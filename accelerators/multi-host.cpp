// Single-context CPU graph with an HTP projection tail per transformer block.
#include "llama.h"
#include "ggml-backend.h"
#include "live-channel.h"
#include "multi-link.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <sys/socket.h>
static void require(bool ok) { if(!ok) std::abort(); }
static double now() {
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#ifdef X2_PROFILE
#include "decode-profile.h"
#endif
static std::atomic<int> active{-1},calls{0};
extern "C" int x2_prefix_rows(const ggml_tensor *t,int ith) {
    int l=active.load();
    if(l<0 || !t->src[0] || weight(l)!=t->src[0]->name) return 0;
    auto x=t->src[1];
    require(x && t->src[0]->type==GGML_TYPE_Q8_0 && x->type==GGML_TYPE_F32 &&
        t->type==GGML_TYPE_F32 && x->ne[0]==2048 && t->ne[0]==columns(l) &&
        x->ne[1]==16 && t->ne[1]==16 && ggml_nelements(x)==16*2048 &&
        ggml_nelements(t)==16*columns(l) && ggml_is_contiguous(x) && ggml_is_contiguous(t));
    if(!ith) ++calls;
    return 12;
}
struct Sample {
    Slot *slots;
    int depth,l=0,ticket=0;
    bool hybrid=false,pending=false,enabled=false;
    double sent=0, copied=0, queued=0;
    bool routes=std::getenv("X2_TRACE_ROUTES");
    int prompt=-1;
    int split=-1; // Enable true partitioning only for selected layers.
    int shadow=-1; // 0 keeps CPU outputs, bits 0..3 inject individual HTP tails.
    bool trace=std::getenv("X2_TRACE_QUEUE");
    bool adaptive=std::getenv("X2_ADAPT"), offload=false;
    int issued=0,observed[2]={0,0};
    double margin[2]={0,0};
    std::vector<std::vector<float>> ref;
};
// Diagnostic only. Never request device reads or use these timings for speed.
static bool fingerprint(ggml_tensor *t,bool ask,void *) {
    if(ask) return t->op!=GGML_OP_NONE && (t->type==GGML_TYPE_F32 ||
        t->type==GGML_TYPE_F16 || t->type==GGML_TYPE_I32) && ggml_is_contiguous(t);
    require(t->buffer && ggml_backend_buffer_is_host(t->buffer));
    const auto *bytes=static_cast<const unsigned char *>(t->data);
    const size_t n=ggml_nbytes(t);
    unsigned long long sum=14695981039346656037ULL;
    for(size_t i=0;i<n;i++) sum=(sum^bytes[i])*1099511628211ULL;
    std::printf("op %s %s %zu %016llx\n",ggml_op_name(t->op),t->name,n,sum);
    return true;
}
static bool route(ggml_tensor *t,bool ask,void *opaque) {
    auto &s=*static_cast<Sample*>(opaque);
    int layer=-1;
    if(!s.enabled || s.prompt<0 || std::sscanf(t->name,"ffn_moe_topk-%d",&layer)!=1) return !ask;
    if(ask) return true;
    int n=layer==39?1:16;
    require(layer>=0 && layer<40 && t->type==GGML_TYPE_I32 && t->ne[0]==8 &&
            t->ne[1]==n && ggml_nelements(t)==8*n && t->nb[0]==4 &&
            t->buffer && ggml_backend_buffer_is_host(t->buffer));
    for(int i=0;i<n;++i) {
        int32_t ids[8];
        ggml_backend_tensor_get(t,ids,i*t->nb[1],sizeof(ids));
        std::printf("route %d %d %d %d",s.prompt,int(s.hybrid),layer,n==1?15:i);
        for(auto id:ids) std::printf(" %d",id);
        std::puts("");
    }
    return true;
}
static bool observe(ggml_tensor *t,bool ask,void *opaque) {
    auto &s=*static_cast<Sample*>(opaque);
    if(s.routes && !std::strncmp(t->name,"ffn_moe_topk-",13)) return route(t,ask,opaque);
    int l=s.l;
    if(!s.enabled || l>=s.depth) return !ask;
    bool src=!s.pending && "hc_mixed-"+std::to_string(l)==t->name;
    bool dst=t->op==GGML_OP_MUL_MAT && t->src[0] && weight(l)==t->src[0]->name;
    if(ask) return src || dst;
    auto &slot=s.slots[s.ticket%2];
    if(src) {
        require(t->type==GGML_TYPE_F32 && t->ne[0]==2048 && t->ne[1]==16 &&
                ggml_nelements(t)==32768 && ggml_is_contiguous(t));
        s.sent=now();
        int kind=l%4==3;
        s.offload=s.hybrid && (s.split<0 || (s.split & (1<<l))) && (!s.adaptive || s.observed[kind]<2 || s.margin[kind]>0);
        if(s.hybrid && !s.offload) {
            float tag=-2-s.ticket++;
            require(channel(&tag,1,true));
        }
        if(s.offload) {
            ++s.issued;
            ggml_backend_tensor_get(t,slot.input,12*2048*4,sizeof(slot.input));
            if(s.trace) s.copied=now();
            float tag=s.ticket;
            require(channel(&tag,1,true));
            if(s.trace) s.queued=now();
            if(s.shadow<0) active=l;
        }
        s.pending=true;
    } else {
        double cpu=now();
        require(dst && s.pending && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                ggml_nelements(t)==16*columns(l) && ggml_backend_buffer_is_host(t->buffer));
        active=-1;
        auto n=4*columns(l);
        auto p=static_cast<float*>(t->data)+3*n;
        if(s.offload) {
            if(s.shadow>=0) {
                require(!calls && l<4 && t->ne[0]==columns(l) && t->ne[1]==16);
                auto x=t->src[1];
                require(x && x->type==GGML_TYPE_F32 && x->ne[0]==2048 && x->ne[1]==16 &&
                        ggml_nelements(x)==16*2048 && t->src[0]->type==GGML_TYPE_Q8_0);
            } else require(calls==s.issued && std::all_of(p,p+n,[](float x){return std::isnan(x);}));
            require(ggml_is_contiguous(t->src[1]) && ggml_backend_buffer_is_host(t->src[1]->buffer));
            require(!std::memcmp(slot.input,static_cast<float*>(t->src[1]->data)+12*2048,sizeof(slot.input)));
            float tag=-1;
            require(channel(&tag,1,false) && tag==s.ticket);
            double acknowledged=s.trace?now():0;
            ++s.ticket;
            if(s.shadow>=0) {
                double delta=0, energy=0, peak=0;
                int changed=0;
                for(int k=0;k<n;k++){
                    double a=p[k], b=slot.output[k], d=a-b;
                    require(std::isfinite(a) && std::isfinite(b));
                    changed+=a!=b;
                    peak=std::max(peak,std::abs(d));
                    delta+=d*d;
                    energy+=a*a;
                }
                require(energy>0);
                bool inject=s.shadow & (1<<l);
                std::printf("shadow %d %d %d %d %d %.12g %.12g\n",
                    s.ticket-1,l,inject,n,changed,delta/energy,peak);
                if(inject) std::memcpy(p,slot.output,n*sizeof(float));
            } else std::memcpy(p,slot.output,n*sizeof(float));
            double joined=now(),err=0,power=0;
            int kind=l%4==3;
            if(s.trace) std::printf("host_us %d %d %.3f %.3f %.3f %.3f %.3f %.3f\n",
                s.ticket-1,l,s.sent,s.copied,s.queued,cpu,acknowledged,joined);
            // Model the extra quarter as a third of the measured CPU prefix time.
            s.margin[kind]+=(cpu-s.sent)/3-(joined-cpu);
            ++s.observed[kind];
            for(int k=0;k<n;k++){
                double ref=s.ref[l].empty()?0:s.ref[l][k],d=p[k]-ref;
                err+=d*d;power+=ref*ref;
            }
            require(std::isfinite(err) && (power>0 || s.ref[l].empty()));
            std::printf("projection %d %.2f %.2f %.2f %.9g\n",l,cpu-s.sent,joined-cpu,slot.elapsed,power?err/power:-1);
        } else if(s.hybrid) {
            require(calls==s.issued);
            std::printf("projection %d %.2f 0 0 -1\n",l,cpu-s.sent);
        } else s.ref[l].assign(p,p+n);
        s.pending=false;
        ++s.l;
    }
    return true;
}
int main(int argc,char **argv) {
    require(argc==3);
    const int cases=std::stoi(argv[2]);
    require(cases>=1 && cases<=4);
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    m.load_mode=LLAMA_LOAD_MODE_MMAP;
#ifdef X2_PARTITION
    m.lazy_mode=LLAMA_LAZY_MODE_ON;
#else
    m.lazy_mode=LLAMA_LAZY_MODE_OFF;
#endif
    m.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],m);
    require(model);
    auto p=llama_context_default_params();
    const bool timed=std::getenv("X2_PAIRED");
    require(!std::getenv("X2_ADAPT") || timed);
    const bool longform=std::getenv("X2_LONG");
    p.n_threads=p.n_threads_batch=timed?6:2;
    p.n_ctx=p.n_batch=p.n_ubatch=256;
    p.op_offload=p.offload_kqv=false;
    const bool control=std::getenv("X2_OBSERVER_CONTROL");
    if(control) {
        if(std::getenv("X2_TWO_DECODE")) p.n_threads=2;
        if(std::getenv("X2_TWO_BATCH")) p.n_threads_batch=2;
    }
    require(!control || (timed && !std::getenv("Q4_LIVE_FD")));
    static Slot scratch[2];
    Sample s{control?scratch:transfer_slots(),std::stoi(std::getenv("DEPTH"))};
    require(s.depth>=1 && s.depth<=40); s.ref.resize(s.depth);
    if(const char *mask=std::getenv("X2_SHADOW_MASK")){
        require(timed && !control && !s.adaptive && s.depth==4 && std::getenv("X2_LOGIT_DIR"));
        s.shadow=std::stoi(mask);
        require(s.shadow>=0 && s.shadow<=15 && std::to_string(s.shadow)==mask);
    }
    if(const char *mask=std::getenv("X2_SPLIT_MASK")){
        require(timed && !control && !s.adaptive && s.depth==4 && s.shadow<0);
        s.split=std::stoi(mask);
        require(s.split>=0 && s.split<=15 && std::to_string(s.split)==mask);
    }
    if(!control) {
        float ready=0; require(channel(&ready,1,false) && ready==-1);
        if(s.shadow>=0 || s.split>=0) {
            // Bound each ticket read after startup. Do not retry a stalled projection.
            const timeval limit{2,0};
            require(!setsockopt(std::stoi(std::getenv("Q4_LIVE_FD")),SOL_SOCKET,
                                SO_RCVTIMEO,&limit,sizeof(limit)));
        }
    } else std::puts("control cpu_observer");
    if(s.routes) {
        require(s.split>=0 && std::getenv("X2_LOGIT_DIR"));
        p.cb_eval=route;
        p.cb_eval_user_data=&s;
    }
    auto plain=timed?llama_init_from_model(model,p):nullptr;
    require(!timed || plain);
    const bool inspect=control && std::getenv("X2_FINGERPRINT");
    p.cb_eval=inspect?fingerprint:observe;
    p.cb_eval_user_data=&s;
    auto hybrid=llama_init_from_model(model,p); auto ctx=hybrid;
    require(ctx);
    auto b=llama_batch_ext_init(ctx);
    require(b);
    auto baseline=timed?llama_batch_ext_init(plain):nullptr;
    auto projected=b;
    require(!timed || baseline);
    auto vocab=llama_model_get_vocab(model);
    int width=llama_vocab_n_tokens(vocab);
    const char *noun[]={"number","answer","result","value"};
    const char *expr[]={"27 times 14","89 plus 45","62 minus 11","36 times 19"};
    for(int index=0;index<cases;index++) {
        int i=index;
#ifdef X2_PROFILE
        if(std::getenv("X2_REVERSE")) i=cases-1-index;
#endif
        std::string text=std::string("What is ")+expr[i]+"? Reply with the "+std::string(noun[i])+" only.";
        if(longform) text="Count from one to two hundred in sequence: 1, 2, 3, 4, 5, 6, 7, 8,";
        llama_token ids[64];
        int n=llama_tokenize(vocab,text.data(),text.size(),ids,64,true,false);
        if(longform) {
            require(n>=16 && n<64);
            // Reproducible 16-token history with a counting continuation.
            std::printf("history");
            for(int k=0;k<16;k++) std::printf(" %d",ids[k]);
            std::puts("");
            n=16;
        }
        require(n==16);
        std::vector<int> sequences[2];
        double totals[2],prefills[2];
        for(int pass=(timed && !index)?-1:0;pass<2;pass++) {
            const int h=pass<0?0:(pass^(timed?(i&1):0));
            if(control && std::getenv("X2_COMPARE_ROWS")){
                if(h) setenv("X2_SINGLE_ROW","1",1);
                else unsetenv("X2_SINGLE_ROW");
                ctx=plain;
                b=baseline;
            } else {
                ctx=timed && !h?plain:hybrid;
                b=timed && !h?baseline:projected;
            }
            s.prompt=pass<0?-1:i;
            s.l=0; s.issued=0; calls=0; s.hybrid=h && !control;
            llama_memory_clear(llama_get_memory(ctx),true);
            int pos=0,token=-1;
            double start=now(),prefill=0;
            std::vector<int> seq;
            for(int step=0;step<std::stoi(std::getenv("STEPS"));step++) {
                s.enabled=step==0;
                llama_batch_ext_clear(b);
                int count=step?1:n;
                for(int j=0;j<count;j++,pos++) {
                    int r=llama_batch_ext_add_token(b,0,step?token:ids[j]);
                    require(r>=0 && llama_batch_ext_set_pos(b,r,&pos) && llama_batch_ext_set_output_logits(b,r,j==count-1));
                }
#ifdef X2_PROFILE
                rusage before{},after{};
                require(!getrusage(RUSAGE_SELF,&before));
                used=0;
                double begin=now();
#endif
                require(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
#ifdef X2_PROFILE
                double wall=now()-begin;
                require(!getrusage(RUSAGE_SELF,&after));
                if(pass>=0 && !h && step) {
                    std::printf("faults %d %d %ld %ld\n",i,step,after.ru_minflt-before.ru_minflt,
                                after.ru_majflt-before.ru_majflt);
                    dump_profile(i,step,wall);
                }
#endif
                if(ctx==hybrid && !inspect) require(s.l==s.depth && !s.pending);
                auto scores=llama_get_logits_ith(ctx,count-1);
                require(scores && std::all_of(scores,scores+width,[](float f){return std::isfinite(f);}));
                token=int(std::max_element(scores,scores+width)-scores);
                if((control || timed) && pass>=0 && std::getenv("X2_LOGIT_DIR")){
                    std::string path=std::string(std::getenv("X2_LOGIT_DIR"))+"/"+
                        std::to_string(i)+"-"+std::to_string(h)+"-"+std::to_string(step)+".f32";
                    FILE *f=std::fopen(path.c_str(),"wbx");
                    require(f && std::fwrite(scores,sizeof(float),width,f)==size_t(width));
                    require(std::fclose(f)==0);
                }
                if(!step) prefill=now()-start;
                seq.push_back(token);
                if(pass<0) break;
                if(llama_vocab_is_eog(vocab,token)) break;
            }
            double elapsed=now()-start;
            sequences[h]=seq; totals[h]=elapsed; prefills[h]=prefill;
        }
        for(int h=0;h<2;h++) {
            std::printf("sequence %d %d %.2f %.2f",i,h,prefills[h],totals[h]);
            for(int id:sequences[h]) std::printf(" %d",id);
            std::puts("");
        }
        std::fflush(stdout);
    }
    if(timed){ llama_batch_ext_free(baseline); llama_free(plain); }
    llama_batch_ext_free(projected);
    llama_free(hybrid);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
