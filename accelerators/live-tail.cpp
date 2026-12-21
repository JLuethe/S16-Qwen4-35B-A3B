// Default is shadow execution. X2_PARTITION uses a separate 12-row CPU backend.
#include "llama.h"
#include "ggml-backend.h"
#include "live-channel.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef X2_PARTITION
#include "split-hook.h"
#endif
static double now() {
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void require(bool ok) { if (!ok) throw std::runtime_error("live projection check failed"); }
struct Sample {
    bool hybrid=false, enabled=false, sent=false, hit=false, error=false;
    double sent_at=0, cpu_done=0, received=0;
    std::vector<float> input,original,output,prefix;
};
static bool observe(ggml_tensor *t,bool ask,void *opaque) {
    Sample &s=*static_cast<Sample*>(opaque);
    if (!s.enabled || s.hit) return !ask;
    bool source=!s.sent && !std::strcmp(t->name,"hc_mixed-0");
    bool projection=t->op==GGML_OP_MUL_MAT && t->src[0] &&
        !std::strcmp(t->src[0]->name,"blk.0.attn_qkv_gate.weight");
    if (ask) return source || projection;
    auto valid=[](ggml_tensor *a,int k) {
        return a && a->type==GGML_TYPE_F32 && a->ne[0]==k && a->ne[1]==16 &&
            ggml_nelements(a)==k*16 && ggml_is_contiguous(a);
    };
    s.error=true;
    if (source) {
        if(!valid(t,2048)) return false;
        s.input.resize(4*2048);
        ggml_backend_tensor_get(t,s.input.data(),12*2048*4,4*2048*4);
        if(s.hybrid && !channel(s.input.data(),s.input.size(),true)) return false;
#ifdef X2_PARTITION
        if(s.hybrid) split_active=true;
#endif
        s.sent_at=now();
        s.sent=true;
    } else if(projection && s.sent) {
        s.cpu_done=now();
#ifdef X2_PARTITION
        split_active=false;
        if(dispatched.load()!=int(s.hybrid)) return false;
        s.prefix.resize(12*12288);
        ggml_backend_tensor_get(t,s.prefix.data(),0,s.prefix.size()*sizeof(float));
        if(!std::all_of(s.prefix.begin(),s.prefix.end(),[](float v){return std::isfinite(v);})) return false;
#endif
        if(!valid(t,12288) || !valid(t->src[1],2048)) return false;
        std::vector<float> actual(4*2048);
        ggml_backend_tensor_get(t->src[1],actual.data(),12*2048*4,4*2048*4);
        if(actual!=s.input) return false;
        s.original.resize(4*12288);
        ggml_backend_tensor_get(t,s.original.data(),12*12288*4,4*12288*4);
        if(s.hybrid) {
#ifdef X2_PARTITION
            if(!std::all_of(s.original.begin(),s.original.end(),[](float v){return std::isnan(v);})) return false;
#endif
            s.output.resize(4*12288);
            if(!channel(s.output.data(),s.output.size(),false)) return false;
            ggml_backend_tensor_set(t,s.output.data(),12*12288*4,4*12288*4);
        }
        s.received=now();
        s.hit=true;
    } else return false;
    s.error=false;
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
    p.n_threads=p.n_threads_batch=2;
    p.n_ctx=p.n_batch=p.n_ubatch=256;
    p.op_offload=p.offload_kqv=false;
    Sample s;
    p.cb_eval=observe;
    p.cb_eval_user_data=&s;
    auto ctx=llama_init_from_model(model,p);
    require(ctx);
    auto b=llama_batch_ext_init(ctx);
    require(b);
    auto vocab=llama_model_get_vocab(model);
    int width=llama_vocab_n_tokens(vocab);
    const char *noun[]={"number","answer","result","value"};
    const char *expr[]={"27 times 14","89 plus 45","62 minus 11","36 times 19"};
    std::vector<float> prev,prev_out;
    for(int i=0;i<cases;i++) {
        std::string text=std::string("What is ")+expr[i]+"? Reply with the "+std::string(noun[i])+" only.";
        llama_token ids[64];
        int n=llama_tokenize(vocab,text.data(),text.size(),ids,64,true,false);
        require(n==16);
        std::vector<float> inputs[2], originals[2], prefixes[2];
        std::vector<int> sequences[2];
        Sample runs[2];
        double totals[2],prefills[2];
        for(int pass=0;pass<2;pass++) {
            const int h=pass^(i&1);
            s=Sample{};
#ifdef X2_PARTITION
            dispatched=0;
#endif
            s.hybrid=h;
            llama_memory_clear(llama_get_memory(ctx),true);
            int pos=0,token=-1;
            double start=now(),prefill=0;
            std::vector<int> seq;
            for(int step=0;step<8;step++) {
                s.enabled=step==0;
                llama_batch_ext_clear(b);
                int count=step?1:n;
                for(int j=0;j<count;j++,pos++) {
                    int r=llama_batch_ext_add_token(b,0,step?token:ids[j]);
                    require(r>=0 && llama_batch_ext_set_pos(b,r,&pos) && llama_batch_ext_set_output_logits(b,r,j==count-1));
                }
                require(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
                require(s.hit && !s.error);
                auto scores=llama_get_logits_ith(ctx,count-1);
                require(scores && std::all_of(scores,scores+width,[](float f){return std::isfinite(f);}));
                token=int(std::max_element(scores,scores+width)-scores);
                if(!step) prefill=now()-start;
                seq.push_back(token);
                if(llama_vocab_is_eog(vocab,token)) break;
            }
            double elapsed=now()-start;
            inputs[h]=s.input;
            originals[h]=s.original;
            sequences[h]=seq;
            totals[h]=elapsed;
            prefills[h]=prefill;
            prefixes[h]=s.prefix;
            runs[h]=std::move(s);
        }
        require(inputs[0]==inputs[1]);
#ifdef X2_PARTITION
        require(prefixes[0]==prefixes[1]);
        std::fprintf(stderr,"partition case=%d cpu=12 npu=4 untouched=49152 prefix_exact=1\n",i);
#else
        require(originals[0]==originals[1]);
#endif
        const auto &hybrid=runs[1];
        require(hybrid.input!=prev && hybrid.output!=prev_out);
        prev=hybrid.input; prev_out=hybrid.output;
        double e=0,power=0;
        for(size_t k=0;k<hybrid.output.size();k++) {
            double diff=hybrid.output[k]-originals[0][k];
            e+=diff*diff; power+=double(originals[0][k])*originals[0][k];
        }
        require(power>0 && std::isfinite(e/power));
        for(int h=0;h<2;h++) {
            const auto &run=runs[h];
            std::printf("%d %d %.1f %.1f %.3f %.3f %.3f %.9g",i,h,prefills[h],totals[h],run.sent_at,run.cpu_done,run.received,h?e/power:0);
            for(int id:sequences[h]) std::printf(" %d",id);
            std::puts(""); std::fflush(stdout);
        }
    }
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
