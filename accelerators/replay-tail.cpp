// Offline counterfactual. Replace only the last four projected rows in CPU scratch.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
static void check(bool ok) { if (!ok) throw std::runtime_error("tail replay failed"); }

struct State {
    std::vector<float> input, original, replacement;
    std::ofstream routes;
    int hits=0;
    bool error=false;
};
static bool observe(ggml_tensor *t,bool ask,void *opaque) {
    auto &s=*static_cast<State*>(opaque);
    int layer=-1;
    if (s.routes.is_open() && std::sscanf(t->name,"ffn_moe_topk-%d",&layer)==1) {
        if (ask) return true;
        const int n=layer==39 ? 1 : 16;
        if (t->type!=GGML_TYPE_I32 || t->ne[0]!=8 || t->ne[1]!=n || ggml_nelements(t)!=8*n || t->nb[0]!=4) {
            s.error=true;
            return false;
        }
        for (int i=0;i<n;++i) {
            int32_t ids[8];
            ggml_backend_tensor_get(t,ids,i*t->nb[1],sizeof(ids));
            s.routes<<layer<<" "<<(n==1 ? 15 : i);
            for (auto id:ids) s.routes<<" "<<id;
            s.routes<<"\n";
        }
        return true;
    }
    if (ask) return t->op==GGML_OP_MUL_MAT && t->src[0] &&
        !std::strcmp(t->src[0]->name,"blk.0.attn_qkv_gate.weight");
    auto x=t->src[1];
    auto valid=[](ggml_tensor *a,int cols) {
        return a && a->type==GGML_TYPE_F32 && a->ne[0]==cols && a->ne[1]==16 &&
            a->ne[2]==1 && a->ne[3]==1 && ggml_is_contiguous(a);
    };
    if (++s.hits!=1 || !valid(t,12288) || !valid(x,2048)) {
        s.error=true;
        return false;
    }
    s.input.resize(4*2048);
    s.original.resize(4*12288);
    ggml_backend_tensor_get(x,s.input.data(),12*2048*4,4*2048*4);
    ggml_backend_tensor_get(t,s.original.data(),12*12288*4,4*12288*4);
    if (!s.replacement.empty()) ggml_backend_tensor_set(t,s.replacement.data(),12*12288*4,4*12288*4);
    return true;
}
static void save(const std::string &path,const float *data,size_t n) {
    check(std::all_of(data,data+n,[](float f){return std::isfinite(f);}));
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(data),n*4);
    f.close();
    check(f.good());
}
int main(int argc,char **argv) {
    check(argc==3 || argc==4);
    std::string first=argv[1],prefix=argv[2];
    State s;
    if (std::getenv("Q4_TRACE_ROUTES")) {
        s.routes.open(prefix+".routes");
        check(s.routes.good());
    }
    if (argc==4) {
        s.replacement.resize(4*12288);
        std::ifstream in(argv[3],std::ios::binary);
        check(bool(in.read(reinterpret_cast<char*>(s.replacement.data()),s.replacement.size()*4)));
        check(std::all_of(s.replacement.begin(),s.replacement.end(),[](float x){return std::isfinite(x);}));
    }
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    m.load_mode=LLAMA_LOAD_MODE_MMAP;
    m.lazy_mode=LLAMA_LAZY_MODE_OFF;
    m.use_extra_bufts=false;
    auto model=llama_model_load_from_file(first.c_str(),m);
    check(model);
    auto p=llama_context_default_params();
    p.n_threads=p.n_threads_batch=2;
    p.n_ctx=p.n_batch=p.n_ubatch=256;
    p.op_offload=p.offload_kqv=false;
    p.cb_eval=observe;
    p.cb_eval_user_data=&s;
    auto ctx=llama_init_from_model(model,p);
    check(ctx);
    auto b=llama_batch_ext_init(ctx);
    check(b);
    auto vocab=llama_model_get_vocab(model);
    const std::string text="What is 27 times 14? Reply with the number only.";
    llama_token tokens[64];
    int n=llama_tokenize(vocab,text.data(),text.size(),tokens,64,true,false);
    check(n>0 && n<=64);
    for (llama_pos i=0;i<n;i++) {
        auto j=llama_batch_ext_add_token(b,0,tokens[i]);
        check(j>=0 && llama_batch_ext_set_pos(b,j,&i) && llama_batch_ext_set_output_logits(b,j,i==n-1));
    }
    check(n==16);
    check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
    check(s.hits==1 && !s.error);
    if (s.routes.is_open()) {
        s.routes.close();
        check(s.routes.good());
    }
    auto scores=llama_get_logits_ith(ctx,n-1);
    check(scores);
    int width=llama_vocab_n_tokens(vocab);
    save(prefix+".input",s.input.data(),s.input.size());
    save(prefix+".cpu",s.original.data(),s.original.size());
    save(prefix+".logits",scores,width);
    std::printf("hits=%d tokens=%d vocab=%d winner=%ld\n",s.hits,n,width,long(std::max_element(scores,scores+width)-scores));
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
