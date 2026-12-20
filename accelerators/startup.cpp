// Local b12973 CPU startup control. No service, no mlock, no global cache changes.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using Clock=std::chrono::steady_clock;
static void check(bool ok) { if (!ok) throw std::runtime_error("startup probe failed"); }
static double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
int main(int argc,char **argv) {
    check(argc==2);
    std::string first=argv[1];
    const std::string tail="00001-of-00002.gguf";
    check(first.size()>tail.size() && first.substr(first.size()-tail.size())==tail);
    std::string lookup=first.substr(0,first.size()-tail.size())+"00002-of-00002.gguf";
    const long page=sysconf(_SC_PAGESIZE);
    check(page>0);
    const auto start=Clock::now();
    int fd=open(lookup.c_str(),O_RDONLY);
    struct stat st;
    check(fd>=0 && fstat(fd,&st)==0 && st.st_size==11520258240LL);
    auto buf=static_cast<unsigned char*>(mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0));
    check(buf!=MAP_FAILED);
    const auto mapped=Clock::now();
    std::vector<unsigned char> residency((st.st_size+page-1)/page);
    auto resident=[&](){
        check(mincore(buf,st.st_size,residency.data())==0);
        return std::count_if(residency.begin(),residency.end(),[](auto x){return (x&1)!=0;});
    };
    auto before=resident();
    auto touch=Clock::now();
    volatile unsigned char sink=0;
    for (off_t i=0;i<st.st_size;i+=page) sink^=buf[i];
    const auto touched=Clock::now();
    auto after=resident();
    check(munmap(buf,st.st_size)==0 && close(fd)==0);
    const auto load=Clock::now();
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    m.load_mode=LLAMA_LOAD_MODE_MMAP;
    m.lazy_mode=LLAMA_LAZY_MODE_OFF;
    m.use_extra_bufts=false;
    auto model=llama_model_load_from_file(first.c_str(),m);
    check(model);
    const auto loaded=Clock::now();
    auto p=llama_context_default_params();
    p.n_threads=p.n_threads_batch=2;
    p.n_ctx=p.n_batch=p.n_ubatch=256;
    p.op_offload=p.offload_kqv=false;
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
    const auto request=Clock::now();
    check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
    auto scores=llama_get_logits_ith(ctx,n-1);
    check(scores);
    const auto evaluated=Clock::now();
    int width=llama_vocab_n_tokens(vocab);
    auto best=std::max_element(scores,scores+width);
    const auto done=Clock::now();
    check(std::all_of(scores,scores+width,[](float x){return std::isfinite(x);}));
    std::printf("pages,before,after,lookup_map_ms,lookup_touch_ms,model_ms,context_and_input_ms,tokens,prefill_ms,request_to_argmax_ms,total_ms,winner\n");
    std::printf("%zu,%ld,%ld,%.4f,%.4f,%.4f,%.4f,%d,%.4f,%.4f,%.4f,%ld\n",
        residency.size(),long(before),long(after),ms(start,mapped),ms(touch,touched),ms(load,loaded),
        ms(loaded,request),n,ms(request,evaluated),ms(request,done),ms(start,done),long(best-scores));
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
