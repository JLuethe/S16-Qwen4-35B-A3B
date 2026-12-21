// Host-only benchmark of a synchronous, read-only b12973 hardware query.
#define main original_tail_main
#define X2_RELEASE_WORKER
#include "async-tail.cpp"
#undef main

int main(int argc,char **argv){
    if(argc!=2)return 2;
    const int count=std::stoi(argv[1]);
    if(count<1 || count>100)return 2;
    const char *root=std::getenv("LAB_LIB");
    check(root,"LAB_LIB");
    ggml_backend_load_all_from_path(root);
    auto dev=ggml_backend_dev_by_name("HTP0");
    check(dev,"device");
    auto reg=ggml_backend_dev_backend_reg(dev);
    auto be=ggml_backend_dev_init(dev,nullptr);
    check(be && be->context,"session");
    auto lib=dlopen((std::string(root)+"/libggml-hexagon.so").c_str(),RTLD_NOW|RTLD_NOLOAD);
    check(lib,"pinned module");
    using query_t=int(*)(uint64_t,uint32_t*,uint32_t*,uint32_t*,uint64_t*);
    auto query=reinterpret_cast<query_t>(dlsym(lib,"htp_iface_hwinfo"));
    // The pinned ggml_hexagon_session begins with std::string name and remote_handle64.
    static_assert(sizeof(std::string)==32);
    auto name=static_cast<const std::string*>(be->context);
    check(query && *name=="HTP0","session layout");
    uint64_t handle=0;
    memcpy(&handle,static_cast<const char*>(be->context)+sizeof(std::string),sizeof(handle));
    check(handle && handle!=UINT64_MAX,"session handle");
    int result=0;
    puts("sample,us,threads,hvx,hmx,vtcm_bytes");
    for(int i=0;i<count;i++){
        uint32_t threads=0,hvx=0,hmx=0;
        uint64_t vtcm=0;
        auto begin=Clock::now();
        int rc=query(handle,&threads,&hvx,&hmx,&vtcm);
        auto elapsed=us(begin,Clock::now());
        if(rc || threads!=10 || hvx!=8 || hmx!=1 || vtcm!=8388608){
            fprintf(stderr,"query failed or unexpected capabilities rc=%d\n",rc);
            result=3;
            break;
        }
        printf("%d,%.3f,%u,%u,%u,%llu\n",i,elapsed,threads,hvx,hmx,(unsigned long long)vtcm);
    }
    dlclose(lib);
    ggml_backend_free(be);
    release_worker_registry(reg);
    return result;
}
