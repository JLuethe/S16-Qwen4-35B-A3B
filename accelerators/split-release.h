// Only for the pinned Linux b12973 one-shot HTP worker. No other registry users.
#include "ggml-backend-impl.h"
#include <dlfcn.h>
#include <cstring>
#include <new>

static void release_worker_registry(ggml_backend_reg_t reg) {
    // b12973 allocates its registry context with new but freeing a backend only
    // deletes the backend wrapper. Release the session while FastRPC is live.
    auto path=std::string(std::getenv("LAB_LIB"))+"/libggml-hexagon.so";
    void *module=dlopen(path.c_str(),RTLD_NOW|RTLD_NOLOAD);
    check(module && reg && reg->api_version==GGML_BACKEND_API_VERSION && reg->context,"HTP registry");
    auto get_reg=reinterpret_cast<ggml_backend_reg_t(*)()>(dlsym(module,"ggml_backend_hexagon_reg"));
    auto destroy=reinterpret_cast<void(*)(void*)>(dlsym(module,"_ZN21ggml_hexagon_registryD1Ev"));
    check(get_reg && get_reg()==reg && destroy && ggml_backend_reg_dev_count(reg)==1,"HTP ABI mismatch");
    void *context=reg->context;
    destroy(context);
    reg->context=nullptr;
    ::operator delete(context);
    dlclose(module);
    std::fprintf(stderr,"worker registry released\n");
}
