// Private, single-model b12973 research server. Forward every other op to the native backend.
#include "adreno.hpp"
#include "ggml-cpu-impl.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <mutex>

namespace {
constexpr uint32_t k=2048, n=12288, max_batch=512, max_weights=30;
constexpr uint32_t bytes_per_weight=k/256*176*n;

bool eligible(const ggml_tensor *dst) {
    if (dst->op!=GGML_OP_MUL_MAT || dst->src[2]) return false;
    auto w=dst->src[0], x=dst->src[1];
    if (w->type!=GGML_TYPE_Q5_K || w->ne[0]!=k || w->ne[1]!=n || ggml_nrows(w)!=n ||
        x->type!=GGML_TYPE_F32 || x->ne[0]!=k || x->ne[1]<32 || x->ne[1]>max_batch ||
        ggml_nrows(x)!=x->ne[1] || dst->type!=GGML_TYPE_F32 || dst->ne[0]!=n ||
        ggml_nrows(dst)!=x->ne[1] || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) return false;
    int layer=-1, consumed=0;
    std::sscanf(w->name,"blk.%d.attn_qkv_gate.weight%n",&layer,&consumed);
    return consumed>0 && w->name[consumed]=='\0' && layer>=0 && layer<40;
}

struct Runtime {
    Adreno vk;
    struct Entry { const void *data; uint32_t offset; };
    // The test runner loads a single immutable GGUF per process.
    std::map<std::string,Entry> weights;
    std::mutex mutex;
    unsigned calls=0;
    Runtime() {
        const char *path=std::getenv("X2_TILE_SHADER");
        if (!path) throw std::runtime_error("missing tile32 shader path");
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        auto bytes=f.tellg();
        if (bytes<=0 || size_t(bytes)%4) throw std::runtime_error("invalid tile32 shader");
        std::vector<uint32_t> code(size_t(bytes)/4);
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(code.data()),bytes)) throw std::runtime_error("short shader read");
        vk.init(code,{bytes_per_weight*max_weights,k*max_batch*4,n*max_batch*4},false,bytes_per_weight);
    }
    void compute(ggml_tensor *dst) {
        std::lock_guard<std::mutex> lock(mutex);
        auto w=dst->src[0], x=dst->src[1];
        auto it=weights.find(w->name);
        if (it==weights.end()) {
            if (weights.size()>=max_weights) throw std::runtime_error("weight slots exceeded");
            auto offset=uint32_t(weights.size())*bytes_per_weight;
            it=weights.emplace(w->name,Entry{nullptr,offset}).first;
        }
        if (it->second.data!=w->data) {
            std::memcpy(static_cast<char*>(vk.buffers[0].mapped)+it->second.offset,w->data,bytes_per_weight);
            it->second.data=w->data;
        }
        vk.record(k,n,x->ne[1],16,32,Adreno::Chain::projection,{},it->second.offset);
        vk.compute(x->data,ggml_nbytes(x),dst->data,ggml_nbytes(dst));
        ++calls;
        if (calls==1 || calls%30==0)
            std::fprintf(stderr,"x2-tile32 calls=%u weights=%zu batch=%ld\n",calls,weights.size(),long(x->ne[1]));
    }
};
}

extern "C" bool ggml_cpu_extra_compute_forward(ggml_compute_params *params,ggml_tensor *dst) {
    using Original=bool(*)(ggml_compute_params *,ggml_tensor *);
    static auto original=reinterpret_cast<Original>(dlsym(RTLD_NEXT,"ggml_cpu_extra_compute_forward"));
    if (!original) {
        std::fputs("x2-tile32: incompatible GGML runtime\n",stderr);
        std::_Exit(EXIT_FAILURE);
    }
    if (params->use_ref || !eligible(dst)) return original(params,dst);
    // The graph executor synchronizes the team before consuming the output of this node.
    if (params->ith==0) {
        try {
            static Runtime runtime;
            runtime.compute(dst);
        } catch (const std::exception &e) {
            std::fprintf(stderr,"x2-tile32 failed: %s\n",e.what());
            std::_Exit(EXIT_FAILURE);
        }
    }
    return true;
}
