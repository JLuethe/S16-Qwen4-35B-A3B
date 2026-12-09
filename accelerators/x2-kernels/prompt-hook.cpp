// Opt-in adapter for the single-slot benchmark server, built against its exact GGML headers.
// Original weights stay on the CPU. Only contiguous batched Qwen4 QKV|Z projections enter here.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu-impl.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32p_f32p/kai_matmul_clamp_f32_f32p2vlx1_f32p2vlx1b_2vlx2vl_sme_mopa.h"
#include "kai/ukernels/matmul/pack/kai_lhs_pack_f32p2vlx1_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme.h"
#include "kai/ukernels/matmul/matmul_clamp_fp32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme_mopa.h"
#include "kai/ukernels/matmul/pack/kai_lhs_pack_bf16p2vlx2_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <asm/hwcap.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/auxv.h>
#include <vector>

namespace {
constexpr size_t k=2048, n=12288, max_batch=512;
using Bytes=std::vector<uint8_t>;
#define SME(op) kai_##op##_matmul_clamp_f32_f32p2vlx1_f32p2vlx1b_2vlx2vl_sme_mopa

#define BF16(op) kai_##op##_matmul_clamp_f32_bf16p2vlx2_bf16p2vlx2_2vlx2vl_sme_mopa

struct Config {
    std::string mode;
    bool vulkan,bfloat,parallel_pack;
    int layers,cold_min;
    Config() {
        const char *setting=std::getenv("X2_PROMPT_ENGINE");
        mode=setting ? setting : "";
        vulkan=mode=="vulkan";
        bfloat=mode=="sme-bf16";
        parallel_pack=bfloat || mode=="sme-parpack";
        if (!vulkan && !parallel_pack && mode!="sme") throw std::runtime_error("invalid X2_PROMPT_ENGINE");
        if (bfloat && !(getauxval(AT_HWCAP2)&HWCAP2_SME_B16F32))
            throw std::runtime_error("SME BF16 to FP32 unavailable");
        const char *cap=std::getenv("X2_PROMPT_LAYERS");
        layers=cap ? std::stoi(cap) : 30;
        const char *threshold=std::getenv("X2_PROMPT_COLD_MIN");
        cold_min=threshold ? std::stoi(threshold) : 64;
        if (cold_min<64 || cold_min>512) throw std::runtime_error("invalid first-use batch threshold");
        if (layers<1 || layers>30) throw std::runtime_error("invalid packed-layer cap");
        if (!vulkan && !(getauxval(AT_HWCAP2)&HWCAP2_SME_F32F32))
            throw std::runtime_error("SME FP32 unavailable");
    }
};

int matching_layer(const ggml_tensor *dst, int cap) {
    const auto *w=dst->src[0], *x=dst->src[1];
    if (dst->src[2] || w->type!=GGML_TYPE_Q5_K || w->ne[0]!=k || w->ne[1]!=n ||
        ggml_nrows(w)!=n || x->type!=GGML_TYPE_F32 || x->ne[0]!=k || x->ne[1]<64 ||
        x->ne[1]>int64_t(max_batch) || ggml_nrows(x)!=x->ne[1] || dst->type!=GGML_TYPE_F32 ||
        dst->ne[0]!=n || ggml_nrows(dst)!=x->ne[1] ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) return -1;
    int layer=-1,end=0;
    std::sscanf(w->name,"blk.%d.attn_qkv_gate.weight%n",&layer,&end);
    // Three recurrent blocks in each group of four, in this specific GGUF.
    if (!end || w->name[end] || layer<0 || layer>=40 || layer%4==3 || layer-layer/4>=cap) return -1;
    return layer;
}

struct Trace {
    unsigned calls=0, weights=0;
    void record(const char *engine,size_t batch,bool added) {
        if (added) ++weights;
        ++calls;
        if (added || calls%30==0)
            std::fprintf(stderr,"x2-prompt %s weights=%u batch=%zu\n",engine,weights,batch);
    }
};

struct Sme {
    const size_t mr=SME(get_mr)(),nr=SME(get_nr)(),kr=SME(get_kr)(),sr=SME(get_sr)();
    std::array<Bytes,40> packed;
    Bytes lhs;
    Trace trace;
    std::array<std::vector<Bytes>,40> slices;

    void pack(const ggml_tensor *w,size_t begin,size_t count,Bytes &rhs,bool bf16) {
        auto decode=ggml_get_type_traits(w->type)->to_float;
        // BF16's packer accepts K-by-N. Transpose one output panel at a time.
        const size_t panel=bf16 ? nr : count;
        std::vector<float> floats(panel*k),bias(panel,0.f);
        std::vector<float> transposed(bf16 ? panel*k : 0);
        rhs.resize(bf16 ? kai_get_rhs_packed_size_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme(count,k) :
                   kai_get_rhs_packed_size_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme(count,k));
        for (size_t first=0;first<count;first+=panel) {
            const size_t width=std::min(panel,count-first);
            for (size_t i=0;i<width;++i)
                decode(static_cast<const uint8_t*>(w->data)+(begin+first+i)*w->nb[1],floats.data()+i*k,k);
            if (bf16) {
                for (size_t j=0;j<k;j+=16)
                    for (size_t i=0;i<width;++i)
                        for (size_t t=0;t<16;++t) transposed[(j+t)*width+i]=floats[i*k+j+t];
                kai_run_rhs_pack_kxn_bf16p2vlx2b_f32_x32_sme(1,width,k,nr,2,1,width*4,
                    transposed.data(),bias.data(),nullptr,rhs.data()+BF16(get_rhs_packed_offset)(first,k),0,nullptr);
            } else {
                kai_run_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme(1,count,k,nr,kr,sr,k*4,
                    floats.data(),bias.data(),nullptr,rhs.data(),0,nullptr);
            }
        }
    }

    void compute(ggml_compute_params *p,ggml_tensor *dst,int layer,const Config &config) {
        const size_t m=dst->ne[1];
        auto &rhs=packed[layer];
        auto &workers=slices[layer];
        if (p->ith==0) {
            const bool added=config.parallel_pack ? workers.empty() : rhs.empty();
            if (config.parallel_pack) {
                if (workers.size()!=size_t(p->nth)) {
                    workers.clear();
                    workers.resize(p->nth);
                }
            } else if (added) {
                pack(dst->src[0],0,n,rhs,false);
            }
            const auto *x=static_cast<const float*>(dst->src[1]->data);
            if (config.bfloat) {
                lhs.resize(kai_get_lhs_packed_size_lhs_pack_bf16p2vlx2_f32_sme(m,k,mr,2,sr));
                kai_run_lhs_pack_bf16p2vlx2_f32_sme(m,k,mr,2,sr,0,x,k*4,lhs.data());
            } else {
                lhs.resize(kai_get_lhs_packed_size_lhs_pack_f32p2vlx1_f32_sme(m,k,mr,kr,sr));
                kai_run_lhs_pack_f32p2vlx1_f32_sme(m,k,mr,kr,sr,0,x,k*4,lhs.data());
            }
            trace.record(config.mode.c_str(),m,added);
        }
        ggml_barrier(p->threadpool);
        const size_t tiles=(n+nr-1)/nr;
        const size_t begin=tiles*p->ith/p->nth*nr;
        const size_t end=std::min(n,tiles*(p->ith+1)/p->nth*nr);
        if (begin>=end) return;
        const uint8_t *weight;
        if (config.parallel_pack) {
            auto &slice=workers[p->ith];
            if (slice.empty()) pack(dst->src[0],begin,end-begin,slice,config.bfloat);
            weight=slice.data();
        } else {
            weight=rhs.data()+SME(get_rhs_packed_offset)(begin,k);
        }
        float *out=static_cast<float*>(dst->data)+begin;
        if (config.bfloat)
            BF16(run)(m,end-begin,k,lhs.data(),weight,out,n*4,4,-INFINITY,INFINITY);
        else
            SME(run)(m,end-begin,k,lhs.data(),weight,out,n*4,4,-INFINITY,INFINITY);
        // GGML joins the worker team at the graph node boundary.
    }
};

using Context=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
using Buffer=std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)>;
struct Weight {
    Context ctx{nullptr,ggml_free};
    Buffer buf{nullptr,ggml_backend_buffer_free};
    ggml_tensor *tensor=nullptr;
};
struct Plan {
    Context ctx{nullptr,ggml_free};
    ggml_tensor *x=nullptr,*y=nullptr;
    ggml_cgraph *graph=nullptr;
};
struct Vulkan {
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend{nullptr,ggml_backend_free};
    std::array<Weight,40> weights;
    Buffer input{nullptr,ggml_backend_buffer_free}, output{nullptr,ggml_backend_buffer_free};
    std::array<Plan,40> plans;
    Trace trace;
    Vulkan() {
        auto device=ggml_backend_dev_by_name("Vulkan0");
        if (!device) {
            const char *plugin=std::getenv("GGML_BACKEND_PATH");
            if (plugin) ggml_backend_load(plugin);
            device=ggml_backend_dev_by_name("Vulkan0");
        }
        if (!device) throw std::runtime_error("Vulkan0 unavailable");
        backend.reset(ggml_backend_dev_init(device,nullptr));
        if (!backend) throw std::runtime_error("Vulkan init failed");
        Context ctx(ggml_init({16384,nullptr,true}),ggml_free);
        if (!ctx) throw std::bad_alloc();
        auto type=ggml_backend_get_default_buffer_type(backend.get());
        auto scratch=[&](size_t width) {
            auto tensor=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,width,max_batch);
            return ggml_backend_alloc_buffer(backend.get(),ggml_backend_buft_get_alloc_size(type,tensor));
        };
        input.reset(scratch(k));
        output.reset(scratch(n));
        if (!input || !output) throw std::bad_alloc();
    }
    void compute(ggml_tensor *dst,int layer) {
        const size_t m=dst->ne[1];
        auto &w=weights[layer];
        const bool added=!w.tensor;
        if (added) {
            w.ctx.reset(ggml_init({16384,nullptr,true}));
            if (!w.ctx) throw std::bad_alloc();
            w.tensor=ggml_new_tensor_2d(w.ctx.get(),GGML_TYPE_Q5_K,k,n);
            w.buf.reset(ggml_backend_alloc_ctx_tensors(w.ctx.get(),backend.get()));
            if (!w.buf) throw std::bad_alloc();
            ggml_backend_tensor_set(w.tensor,dst->src[0]->data,0,ggml_nbytes(w.tensor));
        }
        auto &plan=plans[layer];
        if (!plan.ctx || plan.x->ne[1]!=int64_t(m)) {
            plan.ctx.reset(ggml_init({32768,nullptr,true}));
            if (!plan.ctx) throw std::bad_alloc();
            plan.x=ggml_new_tensor_2d(plan.ctx.get(),GGML_TYPE_F32,k,m);
            plan.y=ggml_mul_mat(plan.ctx.get(),w.tensor,plan.x);
            if (!ggml_backend_supports_op(backend.get(),plan.y))
                throw std::runtime_error("unsupported Vulkan projection");
            if (ggml_backend_tensor_alloc(input.get(),plan.x,ggml_backend_buffer_get_base(input.get()))!=GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(output.get(),plan.y,ggml_backend_buffer_get_base(output.get()))!=GGML_STATUS_SUCCESS)
                throw std::runtime_error("failed to bind Vulkan scratch");
            plan.graph=ggml_new_graph_custom(plan.ctx.get(),16,false);
            ggml_build_forward_expand(plan.graph,plan.y);
        }
        ggml_backend_tensor_set(plan.x,dst->src[1]->data,0,ggml_nbytes(plan.x));
        if (ggml_backend_graph_compute(backend.get(),plan.graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Vulkan graph execution failed");
        ggml_backend_tensor_get(plan.y,dst->data,0,ggml_nbytes(plan.y));
        trace.record("vulkan",m,added);
    }
};
}

extern "C" bool ggml_cpu_extra_compute_forward(ggml_compute_params *p,ggml_tensor *dst) {
    using Forward=bool(*)(ggml_compute_params*,ggml_tensor*);
    static auto original=reinterpret_cast<Forward>(dlsym(RTLD_NEXT,"ggml_cpu_extra_compute_forward"));
    if (!original) std::_Exit(EXIT_FAILURE);
    if (p->use_ref || dst->op!=GGML_OP_MUL_MAT) return original(p,dst);
    try {
        static const Config config;
        const int layer=matching_layer(dst,config.layers);
        static std::array<std::atomic<bool>,40> ready{};
        if (layer<0 || (dst->ne[1]<config.cold_min && !ready[layer].load(std::memory_order_acquire)))
            return original(p,dst);
        if (config.vulkan) {
            if (p->ith==0) {
                static Vulkan gpu;
                gpu.compute(dst,layer);
            }
        } else {
            static Sme cpu;
            cpu.compute(p,dst,layer,config);
        }
        if (p->ith==0 && config.cold_min>64 && dst->ne[1]>=config.cold_min)
            ready[layer].store(true,std::memory_order_release);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"x2-prompt failed: %s\n",e.what());
        std::_Exit(EXIT_FAILURE);
    }
    return true;
}
