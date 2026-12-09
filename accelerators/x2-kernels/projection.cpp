#include "adreno.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32p_f32p/kai_matmul_clamp_f32_f32p2vlx1_f32p2vlx1b_2vlx2vl_sme_mopa.h"
#include "kai/ukernels/matmul/pack/kai_lhs_pack_f32p2vlx1_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme.h"
#include <algorithm>
#include <asm/hwcap.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <omp.h>
#include <random>
#include <sys/auxv.h>
#include <sys/prctl.h>

constexpr size_t k=2048, n=12288;
using Bytes=std::vector<uint8_t>;
using Floats=std::vector<float>;
using Clock=std::chrono::steady_clock;
static double elapsed_ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static Bytes weights(const char *path) {
    ggml_context *meta=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> file(gguf_init_from_file(path,{true,&meta}),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(meta,ggml_free);
    const char *name="blk.0.attn_qkv_gate.weight";
    if (!file || !ctx) throw std::runtime_error("failed to read GGUF");
    const auto id=gguf_find_tensor(file.get(),name);
    const auto *tensor=ggml_get_tensor(meta,name);
    if (id<0 || !tensor || tensor->ne[0]!=k || tensor->ne[1]!=n || tensor->type!=GGML_TYPE_Q5_K ||
        gguf_get_tensor_size(file.get(),id)!=n*ggml_row_size(GGML_TYPE_Q5_K,k))
        throw std::runtime_error("unexpected projection type or dimensions");
    Bytes data(gguf_get_tensor_size(file.get(),id));
    std::ifstream input(path,std::ios::binary);
    input.seekg(gguf_get_data_offset(file.get())+gguf_get_tensor_offset(file.get(),id));
    if (!input.read(reinterpret_cast<char*>(data.data()),data.size())) throw std::runtime_error("short weight read");
    return data;
}
static Floats expand(const Bytes &raw) {
    Floats w(n*k);
    auto decode=ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float;
    for (size_t r=0;r<n;++r) decode(raw.data()+r*ggml_row_size(GGML_TYPE_Q5_K,k),w.data()+r*k,k);
    return w;
}
template<typename Compute>
static void measure(Compute compute,Floats &out) {
    Floats first(out.size());
    for (int i=0;i<11;++i) {
        auto start=Clock::now();
        compute();
        double ms=elapsed_ms(start);
        if (i==0) first=out;
        else if (first!=out) throw std::runtime_error("inconsistent output across identical requests");
        if (i>=2) std::printf("sample_ms %.6f\n",ms);
    }
}
static void cpu(const Bytes &raw,const Floats &x,Floats &out,size_t m) {
    auto start=Clock::now();
    auto params=ggml_threadpool_params_default(12);
    params.strict_cpu=true;
    for (int i=6;i<18;++i) params.cpumask[i]=true;
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&params),ggml_threadpool_free);
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_cpu_init(),ggml_backend_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    if (!ctx || !pool || !backend) throw std::runtime_error("CPU init");
    ggml_backend_cpu_set_threadpool(backend.get(),pool.get());
    ggml_backend_cpu_set_n_threads(backend.get(),12);
    auto w=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_Q5_K,k,n);
    auto a=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,k,m);
    auto y=ggml_mul_mat(ctx.get(),w,a);
    auto graph=ggml_new_graph_custom(ctx.get(),16,false);
    ggml_build_forward_expand(graph,y);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("CPU tensor allocation");
    ggml_backend_tensor_set(w,raw.data(),0,raw.size());
    std::printf("prepare_ms %.4f\nweight_bytes %zu\n",elapsed_ms(start),raw.size());
    measure([&] {
        ggml_backend_tensor_set(a,x.data(),0,x.size()*sizeof(float));
        if (ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("GGML compute");
        ggml_backend_tensor_get(y,out.data(),0,out.size()*sizeof(float));
    },out);
    ggml_backend_cpu_set_threadpool(backend.get(),nullptr);
}
#define SME_FN(op) kai_##op##_matmul_clamp_f32_f32p2vlx1_f32p2vlx1b_2vlx2vl_sme_mopa
static void sme(const Bytes &raw,const Floats &x,Floats &out,size_t m) {
    auto flags=getauxval(AT_HWCAP2);
    if (!(flags&HWCAP2_SME_F32F32) || !(flags&HWCAP2_SVE2)) throw std::runtime_error("SME F32 or SVE2 unavailable");
    const int svl=prctl(PR_SME_GET_VL);
    if (svl<0) throw std::runtime_error("cannot query streaming vector length");
    std::printf("device KleidiAI SME F32 MOPA, SVL %d bytes\n",svl & PR_SME_VL_LEN_MASK);
    auto start=Clock::now();
    const size_t mr=SME_FN(get_mr)(),nr=SME_FN(get_nr)(),kr=SME_FN(get_kr)(),sr=SME_FN(get_sr)();
    Bytes rhs(kai_get_rhs_packed_size_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme(n,k));
    Bytes lhs(kai_get_lhs_packed_size_lhs_pack_f32p2vlx1_f32_sme(m,k,mr,kr,sr));
    {
        auto floats=expand(raw);
        Floats bias(n,0.0f);
        kai_run_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme(1,n,k,nr,kr,sr,k*4,floats.data(),bias.data(),nullptr,rhs.data(),0,nullptr);
    }
    std::printf("prepare_ms %.4f\nweight_bytes %zu\n",elapsed_ms(start),rhs.size());
    measure([&] {
        kai_run_lhs_pack_f32p2vlx1_f32_sme(m,k,mr,kr,sr,0,x.data(),k*4,lhs.data());
        #pragma omp parallel num_threads(12)
        {
            const size_t worker=omp_get_thread_num(),workers=omp_get_num_threads();
            const size_t tiles=(n+nr-1)/nr;
            const size_t begin=tiles*worker/workers*nr;
            const size_t end=std::min(n,tiles*(worker+1)/workers*nr);
            if (begin<end)
                SME_FN(run)(m,end-begin,k,lhs.data(),rhs.data()+SME_FN(get_rhs_packed_offset)(begin,k),
                            out.data()+begin,n*4,4,-INFINITY,INFINITY);
        }
    },out);
}
static void gpu(const char *path,const Bytes &raw,const Floats &x,Floats &out,size_t m) {
    auto start=Clock::now();
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    auto bytes=f.tellg();
    if (bytes<=0 || size_t(bytes)%4) throw std::runtime_error("invalid SPIR-V");
    std::vector<uint32_t> code(size_t(bytes)/4);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(code.data()),bytes)) throw std::runtime_error("short SPIR-V read");
    Adreno vk;
    vk.init(code,{raw.size(),x.size()*4,out.size()*4});
    std::memcpy(vk.buffers[0].mapped,raw.data(),raw.size());
    vk.record(k,n,m);
    std::printf("device %s\nprepare_ms %.4f\nweight_bytes %zu\n",vk.name.c_str(),elapsed_ms(start),raw.size());
    measure([&]{vk.compute(x.data(),x.size()*4,out.data(),out.size()*4);},out);
}
static void verify(const Bytes &raw,const Floats &input,const Floats &out,size_t m) {
    const auto fp=expand(raw);
    double worst_rms=0,worst_peak=0;
    for (size_t token=0;token<m;++token) {
        double sqerr=0,sqref=0,maxerr=0,peak=0;
        for (size_t row=0;row<n;++row) {
            double reference=0;
            for (size_t j=0;j<k;++j) reference+=double(fp[row*k+j])*input[token*k+j];
            double error=out[token*n+row]-reference;
            if (!std::isfinite(error)) throw std::runtime_error("non-finite output");
            sqerr+=error*error; sqref+=reference*reference;
            maxerr=std::max(maxerr,std::abs(error)); peak=std::max(peak,std::abs(reference));
        }
        worst_rms=std::max(worst_rms,std::sqrt(sqerr/sqref));
        worst_peak=std::max(worst_peak,maxerr/peak);
    }
    std::printf("relative_rms %.9g\npeak_fraction %.9g\n",worst_rms,worst_peak);
    if (worst_rms>0.01 || worst_peak>0.04) throw std::runtime_error("numerical tolerance exceeded");
}
int main(int argc,char **argv) {
    if (argc!=5) return 2;
    try {
        const std::string mode=argv[2];
        const size_t m=std::stoul(argv[3]);
        if (m!=1 && m!=8 && m!=32 && m!=64 && m!=214) throw std::runtime_error("unsupported prompt batch");
        const auto raw=weights(argv[1]);
        Floats x(m*k),out(m*n);
        std::mt19937 rng(42);
        for (auto &v:x) v=(int(rng()%8193)-4096)/4096.f;
        if (mode=="cpu") cpu(raw,x,out,m);
        else if (mode=="sme") sme(raw,x,out,m);
        else if (mode=="gpu") gpu(argv[4],raw,x,out,m);
        else throw std::runtime_error("expected cpu, sme or gpu");
        verify(raw,x,out,m);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
