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
#include <filesystem>
#include <functional>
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
static void measure(Compute compute,Floats &out, const std::function<void()> &report = {}) {
    Floats first(out.size());
    for (int i=0;i<11;++i) {
        auto start=Clock::now();
        compute();
        double ms=elapsed_ms(start);
        if (i==0) first=out;
        else if (first!=out) throw std::runtime_error("inconsistent output across identical requests");
        if (i>=2) {
            std::printf("sample_ms %.6f\n",ms);
            if (report) report();
        }
    }
}
static void backend_projection(const Bytes &raw,const Floats &x,Floats &out,size_t m,bool gated,const char *plugin) {
    auto start=Clock::now();
    auto params=ggml_threadpool_params_default(12);
    params.strict_cpu=true;
    for (int i=6;i<18;++i) params.cpumask[i]=true;
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(nullptr,ggml_threadpool_free);
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(nullptr,ggml_backend_free);
    if (plugin) {
        auto registry=ggml_backend_load(plugin);
        if (!registry || !ggml_backend_reg_dev_count(registry)) throw std::runtime_error("Vulkan plugin unavailable");
        auto device=ggml_backend_reg_dev_get(registry,0);
        std::printf("device %s %s\n",ggml_backend_dev_name(device),ggml_backend_dev_description(device));
        backend.reset(ggml_backend_dev_init(device,nullptr));
    } else {
        pool.reset(ggml_threadpool_new(&params));
        backend.reset(ggml_backend_cpu_init());
        if (!pool || !backend) throw std::runtime_error("CPU init");
        ggml_backend_cpu_set_threadpool(backend.get(),pool.get());
        ggml_backend_cpu_set_n_threads(backend.get(),12);
    }
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    if (!ctx || !backend) throw std::runtime_error("backend init");
    auto w=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_Q5_K,k,n);
    ggml_set_name(w,"blk.0.attn_qkv_gate.weight");
    auto a=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,k,m);
    auto y=ggml_mul_mat(ctx.get(),w,a);
    auto graph=ggml_new_graph_custom(ctx.get(),16,false);
    auto last=y;
    if (gated) {
        auto z=ggml_view_2d(ctx.get(),y,4096,m,y->nb[1],(n-4096)*sizeof(float));
        last=ggml_sigmoid_inplace(ctx.get(),z);
    }
    ggml_build_forward_expand(graph,last);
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
    if (!plugin) ggml_backend_cpu_set_threadpool(backend.get(),nullptr);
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
static std::vector<uint32_t> read_shader(const std::filesystem::path &path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    auto bytes=f.tellg();
    if (bytes<=0 || size_t(bytes)%4) throw std::runtime_error("invalid SPIR-V");
    std::vector<uint32_t> code(size_t(bytes)/4);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(code.data()),bytes)) throw std::runtime_error("short SPIR-V read");
    return code;
}
static void gpu(const char *path,const Bytes &raw,const Floats &x,Floats &out,size_t m,bool profile,
                unsigned tile,Adreno::Chain chain) {
    auto start=Clock::now();
    auto code=read_shader(path);
    std::vector<uint32_t> gate;
    if (chain!=Adreno::Chain::projection) gate=read_shader(std::filesystem::path(path).parent_path()/"gate.spv");
    Adreno vk;
    vk.init(code,{raw.size(),x.size()*4,out.size()*4},profile);
    std::memcpy(vk.buffers[0].mapped,raw.data(),raw.size());
    vk.record(k,n,m,tile==4 ? 1 : 16,tile,chain,gate);
    std::printf("device %s\nprepare_ms %.4f\nweight_bytes %zu\n",vk.name.c_str(),elapsed_ms(start),raw.size());
    if (!profile) {
        measure([&]{vk.compute(x.data(),x.size()*4,out.data(),out.size()*4);},out);
        return;
    }
    std::printf("timestamp_bits %u\ntimestamp_period_ns %.9g\n",vk.timestamp_bits,vk.timestamp_period_ns);
    Adreno::HostTimes times{};
    measure([&]{vk.compute(x.data(),x.size()*4,out.data(),out.size()*4,&times);},out,[&] {
        std::printf("dispatch_ms %.6f\ninput_ms %.6f\nsubmit_ms %.6f\nwait_ms %.6f\nreadback_ms %.6f\n",
                    vk.dispatch_ms(),times.input_ms,times.submit_ms,times.wait_ms,times.readback_ms);
    });
}
static void verify(const Bytes &raw,const Floats &input,const Floats &out,size_t m,bool gated) {
    const auto fp=expand(raw);
    double worst_rms=0,worst_peak=0;
    int nonfinite=0;
    // Score QKV and Z separately so a gate error cannot hide behind a larger projection.
    #pragma omp parallel for num_threads(12) reduction(max:worst_rms,worst_peak,nonfinite)
    for (size_t token=0;token<m;++token) {
        double sqerr=0,sqref=0,maxerr=0,peak=0;
        for (size_t row=0;row<n;++row) {
            double reference=0;
            for (size_t j=0;j<k;++j) reference+=double(fp[row*k+j])*input[token*k+j];
            if (gated && row>=n-4096) reference=1.0/(1.0+std::exp(-reference));
            double error=out[token*n+row]-reference;
            if (!std::isfinite(error)) nonfinite=1;
            sqerr+=error*error; sqref+=reference*reference;
            maxerr=std::max(maxerr,std::abs(error)); peak=std::max(peak,std::abs(reference));
            if (row+1==n || (gated && row+1==n-4096)) {
                worst_rms=std::max(worst_rms,std::sqrt(sqerr/sqref));
                worst_peak=std::max(worst_peak,maxerr/peak);
                sqerr=sqref=maxerr=peak=0;
            }
        }
    }
    std::printf("relative_rms %.9g\npeak_fraction %.9g\n",worst_rms,worst_peak);
    if (nonfinite || worst_rms>0.01 || worst_peak>0.04) throw std::runtime_error("numerical tolerance exceeded");
}
int main(int argc,char **argv) {
    if (argc!=5 && argc!=6) return 2;
    try {
        const std::string mode=argv[2];
        const size_t m=std::stoul(argv[3]);
        if (m!=1 && m!=8 && m!=32 && m!=64 && m!=214) throw std::runtime_error("unsupported prompt batch");
        const auto raw=weights(argv[1]);
        Floats x(m*k),out(m*n);
        std::mt19937 rng(42);
        for (auto &v:x) v=(int(rng()%8193)-4096)/4096.f;
        const bool gated=mode=="gpu-resident" || mode=="gpu-bounce" || mode=="cpu-gate" || mode=="vk-gate";
        if (mode=="cpu" || mode=="cpu-gate" || mode=="vk" || mode=="vk-gate")
            backend_projection(raw,x,out,m,gated,mode.rfind("vk",0)==0 ? argv[4] : nullptr);
        else if (mode=="sme") sme(raw,x,out,m);
        else if (mode=="gpu" || mode=="gpu-timed" || mode=="gpu-resident" || mode=="gpu-bounce") {
            const unsigned tile=argc==6 ? std::stoul(argv[5]) : 4;
            if (tile!=4 && tile!=16 && tile!=32 && tile!=64) throw std::runtime_error("invalid tile");
            auto chain=mode=="gpu-resident" ? Adreno::Chain::resident :
                       mode=="gpu-bounce" ? Adreno::Chain::bounce : Adreno::Chain::projection;
            gpu(argv[4],raw,x,out,m,mode=="gpu-timed" || mode=="gpu-resident",tile,chain);
        } else throw std::runtime_error("unknown backend");
        verify(raw,x,out,m,gated);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
