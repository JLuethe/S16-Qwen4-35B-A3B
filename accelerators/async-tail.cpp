// b12973. Single in-flight Q8 projection, four valid rows, optional zero padding.
#include "ggml.h"
#include "live-channel.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
static double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::micro>(b-a).count();
}
static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
#ifdef X2_RELEASE_WORKER
#include "split-release.h"
#endif
struct Shape { const char *name; int k,n; };
static constexpr Shape shapes[]={
    {"blk.0.ssm_out.weight",4096,2048},
    {"blk.0.attn_qkv_gate.weight",2048,12288},
    {"blk.3.attn_q.weight",2048,8192},
    {"blk.3.attn_output.weight",4096,2048},
};

static std::vector<char> load(const char *path, Shape shape) {
    ggml_context *raw=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> f(gguf_init_from_file(path,{true,&raw}),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(raw,ggml_free);
    check(f && ctx,"GGUF metadata");
    auto t=ggml_get_tensor(raw,shape.name);
    auto id=gguf_find_tensor(f.get(),shape.name);
    check(id>=0 && t && t->type==GGML_TYPE_Q8_0 && t->ne[0]==shape.k && t->ne[1]==shape.n &&
          t->ne[2]==1 && t->ne[3]==1,"unexpected weight shape");
    std::vector<char> bytes(ggml_nbytes(t));
    std::ifstream stream(path,std::ios::binary);
    stream.seekg(gguf_get_data_offset(f.get())+gguf_get_tensor_offset(f.get(),id));
    check(bool(stream.read(bytes.data(),bytes.size())),"weight read");
    return bytes;
}

// A second independent input block. This work has no dependency on the projection result.
static double normalize(const std::vector<float>& data,int k) {
    double checksum=0;
    for (int i=0;i<4;++i) {
        double ss=0;
        for (int j=0;j<k;++j) ss+=double(data[i*k+j])*data[i*k+j];
        double scale=1/std::sqrt(ss/k+1e-6);
        for (int j=0;j<k;++j) checksum+=data[i*k+j]*scale;
    }
    return checksum;
}
static void run(int argc,char **argv) {
    check(argc==7,"model cpu|htp shape rows output repetitions");
    const bool cpu=std::string(argv[2])=="cpu";
    check(cpu || std::string(argv[2])=="htp","device");
    int index=std::stoi(argv[3]),m=std::stoi(argv[4]),reps=std::stoi(argv[6]);
    check(index>=0 && index<4 && (m==4 || m==8 || m==16 || m==32) && reps>=1 && reps<=30,"bounds");
    auto shape=shapes[index];
    auto bytes=load(argv[1],shape);
    if (!cpu) {
        check(std::getenv("LAB_LIB"),"set LAB_LIB");
        ggml_backend_load_all_from_path(std::getenv("LAB_LIB"));
    }
    auto device=cpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : ggml_backend_dev_by_name("HTP0");
    check(device,"device missing");
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device,&props);
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(device,nullptr),ggml_backend_free);
    check(bool(backend),"backend init");
    if (cpu) ggml_backend_cpu_set_n_threads(backend.get(),2);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    check(bool(ctx),"allocation");
    auto w=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_Q8_0,shape.k,shape.n);
    auto x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,shape.k,m);
    auto y=ggml_mul_mat(ctx.get(),w,x);
    ggml_set_name(w,shape.name);
    ggml_set_name(y,"tail_projection");
    check(ggml_backend_dev_supports_op(device,y),"unsupported op");
    auto graph=ggml_new_graph_custom(ctx.get(),16,false);
    ggml_build_forward_expand(graph,y);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
    check(bool(buffer),"buffer allocation");
    check(ggml_nbytes(w)==bytes.size(),"weight bytes");
    ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
    ggml_backend_synchronize(backend.get());
    std::vector<float> input(shape.k*m), output(shape.n*m), independent(shape.k*4), first;
    if (std::getenv("Q4_LIVE_FD")) {
        check(index==1 && m==4 && !cpu && props.caps.async,"live configuration");
        for (int i=0;i<reps;++i) {
            check(channel(input.data(),input.size(),false),"live input");
            ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
            auto start=Clock::now();
            check(ggml_backend_graph_compute_async(backend.get(),graph)==GGML_STATUS_SUCCESS,"submit");
            ggml_backend_synchronize(backend.get());
            auto end=Clock::now();
            ggml_backend_tensor_get(y,output.data(),0,ggml_nbytes(y));
            check(std::all_of(output.begin(),output.end(),[](float v){return std::isfinite(v);}),"live output");
            check(channel(output.data(),output.size(),true),"write output");
            std::fprintf(stderr,"worker_us %.3f %.3f\n",us(Clock::time_point{},start),us(Clock::time_point{},end));
        }
#ifdef X2_RELEASE_WORKER
        auto reg=ggml_backend_dev_backend_reg(device);
        buffer.reset();
        ctx.reset();
        backend.reset();
        release_worker_registry(reg);
#endif
        return;
    }
    for (int j=0;j<shape.k*4;++j) {
        input[j]=std::sin(j*0.0031f)+0.6f*std::cos(j*0.073f);
        independent[j]=std::cos(j*0.0161f);
    }
    if (const auto path=std::getenv("Q4_CAPTURE")) {
        check(index==1,"capture is only for QKV gate");
        std::ifstream in(path,std::ios::binary);
        check(bool(in.read(reinterpret_cast<char*>(input.data()),shape.k*4*sizeof(float))) &&
              in.peek()==std::char_traits<char>::eof(),"capture size");
        check(std::all_of(input.begin(),input.end(),[](float f){return std::isfinite(f);}),"capture values");
    }
    // The graph keeps its padded shape. Only the first four contiguous rows
    // have consumers. Seed the entire input once before the paired warmup.
    const bool compact=std::getenv("Q4_COMPACT_AB")!=nullptr;
    if (compact) {
        check(ggml_is_contiguous(x) && ggml_is_contiguous(y),"layout");
        ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
        ggml_backend_synchronize(backend.get());
    }
    std::printf("device,async_cap,shape,width,round,overlap,input_bytes,output_bytes,upload_us,submit_us,cpu_us,wait_us,read_us,total_us,checksum\n");
    for (int i=-1;i<reps;++i) {
        for (int pass=0;pass<2;++pass) {
            const bool overlap=pass!=(i&1);
            const bool partial=compact && overlap;
            const size_t written=partial ? 4*x->nb[1] : ggml_nbytes(x);
            const size_t read=partial ? 4*y->nb[1] : ggml_nbytes(y);
            independent[0]=float(i);
            if (compact) std::fill(output.begin(),output.begin()+4*shape.n,NAN);
            const auto start=Clock::now();
            ggml_backend_tensor_set(x,input.data(),0,written);
            auto uploaded=Clock::now();
            auto rc=ggml_backend_graph_compute_async(backend.get(),graph);
            check(rc==GGML_STATUS_SUCCESS,"graph submission");
            auto submitted=Clock::now();
            double value=0;
            if (overlap) value=normalize(independent,shape.k);
            auto ready=Clock::now();
            ggml_backend_synchronize(backend.get());
            auto finished=Clock::now();
            if (!overlap) value=normalize(independent,shape.k);
            auto computed=Clock::now();
            ggml_backend_tensor_get(y,output.data(),0,read);
            auto end=Clock::now();
            check(std::all_of(output.begin(),output.end(),[](float v){return std::isfinite(v);}),"nonfinite");
            const size_t valid=compact ? 4*shape.n : output.size();
            if (first.empty()) first.assign(output.begin(),output.begin()+valid);
            check(std::memcmp(first.data(),output.data(),valid*sizeof(float))==0,"unstable response");
            if (i>=0) std::printf("%s,%d,%d,%d,%d,%d,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.8f\n",
                ggml_backend_dev_name(device),int(props.caps.async),index,m,i,int(overlap),
                written,read,us(start,uploaded),us(uploaded,submitted),
                overlap?us(submitted,ready):us(finished,computed),us(ready,finished),
                us(computed,end),us(start,end),value);
        }
    }
    std::ofstream out(argv[5],std::ios::binary);
    out.write(reinterpret_cast<const char*>(first.data()),first.size()*sizeof(float));
    out.close();
    check(out.good(),"output");
}
int main(int argc,char **argv) {
    try {run(argc,argv);return 0;}
    catch(const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
