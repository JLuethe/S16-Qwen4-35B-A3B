#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg();
using Clock = std::chrono::steady_clock;
constexpr int width = 512, rows = 2048;

static double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b-a).count();
}

static std::vector<unsigned char> read_weights(const char *path, int layer, int bank) {
    ggml_context *meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> f(gguf_init_from_file(path, {true, &meta}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(meta, ggml_free);
    const auto name = "blk."+std::to_string(layer)+".ffn_down_exps.weight";
    if (!f || !ctx) throw std::runtime_error("could not read model metadata");
    auto t = ggml_get_tensor(meta, name.c_str());
    auto id = gguf_find_tensor(f.get(), name.c_str());
    size_t span = rows * ggml_row_size(GGML_TYPE_Q4_K, width);
    if (id < 0 || !t || t->type != GGML_TYPE_Q4_K || t->ne[0] != width ||
        t->ne[1] != rows || t->ne[2] != 256 || t->ne[3] != 1 ||
        gguf_get_tensor_size(f.get(), id) != 256 * span) throw std::runtime_error("unexpected weight layout");
    std::ifstream input(path, std::ios::binary);
    std::vector<unsigned char> data(bank*span);
    auto offset = gguf_get_data_offset(f.get()) + gguf_get_tensor_offset(f.get(),id);
    for (int i = 0; i < bank; ++i) {
        input.seekg(offset + (bank == 256 ? i : (i * 17) % 256) * span);
        if (!input.read(reinterpret_cast<char *>(data.data()+i*span),span)) throw std::runtime_error("short read");
    }
    return data;
}

// One token per call. "fixed" permutes the same selected IDs; "rotating"
// also moves the selected window around the resident bank.
static void route(int frame, int count, int bank, bool rotating,
                  std::vector<int32_t> &ids, std::vector<float> &x) {
    for (int slot=0; slot<count; ++slot) {
        const int perm = (slot + frame) % count;
        ids[slot] = ((rotating ? 13*frame : 0) + perm) % bank;
        for (int j=0;j<width;++j) {
            x[slot*width+j] = ((j*(29+2*slot) + 17*slot + 19*frame + 13)%251-125)/128.f;
        }
    }
}

static void run(const char *shard, const std::string &mode, int count, int bank, int layer,
                bool rotating, int threads, const std::string &prefix) {
    const bool serial = mode=="serial";
    const bool merge = mode=="cpu-merge";
    const bool cpu = mode=="cpu" || merge;
    const bool trace = mode=="trace";
    const bool oracle = mode=="reference";
    if (!serial && !cpu && !trace && !oracle && mode!="htp") throw std::runtime_error("invalid mode");
    if (count<1 || count>8 || (bank!=16 && bank!=256) || layer<0 || layer>=40 || threads<1 || threads>12) throw std::runtime_error("invalid dimensions");
    auto weights = read_weights(shard,layer,bank);
    constexpr int frames=32;
    std::vector<std::vector<int32_t>> ids(frames,std::vector<int32_t>(count));
    std::vector<std::vector<float>> inputs(frames,std::vector<float>(count*width));
    for (int f=0; f<frames; ++f) route(f,count,bank,rotating,ids[f],inputs[f]);
    std::ofstream vectors(prefix+".f32",std::ios::binary);
    if (!vectors) throw std::runtime_error("opening vectors");
    if (oracle) {
        auto decode=ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
        std::array<float,width> row;
        const size_t stride=ggml_row_size(GGML_TYPE_Q4_K,width);
        for (int f=0; f<frames; ++f) {
            std::vector<float> output(rows*count);
            for (int slot=0;slot<count;++slot) {
                for (int r=0;r<rows;++r) {
                    decode(weights.data()+(ids[f][slot]*rows+r)*stride,row.data(),width);
                    double sum=0;
                    for (int j=0;j<width;++j) sum+=double(row[j])*inputs[f][slot*width+j];
                    output[slot*rows+r]=float(sum);
                }
            }
            vectors.write(reinterpret_cast<const char*>(output.data()),output.size()*sizeof(float));
        }
        vectors.close();
        if (!vectors) throw std::runtime_error("writing oracle");
        return;
    }
    auto device = cpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) :
                         ggml_backend_reg_dev_get(ggml_backend_hexagon_reg(),0);
    if (!device || (!cpu && std::string(ggml_backend_dev_name(device))!="HTP0")) throw std::runtime_error("device unavailable");
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(device,nullptr),ggml_backend_free);
    if (!backend) throw std::runtime_error("backend init");
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(nullptr,ggml_threadpool_free);
    if (cpu) {
        ggml_backend_cpu_set_n_threads(backend.get(),threads);
        if (threads>1) {
            auto params=ggml_threadpool_params_default(threads);
            params.strict_cpu=true;
            for (int i=0;i<threads;++i) params.cpumask[6+i]=true;
            pool.reset(ggml_threadpool_new(&params));
            if (!pool) throw std::runtime_error("thread pool init");
            ggml_backend_cpu_set_threadpool(backend.get(),pool.get());
        }
    }
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    if (!ctx) throw std::runtime_error("graph init");
    const int batch=serial?1:count;
    auto w=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_Q4_K,width,rows,bank);
    auto x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,width,batch,1);
    auto id=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,batch,1);
    auto y=ggml_mul_mat_id(ctx.get(),w,x,id);
    ggml_set_name(w,"down_bank"); ggml_set_name(y,"down_output");
    if (!ggml_backend_dev_supports_op(device,y)) throw std::runtime_error("unsupported graph");
    auto g=ggml_new_graph_custom(ctx.get(),32,false);
    ggml_build_forward_expand(g,y);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
    if (!buf) throw std::runtime_error("allocation");
    auto start=Clock::now();
    ggml_backend_tensor_set(w,weights.data(),0,weights.size());
    ggml_backend_synchronize(backend.get());
    std::fprintf(stderr,"upload_us=%.3f weight_bytes=%zu\n",us(start,Clock::now()),weights.size());
    std::vector<unsigned char>().swap(weights);
    std::ofstream times(prefix+".tsv");
    times<<"call\tframe\thost_ready_us\n";
    const int calls=trace?2:104;
    std::vector<float> out(count*rows);
    std::vector<float> merged(rows), coefficients(count);
    std::ofstream merge_file;
    if (merge) {
        merge_file.open(prefix+".merged.f32",std::ios::binary);
        float total=0;
        for (int slot=0;slot<count;++slot) total+=(slot%4)+1;
        for (int slot=0;slot<count;++slot) coefficients[slot]=((slot%4)+1)/total;
    }
    std::vector<std::vector<float>> saved(frames);
    for (int i=0;i<calls;++i) {
        const int f=i%frames;
        start=Clock::now();
        for (int slot=0;slot<count;slot+=batch) {
            ggml_backend_tensor_set(x,inputs[f].data()+slot*width,0,ggml_nbytes(x));
            ggml_backend_tensor_set(id,ids[f].data()+slot,0,ggml_nbytes(id));
            if (ggml_backend_graph_compute(backend.get(),g)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
            ggml_backend_tensor_get(y,out.data()+slot*rows,0,ggml_nbytes(y));
        }
        if (merge) {
            std::fill(merged.begin(),merged.end(),0.f);
            for (int slot=0;slot<count;++slot) {
                for (int row=0;row<rows;++row) merged[row]+=coefficients[slot]*out[slot*rows+row];
            }
        }
        const double elapsed=us(start,Clock::now());
        if (merge) merge_file.write(reinterpret_cast<const char*>(merged.data()),rows*sizeof(float));
        times<<i<<'\t'<<f<<'\t'<<elapsed<<'\n';
        if (i<frames) {
            saved[f]=out;
            vectors.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(float));
        } else if (out!=saved[f]) throw std::runtime_error("repeat output changed");
    }
    if (pool) ggml_backend_cpu_set_threadpool(backend.get(),nullptr);
    vectors.close(); times.close();
    if (!times || !vectors) throw std::runtime_error("saving results");
    if (merge) {
        merge_file.close();
        if (!merge_file) throw std::runtime_error("saving merged output");
    }
}

int main(int argc,char **argv) {
    if (argc!=9) return 2;
    try {
        run(argv[1],argv[2],std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),
            std::string(argv[6])=="rotating",std::stoi(argv[7]),argv[8]);
    } catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
