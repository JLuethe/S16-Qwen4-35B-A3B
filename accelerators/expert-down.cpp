// Single-token, one-expert Q4_K down projection. The resident bank contains two
// actual experts so an index or stale-output error is observable on every run.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <array>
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
constexpr std::array<int, 2> experts = {0, 127};
static double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b-a).count();
}

static std::vector<unsigned char> read_weights(const char *path) {
    ggml_context *meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> f(gguf_init_from_file(path, {true, &meta}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(meta, ggml_free);
    const char *name = "blk.0.ffn_down_exps.weight";
    if (!f || !ctx) throw std::runtime_error("could not read model metadata");
    auto t = ggml_get_tensor(meta, name);
    auto id = gguf_find_tensor(f.get(), name);
    size_t span = rows * ggml_row_size(GGML_TYPE_Q4_K, width);
    if (id < 0 || !t || t->type != GGML_TYPE_Q4_K || t->ne[0] != width ||
        t->ne[1] != rows || t->ne[2] != 256 || t->ne[3] != 1 ||
        gguf_get_tensor_size(f.get(), id) != 256 * span) throw std::runtime_error("unexpected weight layout");
    std::ifstream input(path, std::ios::binary);
    std::vector<unsigned char> data(experts.size()*span);
    auto offset = gguf_get_data_offset(f.get()) + gguf_get_tensor_offset(f.get(),id);
    for (size_t i = 0; i < experts.size(); ++i) {
        input.seekg(offset + experts[i]*span);
        if (!input.read(reinterpret_cast<char *>(data.data()+i*span),span)) throw std::runtime_error("short read");
    }
    return data;
}

static void run(const char *shard, std::string mode, const std::string &prefix) {
    bool cpu = mode == "cpu";
    if (!cpu && mode != "htp" && mode != "trace") throw std::runtime_error("invalid mode");
    auto weights = read_weights(shard);
    auto device = cpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) :
                         ggml_backend_reg_dev_get(ggml_backend_hexagon_reg(), 0);
    if (!device || (!cpu && std::string(ggml_backend_dev_name(device)) != "HTP0")) throw std::runtime_error("device unavailable");
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(device,nullptr),ggml_backend_free);
    if (!backend) throw std::runtime_error("backend init failed");
    if (cpu) ggml_backend_cpu_set_n_threads(backend.get(), 1);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    if (!ctx) throw std::runtime_error("graph init failed");
    auto w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_K, width, rows, experts.size());
    auto x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, 1);
    auto ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
    auto dst = ggml_mul_mat_id(ctx.get(), w, x, ids);
    ggml_set_name(w,"real_down_experts"); ggml_set_name(x,"input_row");
    ggml_set_name(ids,"expert_index"); ggml_set_name(dst,"expert_output");
    if (!ggml_backend_dev_supports_op(device,dst)) throw std::runtime_error("device rejected graph");
    auto graph = ggml_new_graph_custom(ctx.get(),32,false);
    ggml_build_forward_expand(graph,dst);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
    if (!buf) throw std::runtime_error("buffer allocation failed");
    auto begin = Clock::now();
    ggml_backend_tensor_set(w,weights.data(),0,weights.size());
    ggml_backend_synchronize(backend.get());
    std::fprintf(stderr,"weight_bytes=%zu upload_us=%.3f\n",weights.size(),us(begin,Clock::now()));
    std::array<std::array<float,width>,2> inputs{};
    for (int j=0;j<width;++j) {
        inputs[0][j]=((j*37+13)%251-125)/128.0f;
        inputs[1][j]=-inputs[0][j];
    }
    std::vector<float> output(rows);
    std::ofstream samples(prefix+".tsv");
    std::ofstream vectors(prefix+".f32",std::ios::binary);
    if (!samples || !vectors) throw std::runtime_error("could not open result files");
    samples << "iteration\tbank_index\tnegative\tinput_us\tcompute_sync_us\tread_us\ttotal_us\n";
    int iterations = (mode == "trace") ? 4 : 104;
    std::array<std::vector<float>,4> first_outputs;
    for (int i=0;i<iterations;++i) {
        int32_t index=i%2;
        int sign=(i/2)%2;
        begin=Clock::now();
        ggml_backend_tensor_set(x,inputs[sign].data(),0,ggml_nbytes(x));
        ggml_backend_tensor_set(ids,&index,0,sizeof(index));
        auto uploaded=Clock::now();
        if (ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("execution failed");
        auto finished=Clock::now();
        ggml_backend_tensor_get(dst,output.data(),0,ggml_nbytes(dst));
        auto ready=Clock::now();
        samples<<i<<'\t'<<index<<'\t'<<sign<<'\t'<<us(begin,uploaded)<<'\t'<<us(uploaded,finished)
               <<'\t'<<us(finished,ready)<<'\t'<<us(begin,ready)<<'\n';
        if (i<4) {
            for (float v : output) if (!std::isfinite(v)) throw std::runtime_error("nonfinite output");
            first_outputs[i]=output;
            vectors.write(reinterpret_cast<const char *>(output.data()),ggml_nbytes(dst));
        } else if (output!=first_outputs[i%4]) throw std::runtime_error("output changed between identical inputs");
    }
    samples.close(); vectors.close();
    if (!samples || !vectors) throw std::runtime_error("could not save complete result files");
}

int main(int argc,char **argv) {
    if (argc!=4) return 2;
    try { run(argv[1],argv[2],argv[3]); }
    catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
