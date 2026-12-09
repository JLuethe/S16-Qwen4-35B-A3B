#include "pair.hpp"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void load(gguf_context *file, ggml_context *meta, std::ifstream &in, int layer,
                 const char *kind, ggml_tensor *dst) {
    std::string name = "blk." + std::to_string(layer) + ".ffn_" + kind + "_exps.weight";
    auto id = gguf_find_tensor(file, name.c_str());
    auto *t = ggml_get_tensor(meta, name.c_str());
    if (id < 0 || !t || t->type != dst->type || !ggml_are_same_shape(t, dst))
        throw std::runtime_error("unexpected GGUF weight " + name);
    in.seekg(gguf_get_data_offset(file) + gguf_get_tensor_offset(file, id));
    if (!in.read(static_cast<char *>(dst->data), ggml_nbytes(dst))) throw std::runtime_error("short read");
}

int main(int argc, char **argv) {
    using namespace expert_pair;
    if (argc != 4) return 2;
    int layer = std::stoi(argv[2]), round = std::stoi(argv[3]);
    ggml_context *meta = nullptr;
    auto *file = gguf_init_from_file(argv[1], {true, &meta});
    if (!file) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    auto *ctx = ggml_init({1024 * 1024, nullptr, true});
    auto backend = ggml_backend_cpu_init();
    auto params = ggml_threadpool_params_default(12);
    params.strict_cpu = true;
    for (int i=6; i<=17; ++i) params.cpumask[i] = true;
    auto *pool = ggml_threadpool_new(&params);
    ggml_backend_cpu_set_threadpool(backend, pool);
    ggml_backend_cpu_set_n_threads(backend, 12);
    auto *gate = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_XS, width, rows, 256);
    auto *up = ggml_dup_tensor(ctx, gate);
    auto *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, 1);
    auto *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    auto *g = ggml_mul_mat_id(ctx, gate, x, ids), *u = ggml_mul_mat_id(ctx, up, x, ids);
#ifdef PAIR_MERGED
    auto *merged = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_XS, width, rows*2, 256);
    auto *paired = ggml_mul_mat_id(ctx, merged, x, ids);
#else
    auto *paired = build(ctx, gate, up, x, ids);
#endif
    auto *stock = ggml_new_graph_custom(ctx, 32, false), *candidate = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(stock, g);
    ggml_build_forward_expand(stock, u);
    ggml_build_forward_expand(candidate, paired);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    load(file, meta, in, layer, "gate", gate);
    load(file, meta, in, layer, "up", up);
#ifdef PAIR_MERGED
    for (int expert=0; expert<256; ++expert) {
        auto *dst = static_cast<Byte *>(merged->data) + expert*merged->nb[2];
        std::memcpy(dst, static_cast<Byte *>(gate->data) + expert*gate->nb[2], gate->nb[2]);
        std::memcpy(dst + gate->nb[2], static_cast<Byte *>(up->data) + expert*up->nb[2], up->nb[2]);
    }
#endif
    // Separate plans keep allocation outside both timed sections, as in a resident server.
    auto ref_plan = ggml_backend_graph_plan_create(backend, stock);
    auto pair_plan = ggml_backend_graph_plan_create(backend, candidate);
    GGML_ASSERT(ref_plan && pair_plan);
    auto input_frame = [&](int frame) {
        for (int i=0; i<8; ++i) static_cast<int *>(ids->data)[i] = (frame*17 + i*31 + round*7) % 256;
        for (int i=0; i<width; ++i) static_cast<float *>(x->data)[i] = ((i*31+frame*19+round)%509-254)/256.f;
    };
    for (int frame = 0; frame < 112; ++frame) {
        input_frame(frame);
        double elapsed[2];
        for (int arm=0; arm<2; ++arm) {
            int index = (frame + round + arm) % 2;
            auto start = std::chrono::steady_clock::now();
            auto status = ggml_backend_graph_plan_compute(backend, index ? pair_plan : ref_plan);
            ggml_backend_synchronize(backend);
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            elapsed[index] = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        }
        float worst = 0;
        for (int slot=0; slot<8; ++slot) for (int i=0; i<rows*2; ++i) {
            auto expected = static_cast<float *>((i<rows ? g : u)->data)[slot*rows+i%rows];
            auto got = static_cast<float *>(paired->data)[slot*2*rows+i];
            GGML_ASSERT(std::isfinite(got) && std::isfinite(expected));
            worst = std::max(worst, std::abs(got-expected));
            if (std::abs(got-expected) > 0.00001f * (1 + std::abs(expected))) {
                std::fprintf(stderr,"mismatch L%d frame%d slot%d row%d %.8g %.8g\n",layer,frame,slot,i,got,expected);
                return 1;
            }
        }
        std::printf("%d,%d,%d,%.3f,%.3f,%.9g\n", layer, round, frame, elapsed[0], elapsed[1], worst);
    }
    // Independent passes avoid a second implementation immediately rereading the first one's hot experts.
    // Rotate pass order across starts. All 256 expert IDs participate in the 272-frame schedule.
    for (int pass=0; pass<2; ++pass) {
        int index = (round + pass) % 2;
        for (int frame=0; frame<272; ++frame) {
            input_frame(frame);
            auto start = std::chrono::steady_clock::now();
            auto status = ggml_backend_graph_plan_compute(backend, index ? pair_plan : ref_plan);
            ggml_backend_synchronize(backend);
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            double elapsed = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            std::printf("pass,%d,%d,%d,%d,%.3f\n",layer,round,frame,index,elapsed);
        }
    }
    ggml_backend_graph_plan_free(backend, ref_plan);
    ggml_backend_graph_plan_free(backend, pair_plan);
    ggml_backend_cpu_set_threadpool(backend,nullptr);
    ggml_threadpool_free(pool);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx); ggml_free(meta); gguf_free(file);
}
