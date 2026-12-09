#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <cmath>
#include <cstdio>
#include <vector>

int check(ggml_type type) {
    const int k = 256, rows = 512, cols = 2;
    auto *ctx = ggml_init({1024 * 1024, nullptr, true});
    auto *backend = ggml_backend_cpu_init();
    if (!ctx || !backend) return 1;
    ggml_backend_cpu_set_n_threads(backend, 12);
    auto *weights = ggml_new_tensor_2d(ctx, type, k, rows);
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, cols);
    auto *output = ggml_mul_mat(ctx, weights, input);
    auto *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) return 2;
    std::vector<float> source(rows*k), x(cols*k), y(rows*cols), restored(rows*k);
    uint32_t state = 42;
    for (auto &v : source) {
        state = 1664525u * state + 1013904223u;
        v = static_cast<int>(state >> 24) / 128.0f - 1.0f;
    }
    x[17] = 1;
    x[k+87] = 1;
    std::vector<unsigned char> quant(ggml_nbytes(weights));
    ggml_quantize_chunk(type, source.data(), quant.data(), 0, rows, k, nullptr);
    auto traits = ggml_get_type_traits(type);
    for (int r=0; r<rows; ++r) traits->to_float(quant.data()+r*ggml_row_size(type,k), restored.data()+r*k, k);
    ggml_backend_tensor_set(weights, quant.data(), 0, quant.size());
    ggml_backend_tensor_set(input, x.data(), 0, x.size()*sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 3;
    ggml_backend_tensor_get(output, y.data(), 0, y.size()*sizeof(float));
    double worst = 0;
    for (int r=0; r<rows; ++r) {
        for (int col=0; col<cols; ++col) {
            const float got = y[col*rows+r];
            const float expected = restored[r*k+(col==0 ? 17 : 87)];
            if (!std::isfinite(got)) return 4;
            worst = std::max(worst, double(std::abs(got-expected)));
        }
    }
    std::printf("%s max_abs_error %.7f\n",ggml_type_name(type),worst);
    if (worst > 0.025) return 4;
    std::printf("validated %zu output elements\n", y.size());
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return 0;
}

int main() {
    int status=0;
    for (auto type : {GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q8_0}) status |= check(type);
    return status;
}
