// Query the installed Hexagon plugin using shape metadata only.
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <exception>

extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg();

static int query() {
    auto reg = ggml_backend_hexagon_reg();
    if (!reg) return 1;
    ggml_backend_dev_t htp = nullptr;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        auto dev = ggml_backend_reg_dev_get(reg, i);
        if (std::strcmp(ggml_backend_dev_name(dev), "HTP0") == 0) htp = dev;
    }
    if (!htp) {
        std::fprintf(stderr, "HTP0 unavailable for the capability query\n");
        return 1;
    }
    auto ctx = ggml_init({64 * 1024, nullptr, true});
    if (!ctx) return 1;
    struct Projection { const char *name; ggml_type type; int in, out; bool gated_input; };
    const Projection cases[] = {{"gate_up", GGML_TYPE_IQ4_XS, 2048, 512, false},
                                {"down", GGML_TYPE_Q4_K, 512, 2048, true}};
    std::puts("device\tprojection\ttype\tselected_experts\tsupports_op");
    const int selections[] = {2, 4, 8};
    for (const auto &p : cases) {
        for (int selected : selections) {
            auto w = ggml_new_tensor_3d(ctx, p.type, p.in, p.out, 256);
            auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.in, p.gated_input ? selected : 1, 1);
            auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selected, 1);
            auto op = ggml_mul_mat_id(ctx, w, x, ids);
            std::printf("HTP0\t%s\t%s\t%d\t%s\n", p.name, ggml_type_name(p.type), selected,
                        ggml_backend_dev_supports_op(htp, op) ? "yes" : "no");
        }
    }
    ggml_free(ctx);
    return 0;
}

int main() {
    try {
        return query();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Hexagon session query failed: %s\n", error.what());
        return 1;
    }
}
