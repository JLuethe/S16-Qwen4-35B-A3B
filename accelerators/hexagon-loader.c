#include "ggml-backend.h"
extern ggml_backend_reg_t ggml_backend_hexagon_reg(void);
ggml_backend_reg_t ggml_backend_init(void) {
    return ggml_backend_hexagon_reg();
}
