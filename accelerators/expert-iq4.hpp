// Scalar sketch of the IQ4_XS row dot for the little-endian Snapdragon.
// Both outputs read the packed weights directly. No repacked weights are needed.
#pragma once
#include "ggml.h"
#include <cstdint>
#include <cstring>

struct ExpertDots {
    double floating = 0;
    double quantized = 0;
};

inline ExpertDots iq4_row_dots(const unsigned char *weights, const float *x,
                               const unsigned char *q8, int columns) {
    constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,   13,  25,  38,  53,  69,  89, 113};
    ExpertDots result;
    for (int base = 0; base < columns; base += 256, weights += 136, q8 += 292) {
        ggml_fp16_t half;
        float activation_scale;
        std::memcpy(&half, weights, sizeof(half));
        std::memcpy(&activation_scale, q8, sizeof(activation_scale));
        const double weight_scale = ggml_fp16_to_fp32(half);
        const unsigned upper_scales = weights[2] | (unsigned(weights[3]) << 8);
        int block_dot = 0;
        for (int group = 0; group < 8; ++group) {
            const unsigned low = (weights[4 + group / 2] >> (4 * (group % 2))) & 15;
            const unsigned high = (upper_scales >> (2 * group)) & 3;
            const int scale = int(low | (high << 4)) - 32;
            int integer_sum = 0;
            double float_sum = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const unsigned packed = weights[8 + 16 * group + lane % 16];
                const int level = levels[(packed >> (4 * (lane / 16))) & 15];
                const int index = group * 32 + lane;
                const int value = q8[4 + index];
                integer_sum += level * (value < 128 ? value : value - 256);
                float_sum += level * double(x[base + index]);
            }
            block_dot += scale * integer_sum;
            result.floating += weight_scale * scale * float_sum;
        }
        result.quantized += weight_scale * activation_scale * block_dot;
    }
    return result;
}
