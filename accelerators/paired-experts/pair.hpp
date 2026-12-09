// One IQ4_XS gate/up pair for a single shared F32 activation on AArch64.
#pragma once
#include "ggml.h"
#include "ggml-cpu.h"
#include <arm_neon.h>
#include <cstdint>
#include <cstring>

namespace expert_pair {
constexpr int width = 2048, rows = 512, blocks = width / 256;
constexpr int weight_block = 136, activation_block = 292;
using Byte = uint8_t;

inline int32x4_t group_dot(const Byte *packed, int8x16_t x0, int8x16_t x1, int8x16_t levels) {
    uint8x16_t w = vld1q_u8(packed);
    int8x16_t low = vqtbl1q_s8(levels, vandq_u8(w, vdupq_n_u8(15)));
    int8x16_t high = vqtbl1q_s8(levels, vshrq_n_u8(w, 4));
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), low, x0), high, x1);
}

inline int scale(const Byte *w, int group, unsigned high) {
    return int(((w[4 + group / 2] >> (4 * (group % 2))) & 15) |
               (((high >> (2 * group)) & 3) << 4)) - 32;
}

#ifndef PAIR_PREFETCH_BLOCKS
#define PAIR_PREFETCH_BLOCKS 0
#endif
inline void dual_dot(const Byte *gate, const Byte *up, const Byte *x, float &g, float &u) {
    static constexpr int8_t table[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const auto levels = vld1q_s8(table);
    float gs = 0, us = 0;
    for (int block = 0; block < blocks; ++block) {
        if constexpr (PAIR_PREFETCH_BLOCKS > 0) {
            __builtin_prefetch(gate + PAIR_PREFETCH_BLOCKS * weight_block, 0, 2);
            __builtin_prefetch(up + PAIR_PREFETCH_BLOCKS * weight_block, 0, 2);
            __builtin_prefetch(gate + PAIR_PREFETCH_BLOCKS * weight_block + 64, 0, 2);
            __builtin_prefetch(up + PAIR_PREFETCH_BLOCKS * weight_block + 64, 0, 2);
        }
        auto gd = vdupq_n_s32(0), ud = vdupq_n_s32(0);
        const unsigned gh = gate[2] | (unsigned(gate[3]) << 8);
        const unsigned uh = up[2] | (unsigned(up[3]) << 8);
        for (int k = 0; k < 8; ++k) {
            auto a = reinterpret_cast<const int8_t *>(x + 4 + k * 32);
            auto x0 = vld1q_s8(a), x1 = vld1q_s8(a + 16);
            gd = vmlaq_n_s32(gd, group_dot(gate + 8 + 16*k, x0, x1, levels), scale(gate, k, gh));
            ud = vmlaq_n_s32(ud, group_dot(up + 8 + 16*k, x0, x1, levels), scale(up, k, uh));
        }
        __fp16 dg, du;
        float dx;
        std::memcpy(&dg, gate, sizeof(dg));
        std::memcpy(&du, up, sizeof(du));
        std::memcpy(&dx, x, sizeof(dx));
        gs += (float(dg) * dx) * vaddvq_s32(gd);
        us += (float(du) * dx) * vaddvq_s32(ud);
        gate += weight_block;
        up += weight_block;
        x += activation_block;
    }
    g = gs;
    u = us;
}

inline void pack(ggml_tensor *dst, int ith, int, void *) {
    if (ith == 0) ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(
        static_cast<const float *>(dst->src[0]->data), dst->data, width);
}

inline void project(ggml_tensor *dst, int ith, int nth, void *) {
    const auto *gate = dst->src[0], *up = dst->src[1], *ids = dst->src[3];
    auto *x = static_cast<const Byte *>(dst->src[2]->data);
    auto *out = static_cast<float *>(dst->data);
#ifdef PAIR_NATIVE_DOT
    const auto native = ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS)->vec_dot;
#endif
    const int total = rows * ids->ne[0];
    for (int index = total * ith / nth; index < total * (ith + 1) / nth; ++index) {
        const int slot = index / rows, row = index % rows;
        const int expert = static_cast<const int32_t *>(ids->data)[slot];
        GGML_ASSERT(expert >= 0 && expert < gate->ne[2]);
        const size_t offset = expert * gate->nb[2] + row * gate->nb[1];
#ifdef PAIR_NATIVE_DOT
        native(width, out + slot*2*rows+row, 0, static_cast<const Byte *>(gate->data)+offset, 0, x, 0, 1);
        native(width, out + slot*2*rows+rows+row, 0, static_cast<const Byte *>(up->data)+offset, 0, x, 0, 1);
#else
        dual_dot(static_cast<const Byte *>(gate->data) + offset,
                 static_cast<const Byte *>(up->data) + offset, x,
                 out[slot * rows * 2 + row], out[slot * rows * 2 + rows + row]);
#endif
    }
}

inline ggml_tensor *build(ggml_context *ctx, ggml_tensor *gate, ggml_tensor *up,
                          ggml_tensor *x, ggml_tensor *ids) {
    ggml_tensor *input[] = {x};
    auto *q8 = ggml_custom_4d(ctx, GGML_TYPE_I8, blocks*activation_block, 1, 1, 1,
                              input, 1, pack, 1, nullptr);
    ggml_tensor *args[] = {gate, up, q8, ids};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2*rows, ids->ne[0], 1, 1,
                          args, 4, project, GGML_N_TASKS_MAX, nullptr);
}
}
