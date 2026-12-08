// Workday reference fixture for selected projections of one real Qwen expert.
// Invocation: expert-reference <first GGUF shard> <layer 0..39> <expert 0..255>
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpu.h"
#include "expert-iq4.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static int index_arg(std::string_view text, int limit) {
    int value = -1;
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 0 || value >= limit) {
        throw std::invalid_argument("layer or expert index outside the supported range");
    }
    return value;
}

int main(int argc, char **argv) {
    const bool emulate = argc == 5 && std::string_view(argv[4]) == "--emulate";
    if (argc != 4 && !emulate) {
        std::fprintf(stderr, "Usage: %s <weight-shard.gguf> <layer> <expert> [--emulate]\n", argv[0]);
        return 2;
    }
    try {
        const int layer = index_arg(argv[2], 40);
        const int expert = index_arg(argv[3], 256);
        ggml_context *metadata = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(argv[1], {true, &metadata}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(metadata, ggml_free);
        std::ifstream weights(argv[1], std::ios::binary);
        if (!file || !tensors || !weights) throw std::runtime_error("could not read GGUF metadata");
        if (emulate) ggml_cpu_init();
        std::puts(emulate ? "tensor\texpert\trow\tfloating\tq8_emulated\tq8_cpu" : "tensor\texpert\trow\tdot");
        for (std::string role : {"gate", "up", "down"}) {
            const bool down = role == "down";
            if (emulate && down) continue;
            const std::string name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
            const auto id = gguf_find_tensor(file.get(), name.c_str());
            const auto *t = ggml_get_tensor(tensors.get(), name.c_str());
            if (id < 0 || !t) throw std::runtime_error("missing " + name);
            const int columns = down ? 512 : 2048;
            const int rows = down ? 2048 : 512;
            if (t->type != (down ? GGML_TYPE_Q4_K : GGML_TYPE_IQ4_XS) ||
                t->ne[0] != columns || t->ne[1] != rows || t->ne[2] != 256 || t->ne[3] != 1) {
                throw std::runtime_error("unexpected type or dimensions for " + name);
            }
            const size_t row_bytes = ggml_row_size(t->type, columns);
            const size_t span = row_bytes * rows;
            if (span * 256 != gguf_get_tensor_size(file.get(), id)) {
                throw std::runtime_error("unexpected expert stride for " + name);
            }
            weights.seekg(gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), id) + expert * span);
            std::vector<unsigned char> packed(span);
            if (!weights.read(reinterpret_cast<char *>(packed.data()), span)) {
                throw std::runtime_error("short weight read for " + name);
            }
            std::vector<float> input(columns);
            for (int j = 0; j < columns; ++j) input[j] = ((j * 37 + 13) % 251 - 125) / 128.0f;
            if (emulate) {
                const auto *traits = ggml_get_type_traits_cpu(t->type);
                if (!traits->vec_dot || traits->vec_dot_type != GGML_TYPE_Q8_K ||
                    row_bytes != size_t(columns / 256) * 136 ||
                    ggml_row_size(GGML_TYPE_Q8_K, columns) != size_t(columns / 256) * 292) {
                    throw std::runtime_error("unexpected CPU dot path or block layout");
                }
                std::vector<unsigned char> q8(ggml_row_size(GGML_TYPE_Q8_K, columns));
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input.data(), q8.data(), columns);
                for (int row = 0; row < rows; ++row) {
                    const auto *w = packed.data() + row * row_bytes;
                    const auto dots = iq4_row_dots(w, input.data(), q8.data(), columns);
                    float cpu;
                    traits->vec_dot(columns, &cpu, 0, w, 0, q8.data(), 0, 1);
                    std::printf("%s\t%d\t%d\t%.17g\t%.17g\t%.17g\n", name.c_str(), expert,
                                row, dots.floating, dots.quantized, double(cpu));
                }
                continue;
            }
            const auto unpack = ggml_get_type_traits(t->type)->to_float;
            if (!unpack) throw std::runtime_error("no CPU dequantizer for " + name);
            std::vector<float> values(columns);
            for (int row = 0; row < rows; ++row) {
                unpack(packed.data() + row * row_bytes, values.data(), columns);
                double dot = 0;
                for (int j = 0; j < columns; ++j) {
                    dot += double(values[j]) * input[j];
                }
                if (!std::isfinite(dot)) throw std::runtime_error("non-finite reference value");
                std::printf("%s\t%d\t%d\t%.12g\n", name.c_str(), expert, row, dot);
            }
        }
        return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
