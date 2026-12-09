// Merge the 40 Qwen4 gate/up pairs without changing their quantized payloads.
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

struct Piece {
    size_t from;
    size_t to;
    size_t bytes;
};

static void require(bool ok, const std::string &detail) {
    if (!ok) throw std::runtime_error(detail);
}

static void verify_piece(int input, int output, const Piece &piece) {
    static std::vector<unsigned char> source(1 << 20), result(source.size());
    for (size_t done = 0; done < piece.bytes;) {
        size_t count = std::min(source.size(), piece.bytes - done);
        require(pread(input, source.data(), count, piece.from + done) == ssize_t(count), "short source read");
        require(pread(output, result.data(), count, piece.to + done) == ssize_t(count), "short output read");
        require(std::memcmp(source.data(), result.data(), count) == 0, "tensor bytes changed");
        done += count;
    }
}

static void transfer(int input, int output, const Piece &piece) {
    off_t from = piece.from, to = piece.to;
    size_t left = piece.bytes;
    while (left) {
        auto n = copy_file_range(input, &from, output, &to, std::min(left, size_t(32 << 20)), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EXDEV || errno == EOPNOTSUPP || errno == ENOSYS || errno == EINVAL)) {
            // The original shards can live on another filesystem.
            static std::vector<unsigned char> buffer(1 << 20);
            size_t count = std::min(left, buffer.size());
            require(pread(input, buffer.data(), count, from) == ssize_t(count), "short buffered read");
            require(pwrite(output, buffer.data(), count, to) == ssize_t(count), "short buffered write");
            from += count;
            to += count;
            n = count;
        }
        require(n != 0, "unexpected end of source tensor");
        require(n > 0, "copy_file_range: " + std::string(strerror(errno)));
        left -= n;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int shard = std::stoi(argv[3]);
    require(shard == 1 || shard == 2, "shard must be 1 or 2");

    ggml_context *meta = nullptr;
    auto *src = gguf_init_from_file(argv[1], {true, &meta});
    require(src && meta, "invalid source");
    auto *out = gguf_init_empty();
    gguf_set_kv(out, src);
    auto count = gguf_find_key(src, "split.tensors.count");
    require(count >= 0 && gguf_get_kv_type(src, count) == GGUF_TYPE_INT32, "unexpected split count field");
    gguf_set_val_i32(out, "split.tensors.count", gguf_get_val_i32(src, count) - 40);

    const std::string gate = ".ffn_gate_exps.weight", up = ".ffn_up_exps.weight";
    auto *shapes = ggml_init({1 << 20, nullptr, true});
    std::vector<Piece> pieces;
    size_t end = 0;
    int pairs = 0, skips = 0;
    for (int64_t id = 0; id < gguf_get_n_tensors(src); ++id) {
        std::string name = gguf_get_tensor_name(src, id);
        auto *tensor = ggml_get_tensor(meta, name.c_str());
        std::string prefix;
        if (shard == 1 && name.rfind("blk.", 0) == 0) {
            auto dot = name.find('.', 4);
            if (dot != std::string::npos && std::stoi(name.substr(4, dot - 4)) < 40)
                prefix = name.substr(0, dot);
        }
        if (!prefix.empty() && name == prefix + up) {
            ++skips;
            continue;
        }
        if (!prefix.empty() && name == prefix + gate) {
            auto uid = gguf_find_tensor(src, (prefix + up).c_str());
            auto *other = ggml_get_tensor(meta, (prefix + up).c_str());
            require(uid >= 0 && other && ggml_are_same_shape(tensor, other) &&
                    tensor->type == GGML_TYPE_IQ4_XS && other->type == tensor->type &&
                    tensor->ne[0] == 2048 && tensor->ne[1] == 512 &&
                    tensor->ne[2] == 256 && tensor->ne[3] == 1, "invalid expert shape");
            auto *merged = ggml_new_tensor_3d(shapes, tensor->type, 2048, 1024, 256);
            ggml_set_name(merged, (prefix + ".ffn_gate_up_exps.weight").c_str());
            gguf_add_tensor(out, merged);
            size_t target = gguf_get_tensor_offset(out, gguf_get_n_tensors(out) - 1);
            for (int expert = 0; expert < 256; ++expert) {
                for (auto source : {id, uid}) {
                    size_t bytes = tensor->nb[2];
                    pieces.push_back({gguf_get_tensor_offset(src, source) + expert * bytes, target, bytes});
                    target += bytes;
                }
            }
            end = target;
            ++pairs;
        } else {
            gguf_add_tensor(out, tensor);
            size_t target = gguf_get_tensor_offset(out, gguf_get_n_tensors(out) - 1);
            size_t size = gguf_get_tensor_size(src, id);
            pieces.push_back({gguf_get_tensor_offset(src, id), target, size});
            end = target + size;
        }
    }
    require(pairs == (shard == 1 ? 40 : 0) && skips == pairs, "unexpected expert count");

    size_t base = gguf_get_meta_size(out);
    std::vector<unsigned char> header(base);
    gguf_get_meta_data(out, header.data());
    int input = open(argv[1], O_RDONLY);
    int output = open(argv[2], O_CREAT | O_EXCL | O_RDWR, 0644);
    require(input != -1 && output != -1, "cannot open new output or input");
    require(write(output, header.data(), base) == ssize_t(base), "short header write");

    for (auto &piece : pieces) {
        piece.from += gguf_get_data_offset(src);
        piece.to += base;
        transfer(input, output, piece);
    }
    size_t align = gguf_get_alignment(out);
    require(ftruncate(output, base + ((end + align - 1) / align) * align) == 0, "cannot finish file");
    for (const auto &piece : pieces) verify_piece(input, output, piece);

    require(close(output) == 0 && close(input) == 0, "close failed");
    std::printf("shard %d, %d pairs, %zu pieces\n", shard, pairs, pieces.size());
    gguf_free(out);
    gguf_free(src);
    ggml_free(meta);
    ggml_free(shapes);
    return 0;
}
