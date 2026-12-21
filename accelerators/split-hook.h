// Only linked into the single-context partition experiment.
#include <atomic>
static std::atomic<bool> split_active{false};
static std::atomic<int> dispatched{0};
extern "C" int x2_prefix_rows(const ggml_tensor *dst,int thread) {
    if (!split_active.load(std::memory_order_acquire) || !dst->src[0] ||
        std::strcmp(dst->src[0]->name,"blk.0.attn_qkv_gate.weight")) return 0;
    const auto *x=dst->src[1];
    if(!x || dst->src[0]->type!=GGML_TYPE_Q8_0 || x->type!=GGML_TYPE_F32 ||
       dst->type!=GGML_TYPE_F32 || x->ne[0]!=2048 || dst->ne[0]!=12288 ||
       x->ne[1]!=16 || dst->ne[1]!=16 || ggml_nelements(x)!=16*2048 ||
       ggml_nelements(dst)!=16*12288 || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst))
        std::abort();
    if(!thread) ++dispatched;
    return 12;
}
