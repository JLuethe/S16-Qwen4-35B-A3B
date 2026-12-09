# Checkpoint storage and Arm integer matrix scheduling on the Zenbook A16

Keep tuned b13056 and a 1,536 MiB host prompt cache for switching among these document chats. The checkpoint patch saved memory in longer multi-turn histories. The i8mm patch accelerated one raw prompt length and produced a repetitive completion. Fresh chat and first-edit latency were effectively flat. [Per-run measurements, output hashes and binary checksums](runs.json)

## Returning to three document chats

| Cache budget | Control, seconds to first token on return | Checkpoint patch, seconds | New tokens evaluated per return, median for both builds | Whole prompts evicted per start, both builds |
|---|---:|---:|---:|---:|
| 512 MiB | 21.33 | 21.45 | 2,357 | 4 |
| 1,536 MiB | 0.89 | 0.87 | 24 | 0 |

Each timing is the pooled median of six returns. Across 48 initial and follow-up requests, every inventory answer matched. Both builds took about 20.3–20.4 seconds to read a new inventory. At 1,536 MiB every return reused its document and processed just 23–24 new tokens. At the default checkpoint spacing, both builds recorded zero checkpoint removals by the spacing rule. Peak anonymous RAM, expressed as the median of the two per-start peaks, was 1,132 and 1,164 MiB for the control and patch at the smaller budget, and 1,880 and 1,976 MiB at the larger budget.

## When the checkpoint rule actually ran

With 512-token checkpoint spacing and a 1,536 MiB cache budget, Qwen answered all **96/96** requests correctly. Each patched process discarded 36 older checkpoints and reached a maximum of 10 checkpoints in one chat. The control reached 20 and discarded zero under its spacing rule. Median peak anonymous server RAM fell from **3,192 to 2,424 MiB**. This is whole-process anonymous memory, including the active chat and server allocations.

Both builds still evicted three whole prompt entries per start. All six returns per build evaluated exactly **1,412 tokens**. The median time to the first visible token was **13.07 s** on the control and **12.75 s** with the patch. The patch reduced memory consumption on this workload. Neither the measured token reuse nor the elapsed-time difference justifies a speed upgrade for these chats.

## Fresh chat and the first code edit

| Workload | Control | Arm row-alignment patch |
|---|---:|---:|
| Fresh prose, output tokens/s | 34.57 | 34.56 |
| Fresh prose, total seconds for 320 tokens | 9.952 | 9.955 |
| First visible prose token, seconds | 0.726 | 0.725 |
| First checked parser repair, seconds | 6.158 | 6.146 |
| Fixed 214-token raw prompt, input tokens/s | 92.86 | 117.70 |
| Fixed 64-token reply with K=8 drafting, output tokens/s | 34.39 | 42.95 |

These are medians across four starts per build. All eight parser patches were byte-identical and passed all six assertions. The prose answers were repeatable within each build and differed between builds. Neither chat nor the first edit reached the 5% threshold.

The patched fixed-prompt completion repeatedly copied the question. The control started an answer about the difference between processing a prompt and generating a reply. The patch accepted 23/23 speculative tokens on every run. The control proposed zero. The 42.95 tokens/s figure includes drafting that repeated text.

### Follow-up with drafting disabled

Two starts per build ran the same 214-token raw prompt with speculation off, plus variants that removed or duplicated one early input token. At **214** tokens, median prompt processing still rose from **92.80 to 117.83 tokens/s**, while generation measured **34.53 and 34.59 tokens/s**. The exact 64-token answers diverged even with drafting off. At **213** and **215** tokens, both builds read about **93 tokens/s**. All three fixed replies differed across builds. A four-prompt warehouse ticket check returned the correct ticket on all **16/16** trials, with similar prompt rates across builds. Both builds also passed **12/12** short arithmetic and copying checks. The fixed-prompt repetition warrants broader correctness testing before deploying the patch. [No-draft runner](no-draft.py)

### Did the patched path run?

A separate instrumented run recorded **1,175,052** useful multi-row chunks that took the two-row path where the old chunk geometry would have selected one row. None of the **13,649,652** single-column chunks used that path. These counts cover the complete traced server session, including startup and the smoke request. Instrumentation was excluded from speed measurements. A synthetic test with distinct weights and inputs verified 1,024 outputs per quantization for Q4_K, Q5_K, Q6_K and Q8_0 in both builds. Its largest absolute error versus its dequantized-weight reference was 0.000061. This check exercises one matrix shape. It does not resolve the cause of the full-model output changes. [Numerical check](dispatch-numerics.cpp)

## Methods

The control was tuned llama.cpp b13056 at `d7e1e799b8d5c0c510b6656e079df62fe4f889ac`. Each candidate combined the control binaries with one replacement shared library built from the same tuned source. The cache candidate replaced `libllama-server-impl.so` with the checkpoint change. The CPU candidate replaced `libggml-cpu.so` with the two-line chunk-alignment change. Each process loaded libraries from its assigned directory. The CPU timing runs excluded the diagnostic counters. [Checkpoint PR #34101](https://github.com/ggml-org/llama.cpp/pull/34101) · [Arm CPU PR #33541](https://github.com/ggml-org/llama.cpp/pull/33541)

The model was the original two-shard Unsloth Qwen4-35B-A3B UD-IQ4_XS. All runs used external power, Power Saver, kernel 7.3.6-29-omarchy, twelve threads on cores 6–17, a 560/1024 utilization limit, one CPU-only 8,192-token slot, ordinary mmap, lazy loading off, no repacking, and K=8 n-gram drafting. [Model files and previous settings](../FOLLOWUP-RESULTS.md#reproduction-details)

1. **Three document chats.** Each server opened A and B, returned to A, opened C, then returned to B and A. Each document contained distinct shipment and inspection codes. The client used greedy streaming and left prompt reuse at its server default. The primary comparison used 512 and 1,536 MiB cache budgets and the default 8,192-token checkpoint spacing. Each build/budget combination ran twice on fresh servers in reversed order. RAM is sampled peak anonymous server memory, which excludes model-file mappings.
2. **Checkpoint pruning inside an 8K slot.** The new policy protects every checkpoint within the most recent minimum-spacing interval. To exercise it within the same context, a separate test set that interval to 512 tokens, leaving the cache budget at 1,536 MiB. Each server built three independent seven-turn inventory chats, then switched back to each for an eighth turn. Each turn checked the answer against that chat’s original shipment code. Two starts per build used reversed order.
3. **Arm scheduling.** Four paired fresh server starts per build alternated the order. Each ran an uncached 320-token prose reply, a fixed 214-input/64-output-token completion and a first parser repair with six sandbox assertions. The checked-edit time includes generation and running the assertions. The CPU launch explicitly selected flash attention and F16 KV. For this comparison we used the same 5% end-to-end improvement threshold as the previous runtime test. A separate instrumented server counted useful single-row and two-row chunks at dispatch, including chunks for which the earlier unpadded geometry would have selected one row.

## Reproduction on the configured laptop

The runners reuse the existing A16 lab’s synthetic documents, streaming clients, model shards and sandbox fixture under `~/local-ai/qwen4-cpu`. The CPU toolchain and matching control build are the ones used for the preceding runtime comparison. The document tests need port 18187 and the CPU tests need port 8080. Run the following in this directory with those ports free. The checkpoint and CPU candidates are independent.

```bash
./build-arm checkpoint
python cache-test.py
python multi-turn.py
./build-arm cpu
python cpu-test.py
./build-arm trace
python cpu-test.py --trace
python no-draft.py
```

The runners keep complete session logs and answers under `~/local-ai/qwen4-cpu/cache-i8mm` and skip completed runs. [Build script](build-arm) · [Document runner](cache-test.py) · [Multi-turn runner](multi-turn.py) · [CPU runner](cpu-test.py) · [Dispatch instrumentation](trace.patch)

One interrupted document run was discarded and rerun from a fresh server. The first CPU candidate launch briefly lost the external-power indication before starting and was retried on charging power. All scored primary runs sampled external power throughout.
