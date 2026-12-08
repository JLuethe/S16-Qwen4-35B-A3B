# CPU matrix kernels and speculative code edits on the Zenbook A16

**Keep ordinary CPU weights and K=8 n-gram drafting for fresh chat.** Across six paired server starts, fresh prose generated at 33.52 tok/s with ordinary weights and 33.48 tok/s with a packed output projection. Packing just that projection helped when the server had already seen the exact edit. The repeated 128-token request fell from 4.56 to 4.38 seconds. The shorter draft-match settings both slowed the first edit. Tested December 7, 2026.

## What takes time during fresh chat

On this 48 GB Snapdragon X2 Zenbook, three dense projections took **9.53 milliseconds per output token**. Reading those same weights from RAM in a standalone benchmark took **8.37 ms**. The read benchmark used 12 pinned workers and a barrier after each tensor. It discarded the values after reading them. It provides a reference for this implementation. Cache state and scheduling can differ inside the model, so the 1.16 ms gap is an estimate. A 5% gain over the earlier 34.36 tok/s chat result would require saving about 1.39 ms/token overall.

| Weight group | GGUF quantization | Calls per sampled token | Matrix dimensions (input × output) | Mean ms/token, 3 traces | Median read-only ms, 35 passes |
|---|---|---:|---:|---:|---:|
| Attention QKV and gate | Q5_K | 30 | 2,048 × 12,288 | 4.13 | 3.60 |
| Vocabulary output | Q6_K | 1 | 2,048 × 248,320 | 3.36 | 2.88 |
| State-space output | Q8_0 | 30 | 4,096 × 2,048 | 2.04 | 1.89 |
| Routed expert down | Q4_K | 40 | 512 × 2,048 per expert | 1.71 | — |
| Routed expert up | IQ4_XS | 40 | 2,048 × 512 per expert | 1.66 | — |
| Routed expert gate | IQ4_XS | 40 | 2,048 × 512 per expert | 1.66 | — |

Each of three fresh servers contributed 20 sampled single-token graphs during the same prose request. Each graph contained 506 ordinary and 120 routed-expert matrix operations. Times include synchronization. The standalone read benchmark streamed 519,045,120, 417,177,600 and 267,386,880 bytes for the first three rows, respectively, after five warmup passes. Observed rates were 144.1, 145.1 and 141.3 decimal GB/s.

## Fresh-chat experiments

The experimental loader can pack one weight family at a time. CPU_REPACK is llama.cpp's native packed CPU buffer. CPU_KLEIDIAI is the Arm KleidiAI buffer. The scheduling variants change work assignment on just the three leading shapes during single-token decode. Each screening row below is one release run unless a range is shown. The two output checks compare visible prose bytes and all 64 fixed-prompt token IDs to the archived control.

| CPU variant | Fresh chat, output tok/s | Same prose | Same 64 IDs |
|---|---:|:---:|:---:|
| Ordinary weights, three initial controls | 33.97–34.70 | Yes | Yes |
| Pack Q5_K attention | 32.80 | No | Yes |
| Pack Q6_K vocabulary output | 34.32 | Yes | Yes |
| Pack Q8_0 state-space output | 34.02 | No | No |
| KleidiAI Q6_K vocabulary output | 34.32 | No | Yes |
| KleidiAI Q8_0 state-space output | 34.01 | No | No |
| 16-row dynamic scheduling | 32.71 | Yes | Yes |
| 256-row dynamic scheduling | 33.88 | Yes | Yes |
| One contiguous partition per worker | 33.97 | Yes | Yes |

Additional instrumented runs confirmed dispatch to the selected backend. Packing the attention weights increased their measured time from 4.13 to 4.74 ms/token. Packing just the vocabulary output reduced its time from 3.36 to 3.15 ms/token. These are operation timings from separate traces. The native packed output buffer occupied 397.85 MiB and the KleidiAI output buffer occupied 975.68 MiB. These are buffer sizes, not whole-process memory deltas.

## Can shorter draft matches speed up a first edit?

The first edit requested a 128-token completion for a 272-token code prompt that this server had not yet seen. Three identical repeats followed in the same server with prompt caching disabled. This permits the n-gram drafter to learn from earlier output. The control column reports the median across two extended controls. Each alternative was screened once. All three recipes returned the same 128 edit token IDs in each of these requests.

| Draft recipe on stock weights | First edit, s | Draft tokens accepted/proposed on first edit | Repeated edit, output tok/s | Exact-answer cases | Coding fixtures passed |
|---|---:|---:|---:|---:|---:|
| Default ngram-mod, K=8 | 6.10 | 0/0 | 56.71 | 12/12 | 2/3 |
| ngram-mod, match 8, minimum 2, K=8 | 6.58 | 20/47 | 38.61 | 12/12 | 2/3 |
| ngram-simple, match 4, draft 8, one hit | 7.77 | 54/184 | 23.47 | 12/12 | 2/3 |

Both shorter-match arms spent longer on the first edit despite accepting some proposals. All extended arms passed the parser and refactor checks. The two-module catalog fixture failed its Unicode and whitespace normalization check in each arm.

## Does packing the output projection help on edits?

Each table row below is one pair of fresh processes. Within each process the repeated-edit value is the median of three timed repeats after the initial edit. Order was balanced across the six pairs. Output throughput covers generation. Elapsed time also includes prompt processing and request overhead.

| Pair | Control, output tok/s | Packed head, output tok/s | Control, elapsed s | Packed head, elapsed s |
|---|---:|---:|---:|---:|
| 1 | 56.22 | 62.35 | 4.56 | 4.34 |
| 2 | 57.20 | 61.79 | 4.54 | 4.38 |
| 3 | 56.83 | 60.54 | 4.56 | 4.43 |
| 4 | 56.73 | 61.26 | 4.57 | 4.39 |
| 5 | 55.58 | 61.73 | 4.59 | 4.38 |
| 6 | 55.84 | 61.44 | 4.60 | 4.39 |

The packed head finished sooner in 6/6 pairs on the repeated edit. Median paired change was +9.0% in generation and -4.3% in total elapsed time. Every arm accepted all 104 proposed draft tokens on each repeat and returned the same 128 token IDs. The first edit took 6.19 s on the control and 6.21 s with the packed head. Packing improved the cost of serving an already predictable response. Draft acceptance was identical.

## Does the gain carry over to a related request?

Two more pairs used four fresh processes, with the order reversed in the second pair. Each process saw the original edit, an identical repeat, then a version with renamed identifiers. It then received the parser repair twice. Parser time includes executing its sandboxed checks, and 8/8 repairs passed. The table shows the median elapsed seconds by arm. All four renamed requests returned the same 128 token IDs across configurations.

| CPU variant | Original edit, s | Identical repeat, s | Renamed edit, s | First passing parser repair, s | Repeated passing parser repair, s |
|---|---:|---:|---:|---:|---:|
| Control | 6.20 | 4.60 | 6.19 | 6.38 | 4.74 |
| Packed head | 6.22 | 4.40 | 6.23 | 6.39 | 4.54 |

Renaming the identifiers produced zero draft proposals in all four runs. The first parser repair took about 6.38 s with either configuration. Repeating the repair reduced the median from 4.74 to 4.54 s with packing. These two pairs support testing this setting for workloads that actually repeat edits.

## Build and reproduction

- Hardware and OS were the 48 GB Asus Zenbook A16 with Snapdragon X2 and Omarchy kernel `7.3.6-29-omarchy`. All inference used the CPU. The profile was Power Saver throughout. The early screens ran on battery, the laptop began charging during the second extended control, and the follow-up pairs ran while charging. Battery status and maximum sampled CPU temperature are recorded per launch.
- Model was the two-shard Qwen4-35B-A3B UD-IQ4_XS GGUF, including the matching lookup shard. The source was llama.cpp b13056, commit `d7e1e799b8d5c0c510b6656e079df62fe4f889ac`, plus the previously tested CPU build patch (SHA-256 `fac09e0c03309b078acfc80b440b5d5297861729fc5dd13558a383a75f4f20d0`). The Release build used `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, `GGML_CPU_KLEIDIAI=ON`, `GGML_CPU_REPACK=ON` and `GGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod`. [Model revisions and build lineage](DFLASH2-PLAN.md)
- The server used 12 threads and 12 batch threads pinned strictly to CPUs 6–17, `uclampset -m 0 -M 560`, one slot, 8,192 context, F16 K/V, flash attention on, plain mmap with lazy loading off, and a 512 MiB cache. Each scored request set `cache_prompt=false`. Generation was greedy with seed 42. The chat template disabled thinking. The prose benchmark processed 62 prompt tokens and allowed 320 generated tokens. The separate fixed test used 214 input and 64 output tokens. Starts waited for a sampled CPU temperature of 55 °C or less.
- The control used `--no-repack --device none -ngl 0 --spec-type ngram-mod --spec-ngram-mod-n-max 8`. The experimental loader applied a full-name regular expression after explicit tensor overrides and before default buffer selection. For the native packed output arm, use the release experiment patch with `QWEN_PACK_PATTERN='output\.weight' QWEN_PACK_BACKEND=CPU_REPACK` and the control launch arguments. These variables belong to the patched source. The timing-only patch and the release patch apply separately to the matched source. Both passed `git apply --check`.
- To reproduce the shorter-match screens on the control binary, append `--spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 2` to the default K=8 recipe, or replace the speculation arguments with `--spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 8 --spec-ngram-simple-min-hits 1`.
- The local experiment directory `~/local-ai/qwen4-cpu/matrix-decode-lab` contains the release and timing patches, `stream.cpp`, the harnesses, exact launch arguments and raw server records. The machine-readable summary contains per-run checks, trace groups, process storage reads during prose, per-pair edit timings and the changed-edit checks. [Measurements](matrix-decode-runs.json) · [Previous recurrent-state experiment](CPU-DECODE-RESULTS.md)
