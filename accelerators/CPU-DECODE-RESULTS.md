# Recurrent-state copy profiling on the Zenbook A16 CPU

**Stop at the profiling gate.** The warm K=8 baseline on battery was 34.29 output tokens/s. A 5% increase would require saving 1.389 ms per generated token. Across three K=8 traces, the directly timed copy, gather, and barrier budget averaged 1.296–1.317 ms per token. Treating the largest run mean as fully removable would project 35.91 tokens/s (+4.73%). That is an optimistic projection for these operations. A production patch would retain some synchronization. Indirect cache effects would require a separate experiment. [Experiment plan](CPU-DECODE-PLAN.md) · [Original CPU benchmark](DFLASH2-RESULTS.md)

## Controls

The original and independently rebuilt b13056 servers used the same IQ4_XS shards and saved launch arguments, 12 workers on cores 6–17, clamp 560/1024, one 8K slot, F16 KV and flash attention. A temporary Power Saver hold matched the earlier profile. The laptop was discharging. Each launch warmed with a short arithmetic question, then processed the uncached 62-token library-staff prompt with a 320-token output cap, followed by the fixed 214/64 test. Throughput excludes prompt processing and model load. Linux process storage reads were recorded around the prose request.

| Server and mode | Fresh prose tok/s | SSD reads during prose, MiB | Fixed TG64 tok/s |
|---|---:|---:|---:|
| Original K=8, cold filesystem cache | 12.16 | 4665.3 | 18.29 |
| Rebuilt K=8 | 34.42 | 0.0 | 34.28 |
| Original K=8, warm | 34.29 | 0.0 | 34.11 |
| Rebuilt K=8, repeat | 33.73 | 0.0 | 34.30 |
| Original plain | 34.38 | 0.0 | 34.29 |
| Rebuilt plain | 34.42 | 0.0 | 34.32 |

All launches reproduced the archived visible prose byte for byte and all 64 fixed-test token IDs. All warm runs recorded zero storage bytes during the prose request.

## Time per one-token decode graph

Each trace covered 319 steady-state one-token graphs from a fresh prose response. Each graph issued 30 Gated DeltaNet operations on F32 state shaped 128 × 128 × 32 × 1 per layer. The layout trace confirmed that every state writeback targeted the same address and byte extent as the corresponding persistent input. The state gather nodes had zero payload. Kernel initialization and writeback each copied 60 MiB per generated token.

| Trace | Input copy, ms | Writeback incl. graph barrier, ms | Gather, ms | Internal barrier, ms | Optimistic sum, ms | Output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Plain 1 | 0.686 | 0.585 | 0.019 | 0.026 | 1.315 | 34.10 |
| K=8 1 | 0.690 | 0.584 | 0.018 | 0.025 | 1.317 | 34.14 |
| K=8 2 | 0.687 | 0.568 | 0.018 | 0.025 | 1.298 | 34.37 |
| Plain 2 | 0.694 | 0.572 | 0.019 | 0.026 | 1.311 | 34.31 |
| K=8 3 | 0.683 | 0.568 | 0.019 | 0.026 | 1.296 | 34.29 |
| K=8 layout and operation trace | 0.691 | 0.580 | 0.018 | 0.026 | 1.314 | 34.45 |

The input copy and kernel barrier columns sum the largest worker duration per layer. Writeback and gather use the lead worker elapsed time through the graph barrier. The sum credits all these intervals to potential savings, including waits that can overlap or remain necessary. Tracing and scheduler noise affect sub-millisecond timings. The K=8 n-gram drafter proposed zero tokens on this fresh prose workload.

## Next candidate

In a separate diagnostic run, 120 selected-expert matrix operations (GGML_OP_MUL_MAT_ID) averaged **5.04 ms per output token**. Another 506 ordinary matrix operations (GGML_OP_MUL_MAT) accounted for **17.55 ms**. Both include each operation’s worker synchronization. The next experiment should rank individual weight tensors by elapsed time within both groups, starting with the larger ordinary-matrix group. Record projection, quantization and matrix shape for the leaders before selecting an ARM kernel.

The [per-matrix follow-up](MATRIX-DECODE-RESULTS.md) measures those weights individually and tests packed CPU kernels, worker scheduling and shorter draft matches.

## Reproduction materials

The matched source used base d7e1e799 with the existing experimental patch, GCC 16.1.1 and the release settings in the plan. The local cpu-decode-lab directory contains the exact control and diagnostic builds, trial.py, timing-only.patch, raw per-graph records, decoded output and temperature samples. Apply the diagnostic patch on top of the matched DFlash2 source. The everyday launcher and model weights were untouched. Production-patch correctness, six-pair promotion benchmarking and the 15-minute soak were conditional on passing the profiling gate.

[Per-run measurements and output checks](cpu-decode-runs.json)
