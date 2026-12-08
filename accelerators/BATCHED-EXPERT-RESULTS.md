# Batched Qwen4 expert down projections on Snapdragon X2

On the 48 GB Zenbook A16, keep all eight selected Q4_K down projections on the 12 CPU cores during single-token generation. Even the two-expert Hexagon branch took longer to return than the complete eight-expert CPU operation with its weighted sum. The measurements below use the original Qwen4-35B-A3B UD-IQ4_XS weights, Snapdragon llama.cpp b12973, HTP0 v81 and the power-saver profile on external power. [Test plan](BATCHED-EXPERT-PLAN.md) · [Per-start timings, DSP traces and numerical checks](batched-expert-results.json)

## One token with a resident 256-expert bank

Each cell gives the warm **median / p95 in microseconds**, summarized by taking the median of the three independent starts for each statistic. IDs rotate and the activation vector differs by expert. The CPU pool has 12 persistent threads pinned to cores 6–17. The NPU columns include submission and host readback. The CPU sum column includes the projection, readback and a weighted sum of all eight returned vectors. It uses the same fixed positive coefficients as the independent numerical check.

| Layer | CPU, 8 | CPU, 8 + sum | NPU, 2 | NPU, 4 | NPU, 8 |
|---:|---:|---:|---:|---:|---:|
| 0 | 42.2 / 45.1 | 43.9 / 48.6 | 207.4 / 221.8 | 223.9 / 238.5 | 261.5 / 292.0 |
| 20 | 41.8 / 44.9 | 44.3 / 47.8 | 202.9 / 216.7 | 224.2 / 241.5 | — |
| 39 | 41.8 / 44.5 | 44.0 / 46.9 | — | — | — |

The NPU columns show completed three-start arms from the initial full-bank sweep. Corrected CPU measurements for this table came from separate three-start runs, so columns are comparable by layer but are unpaired. The dash marks a missing three-start result. All CPU and CPU-with-sum cells are complete. Layer 20 with eight experts and all three layer 39 NPU arms still require confirmation.

The NPU branch alone sets a lower bound on a split if its isolated latency holds. Adding six CPU experts in parallel with two NPU experts, or four with four, already misses the all-CPU time before partitioning or joining. The existing down-only dispatch failed the plan’s timing criterion for a concurrent implementation or a full-model trial. This run measured projection latency. It produced no new chat tokens/s measurement.

## Compact bank and serial submissions

Layer 0 used 16 resident experts, one CPU thread, cores 0–3 and a half-core CPU quota. Each expert produces 8 KiB of host output. “Fixed” permutes the same expert set. “Rotating” also changes the set each frame. Quota and scheduling can affect these timings, particularly the rotating four-expert CPU and serial arms. The per-start samples preserve that variability.

| Route | Experts | CPU, one thread | NPU, one batch | NPU, separate calls |
|---|---:|---:|---:|---:|
| fixed | 1 | 34.2 / 34.5 | 180.3 / 195.5 | — |
| fixed | 2 | 68.2 / 71.2 | 201.4 / 215.2 | 251.6 / 271.5 |
| fixed | 4 | 135.4 / 139.9 | 220.9 / 238.4 | 404.0 / 731.3 |
| fixed | 8 | 270.3 / 278.6 | 260.3 / 275.1 | 695.9 / 783.1 |
| rotating | 1 | 51.0 / 61.9 | 179.8 / 194.6 | — |
| rotating | 2 | 69.3 / 76.0 | 201.8 / 214.7 | 251.3 / 271.7 |
| rotating | 4 | 344.1 / 495.7 | 221.2 / 237.2 | 684.4 / 739.1 |
| rotating | 8 | 323.5 / 342.4 | 259.7 / 278.6 | 692.3 / 807.9 |

The original two-weight single-expert harness also repeated at 34.2 µs CPU and 180.2 µs NPU. Its four reference-vector checks passed. Batching eight rotating experts improved NPU latency from 692.3 to 259.7 µs on the compact bank. That crossover against one CPU thread led to the 12-core confirmation.

## Measurement and correctness

Each clean process preloaded one layer, warmed up for eight calls and returned every output on the next 96 calls. The 32 deterministic synthetic frames repeat with the same ID and input schedule across arms. Activations and IDs start on the host. The timer includes input writes, execution and host readback. Three process starts per arm rotated the CPU and NPU launch order. The compact and full weight banks used 9 MiB and 144 MiB, respectively. Weight upload and first-call times are separate fields in the results. Each diagnostic run records two profiled MUL_MAT_ID operations, including kernel name, cycles and DSP time. Performance samples used profiling off. Live router IDs and coefficients from a conversation were unavailable for this run.

Independent dequantization and double accumulation checked every distinct returned vector. Across all scored starts and traces, worst relative RMS was 0.440% per vector, worst absolute error was 1.143% of reference peak and worst weighted-sum relative RMS was 0.434%. The largest absolute residual for a deliberately cancelled reference component was 0.00664. Deliberately swapping the first two slots was detected for every multi-expert case. Where a clean HTP run was available, the two traced frames matched its output byte for byte.

An initial full-bank pass exposed two issues. The standalone CPU backend created and destroyed a thread pool on every invocation until the harness attached a persistent pool. Those initial CPU timings were discarded. A separate HTP process finished writing its vectors and then segfaulted. The core dump showed the FastRPC queue-monitor thread in remote_handle_invoke_domain while the main thread was deinitializing FastRPC. Only clean process exits contribute to the tables.

During the initial screen, the highest sampled CPU thermal-zone reading ranged from 32.0 to 35.9 °C. The initial full-bank service peaked at 377.1 MiB and the CPU-with-sum service peaked at 367.6 MiB, each with zero swap.

## Reproduce a single arm

Build against the b12973 Snapdragon package and use the FastRPC and OEM CDSP library paths from the bring-up instructions. The shard argument is the first UD-IQ4_XS GGUF shard. The program writes a timing TSV and binary F32 vectors under the chosen output prefix. The cpu-merge mode also writes the weighted outputs. Use a host with cores 6–17 available for the 12-thread example. [Source](expert-batch.cpp) · [Backend setup](BRINGUP.md) · [Model provenance](FOLLOWUP-RESULTS.md)

```sh
c++ -std=c++17 -O2 -I"$pkg/include" expert-batch.cpp -L"$pkg/lib" \
  -Wl,-rpath-link,"$pkg/lib" -lggml-hexagon -lggml-cpu -lggml -lggml-base -o expert-batch
taskset -c 6-17 ./expert-batch "$shard" cpu-merge 8 256 20 rotating 12 cpu-layer20
taskset -c 6-17 ./expert-batch "$shard" htp 2 256 20 rotating 12 htp-layer20
GGML_HEXAGON_VERBOSE=1 GGML_HEXAGON_PROFILE=1 \
  taskset -c 6-17 ./expert-batch "$shard" trace 2 256 20 rotating 12 trace-layer20
./expert-batch "$shard" reference 2 256 20 rotating 12 oracle-layer20
```
