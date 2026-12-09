# Snapdragon X2 runtime and prompt kernel results

On December 8, 2026, the tuned b13056 runtime retained its place for daily Qwen4 use. The clearest opportunity for custom code was Arm’s SME matrix kernel on batches of 64 or more tokens. The Adreno shader passed numerical checks but took longer than the CPU at every batch size. [Build specs](SPEC.md) · [Per-run measurements, launch arguments and hashes](measurements.json)

## Full-model runtime

Both servers used Unsloth Qwen4-35B-A3B UD-IQ4_XS, one 8,192-token slot, K=8 n-gram drafting, F16 KV, flash attention, ordinary mmap and 512 MiB of prompt-cache capacity. All timed requests disabled prompt reuse. The 12 generation and batch threads used cores 6–17 with a utilization cap of 560/1024. The six launches sampled external power throughout, used Power Saver and ran on kernel 7.3.6-29-omarchy. The highest sampled CPU temperature was 68.3 °C. [Model revision and shard details](../FOLLOWUP-RESULTS.md#reproduction-details)

| Workload | Tuned b13056 | Patched b13084 | Median change within a pair |
|---|---:|---:|---:|
| Fresh library-staff chat, output tokens/s | 33.66 | 34.34 | +1.25% |
| Fresh chat, total seconds for 320 output tokens | 10.48 | 10.18 | −1.75% |
| Fresh chat, seconds to first visible token | 0.976 | 0.894 | −6.83% |
| Parser edit, seconds including sandbox checks | 6.42 | 6.25 | −2.63% |
| Fixed 214-token prompt, input tokens/s | 84.13 | 84.69 | +0.28% |
| Fixed 64-token reply, output tokens/s | 33.52 | 33.56 | +0.09% |

Each version column gives the median of three fresh server starts. The last column takes the percentage change within each pair first, then the median. The run order was old/new, new/old, old/new. All six runs passed the parser checks and produced identical prose text, parser-edit text and fixed-reply token IDs. The faster first token is worth recording, but total chat and checked-edit times missed the prespecified 5% improvement. This comparison used a server build with the web UI disabled. [Runtime build](build-runtime) · [Paired runner](runtime-tests.py)

## One real Qwen prompt projection

The input was the layer-zero Q5_K attention projection from the same GGUF, with 2,048 input features and 12,288 outputs. All three backends consumed the same deterministic synthetic activations. Each cell is warm wall-clock milliseconds, expressed as the median of three process medians. Lower is better.

| Prompt tokens | Native CPU Q5_K | Arm KleidiAI SME, packed FP32 | Adreno X2-90 Vulkan Q5_K |
|---:|---:|---:|---:|
| 1 | **0.163** | 1.854 | 1.917 |
| 8 | **0.785** | 2.545 | 3.819 |
| 32 | 3.005 | **2.609** | 14.818 |
| 64 | 4.479 | **3.550** | 29.510 |
| 214 | 14.907 | **9.478** | 98.456 |

The initial batches were 1, 8 and 32. SME won two of three starts at 32, so we added 64 and 214 as follow-up measurements. SME won all three starts at each larger size. At 214 tokens it saved **5.43 ms per projection**, or 36.4%. This trial exercised one weight tensor in isolation with resident weights. Other layers, memory contention and end-to-end prompt latency still need testing.

| At 214 tokens | Native CPU | SME | Adreno |
|---|---:|---:|---:|
| Median of the three per-process p95 times, ms | 15.89 | 11.15 | 100.67 |
| Resident weight representation, MiB | 16.50 | 96.05 | 16.50 |

Each process used two warmups and nine timed invocations, for **405 timed calls across 45 processes**. Every start compared every output vector with a double-accumulation reference using the original dequantized weights. Across all batches, worst relative RMS error was 0.457% for native GGML, 0.000086% for SME and 0.000014% for Adreno. All passed the 1% RMS and 4% peak-error limits. This check covers numerical behavior for these inputs. Full-model output checks remain necessary for integration.

- **Native CPU** used the b13056 GGML Q5_K matrix path with a persistent 12-thread pool. Input update, GGML computation and output copy were timed.
- **Arm SME** used KleidiAI 1.32.0’s FP32 outer-product kernel on 12 pinned threads. The harness checked SME FP32 and SVE2 capability, queried a 64-byte streaming vector length and called the SME kernel directly. Disassembly confirmed the matrix outer-product instruction `fmopa`. Every call included activation packing. One-time preparation including dequantization and weight packing took a median 19.44 ms across 15 starts, compared with 3.33 ms setup for native CPU. Keeping an additional packed copy for each of the 30 matching projections would cost **about 2.81 GiB**. The microbenchmark allocated only one packed projection.
- **Adreno** used a custom Vulkan compute shader reading the original Q5_K bytes. The host checked the physical device, updated the input and waited for the fence before copying the result back. All three steps were inside the timer. Device and pipeline setup with the resident weight copy took a median 15.69 ms across 15 starts. This result applies to this shader and transfer pattern. [Projection harness](projection.cpp) · [Adreno shader](q5k.comp) · [Vulkan host code](adreno.hpp)

## Where the Adreno projection spends its time

On December 8, 2026 we timed the existing Q5_K shader directly on the Adreno X2-90. At 214 prompt tokens the GPU dispatch took **91.70 ms** and the result was ready on the CPU in **98.02 ms**. The tuned 12-core CPU completed the same projection in **14.87 ms**. Even eliminating all the measured time outside the dispatch would leave the GPU over six times slower on this operation. A faster GPU implementation needs to reduce the work inside the dispatch. This test cannot distinguish shader arithmetic, GPU-side memory access and on-device stalls. [Paired timing samples](adreno-timestamps.json)

| Prompt tokens | CPU, ms | GPU wall time without queries, ms | GPU wall time with queries, ms | Timed GPU dispatch, ms | Share of wall time inside dispatch |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.16 | 1.91 | 1.91 | 1.76 | 91.8% |
| 8 | 0.74 | 3.82 | 3.80 | 3.50 | 92.1% |
| 32 | 2.76 | 15.37 | 15.40 | 13.69 | 92.1% |
| 64 | 4.72 | 29.66 | 29.43 | 27.17 | 92.3% |
| 214 | 14.87 | 97.98 | 98.02 | 91.70 | 93.6% |

The CPU-side clocks at 214 tokens measured about 0.040 ms for the input copy, 0.025 ms for fence reset and submission, 92.06 ms waiting for completion and 5.67 ms copying the mapped output into the caller’s buffer. The fence wait includes the GPU dispatch. The output copy moves about 10 MiB within shared memory. The percentage column uses the dispatch/wall ratio from each invocation before taking medians. Durations are independently rounded medians.

Each of five batch sizes ran in three separate processes per mode, rotating the CPU, GPU and timestamped GPU order. Each process ran two warmups and nine timed invocations. All 45 processes passed the original numerical checks. The three 214-token dispatch medians were 91.700, 91.699 and 91.695 ms. Wall-time medians with and without instrumentation differed by less than 0.8% at every batch size. The laptop was on battery in Power Saver (89% at the start, 88% at the end) with the existing CPU affinity and utilization cap. GPU and CPU controls were rerun in the same session.

The command buffer writes top- and bottom-of-pipe timestamps around one dispatch, before the shader-write to host-read barrier. The queue reported 48 valid timestamp bits and 52.0833321 ns per tick. The harness reads the queries after the fence and after stopping the end-to-end timer. The shader binary matched the original SHA-256. The GPU path uses a custom GLSL shader and Vulkan host code. GGUF weight loading, reference dequantization and the CPU control use the llama.cpp libraries. [Vulkan host code](adreno.hpp) · [Khronos timestamp example](https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html)

To reproduce this comparison from this directory on the configured laptop:

```bash
export X2_WORK="$HOME/local-ai/qwen4-cpu/adreno-timestamps"
./build-projection
python projection-tests.py --timestamps
```

The follow-up compares three tiled shaders, a resident sigmoid gate and the existing GGML Vulkan backend, then tests GPU placement in Qwen. [Adreno follow-up measurements](ADRENO.md)

## Full-model follow-up

The integrated FP32 and BF16 CPU paths, prompt-only stock Vulkan, layer-cap tests and matched daily-profile checks are now measured on this laptop. The BF16 path took 58.2–58.8 seconds for a 7,020-token document on b13056 with K=8. [Results and launcher](PROMPT-PATHS.md)

## Rerun on the configured Zenbook

Run from this directory. The projection experiments need the original IQ4_XS shard, the b13056 control source and shared libraries under `~/local-ai/qwen4-cpu/dec07-mtp-update`, the configured KleidiAI 1.32.0 source, a C++ compiler with OpenMP, Vulkan headers and loader, and `glslc`. Set `VULKAN_HEADERS` to the include directory if the headers are in a separate SDK. The server comparison also uses the lab’s three pinned patch files, its existing streaming and sandbox harness at `dflash2-stage/experiment/bench.py`, its parser fixture and its `followup-dec06` helpers. Port 8080 must be available for the six temporary servers.

```bash
./build-runtime
python runtime-tests.py
./build-projection
python projection-tests.py
python projection-tests.py --extended
```

The default output directory is `~/local-ai/qwen4-cpu/x2-kernels`. The runtime runner resumes by skipping completed score files. For an independent run, set `X2_WORK` to a fresh directory before the build commands. Kernel timing runs overwrite the corresponding projection measurement files in that directory.
