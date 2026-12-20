# When to use the Qwen4 NPU handoff

The [original measurements](results.json) support using the handoff for fresh documents. They show no measured crossover in the 214–6997 document-token range. The shortest document saved 0.50 seconds, the middle one 5.39 seconds and the longest 16.27 seconds to first output. Each used three runs with an empty cache. The server processed 23 extra tokens for each document.

A least-squares fit on the three median differences gives 0.313 seconds plus 0.00230 seconds per document token. Its zero lies outside the observed range at a negative token count. Shorter prompts need direct measurement. The daily CPU baseline and the handoff differ in more than device placement.

## Replaying a mix of requests

The separate follow-up experiment used a tuned CPU control and matched 2056-token first requests, then reused 2062 cached tokens. The handoff saved about 4.61 seconds on the first request and cost 23 milliseconds on the median follow-up. Under an additive model based on these specific medians, a 25% fresh mix saves 1.13 seconds per request. At 1% fresh, the expected saving is only 23 milliseconds. The estimated break-even fraction of 0.51% is sensitive to noise in three cached measurements. Do not use it as a production threshold.

The traces separate prompt evaluation from residual time to first output. The residual includes request overhead. Lookup-file startup and model loading were outside these measurements. The published client traces only contain aggregate counts. Archived server logs supply additional counters below.

## Next comparison

The historical Vulkan 54.21 prompt and 17.97 generation tokens/s came from selective input and output projections on UD-Q4_K_XL with experts on CPU. Compare each placement against itself on the two Vulkan revisions. Keep the same GGUF, lookup residency, power profile, CPU affinity and speculation settings across both builds. Verify actual expert placement. The [16-case matrix](handoff-analysis.json) varies prompt and generation lengths independently. Full offload is exploratory and needs a memory and correctness check first.

An asynchronous prototype should keep one request in flight, timestamp submission and completion separately, and compare the CPU's first next-token logits against a CPU-only reference before allowing a second overlapped buffer. Record transfer bytes and CPU waiting time separately.

Reproduce the analysis with `python3 accelerators/handoff_analysis.py`. No new inference is required.

## Server trace recovery

[Six server logs](draft-positions.json) contain cumulative verification counts and position-level prefix acceptance. The final row per method is used once. Every reported rate is normalized by verification count, including drafts shorter than that position. Reproduce with draft_positions.py pointed at the local qwen4-cpu directory.

| Historical run | Method | Calls | Verifications | Accepted per call | Tokens per verification including bonus |
|---|---|---:|---:|---:|---:|
| B1 | ngram-mod | 2262 | 125 | 0.431 | 8.79 |
| NPU wide documents k8 | ngram-mod | 1781 | 68 | 0.299 | 8.84 |
| MTP pool alone | draft-mtp | 1061 | 1061 | 1.104 | 2.10 |
| MTP pool with ngrams | ngram-mod | 868 | 75 | 0.639 | 8.40 |
| MTP pool with ngrams | draft-mtp | 793 | 793 | 1.026 | 2.03 |

In the MTP-only trace the first and second positions were accepted in 71.5% and 38.8% of verifications. MTP drafting cost 12.07 ms per call. In the NPU document log the eighth ngram position was accepted in 94.1% of verifications, but only 68 of 1781 calls produced a draft. These are distinct workloads. The numbers describe coverage and cost within each run, without establishing which implementation is faster.

The unified-final server began loading at 0.022 s, reached warmup after 3.619 s of loading and completed initialization another 0.150 s later. Total time to ready was 3.791 s. The trace lacks a separate lookup mapping timer. Client TTFT starts after server readiness.

## How much time could asynchronous projection hide?

[An archived profile](overlap-trace.json) contains a 39-token arithmetic request split across 13, 22 and 4 positions. The 240 Q8 weight products on HTP0 took a summed 55.768 ms during 591.12 ms of reported prompt evaluation. This subset excludes attention products between activations. Run overlap_trace.py against unified-profile-server.log to reproduce the calculation.

| Positions | Kernel | Projection time | Logical activation input plus output |
|---|---|---:|---:|
| 13 | HMX W8A8 | 18.193 ms | 40,415,232 bytes |
| 22 | HMX W8A8 | 18.402 ms | 68,395,008 bytes |
| 4 | HVX tiled | 19.173 ms | 12,435,456 bytes |

Assume the profiled durations are serial and every other cost stays fixed. Completely hiding these operations saves at most 9.43% of this request. Hiding half allows about 116 microseconds of added scheduling and synchronization per product before the savings disappear. Tensor byte counts describe shapes. Actual DMA traffic, aliasing, cache hits and existing overlap were not measured.

The smallest group took longer than the larger groups. Probe a four-token tail against an HMX-padded tail and verify first-token logits before enabling double buffering. Verbose profiling affects wall time. This trace cannot establish the ceiling on a long document or reproduce Kobo's async path.

## Separate CPU startup control

The historical server log lacks a lookup-only interval. A new [b12973 CPU probe](startup.cpp) records the time to open and map the second UD-Q4_K_XL shard and touch one byte on every page, then unmaps it and times the ordinary two-shard llama.cpp model load. Two processes were launched in order on cores 0 and 1 without changing cache settings. The loader used mmap, lazy mode off, no repacking and no memory locking. The model load can fault lookup pages again. It cannot be interpreted as a pure first-shard read.

| [Observed timings](startup.csv) | First process | Second process |
|---|---:|---:|
| Lookup pages resident before touch | 0 / 2812564 | 2502743 / 2812564 |
| Lookup map ms | 0.009 | 0.010 |
| Lookup page touch ms | 8178.31 | 1101.81 |
| Pages still resident after touch | 2382597 | 2812564 |
| Model and backend load ms | 24424.63 | 2367.78 |
| Context and 16-token input preparation ms | 25.30 | 14.72 |
| Prompt evaluation ms | 8745.48 | 1445.12 |
| Request to first greedy token ms | 8746.18 | 1445.81 |
| Start to first greedy token ms | 41547.13 | 5182.42 |

Both returned token ID 271 and finite logits. The total includes mincore checks and unmapping. The second process started with about 89% of the lookup resident. The first touch did not guarantee residency. These runs do not recreate the earlier mlock server or estimate a production cold-start distribution. Build startup.cpp with C++17 and link the CPU-only b12973 llama and ggml libraries. Run under the thermal guard with the first shard as argument. Peaks were 58.5°C and 43.6°C.

## Single in-flight projection

The [Q8 tail experiment](ASYNC-TAIL.md) confirmed that four unpadded HTP matrix shapes can overlap independent CPU work in a single graph submission. Replaying one real joint QKV and gate projection preserved the CPU winner but changed 44 of 157 downstream expert sets. Padding to eight increased both latency and numerical drift on that projection. Full-model asynchronous throughput remains unmeasured.

## Historical startup timing audit

[The archived server timeline](startup-trace.json) places the 10,986.57 MiB CPU buffer report at 1,587.582 ms after the logger epoch. The server ran with mmap and mlock. The timestamps give these intervals.

| Boundary | Elapsed ms |
|---|---:|
| Load request to second GGUF metadata report | 319.375 |
| Metadata report to tensor loading | 128.125 |
| Tensor loading to lookup-sized buffer report | 1118.117 |
| Buffer report to context construction | 1890.476 |
| Context construction to warm-up | 162.882 |
| Warm-up to listening | 150.049 |

The [loader at 59b7165](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/src/llama-model.cpp#L2006-L2152) initializes mappings for all shards before printing buffer sizes. It loads tensor data afterward. The 1118.117 ms interval includes other work and cannot be assigned to the lookup shard. The second interval also includes other tensor work. Neither interval establishes the time spent locking lookup pages.

The inventory scanned 359 archived server logs (96,636,253 bytes), including 297 with that buffer size. No log named the second shard explicitly or included a duration matching the lookup patterns. Both unknown fields remain null. Only a contemporaneous trace with separate shard timers could recover the missing split for this run.

Nine streaming client records matched unique server events by prompt count and rounded server time, in order. The first of those nine took 1464.799 ms of prompt evaluation and 1471.315 ms to first output. The difference ranged from 5.237 to 180.479 ms across the nine requests and includes client overhead. These times begin after readiness. Reproduce with `python3 accelerators/startup-trace.py /path/to/qwen4-cpu` and check the parser with `python3 accelerators/test_startup_trace.py`.
