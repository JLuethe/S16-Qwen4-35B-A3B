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
