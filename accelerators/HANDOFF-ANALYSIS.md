# When to use the Qwen4 NPU handoff

The [original measurements](results.json) support using the handoff for fresh documents. They show no measured crossover in the 214–6997 document-token range. The shortest document saved 0.50 seconds, the middle one 5.39 seconds and the longest 16.27 seconds to first output. Each used three runs with an empty cache. The server processed 23 extra tokens for each document.

A least-squares fit on the three median differences gives 0.313 seconds plus 0.00230 seconds per document token. Its zero lies outside the observed range at a negative token count. Shorter prompts need direct measurement. The daily CPU baseline and the handoff differ in more than device placement.

## Replaying a mix of requests

The separate follow-up experiment used a tuned CPU control and matched 2056-token first requests, then reused 2062 cached tokens. The handoff saved about 4.61 seconds on the first request and cost 23 milliseconds on the median follow-up. Under an additive model based on these specific medians, a 25% fresh mix saves 1.13 seconds per request. At 1% fresh, the expected saving is only 23 milliseconds. The estimated break-even fraction of 0.51% is sensitive to noise in three cached measurements. Do not use it as a production threshold.

The traces separate prompt evaluation from residual time to first output. The residual includes request overhead. Lookup-file startup and model loading were outside these measurements. The draft traces contain aggregate counts, without position-level decisions or verification invocation counts.

## Next comparison

The historical Vulkan 54.21 prompt and 17.97 generation tokens/s came from selective input and output projections on UD-Q4_K_XL with experts on CPU. Compare each placement against itself on the two Vulkan revisions. Keep the same GGUF, lookup residency, power profile, CPU affinity and speculation settings across both builds. Verify actual expert placement. The [16-case matrix](handoff-analysis.json) varies prompt and generation lengths independently. Full offload is exploratory and needs a memory and correctness check first.

An asynchronous prototype should keep one request in flight, timestamp submission and completion separately, and compare the CPU's first next-token logits against a CPU-only reference before allowing a second overlapped buffer. Record transfer bytes and CPU waiting time separately.

Reproduce the analysis with `python3 accelerators/handoff_analysis.py`. No new inference is required.
