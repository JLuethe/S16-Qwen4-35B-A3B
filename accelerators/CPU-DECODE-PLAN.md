# Faster single-token CPU decode on the Snapdragon X2 Zenbook

**Goal.** Speed up fresh Qwen4-35B-A3B output on the 48 GB A16 by eliminating measurable recurrent-state movement. The historical IQ4_XS rates were 34.36 output tokens/s with K=8 and 34.17 with speculation off. A 5% gain over 34.36 means 36.08 tokens/s, or about 1.39 ms saved from a 29.10 ms token. Judge the patch against a contemporary paired control. [Measured baseline and binary hashes](DFLASH2-RESULTS.md)

## 1. Reproduce the control

- Use the exact b13056 source commit `d7e1e799b8d5c0c510b6656e079df62fe4f889ac` plus the local DFlash2 experiment's complete `candidate.patch` (SHA-256 `fac09e0c03309b078acfc80b440b5d5297861729fc5dd13558a383a75f4f20d0`). Create an isolated checkout and build directory. Record compiler version, flags, patch and binary hashes. Keep the installed server available for rollback.
- Match the original IQ4_XS shards, release flags, Power Saver on AC, 12 threads on cores 6–17, utilization cap 560/1024, one slot, 8,192 context, F16 KV, flash attention on, ordinary mmap, lazy mode off, no repack and 512 MiB prompt cache. Reuse the fixed 214-input/64-output test and the library-staff prose prompt with a 320-token cap, seed 42, greedy decoding and thinking disabled.
- Run the existing unmodified binary and the rebuilt control first. Check generated token IDs, warm-weight storage reads and decode speed. Investigate a mismatch before timing candidate changes. Collect separate baselines for plain CPU and K=8.

## 2. Locate the copy on the critical path

The recurrent-memory code already allows eligible state reads in place. The CPU Gated DeltaNet kernel also contains a per-head input-state memcpy. In the ordinary graph, the kernel returns output and new state in a packed result, then a separate graph copy commits new state to the persistent cell. Replay has a separate graph. An archived K=8 server reported 60 MiB of S state. Allocation size alone does not establish traffic per token. [Recurrent-memory eligibility](https://github.com/ggml-org/llama.cpp/blob/d7e1e799b8d5c0c510b6656e079df62fe4f889ac/src/llama-memory-recurrent.cpp) · [Graph construction and replay](https://github.com/ggml-org/llama.cpp/blob/d7e1e799b8d5c0c510b6656e079df62fe4f889ac/src/models/delta-net-base.cpp) · [CPU kernel](https://github.com/ggml-org/llama.cpp/blob/d7e1e799b8d5c0c510b6656e079df62fe4f889ac/ggml/src/ggml-cpu/ops.cpp)

- Trace one ordinary decode step from Qwen4's `build_recurrent_attn` call to the CPU kernel and the persistent cell. Record which branches execute, shapes, strides, source/destination identity and bytes copied per layer. Separate input gather, kernel initialization copy, state writeback and worker synchronization. Mark prefill, one-token decode and multi-token speculative verification separately.
- Use a diagnostic build with sampled timers and thread-local counters, then compare its overhead with tracing off. Use wall time for the slowest worker plus nonoverlapping graph steps. Summed worker CPU times overcount the potential saving. The local shell had no `perf` executable on PATH when this plan was written. The experiment can proceed using internal timing.
- **Decision point.** If even the estimated upper bound on removable critical-path time is below the saving needed for 5%, record the bound and stop this patch. If the estimate straddles the threshold, repeat the trace. Proceed only with a specific copy or synchronization cost and an identified owner of the destination state.

## 3. Prototype one guarded change

Start with the simplest eligible case: CPU Qwen4, one token, one sequence, an exclusively owned writable state cell, matching type and strides, and no pending replay, snapshot, or state copy requirement. Depending on the trace, either let the kernel commit the new state directly to that cell, or update the cell in place. Remove only the copy this replaces. Preserve the packed result's activation output and all graph dependencies. Check for later readers of the old state, graph reuse, and disjoint writes by worker threads. Express mutation through the graph/backend contract. A backend writing through a pointer declared read-only can appear to work until the scheduler reuses the buffer.

Use a runtime switch in the experimental build for control versus candidate. Preserve the baseline path for initialization, prompt batches, multi-sequence work, speculative verification, rollback and unsupported layouts. Count fast-path hits and fallback reasons. Run both switch settings against the unmodified control to detect instrumentation or dispatch effects.

## 4. Prove correctness before scoring speed

1. Replay identical layer inputs for one step and then a multi-step continuation. Require bit-identical activation outputs, recurrent state and next-token logits for the pure copy change. Run with the benchmark's 12 workers to expose aliasing or partition errors.
2. Compare generated token IDs for the fixed workload and fresh prose, with speculation off and with K=8. Repeat the 12 exact-answer cases, multi-turn recall, Python checks, and the three held-out coding fixtures. Record each fixture's baseline outcome.
3. Exercise prompt-to-decode transition, reset, save/restore, cached follow-up and sequence reuse. Force a draft rejection after a partially accepted prefix in a controlled test. Verify from counters that the rollback occurred and compare the continuation with a clean replay of the accepted prefix. Exercise two sequences where one advances and the other resumes. Unsupported branches must take the fallback and preserve both states.

## 5. Run paired benchmarks and decide

- Score trace-free release builds. Use at least six pairs of fresh server starts per mode, with three A/B pairs and three B/A pairs in mixed order. Keep one matched warmup on each start, the prompt cache off for the fresh request, and filesystem cache conditions comparable. Use the previous 55 °C start and 85 °C stop limits and log AC status, temperature, process storage reads, swap and peak RSS.
- Primary metric is fresh-prose output tokens/s with K=8. Plain CPU isolates the one-token kernel. Also record milliseconds per generated token, first visible token, total request time, proposal/acceptance counts and fast-path coverage in separate diagnostic runs. Check the 214/64 fixed test, repeated edits and elapsed time through a passing patch. Report per-pair results, median improvement and variability.
- Promote only if correctness passes, median K=8 fresh-prose speed improves at least 5% against the matched control, the gain exceeds run-to-run variation, and repeated edits and time to first token show no material regression outside baseline noise. If results are borderline, repeat an independent session. If successful, finish with a 15-minute mixed-workload soak before changing the everyday launcher.
- Preserve the smallest patch, reproduction commands, baseline and candidate raw timings, and a short result explaining the gain or the measured reason to stop.
