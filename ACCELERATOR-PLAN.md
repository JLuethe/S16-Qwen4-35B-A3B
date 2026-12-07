# Snapdragon X2 accelerator research plan

**Question.** On the 48 GB Zenbook A16 UX3607OA, can Hexagon shorten the wait for the first answer token from Qwen4-35B-A3B? Can Adreno improve that further, or offer a better alternative for some workloads? Use the existing UD-Q4_K_XL quantization and keep its 10.73 GiB lookup file resident. Chat downtime is acceptable. Run one full model at a time.

For the December 7 weight refresh, llama.cpp b13056 and speculative decoding experiments, see the [updated CPU, MTP and accelerator test plan](accelerators/DEC07-MTP-PLAN.md).

## Starting evidence

- The CPU build processes the 214-token benchmark prompt at 108.6 tokens/s. A fresh natural-language answer generated 31.5 tokens/s. A 7,189-token retrieval request took 63.7 seconds end to end. Kobo Lab reports 184.38 input tokens/s with asynchronous Q8_0 projections on Hexagon and 32.06 output tokens/s. Its prompt and build differ from ours. Treat those numbers as reference points. [Local results](RESULTS.md) · [Author's Qwen4 recipe](https://kareemai.com/en/lab/qwen4-35b-a3b.html)
- The compute DSP reports `running`. Both `/dev/fastrpc-cdsp` and `/dev/dma_heap/system` are root-only on the installed system. Omarchy has merged an active-seat access rule for these devices. Verify that the rule is installed and effective for the account launching the experiment. [Omarchy change](https://github.com/omacom/omarchy/pull/21464)
- Mesa Freedreno Vulkan 26.3.1 and its driver manifest are installed. The desktop uses the render node. The only OpenCL manifest found was NVIDIA's. Vulkan compute on the actual Adreno device is the first GPU candidate. Qualcomm identifies Turnip and FastRPC as the respective GPU and NPU paths for Linux on X2. [Qualcomm Linux platform notes](https://www.qualcomm.com/developer/blog/2026/09/announcing-linux-on-snapdragon-x2-series-early-developer-preview)

## Run order

### 1. Measure the CPU control and release the memory

Plug in, choose the same power profile for matched trials and capture the kernel, firmware, build commit, launch arguments and model hashes. Use the existing workload scripts. Add a streaming timing measurement from request submission to the first visible answer token. Run a fresh document, a follow-up about the same document, and an ordinary chat. Record the two separately when the server reports reasoning tokens before the visible answer.

When ready to switch, stop the CPU unit. Killing its process directly triggers automatic restart. At plan time the live system reported only about 2.6 GiB available with the model loaded.

```bash
sudo systemctl stop qwen4-cpu
systemctl is-active qwen4-cpu
free -h
ss -lnt 'sport = :8080'
```

Use loopback port 8080 and model alias `qwen4-cpu` for each research server to reuse the existing clients. Record the actual backend separately in each result. Launch full-size trials with the existing 40 GiB memlock allowance, or an equivalent experimental unit. Point the residency verifier at that unit with `verify.py --unit UNIT`. Adapt the sustained-test script's CPU-unit PID and cgroup references before using it for an experimental unit.

### 2. Prove the NPU can perform a correct calculation

Check the two device ACLs with `getfacl /dev/fastrpc-cdsp /dev/dma_heap/system`. If needed, apply the upstream active-seat rule for those two devices and recheck access as the desktop user. Use a non-root test process. Keep its permissions scoped to the compute DSP and required system heap.

Start with the official ARM64 Linux Snapdragon archive for the installed llama.cpp tag `b12973`. The release API lists `llama-b12973-bin-linux-arm64-snapdragon.tar.gz`, SHA-256 `dc48b12957ad489a828cfd9e09c642389196920b0e7aee23e3e36a15a0a5a855`. Extract it separately. Check host shared-library dependencies, the FastRPC userspace runtime, and the Hexagon v81 DSP library. Use the package's library paths for this shell only. If the binary is incompatible, build the pinned Snapdragon Linux preset using its documented toolchain. [Release](https://github.com/ggml-org/llama.cpp/releases/tag/b12973) · [Pinned Linux instructions](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/docs/backend/snapdragon/linux.md)

Run `llama-cli --list-devices` from that build. Use the reported HTP device ID for a bounded `test-backend-ops -b DEVICE -o MUL_MAT` correctness check. Build the test target if the archive omits it. Require successful DSP execution and a numerical pass against the CPU reference. Follow with a small supported Q4_0 GGUF and a short known-answer prompt. Save the device name, DSP dispatch logs and memory use. An earlier A16 kernel could initialize FastRPC and then hang on the first compute request. If this occurs, capture the kernel, firmware and runtime versions and stop the trial before loading Qwen. [Upstream operation test](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/docs/backend/snapdragon/README.md) · [A16 FastRPC issue](https://github.com/qualcomm/fastrpc/issues/377)

### 3. Measure CPU + NPU on Qwen4

Locate and pin the source that dispatches Qwen4's dense Q8_0 prompt projections to Hexagon while the CPU handles its other work. The author has a public commit for shared HTP buffers and CPU decoding. His Qwen4 recipe describes the asynchronous projection path as experimental. Inspect the graph/backend code for that specific path and capture a trace showing Qwen4 actually dispatching those operations. If the exact source is unavailable, benchmark the upstream partial-offload path under its own name and record the published result as unreproduced. [Public hybrid commit](https://github.com/abdelkareemkobo/llama.cpp/commit/86721d24c32a692dd0d7b4f1edb91f9370604180) · [Qwen4 recipe](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

Start at 2,048 context with one slot, 12 CPU threads on cores 6–17 and speculation off. Test the same candidate build with accelerator dispatch disabled, then with a small supported subset enabled. Preserve the known ARM CPU patches where compatible. Observe RSS, lookup-file residency, available memory and accelerator DMA buffers at each increase. The CPU, GPU and NPU share system RAM. Check for duplicated weights and for DMA buffers returning toward baseline after exit. Keep ordinary token generation on the CPU for this first comparison. Increase to 8,192 context after the short workload passes.

### 4. Compare Adreno independently

Use `vulkaninfo --summary` from Vulkan Tools and a Vulkan-enabled llama.cpp build (`-DGGML_VULKAN=ON`). Select the enumerated Qualcomm device. Check that its compute queue is available, run the same backend operation check and small model, and record the inference process's GPU activity or a dispatch trace. Desktop GPU activity alone cannot attribute work to inference.

For Qwen4, compare CPU-only and CPU + Adreno from the same build. Begin with one offloaded layer. Increase placement in small steps while monitoring allocations, desktop responsiveness and the latency of fresh prompts and replies. Record which operations actually execute on the GPU. If the Vulkan backend lacks a necessary operation, document its CPU fallback and the observed cost. An Adreno OpenCL runtime would be a separate follow-up. [llama.cpp Vulkan build](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/docs/build.md)

### 5. Test all three processors only where the work can be divided

Use the standalone measurements to identify an expensive operation still on the CPU that Adreno handles well while Hexagon is busy. Confirm that one build supports both backends and that its graph scheduler can place the intended operations. Selecting two device names is insufficient evidence of simultaneous execution. Compare CPU + NPU, CPU + GPU, and the combined candidate with exactly the same input. Capture per-backend dispatch, buffer transfers and synchronization. If the scheduler cannot express the split, record the missing implementation as a research result. If a combined run is slower, retain the faster two-processor configuration.

## How to judge a result

| Measure | Procedure |
|---|---|
| Time until the answer starts | Use streaming wall time on fresh 214-, roughly 2,000- and roughly 7,000-token inputs within context. Grade the long document by time to first visible answer token and correct retrieval. Record cached follow-ups separately. |
| Writing speed and correctness | Use identical prompts, greedy settings and output caps. Separate plain generation, first edits and repeated edits. Compare token sequences, arithmetic, Python cases and long-context recall. Enable K=8 speculation only in a separate final comparison. |
| Actual accelerator work | Preserve backend and device IDs, op assignment and accelerator dispatch evidence. Document unsupported operators and CPU fallback. |
| Repeatability and sustained load | Warm up once, take at least three measured runs and report median plus range. Repeat the finalist for 15 minutes under the same AC power profile. The previous Power Saver control peaked at 74.1°C. Log CPU and available DSP/GPU sensors, memory, swap and errors. Use the existing 85°C CPU test cutoff and stop on a driver reset, memory exhaustion or a hung job. |
| Decision | Prefer lower long-document latency while keeping normal chat speed and correctness comparable. As an initial research target, look for at least 15% lower median time to first token and no more than 5% slower fresh generation, with differences exceeding run-to-run variation. Report smaller gains separately. |

Store raw timings, build and model hashes, device placement, permission changes, launch commands and failure logs alongside each trial. After each run, shut the experimental process down cleanly and check that its allocations were released. If CPU chat is wanted again, stop the research listener and run `sudo systemctl start qwen4-cpu`.

## Follow-up experiments on the Zenbook A16

These are proposed trials. The existing [CPU measurements](RESULTS.md) and [Hexagon measurements](accelerators/RESULTS.md) supply historical reference points. Run fresh controls on the day of testing.

| Run | Server | Qwen4-35B-A3B weights | N-gram drafting | Paired comparison |
|---|---|---|---|---|
| A | Patched Hexagon prefill + CPU decode | Unsloth UD-Q4_K_XL | Off | Reference for B |
| B | Same as A | UD-Q4_K_XL | K=8 | Does drafting speed up repeated edits while preserving fresh-document latency? |
| C | Tuned daily CPU binary | UD-Q4_K_XL | K=8 | Reference for D and daily-use comparison for B |
| D | Same as C | Unsloth UD-IQ4_XS | K=8 | Does the smaller model improve ordinary chat speed or free measurable RAM at acceptable quality? |

### 1. Prepare the trials

- Use AC power, Power Saver, cores 6–17, 12 generation and 12 batch threads with strict affinity, utilization clamp 560, one slot, 8,192-token context, eager mmap + mlock and `--no-repack`. Run one temporary server at a time with the existing memlock allowance. Record binary hashes, model hashes, exact arguments and idle temperatures.
- Use the [placement launcher and transient unit](accelerators/BRINGUP.md) for A and B. In a trial copy of the launcher, keep the existing `npu-prefill` placement and `LLAMA_UNIFIED_CPU_DECODE=1`. Append `--spec-type ngram-mod --spec-ngram-mod-n-max 8` only for B. The tracked launcher currently ignores extra positional arguments. Confirm Hexagon placement at startup and use a separate untimed trace to check which device handles draft verification.
- For C and D, use the same tuned CPU launcher and [daily flags](settings.example) with a trial-only model path override. The current daily launcher hard-codes the first Q4 shard. Keep the installed service settings intact.
- For D, fetch the first IQ4_XS shard into its own model directory and verify SHA-256 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`. Verify the existing Q4 second shard against `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`. The publisher lists that same digest for the IQ4_XS second shard. On the same filesystem, hard-link it under the published IQ4_XS second-shard filename. Pass the first IQ4_XS shard to the server. This requires 19.11 GiB of additional weights. [Pinned IQ4_XS manifest](https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS)
- Parameterize the table filename used by the trial copies of `verify.py` and its imported memory checks in `soak.py`. Confirm the mapped shard's path, actual size, resident page count and eager lock for each server.

### 2. Measure all four configurations

Run A then B, and C then D. Repeat each pair in reverse order from comparable idle temperatures. In each block, create a new output directory and set `OUT` to its path. Record the time to load separately. Poll `/health` for readiness. Use the edit test as the first inference after restart so earlier requests cannot train its n-gram history.

```bash
python edit-speed.py "$OUT/edits.json"
python chat-speed.py "$OUT/chat.json"
python accelerators/time-first-token.py 214 2048 7000 > "$OUT/retrieval.jsonl"
python benchmark.py "$OUT/throughput.json" --repeats 3
python quality.py > "$OUT/quality.json"
```

- Report the first, repeated and changed edit speeds separately, with proposed and accepted draft-token counts. Compare greedy token hashes for A versus B. Investigate any difference before calling the speedup equivalent.
- For ordinary chat, report the first uncached request and the median of the next three. For documents, report median seconds to first visible answer token, actual input length and total time. Check zero cached tokens and an exact identifier for every retrieval. The script's built-in pass condition accepts a substring, so also check the saved answers.
- Capture server RSS, locked memory, minimum system MemAvailable, swap change, temperatures and cgroup OOM events at matching stages. IQ4_XS is about 3.91 GiB smaller on disk across both shards. Measure the actual RAM difference under load.
- For C versus D, evaluate arithmetic, multi-turn recall, all three generated-Python cases and long-document retrieval. Compare ordinary chat outputs against the same prompt requirements for four practical steps, staff assignments and reasons. Different quants can produce different valid wording. Record failures and representative answers.

### 3. Decide and confirm

Use these proposed thresholds before looking at results. Report medians and ranges by block. Repeat close or inconsistent comparisons.

| Candidate | Proposed threshold |
|---|---|
| B for long documents and edits | At least 15% faster repeated edits than A, with draft tokens accepted. Keep 7k-token first-answer latency and fresh chat generation within 5% of A. Confirm that B still starts the 7k answer at least 15% sooner than daily CPU C. Report any first-edit or changed-edit penalty. |
| D for everyday CPU chat | At least 10% faster median ordinary-chat generation than C, or at least 2 GiB more minimum available RAM with chat speed within 5% of C. Identify a memory-only gain explicitly. Require the same correctness checks to pass. |

Run each qualifying candidate through the existing 15-minute `soak.py` workload with its trial unit and matching table filename. Recheck quality, lookup residency, swap, temperatures and OOM events. Use the cutoff in the preceding section. Save raw JSON, logs and exact launch commands alongside a summary of passing and failed trials. Stop the trial unit and leave Qwen off at the end.

## Additional December 6 research leads

Use Qwen4-35B-A3B UD-Q4_K_XL for these comparisons, with speculation off except for the explicitly labeled MTP edit trials. Preserve the 214-input/64-output uncached completion, one warmup followed by three timed requests and the individual greedy token IDs. Record device allocation, actual batch and microbatch, flash-attention settings, driver overrides, correctness and temperatures. Compare each treatment against a same-session control.

1. **Hexagon placement and polling.** Repeat the public CPU handoff with the original projection pattern, then with all Q8_0 projection families from blocks 0–39 plus the two output hyper-connection weights. Measure the variant that leaves out the 80 down-inject weights. Compare default versus full polling with the original and wide patterns. Read actual HTP0 allocation from the loader. The GGUF contains 1,296.25 MiB in the narrow set, 1,601.98 MiB without down-inject and 1,774.64 MiB in the full set. Count tensors separately from executed operations. The published 184.38 tok/s uses a separate async implementation; placement experiments cannot establish the cause of any residual difference. [Kobo Lab](https://kareemai.com/en/lab/qwen4-35b-a3b.html)
2. **CPU SVE.** Build matched SVE-enabled backends from the pinned release plus the three daily CPU patches. Apply only PR #33924 to the treatment and verify the loaded library path. Test the 214/64 completion and 320-token library-staff chat with flash attention on and auto. The ordinary daily build omits SVE in its compilation flags. Separately repeat depth-two MTP cold and repeated edits with and without K=8. The original Kobo cold-edit prompt remains unavailable. [PR #33924](https://github.com/ggml-org/llama.cpp/pull/33924)
3. **Adreno software baselines.** On the running kernel, compare GPU dense placement with flash attention auto, on and off. Isolate the integer-dot-product switch, record the process environment and check DRM engine counters. Try a private Mesa main Turnip ICD with the same server, model and kernel, surrounded by system-ICD controls. Keep the desktop on its packaged driver. [Adreno 6xx-specific upstream change](https://github.com/ggml-org/llama.cpp/pull/33922)
4. **Boot comparisons.** First record a GPU baseline on 7.3.6-29 and inventory the running boot image. Measure the AQE-only migration followed by a second boot on the same kernel, then measure an officially available newer kernel with AQE present in both boots. Keep Mesa and the benchmark executable fixed. Record the booted image firmware manifest, kernel release, GPU allocation, driver initialization messages and per-run throughput. A reboot requires a saved desktop session. [AQE migration](https://github.com/omacom/omarchy/pull/21429) · [7.3.6-38 GPU changes](https://github.com/omacom/omarchy-pkgs/pull/4536)
