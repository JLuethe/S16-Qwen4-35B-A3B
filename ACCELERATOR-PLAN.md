# Snapdragon X2 accelerator research plan

**Question.** On the 48 GB Zenbook A16 UX3607OA, can Hexagon shorten the wait for the first answer token from Qwen4-35B-A3B? Can Adreno improve that further, or offer a better alternative for some workloads? Use the existing UD-Q4_K_XL quantization and keep its 10.73 GiB lookup file resident. Chat downtime is acceptable. Run one full model at a time.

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
