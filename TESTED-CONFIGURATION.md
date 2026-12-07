# Running Qwen4-35B-A3B on a 48 GB ASUS Zenbook A16

For a first installation from the shared ZIP, follow the [numbered setup guide](START-HERE.md).

Measured December 6, 2026, on one ASUS Zenbook A16 UX3607OA running Omarchy Linux. For interactive chat and code edits, the tuned CPU service generated ordinary replies at **32.4 tokens/s**. For fresh documents, the experimental Hexagon prompt-processing build reduced the wait for the first visible answer token on 6,997 input tokens from **62.78 s to 46.51 s**, then wrote ordinary replies at **30.5 tokens/s**. Both profiles used the same text model and the same two files. A cached follow-up took less than half a second on either setup.

## Model files and checksums

**Model:** Qwen4-35B-A3B. **GGUF publisher and repository:** `unsloth/Qwen4-35B-A3B-GGUF`. **Revision:** `85a51187d937d87d799be9a10fa30732ee31432c`. **Quantization directory:** `UD-Q4_K_XL`. Format GGUF V3, architecture `qwen4exp`. The loader reported 40 inference layers, 256 experts and eight selected experts. The quantization mixes tensor types, including Q4_K, Q5_K, Q6_K and Q8_0. Both filenames matter when reproducing the result. [Pinned model directory](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL)

| File in `UD-Q4_K_XL/` | Size in bytes | SHA-256 of the file used |
|---|---:|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

Keep both shards in the same directory. Pass the **first** shard to `llama-server -m`. The second holds the lookup table and loads automatically. The combined size is **33.75 GiB**, including the **10.73 GiB** lookup shard. We rehashed both local files and matched the size and SHA-256 of each to the pinned Hugging Face file manifest. The server alias `qwen4-cpu` was also used for NPU runs so the same clients and prompts worked for both.

Two other files appeared in the experiments:

| File | Purpose | Bytes and SHA-256 |
|---|---|---|
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in the same Unsloth revision | Optional multi-token prediction head in a separate CPU speculation experiment. Neither recommended profile loads it. Daily CPU n-gram speculation uses token history and requires no draft weights. | 2,006,805,984 · `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89` |
| `Llama-3.2-1B-Instruct-Q4_0.gguf` | Small model used to check arithmetic and device execution before loading Qwen. Its speeds do not contribute to the Qwen benchmarks. [Matching file](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/main/Llama-3.2-1B-Instruct-Q4_0.gguf) | 773,025,920 · `fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8` |

## Machine and runtime

| Component | Tested configuration |
|---|---|
| Laptop and SoC | ASUS Zenbook A16 UX3607OA, Qualcomm Snapdragon X2 Elite Extreme (Glymur), ARM64 |
| CPU topology | 18 physical cores, one hardware thread per core. Linux cores 0–5 had a 3.61 GHz ceiling and cores 6–17 a 4.45 GHz ceiling. The benchmark used cores 6–17 for both thread pools. |
| Graphics and NPU | Adreno X2-90 with Mesa Turnip Vulkan; Hexagon v81 exposed as `HTP0`. GPU, NPU and CPU share physical RAM. |
| RAM | 48 GB product configuration; Linux reported 46.54 GiB. |
| OS and board packages | Omarchy `4.6.0-1`, arm64 kernel `7.3.6-29-omarchy`, `asus-zenbook-a16-support 1-7`, `asus-zenbook-a16-firmware 1.312.4500.0-3`, Mesa and `vulkan-freedreno` `1:26.3.1-3`. |
| Build tools | GCC 16.1.1, CMake 4.5.1, Ninja 1.13.2, Arm KleidiAI v1.32.0. |
| Baseline source | llama.cpp tag `b12973`, commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. [Upstream release and ARM64 archives](https://github.com/ggml-org/llama.cpp/releases/tag/b12973) |
| Power | Plugged in; Power Saver during the measured comparisons. `uclampset -m 0 -M 560` set the model process's scheduler utilization range to 0–560 on Linux's 0–1024 scale. This setting does not fix a clock frequency. |

The CPU build used CMake Release, Ninja, `GGML_NATIVE=OFF`, `GGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod`, `GGML_CPU_KLEIDIAI=ON`, `GGML_OPENMP=OFF`, and disabled Vulkan, OpenCL and CUDA in the CPU build. Three pinned patches added the BFDOT kernel, i8mm MoE tiles and Qwen sparse-attention prefix bypass. The build script downloads each exact diff and verifies its hash. [Build script with pins](prepare.sh) · [BFDOT](https://github.com/ggml-org/llama.cpp/pull/33837) · [i8mm](https://github.com/ggml-org/llama.cpp/pull/33872) · [Prefix bypass](https://github.com/ggml-org/llama.cpp/pull/33873)

## Exact inference settings

| Setting | Daily CPU chat and code | Hexagon prompt processing, CPU generation |
|---|---|---|
| Server | Tuned `llama-server` | Same tuned source plus public CPU handoff patch `86721d24c32a692dd0d7b4f1edb91f9370604180`; staged Hexagon backend from the same llama.cpp release |
| Backend selection | `--device none -ngl 0` | `--device HTP0 -ngl 0`, tensor override below; `LLAMA_UNIFIED_CPU_DECODE=1` |
| Placement | All inference on CPU | Hexagon processes selected Q8_0 projections during prompt ingestion. CPU handles experts, lookup table and single-token decoding. GPU receives no inference work in this profile. |
| CPU affinity and threads | `taskset -c 6-17`, `-t 12 -tb 12 --cpu-range 6-17 --cpu-strict 1 --cpu-range-batch 6-17 --cpu-strict-batch 1` | Same |
| Context and scheduling | `-c 8192 -np 1`, one concurrent request slot. Runtime batch 2,048 and microbatch 512. | Same |
| Model memory | `--load-mode mmap+mlock --lazy-mode off --no-repack`; systemd `LimitMEMLOCK=40G` | Same |
| Attention and KV cache | Automatic Flash Attention. Matched CPU control enabled it. Default F16 keys and values. | Automatic Flash Attention. The runtime disabled it for this placement. Default F16 keys and values. |
| Speculative decoding | `--spec-type ngram-mod --spec-ngram-mod-n-max 8` | Off; no speculation flags or draft model |
| API | `--alias qwen4-cpu --host 127.0.0.1 --port 8080` | Same |

The tensor override below applies to matching projection weights across all inference blocks. Whole-layer offload stays at zero. The 1,296.25 MiB of projection weights reside in shared accelerator buffers, and the patched CPU path can read the tiled weights when generating tokens.

```text
-ot 'blk\.[0-9]+\.(attn_qkv_gate|ssm_out|attn_q|attn_k|attn_v|attn_output)\.weight=HTP0'
```

### Launch the daily CPU profile

From the extracted guide's root directory, these commands download the checked shards, build the pinned CPU runtime and start the local service. The installer grants the model user the required memlock allowance through systemd. Run one full model server at a time. The CPU numbering and utilization clamp above were tested on the UX3607OA. [Prerequisites and service details](README.md)

```bash
./prepare.sh weights
./prepare.sh tuned
./install-service.sh
curl -fsS http://127.0.0.1:8080/health
```

The service needs time to load the weights; run the health check again once loading finishes. The installer uses the included settings on a fresh install and preserves an existing settings file. [Full CPU command](run-server) · [Daily settings](settings.example)

### Launch the NPU profile

Use the board-specific setup and transient unit commands in the linked guide. They establish the library paths and memlock allowance before invoking `accelerators/run-placement npu-prefill`. The public handoff commit changes the CPU kernels and graph execution; enabling an environment variable on an unpatched server will not reproduce this result. [Board setup, hashes, build and launch commands](accelerators/BRINGUP.md) · [Exact placement launcher](accelerators/run-placement)

The tested setup used the Linux ARM64 Snapdragon `b12973` backend, ASUS BSP `V1.312.4500.0`, DSP firmware build `CDSP.HT.3.3-00304-GLYMUR-1`, Qualcomm FastRPC commit `cee3789f0dad7238908acf3c6fded7d17a71ba6a` and the Queue Monitor patch identified in the guide. The unprivileged inference account had access to `/dev/fastrpc-cdsp` and `/dev/dma_heap/system`. One low-level probe segfaulted during bring-up. Its debugger rerun and the subsequent full-model tests completed.

## What was timed

| Workload | Request settings and metric |
|---|---|
| Fixed throughput test | `/completion`, 214 pretokenized input tokens, 64 generated tokens, greedy temperature 0, seed 42, `cache_prompt=false`. One warmup followed by three measured runs. Input and output rates come separately from server timings. |
| Ordinary chat | `/v1/chat/completions`, same library-staff writing prompt, temperature 0, seed 42, cap 320 output tokens, `cache_prompt=false`, `chat_template_kwargs.enable_thinking=false`. First request recorded separately; table below uses the median of the next three uncached requests. |
| Document retrieval | Streaming chat, temperature 0, cap 48 output tokens, thinking off, `cache_prompt=false`. Three runs per document length with different identifiers. Wall-clock time from HTTP request to first visible answer text. Document sizes exclude chat-template tokens. |
| Sustained run | On AC under Power Saver, alternate 128-token reasoning and code-edit completions for 15 minutes. Check temperatures, memory events and lookup-file residency. |

| Median on this laptop | CPU | NPU prompt + CPU generation |
|---|---:|---:|
| Fixed prompt processing, tokens/s | 108.6 (tuned CPU, speculation off) | 156.9 (158.1 on a clean repeat with the distributed launcher) |
| First visible answer, 214-token document | 2.02 s | 1.52 s |
| First visible answer, 2,033-token document | 17.79 s | 12.40 s |
| First visible answer, 6,997-token document | 62.78 s | 46.51 s |
| Ordinary chat generation, tokens/s | 32.4 (daily CPU settings) | 30.5 |
| Cached follow-up, 2,062 tokens reused | 0.42 s (tuned CPU, speculation off) | 0.45 s |

The matched CPU-only run of the handoff binary measured 31.7 tokens/s in ordinary chat. The installed CPU profile reached about 60 tokens/s on a previously seen code edit when the n-gram predictor could reuse text. Fresh chat, repeated edits and reading a long prompt are different workloads. The combined Hexagon-input/Adreno-output placement processed 58.4 input tokens/s and generated 18.0 tokens/s on the fixed test. [CPU measurements](RESULTS.md) · [All accelerator configurations and dispatch evidence](accelerators/RESULTS.md) · [Raw trial data](accelerators/results.json)

## Memory and repeatability

The server recorded about **33.74 GiB locked**, including the lookup mapping. The NPU run used about **1.76 GiB of shared DMA buffers**; the **1.27 GiB of device projection weights are part of those buffers**. The 40 GiB memlock setting is a limit. System-wide available memory after a short run was 5.9 GiB on the tuned CPU and 3.4–4.3 GiB across NPU handoff runs. At the end of the sustained NPU run there was 1.6 GiB available, and all 2,812,564 lookup-file pages were resident. Desktop processes and caches affect these headroom readings.

The hybrid completed 152 requests in 15.02 minutes, with maximum sensor readings of 68.7°C CPU and 65.1°C NPU, and passed recall and generated-Python checks afterward. To compare another machine, record the power profile, core placement, GGUF hashes, context, speculation settings and cache state alongside timings. The next experiments proposed for this laptop are repeated NPU starts and stops, a matched 4K/8K context memory comparison, and K=8 enabled versus disabled on the hybrid build.
