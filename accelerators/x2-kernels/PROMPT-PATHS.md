# CPU matrix instructions and prompt-only Vulkan on Qwen4

These tests use both shards of Qwen4-35B-A3B UD-IQ4_XS on the 48 GB Zenbook A16. Thirty recurrent blocks contain a 2,048-by-12,288 Q5_K projection named `blk.<layer>.attn_qkv_gate.weight`. The private server adapter intercepts just those matrix multiplies. Each original quantized weight stays accessible to the regular CPU backend for single-token generation.

The quickest IQ4_XS document result in this series used Hexagon and CPU SME together at **50.3–50.7 s**. The CPU-only BF16 SME profile reached **58.2–58.8 s**. For short conversations the ordinary tuned CPU profile remains the better default. [Hexagon + SME setup](#combining-hexagon-and-sme-on-iq4_xs)

## Run the CPU document profile

These steps start a single-slot local API on the 48 GB Snapdragon X2-90 Zenbook A16 under Omarchy. The two pinned IQ4_XS shards total 32.04 GB (29.84 GiB). Allow additional space for the source and builds. The CPU path uses the Prime cores numbered 6–17 and Arm SME BF16 instructions.

1. Install the build tools and clone the guide. Choose a persistent install directory separate from an existing research installation. Keep the same `AI_ROOT` for each command, including in a new terminal.

   ```bash
   omarchy pkg add base-devel cmake ninja git curl python util-linux
   git clone https://github.com/JLuethe/S16-Qwen4-35B-A3B.git
   cd S16-Qwen4-35B-A3B
   export AI_ROOT="$HOME/local-ai/qwen4-document"
   ```

2. Build the tuned b13056 server and matching SME adapter, and download both SHA-256-checked model shards. To reuse a downloaded model, place both original-revision GGUF files under `$AI_ROOT/models/UD-IQ4_XS/` first. The installer checks their digests either way.

   ```bash
   ./accelerators/x2-kernels/prepare-document cpu
   ```

3. Check the model on a temporary loopback port. The check sends a document, requires the exact answer `ORBIT-378`, verifies that all 30 SME weights were packed, and stops its server. Then launch the persistent session in the foreground. Press Ctrl+C to stop it.

   ```bash
   python accelerators/x2-kernels/document_check.py
   PORT=8080 ./accelerators/x2-kernels/run-sme-document
   ```

   The endpoint is `http://127.0.0.1:8080/v1/chat/completions`, with model alias `qwen4-cpu`. Choose another port if 8080 is busy. Allow enough free RAM for one full model instance.

4. Optionally build the Hexagon-plus-SME profile on a UX3607OA with matching CDSP firmware. This can also be the first profile you build. It fetches its own b12973 server, Snapdragon plugin, ASUS board package and FastRPC sources. The installer checks the installed firmware hash against the OEM image, builds the host libraries under `AI_ROOT`, and reads the Windows package as an archive. The runtime embeds that directory's absolute path. Check the device permissions in the numbered NPU guide if the command below reports a missing permission. [Device access and firmware details](../BRINGUP.md#1-set-paths-and-check-device-access)

   ```bash
   omarchy pkg add libarchive libbsd libyaml xz
   ./accelerators/x2-kernels/prepare-document hexagon
   python accelerators/x2-kernels/document_check.py --hexagon
   PORT=8080 ./accelerators/x2-kernels/run-sme-document --hexagon
   ```

   Stop the CPU server before running the Hexagon check. The check also verifies **531.25 MiB** of model weights on HTP0. Single-token generation uses the CPU.

**Clean-checkout verification.** Both runtimes were rebuilt on the UX3607OA with GCC 16.1.1, CMake 4.5.1 and kernel `7.3.6-29-omarchy`. The validation reused checksum-verified copies of the two model files, the ASUS download and the Snapdragon release archive. It fetched the pinned engine sources, patches, KleidiAI and FastRPC, and rebuilt the server, adapters and FastRPC library. The patched source diffs matched the two original benchmark trees. Both servers answered `ORBIT-378` on 1,131 input tokens and logged dispatch on all 30 SME weights. The Hexagon server also reported a 531.25 MiB HTP0 model buffer. The checks ran one server at a time on private ports.

Both BF16 daily trials used this launcher. A cold layer waits for a 512-token batch before packing. Already prepared layers handle batches of 64–512 tokens. The 30 layers add about **1.41 GiB** of packed weights. [Launcher](run-sme-document)

## Daily-profile results

| b13056 IQ4_XS, K=8 | CPU | BF16 SME document launcher |
|---|---:|---:|
| First text on 7,020 tokens, short request first | 68.11 s | 58.81 s |
| First text on 7,020 tokens, document first after startup | 67.89 s | 58.21 s |
| First text on 237 tokens, first request | 2.07 s | 2.07 s |
| First text on 237 tokens, after the long document | 2.07 s | 2.52 s |
| Short prose chat, first visible text | 0.73–0.75 s | 1.07–1.10 s |
| Checked parser repair | 6.13–6.44 s | 6.19–6.33 s |
| Matched 64-token CPU decode | 34.75–35.54 tok/s | 34.58–35.36 tok/s |
| Peak server RSS | 31.08 GiB | 32.48 GiB |

The CPU document launcher saved **9.3–9.7 seconds** to first text, a **13.7–14.3%** reduction in wall time. On the short decode control both arms produced identical token IDs. After a batched 231-token prompt, the fixed completion differed across arms and repeated within each arm. Every inventory identifier and parser repair passed. The twelve batched exact-answer tests scored **10/12** on CPU and **11/12** on BF16 in each start. The missed exact matches were correct ticket identifiers wrapped in Markdown bold. Every BF16 answer-key prompt recorded a kernel dispatch. These results support the launcher for long CPU-prefilled prompts; the short prose workload favored the ordinary CPU configuration. [Trial data and numerical checks](prompt-paths.json)

## What we built

- **SME FP32** uses Arm KleidiAI 1.32.0's FP32 SME outer-product kernel. The first batch to visit a layer dequantizes and packs the weights. Subsequent batches reuse the packed matrix. The model's existing worker team divides output columns among 12 cores.
- **Parallel FP32 packing** gives each worker its own output-column range to prepare and retain. This addresses the first request's serial packing cost. Once packed, it invokes the same FP32 kernel.
- **SME BF16** uses the same worker split and converts the weight and activation panels to bfloat16. The SME kernel accumulates in FP32. We compiled KleidiAI's SME1 version for this chip and used its existing SME packers. Packing all 30 weights adds about 1.41 GiB in BF16 or 2.81 GiB in FP32, in addition to the model's original weights.
- **Stock Vulkan for prompts** keeps a Q5_K copy of each selected weight on the Adreno X2-90. It uses GGML's Vulkan kernel, shares input and output scratch buffers across layers, and includes the input transfer, synchronization and result readback. The rest of the graph, including decode, runs on CPU. Thirty weight copies occupy 495 MiB.

`X2_PROMPT_LAYERS` caps the number of eligible recurrent layers. The default is 30. The warm batch threshold is 64. `X2_PROMPT_COLD_MIN` controls when a layer can first allocate and pack or upload its weight. At 512, a short chat can run entirely on CPU before the first long prompt. These adapters target a private, single-slot server with one immutable model. Build the adapter against the exact GGML revision loaded by the process. [Adapter source](prompt-hook.cpp) · [Build commands](build-prompt-paths)

## How we compared them

Each arm starts a fresh loopback server, uses the same IQ4_XS weights and runs on cores 6–17 with 12 prompt and decode threads, Power Saver and a utilization clamp of 560/1024. The context is 8,192 tokens, flash attention is on and both KV caches are FP16. The model uses mmap, eager loading and the original quantized weights. The research driver launches on an unused port and stops the server after every trial.

The host ran on external power in the Power Saver profile throughout the reported full-model runs. Peak RSS includes file-backed model pages. Linux MemAvailable also includes reclaimable pages, so it cannot be treated as dedicated free accelerator memory.

The screening workload sends a 237-token inventory question first, then a 7,020-token inventory question. It checks the exact identifier, times a short library-staff chat, runs a generated parser repair against the fixture's sandboxed tests, and records the token IDs and generation speed for 64 greedy output tokens after a 231-token prompt. The first document includes first-use preparation. The long document normally benefits from already prepared weights. The screen disables speculation and host prompt caching to isolate the backend change. [Full-model runner](prompt-paths.py)

The daily-profile follow-up enables K=8 n-gram drafting and a 512 MiB host prompt cache. It reverses the document order on the second pair, so the long document is also tested as the first real request. A separate short-prompt 64-token completion measures decode on matching inputs. Twelve arithmetic and ticket-copy prompts check exact answers after batched prefill. GPU copies and packed weights can change the numerical result of a projection. We report exact fixed-token agreement separately from passing application checks.

## Screening results

The six b12973 starts ran CPU, FP32 SME, Vulkan, Vulkan, FP32 SME, CPU. Stock Vulkan's prompt-only routing restored CPU-like output speed to 33.3–33.6 tokens/s. The earlier stock placement that also used Vulkan in decode reached 18.15 tokens/s. Long-document times for the prompt-only arms were **68.2–69.2 seconds on CPU, 62.3–62.8 on FP32 SME and 76.9–77.8 on Vulkan**. All six runs returned both document identifiers exactly and passed the parser fixture. The 64-token responses after batched prefill were repeatable within each arm and differed across arms. [Previous unconditional Vulkan comparison](ADRENO.md)

The b13056 screen below used the same requests and one fresh process per configuration. The short request was the first real batch in the process. CPU generation remained active at every single-token step.

| b13056 configuration | First 237-token answer, s | 7,020-token first text, s | Long prefill, tokens/s | Checked parser repair, s | Peak server RSS, GiB |
|---|---:|---:|---:|---:|---:|
| CPU | 2.06 | 68.09 | 103.11 | 6.20 | 30.61 |
| FP32 SME, serial pack, 30 layers | 6.29 | 62.38 | 112.55 | 6.57 | 33.35 |
| FP32 SME, parallel pack, 30 layers | 3.67 | 62.69 | 111.99 | 6.51 | 33.50 |
| BF16 SME, parallel pack, 15 layers | 1.97 | 62.99 | 111.46 | 6.15 | 31.32 |
| BF16 SME, parallel pack, 30 layers | 2.29 | 58.17 | 120.69 | 6.26 | 32.01 |
| Stock b13056 Vulkan, 30 layers | 2.46 | 71.83 | 97.73 | 6.38 | 30.67 |

All six parser repairs passed. On b13056 the separately built native Vulkan module still trailed CPU on document latency, although generation reached 34.60 tokens/s. Parallel FP32 packing reduced first-use latency while preserving the FP32 fixed completion. BF16 packing reduced both persistent weight storage and warm compute time. At 214 tokens the isolated BF16 projection took **5.22 ms** compared with **9.65 ms** for FP32 SME. BF16's worst relative RMS error was **0.235%** on the 64/214-token test inputs, within the 1% limit. The custom paths all fell back to ordinary CPU for the one-token numerical check. [Numerical checks](check-prompt-paths)

## Reproduce the historical Vulkan and kernel comparisons

Run the following from `accelerators/x2-kernels` in the configured research checkout. The build uses the existing b12973 and b13056 GGML headers and CPU libraries, and the locally pinned KleidiAI source. The stock b12973 backend already exists in the accelerator research directory. The separate b13056 Vulkan build extracts the Vulkan and SPIR-V header packages into the research workspace and checks their SHA-256 digests against the local package database.

```bash
export X2_WORK="$HOME/local-ai/qwen4-cpu/prompt-paths"
./build-prompt-paths
./build-projection
./check-prompt-paths
python prompt-paths.py b12973 cpu 1
python prompt-paths.py b12973 sme 1
python prompt-paths.py b12973 vulkan 1
python prompt-paths.py b13056 sme-parpack 1
python prompt-paths.py b13056 sme-bf16 1
python prompt-paths.py b13056 sme-bf16 2 --layers 15
python prompt-paths.py b13056 cpu 1 --daily
python prompt-paths.py b13056 sme-bf16 1 --daily --cold-min 512
python prompt-paths.py b13056 sme-bf16 2 --daily --cold-min 512
python prompt-paths.py b13056 cpu 2 --daily
./build-stock-vulkan
python prompt-paths.py b13056 vulkan 1
```

The optional `--q8-npu` comparison uses the b12973 Hexagon handoff runtime and the 70 IQ4_XS Q8 tensor names previously selected from this model's header. It requires the FastRPC userspace, model-specific DSP firmware and access to the compute DSP device prepared in the earlier accelerator tests. [Hexagon setup](../BRINGUP.md)

## Combining Hexagon and SME on IQ4_XS

The same IQ4_XS model has 70 Q8_0 projection weights separate from the 30 Q5_K weights. We assigned the 30 `ssm_out` and 40 full-attention projection weights to `HTP0` and used the existing b12973 CPU-decode handoff. The server reported **531.25 MiB** of weights on Hexagon. The experimental combination adds BF16 SME on the ordinary CPU side of that graph. Both arms use K=8, a 512 MiB host prompt cache and mmap. The CPU handles single-token generation.

| b12973 IQ4_XS, K=8 | Hexagon Q8 + ordinary CPU | Hexagon Q8 + BF16 SME |
|---|---:|---:|
| First text on 7,020 tokens, short request first | 59.32 s | 50.72 s |
| First text on 7,020 tokens, document first after startup | 59.06 s | 50.30 s |
| Long-document prefill rate | 118.3–118.9 tok/s | 138.4–139.6 tok/s |
| 64-token decode control | 33.3–34.8 tok/s | 31.4–33.3 tok/s |
| Checked parser repair | 6.38–7.33 s | 7.16–7.65 s |
| Peak server RSS | 30.55–30.93 GiB | 31.76–31.94 GiB |

Adding SME to the matched Hexagon profile saved **8.60–8.76 s**, or **14.5–14.8%**, on time to first text. Both combined starts scored **12/12** on the batched answer key, versus **11/12** for each Hexagon-only control. Both arms passed both document checks and the parser repair on each start. The short-prompt decode control produced identical token IDs across all four starts. The fixed completion after accelerated prefill differed between the two arms. The comparison used two completed starts per arm. We discarded one partial combined run and restarted with verbose placement logging so both completed starts could verify the 531.25 MiB Hexagon allocation.

On the configured laptop, use the optional Hexagon argument to start this server. It requires the previously prepared Hexagon userspace and firmware alongside both model shards.

```bash
./run-sme-document --hexagon
```

To reproduce the two request orders independently:

```bash
python prompt-paths.py b12973 cpu 1 --daily --q8-npu
python prompt-paths.py b12973 sme-bf16 1 --daily --cold-min 512 --q8-npu
python prompt-paths.py b12973 sme-bf16 2 --daily --cold-min 512 --q8-npu
python prompt-paths.py b12973 cpu 2 --daily --q8-npu
```

The separate UD-Q4_K_XL wide Hexagon profile previously returned first text on a 7k document in about 41 seconds. A GGUF header check on this laptop found that all 30 corresponding QKV|Z weights in UD-Q4_K_XL are Q8_0 and all 30 are Q5_K in IQ4_XS. The new Q5_K SME adapter applies to IQ4_XS. [Earlier Q4_K_XL document results](../RESEARCH-LEADS.md#long-documents-and-memory-pressure)
