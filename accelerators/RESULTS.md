# Qwen4 on Hexagon and Adreno, December 6, 2026

We tested the two accelerators on a 48 GB ASUS Zenbook A16 UX3607OA running Omarchy. The model, quantization and 10.73 GiB lookup file were identical across placements. We verified file residency and the eager lock against the inference process. Each timed server used AC power, the Power Saver profile, cores 6–17 with 12 threads, an 8,192-token context, one slot and no speculative decoding. Measurements are from this laptop.

Later tests on this machine covered a smaller quantization, n-gram drafting, wider Hexagon placement, the SVE CPU patch and Vulkan drivers. [Quantization and drafting results](FOLLOWUP-RESULTS.md) · [CPU, NPU and GPU follow-up measurements](RESEARCH-LEADS.md)

## NPU prompt processing with CPU token generation

We built Kobo Lab's public CPU handoff patch on top of the tuned CPU kernels. The same patched executable ran with the handoff disabled and enabled. In each case the 1,296.25 MiB of dense projection weights were placed on Hexagon. The handoff raised generation from **19.8 to 30.5 tokens/s** while prompt processing held at **156.5–156.9 tokens/s**. Both produced exactly the tuned CPU's 64-token sequence on the fixed benchmark and passed arithmetic, multi-turn retrieval and three generated-code cases.

For user-visible latency, we streamed three fresh chat requests per length, varying the identifier to retrieve. Each answer was correct. The lengths below count document tokens before the chat template. All nine finalist requests reported zero cached tokens. Times are measured to the first visible answer token, with thinking disabled.

| Document tokens | Daily CPU median | NPU prompt + CPU generation median | Reduction |
|---:|---:|---:|---:|
| 214 | 2.02 s | 1.52 s | 25% |
| 2,033 | 17.79 s | 12.40 s | 30% |
| 6,997 | 62.78 s | 46.51 s | 26% |

In a separate test, the next question reused 2,062 cached tokens from the same conversation. Its first answer token took a median **0.42 s** on the tuned CPU and **0.45 s** with the NPU handoff. The main benefit was reading a fresh document. The CPU baseline is the installed daily configuration for fresh document tests. The cached-follow-up control used the tuned CPU with speculation off.

Kobo Lab reports 184.38 prompt tokens/s and 32.06 generated tokens/s using a separate asynchronous Q8_0 prompt path. We measured 156.9 prompt tokens/s using the public CPU handoff patch and our own workload. That result does not reproduce the author's asynchronous implementation. [Published methodology and results](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

## Reading a prompt versus writing an answer

The table uses a fixed 214-token input and generates 64 tokens. Each value is the median of three runs after one warmup. “Input projections” here means Q/K/V and the fused QKV/gate weight. “Output projections” means attention output and SSM output. Experts and the lookup table stayed on the CPU in the selective-placement trials.

| Tuned build and placement | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|
| CPU only | 108.6 | 32.0 |
| Hexagon, input and output projections in the first four blocks | 108.1 | 29.0 |
| Hexagon, input projections across all blocks | 140.0 | 26.0 |
| Hexagon, input and output projections across all blocks | 154.8 | 19.5 |
| Adreno, output projections across all blocks | 53.6 | 18.2 |
| Adreno, input and output projections across all blocks | 54.2 | 18.0 |
| Hexagon inputs and Adreno outputs together | 58.4 | 18.0 |

In the combined run, the server assigned 956.25 MiB of weights to Hexagon and 340.00 MiB to Adreno. On this partition, adding Adreno reduced throughput on both phases compared with just putting the input projections on Hexagon.

## What happens with ordinary layer offload?

| Release build | Offloaded layers | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|---:|
| Linux Snapdragon | 0, CPU control | 76.6 | 29.5 |
| Linux Snapdragon, Hexagon | 1 | 75.6 | 29.0 |
| Linux Snapdragon, Hexagon | 3 | 77.2 | 28.8 |
| Linux Snapdragon, Hexagon | 6 | 81.2 | 28.5 |
| Ubuntu ARM64 Vulkan | 0, CPU control | 60.1 | 27.4 |
| Ubuntu ARM64 Vulkan, Adreno | 1 | 48.8 | 13.9 |
| Ubuntu ARM64 Vulkan, Adreno | 3 | 49.7 | 15.0 |
| Ubuntu ARM64 Vulkan, Adreno | 6 | 56.5 | 15.7 |

These two unmodified release executables have different CPU performance. Compare each against its own CPU control when evaluating its backend. The tuned CPU build is the practical reference for the installed laptop. All fifteen stock/tuned rows above passed two-turn recall and all three generated-Python cases. Token hashes, first-run measurements and ranges are in the machine-readable results.

## Ordinary chat and sustained use

On the library-staff writing task, the handoff build generated its first 320-token reply at **30.5 tokens/s**, with a median of **30.5 tokens/s** across the next three uncached requests. The matched binary in CPU-only mode measured 31.6 and 31.7 tokens/s respectively. The previously installed daily CPU setup measured 31.5 and 32.4. Relative to the installed daily setup, the first reply was 3.2% slower, and the subsequent median was 5.8% slower. Against the matched CPU binary, the median ordinary-chat penalty was 3.6%. The handoff met the 15% improvement target for document latency. The fresh reply came within the planned 5% generation margin, while the repeated uncached chat median fell just outside it against the installed daily setup.

The finalist completed **152 requests in 15.02 minutes**, alternating 128-token writing and code-edit completions. Maximum observed temperatures were **68.7°C CPU**, **65.1°C NPU**, and **59.7°C GPU**. The GPU sensor also measures heat during the CPU/NPU workload. Median generation for the first and last five writing requests was 30.3 and 30.3 tokens/s, and for code edits it was 30.1 and 30.1. No OOM or OOM-kill event occurred in the test cgroup. The entire 10.73 GiB lookup file was still resident at the end (2,812,564 pages), and the full mapping remained eagerly locked. Multi-turn recall and all three code cases passed again after sustained load.

The separate CPU-handoff trace returned 378 and recorded 300 Hexagon matrix multiplications during that request. The observed input widths and counts were 13 tokens × 100 operations, 22 tokens × 100 operations, 4 tokens × 100 operations. The trace contained no single-token Hexagon matrix multiplications during generation.

A final clean launch with the repository script measured **158.1 prompt tokens/s and 30.5 generated tokens/s** and passed the quality checks. The primary handoff trials and the 15-minute run took place after compilation finished. The initial mixed-device placement and static dense long-document trials overlapped with compilation restricted to cores 0–3, which can still affect shared memory bandwidth.

## Reproduce

[Device setup, downloads and firmware checks](BRINGUP.md) · [Placement launcher](run-placement) · [Time to first visible token](time-first-token.py) · [Measurements and token hashes](results.json) · [CPU setup and baseline](../RESULTS.md)

## Evidence of accelerator execution

A Qwen request asking for 27 × 14 returned 378 with both accelerators configured. Between request admission and its timing summary, the Hexagon trace contained 300 profiled matrix multiplications, including 100 using the `hmx-w8a8` kernel. An example is the Q8_0 `blk.0.attn_qkv_gate.weight` projection. During the same request the server's DRM counters advanced by 319,952,729 ns of Adreno engine time and 156,499,968 GPU cycles. This places both devices in one inference request. The trace does not measure whether their work overlapped in time. [DSP trace excerpt](dispatch.txt) · [Per-process GPU deltas](results.json)

Hexagon's low-level matrix probe initially hung with an unpatched host runtime. The patched runtime passed the numerical checks and one invocation segfaulted after a buffer release. The debugger rerun and the later inference results are recorded separately. This matters when considering the experimental stack for unattended use. [Bring-up notes](BRINGUP.md)
