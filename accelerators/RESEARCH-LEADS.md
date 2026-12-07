# Qwen4 on Snapdragon X2: December 6–7 research results

These experiments use Qwen4-35B-A3B, the 48 GB ASUS Zenbook A16 UX3607OA and Omarchy. Grok's three supplied reports proposed widening Hexagon placement, testing an SVE CPU patch and checking newer Adreno firmware and driver software. The results below are local measurements. The [earlier quantization and drafting trials](FOLLOWUP-RESULTS.md) use a separate test matrix.

## Hexagon Q8_0 placement

We used the same public Hexagon CPU-decode handoff binary, UD-Q4_K_XL GGUF, 12 Prime cores, Power Saver, 560/1024 utilization clamp, 8,192-token context, one slot and speculation off. Each throughput row is the median of three uncached 214-token inputs with 64 greedy output tokens, after one warmup. Both original and wide placements were tested twice on fresh servers.

| Placement | HTP0 model allocation | Prompt tokens/s | Generated tokens/s | Arithmetic |
|---|---:|---:|---:|---|
| Original | 1,296.25 MiB | 158.92 / 158.81 | 30.72 / 31.02 | 378 |
| Wide | 1,793.23 MiB | 182.96 / 183.32 | 28.65 / 28.77 | 378 |
| Wide without down-inject | 1,601.98 MiB | 171.07 | 29.28 | Failed, answered 28 |
| Original + full polling | 1,296.25 MiB | 158.9 | 31.0 | 378 |
| Wide + full polling | 1,793.23 MiB | 183.3 | 28.9 | 378 |

The header gives 412 Q8_0 tensors and 1,774.64 MiB of packed weights for the wide selection. The runtime reports the device allocation separately. A tensor count and the number of executed operations measure different things. The wide selection changed the greedy token sequence relative to the original in both launches. The arithmetic, multi-turn recall and generated-code checks passed for both wide launches. The fallback without down-inject also added unwanted text after the recall marker. Full polling made little difference to these short benchmarks. [GGUF counts](research-leads-dec06/q8-placement-bytes.json) · [Original run](research-leads-dec06/npu-control-1/fixed.json) · [Wide run](research-leads-dec06/npu-wide-1/fixed.json) · [Fallback answer](research-leads-dec06/npu-wide-no-down/verify.json)

Use the [NPU handoff launcher](BRINGUP.md) with `LLAMA_UNIFIED_CPU_DECODE=1` and replace its tensor override with the following argument for the wide selection. Tensor names are for this pinned **UD-Q4_K_XL**. Other quantizations can use different types for the same names.

```bash
wide='blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|ffn_(gate|up|down)_shexp|hc_(attn|ffn)_(up|down_inject)|ssm_beta_alpha)\.weight|output_hc_(up|down)\.weight'
# In the npu-prefill launcher:
args=(-ot "$wide=HTP0")
# For the recommended long-document profile, also append:
args+=(--spec-type ngram-mod --spec-ngram-mod-n-max 8 --cache-ram 512)
```

Kobo Lab reports 184.38 prompt tokens/s for an asynchronous CPU/NPU path. Its published recipe data still identifies that path as unpublished. Our 183-token/s runs use wider placement with the public handoff patch. A similar rate establishes neither implementation equivalence nor output parity. [Kobo Lab measurement](https://kareemai.com/en/lab/qwen4-35b-a3b.html) · [Public handoff commit](https://github.com/abdelkareemkobo/llama.cpp/commit/86721d24c32a692dd0d7b4f1edb91f9370604180)

### Long documents and memory pressure

Wide placement answered 12/12 short arithmetic and copy prompts exactly and retrieved 9/9 fresh document markers on each of two servers. On a 7,000-token document it reduced the median time to the first visible answer from 46.53 to 41.53 seconds with drafting off and from 46.31 to 41.61 seconds with n-gram drafting at K=8. Wide K=8 generated uncached chat at 28.72 tokens/s and repeated edits at 47.62 tokens/s. Original-placement K=8 reached 30.57 and 58.65 on those workloads. [Document timings](research-leads-dec06/npu-wide-docs/retrieval.jsonl) · [Wide K=8 edits](research-leads-dec06/npu-wide-docs-k8/edits.json) · [Original-placement results](FOLLOWUP-RESULTS.md)

Memory pressure matters on the 48 GB machine. With the default 8,192 MiB host prompt-cache budget, Linux reported a minimum of 18 MiB available during the wide no-drafting workload and briefly reported zero available during wide K=8. Both finished their document requests, but both ended with lookup-file pages missing from RAM. The server retained several GiB of prompt states even though the test requests set `cache_prompt=false`. The file residency check and answer accuracy are reported separately. [No-drafting memory samples](research-leads-dec06/npu-wide-docs/samples.jsonl) · [K=8 residency check](research-leads-dec06/npu-wide-docs-k8/verify.json)

The same wide K=8 trial with **`--cache-ram 512`** kept at least 3.80 GiB of system RAM available. The range in free swap over the workload fell from 4,092 to 4.7 MiB. All nine document answers and all 12 short answers were exact. First visible answer on the 7k document took **40.99 s**, fresh-prompt chat ran at **28.61 tokens/s**, and repeated edits at **50.21 tokens/s**. The CPU peaked at 70.2 °C. At exit both independent file-residency checks found all 2,812,564 pages in RAM. The process mapping reported 10.461 GiB locked at that instant, below the 10.70 GiB soak target. This is a single mixed-workload run on AC. [Launch and cache setting](research-leads-dec06/npu-wide-k8-cache512/launch.json) · [Memory samples](research-leads-dec06/npu-wide-k8-cache512/samples.jsonl) · [End verification](research-leads-dec06/npu-wide-k8-cache512/verify.json) · [Streaming timings](research-leads-dec06/npu-wide-k8-cache512/retrieval.jsonl)

### December 7 repeat after reboot

On USB-C power with the same 7.3.6-29 kernel, Mesa 26.3.1, wide Hexagon placement, CPU decode, K=8 and `--cache-ram 512`, Qwen returned the first visible answer on a 6,997-token document in **41.24 s** (three runs, 41.23–41.40 s). The December 6 median was 40.99 s. All nine document answers matched exactly and reported zero cached prompt tokens. All 12 short answers, multi-turn recall and three generated Python cases passed. Ordinary chat reached **28.69 tokens/s** and repeated edits **49.16 tokens/s**. Minimum available system RAM in the mixed workload was **2.10 GiB**, down from 3.80 GiB in the previous session. [Streaming answers](research-leads-dec07/retrieval.jsonl) · [Measured settings and results](research-leads-dec07/summary.json)

The same server then completed **232 alternating 128-token requests in 900.97 s**. Peak CPU temperature was **69.9 °C**, minimum available system RAM was **1.97 GiB**, and the service recorded zero out-of-memory kills. All 15 once-per-minute samples and both endpoint checks found every lookup page resident and 10.729 GiB process-locked. The soak repeatedly uses the same two inputs, so its throughput includes learned n-gram matches. [Request timings](research-leads-dec07/soak.json) · [Lookup residency samples](research-leads-dec07/soak-residency.jsonl)

On this boot the installed Adreno driver processed **59.08 / 59.72 / 59.69 prompt tokens/s** and generated **18.22 / 18.35 / 17.74 tokens/s** with flash attention auto / on / off, respectively. All three used PP214/TG64, passed the checks and recorded GPU engine activity. These are pre-migration baselines. A separate CPU-only smoke test ran `UD-IQ4_XS` as an ordinary user with `--load-mode mmap` and the normal 8 MiB memlock limit. It answered 12/12 short prompts exactly with zero lookup pages locked. Long-run behavior under memory pressure was outside that CPU test. [GPU and CPU checks](research-leads-dec07/summary.json)

## Reusing a document in chat

CPU-only Qwen4-35B-A3B `UD-IQ4_XS` ran with 12 Prime cores, Power Saver on USB-C, utilization capped at 560/1024, K=8 n-gram drafting, one 8,192-token slot, memory-mapped weights without a lock, and `--cache-ram 512`. We timed the first visible answer through the streaming chat API with greedy sampling and thinking disabled. Each comparison started with a fresh inventory document containing different incoming and outbound shipment codes. We asked about the other code in a second turn, or changed the code in the document and asked for its revised value. Each cached request was followed by the identical request with `cache_prompt=false`. The 2k cases each ran three times in rotating order. The 7k case ran once.

| Document and request | First visible answer with caching | With caching off | Prompt tokens reused / evaluated with caching |
|---|---:|---:|---:|
| 2k, second question in the same chat | 0.40 s | 18.49 s | 2,083 / 24 |
| 2k, edit near the beginning | 18.02 s | 18.17 s | 13 / 2,065 |
| 2k, edit near the end | 4.69 s | 18.16 s | 1,562 / 516 |
| 7k, second question in the same chat | 0.41 s | 68.31 s | 7,047 / 24 |

The initial 7k read took 68.41 seconds. All 20 paired follow-up answers matched exactly, including the updated identifiers after edits. The server restored an earlier context checkpoint on edits. Keeping the original document in the conversation and appending a question gave the largest reduction in reading time. [Paired measurements and answers](research-leads-dec07/document-reuse.jsonl)

On a separate server start with the same configuration, we omitted the `cache_prompt` field for the follow-up. Across three trials per condition, the first visible token arrived in 0.38 s when continuing directly and 0.39 s after an unrelated one-question chat on the same server. Both paths reused 2,385 tokens and processed 23 more. All six follow-ups returned the requested code. These measurements cover a single short intervening conversation and a running server. [Chat-switch trials](research-leads-dec07/chat-switch.jsonl) · [Summary](research-leads-dec07/document-reuse-summary.json)

### Switching among three long chats

On the same CPU-only IQ4_XS configuration with ordinary mmap, we varied only the host prompt-cache budget. Each fresh server processed the same three inventories, each about 2,300 prompt tokens with distinct shipment and inspection codes. The request order was **A, B, return to A, C, return to B, return to A**. Each return appended a new question to that document’s own chat history. Requests left prompt caching at its default. The budget order in MiB was 512, 1,536, 1,536, 512, 1,024, 1,024. Times below are pooled medians over six first reads or six returns per budget.

| Host prompt cache | First visible token on first read | First visible token on return | Returns reusing over 2,000 tokens | Median peak anonymous server RAM |
|---:|---:|---:|---:|---:|
| 512 MiB | 20.32 s | 21.39 s | 0/6 | 1,098 MiB |
| 1,024 MiB | 20.17 s | 21.28 s | 2/6 | 1,530 MiB |
| 1,536 MiB | 20.39 s | 0.41 s | 6/6 | 1,881 MiB |

**For CPU chat with several active documents this size, use `--cache-ram 1536`.** At 1,024 MiB the first return to A was fast on both starts, but the next two returns reread their documents. At 1,536 MiB the runtime reported zero oldest-entry evictions and evaluated only 23–24 new tokens per return. All 36 answers matched their document’s expected code. The extra anonymous RAM compared with 512 MiB was about 784 MiB, using the median of the two sampled process peaks per budget. Anonymous RAM excludes file-backed model weights. The wide Hexagon profile has its own tighter memory budget and was tested separately at 512 MiB. [Per-request answers and timings](research-leads-dec07/cache-capacity-requests.jsonl) · [Memory and eviction measurements](research-leads-dec07/cache-capacity-summary.json)

## GPU and boot evidence

The active boot image contained the gen80100 SQE and GMU firmware but omitted AQE. The AQE file was present on the root filesystem. There were no AQE matches in the current kernel journal. The running kernel and the configured stable repository both reported 7.3.6-29. Mesa and vulkan-freedreno were 1:26.3.1-3. The older GPU log also records flash attention auto, batch 2,048 and microbatch 512. New trials explicitly record driver overrides and per-process DRM engine counters. [Boot preflight](research-leads-dec06/boot-baseline.json) · [AQE migration](https://github.com/omacom/omarchy/pull/21429) · [Newer kernel changes](https://github.com/omacom/omarchy-pkgs/pull/4536)

The release-channel package database was checked again after the experiments and still offered 7.3.6-29. A clean AQE comparison requires the same kernel and system Mesa with the firmware present in the **booted** image. That second boot has not been measured. The migration and a three-mode GPU replay are staged locally. The newer-kernel comparison requires an official package and a separate boot. Keep AQE present for both kernel runs so that the firmware and kernel effects can be distinguished.

### Turnip with the installed Mesa

All five servers used the same dense-projection override on Vulkan0, zero full GPU layers, a 2,048 batch and a 512 microbatch. Each row is the median of three PP214/TG64 completions after one warmup. The per-process GPU engine counter advanced by 17.3–18.5 seconds over the four requests for each launch. All five passed arithmetic, recall, the Python cases and the full lookup residency check. The greedy output hash varied with the flash-attention setting. [GPU allocation and settings](research-leads-dec06/gpu-auto/launch.json) · [GPU counters](research-leads-dec06/gpu-on/drm.json)

| Flash attention | Vulkan environment change | Prompt tokens/s | Generated tokens/s |
|---|---|---:|---:|
| Auto, two launches | None | 52.03 / 50.63 | 18.44 / 17.87 |
| On | None | 56.55 | 18.07 |
| Off | None | 55.24 | 18.04 |
| Auto | `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | 52.99 | 18.10 |

### Mesa main compared with the installed driver

We built Turnip from Mesa main commit `5c23a0adeddf2638eb8359271d6d881b8f695659`, which identified itself as 27.0.0-devel. The release build enabled only the Freedreno Vulkan driver and MSM kernel interface. The loader selected the private ICD using `VK_DRIVER_FILES` for two server processes. We verified the actual driver pathname in each process. The desktop used its installed Mesa throughout. All four launches below used flash attention auto, the same kernel, the same GPU placement, one warmup and three measured completions per launch.

| Launch order | Driver | Prompt tokens/s | Generated tokens/s | GPU engine seconds across four requests |
|---:|---|---:|---:|---:|
| 1 | Installed Mesa | 56.65 | 18.36 | 17.16 |
| 2 | Mesa main | 55.94 | 18.04 | 17.38 |
| 3 | Mesa main | 54.52 | 18.45 | 17.99 |
| 4 | Installed Mesa | 56.20 | 18.47 | 17.70 |

All four launches passed arithmetic, recall, generated-code cases and lookup residency. Mesa main showed no reproducible speed advantage on this Qwen4 workload. The installed driver's last two launches also processed prompts faster than its two earlier auto runs, so small driver differences warrant repeated, interleaved controls. [Driver source and build settings](research-leads-dec06/mesa-source.json) · [Private driver hash](research-leads-dec06/mesa-lib.sha256) · [Private process map](research-leads-dec06/gpu-mesa-main/driver-maps.json) · [System process map](research-leads-dec06/gpu-system-last/driver-maps.json) · [Measurement summary](research-leads-dec06/summary.json)

## SVE flash attention on the CPU

The stock tuned CPU build on this machine targets `armv8.6-a+i8mm+bf16+dotprod`. For a controlled patch comparison, we also compiled two CPU libraries with `+sve` and KleidiAI enabled, OpenMP disabled, and the same three daily CPU patches. Both loaded into the same b12973 server. The treatment additionally applied [llama.cpp PR #33924](https://github.com/ggml-org/llama.cpp/pull/33924) at `1356e5dc5ada51ec488ec7c85cc18cfbf2db99b8`. Linux reported a 128-bit SVE vector length. The forced-on patch comparison used control, patch, patch, control launch order. The fresh-chat column measures the first library-staff reply after a server restart with speculation off and a 320-token ceiling. [CPU library hashes](research-leads-dec06/sve-libraries.sha256) · [Verified loaded patch library](research-leads-dec06/sve-onpatch-onfa/loaded.json) · [Fresh chat and replies](research-leads-dec06/sve-onpatch-onfa/chat.json)

| Qwen4 CPU build | Flash attention | Prompt tokens/s | Generated tokens/s | Fresh chat tokens/s |
|---|---|---:|---:|---:|
| Daily | Auto | 108.63 | 32.16 | 32.18 |
| Daily | On | 108.32 | 32.20 | 32.45 |
| SVE control | On, two starts | 84.77 / 84.84 | 31.96 / 31.85 | 31.87 / 32.00 |
| SVE + patch | On, two starts | 101.76 / 101.82 | 31.91 / 31.84 | 32.07 / 32.07 |
| SVE control | Auto | 84.62 | 31.88 | 31.95 |
| SVE + patch | Auto | 101.44 | 31.87 | 32.00 |

The patch raised Qwen4 prefill about 20% within the SVE build. The existing daily build was still faster at both prompt processing and generation. All six SVE runs produced the same fixed-benchmark token hash. As a positive control, the same library swap raised Llama-3.2-1B Q4_0 prompt speed from 482.28 to 1,084.39 tokens/s at 512 tokens and from 196.52 to 823.74 at 2,048. Its TG64 changed from 143.42 to 146.26. A 140-case numerical probe passed on both libraries. [Small-model control](research-leads-dec06/sve-control/small-model.json) · [Small-model patch](research-leads-dec06/sve-patch/small-model.json) · [Numerical probe](research-leads-dec06/sve-patch/probe.json)

## CPU multi-token prediction on a first edit

The Q8_0 MTP draft head used `--spec-draft-n-max 2`. For the combined run we also set `--spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 2`. On the installed b12973 server, MTP alone and MTP with n-grams both hit the 180-second edit-client timeout. Explicitly specifying 12 draft threads and cores 6–17 for generation and batch also timed out in both cases. During the explicit-mask trial, eleven active draft workers shared core 17. The main CPU worker pool already had individual affinities. [MTP-only arguments](research-leads-dec06/cpu-mtp-only-mask/launch.json) · [Combined timeout](research-leads-dec06/cpu-mtp-ngram-mask/failure.txt)

We tested a local change to attach llama.cpp's existing `common_threadpools` to the MTP draft context, as the target context already does. We recompiled only the speculative-decoding translation unit and relinked a private copy of `libllama-common.so.1` against the installed tuned build objects. Both launches verified the custom library in the process map. Each used the same 12 strictly pinned Prime cores and 560 utilization clamp as the daily profile. The patch and the loaded library hash are included for reproduction on this pinned revision. [Experimental patch](research-leads-dec06/mtp-draft-threadpool.patch) · [Library hash](research-leads-dec06/mtp-draft-library.sha256) · [Observed worker affinities](research-leads-dec06/mtp-pool-only/worker-affinity.json)

| CPU configuration | First edit after restart | Median of three repeated edits | Renamed edit | Ordinary chat |
|---|---:|---:|---:|---:|
| Patched draft pool, MTP only | 29.78 | 29.90 | 30.61 | 19.80 |
| Patched draft pool, MTP + n-gram K=8 | 29.88 | 53.62 | 30.98 | 21.23 |
| Daily CPU, n-gram K=8, two-start median | 31.81 | 60.42 | 31.90 | 32.62 |

Units are generated tokens/s. Both patched configurations completed the edits and scored 12/12 on the short exact-answer test. MTP + n-grams accepted 110/110 speculative tokens on each repeated edit. The patch made the capped MTP configuration usable, but adding the extra draft model slowed every workload in this table compared with the daily n-gram setting. The first-edit result remains below Kobo's published 38.61 tokens/s. The original Kobo edit prompt is unavailable, which limits cross-machine comparison. [MTP edits](research-leads-dec06/mtp-pool-only/edits.json) · [Combined edits](research-leads-dec06/mtp-pool-ngram/edits.json) · [Daily K=8 measurements](FOLLOWUP-RESULTS.md) · [Kobo Lab](https://kareemai.com/en/lab/qwen4-35b-a3b.html)
