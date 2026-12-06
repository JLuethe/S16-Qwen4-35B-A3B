# Zenbook A16 measurements, 6 December 2026

## Hardware and workload

ASUS Zenbook A16 UX3607OA, Snapdragon X2 Elite Extreme (Glymur), 18 ARM64 cores, 46.54 GiB Linux-visible memory. Cores 0–5 have a 3.61 GHz ceiling and cores 6–17 have a 4.45 GHz ceiling. The tests ran on AC with Omarchy kernel `7.3.6-29-omarchy`, GCC 16.1.1, CMake 4.5.1, Ninja 1.13.2 and KleidiAI v1.32.0.

The server used the UD-Q4_K_XL pair, CPU only, mmap with mlock, eager loading, one serving slot and disabled weight repacking. There was no GPU or NPU offload. The source tag was `b12973` (commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`). The model revision was `85a51187d937d87d799be9a10fa30732ee31432c`. The download/build script pins all three model hashes and the three patches. The files occupy 24,719,106,144 and 11,520,258,240 bytes, plus an optional 2,006,805,984-byte MTP head. [Build and download commands](prepare.sh)

The ordinary synthetic completion used 214 input tokens and 64 output tokens. The repetitive edit used 272 input tokens and 128 output tokens. Each cell is the median of three timed runs following a separate first request. The prompts, seed and greedy sampling were fixed. Prompt caching was disabled and the server reported the full input token count. An n-gram predictor can still learn token sequences across requests. That distinction matters when reading the repeated-generation columns. Time is from llama.cpp's per-request counters. [Benchmark source](benchmark.py) · [Per-run timings, token IDs, output and settings](results/trials.json)

## Throughput in tokens per second

The build comparisons were cumulative. All tests through the 8,192-context row used a temporary power-saver profile. They used 12 generation threads and 12 prompt threads on cores 6–17 and a 2,048-token context unless the row changes those settings. The 4,096- and 8,192-token rows used the fully patched build without speculation. The final three rows used n-gram K=8 and 8,192 context.
| Trial | Prompt read | Reply write | Edit read | Edit write | Peak °C | GHz¹ |
|---|---:|---:|---:|---:|---:|---:|
| Stock native | 63.0 | 28.5 | 71.5 | 28.2 | 63.7 | 2.61 |
| ARMv8.6 target | 73.5 | 28.8 | 81.8 | 28.4 | 68.3 | 2.61 |
| + BF16 dot product | 94.9 | 31.3 | 110.4 | 30.8 | 70.2 | 2.61 |
| + i8mm expert tiles | 107.4 | 31.2 | 128.3 | 30.7 | 70.2 | 2.61 |
| + sparse prefix bypass (all patches) | 108.0 | 31.1 | 129.1 | 30.5 | 70.6 | 2.61 |
| 8 generation threads | 108.1 | 26.3 | 129.3 | 25.8 | 69.5 | 2.61 |
| All 18 cores and threads | 108.0 | 28.6 | 129.6 | 28.3 | 69.5 | 2.61 |
| 8 prompt threads | 75.8 | 31.5 | 90.5 | 30.8 | 68.7 | 2.61 |
| Force flash attention on | 107.9 | 31.5 | 129.0 | 30.8 | 71.0 | 2.61 |
| Published n-gram K=8 | 108.0 | 64.4 | 129.2 | 59.0 | 71.4 | 2.61 |
| N-gram min=2, max=8 | 108.0 | 64.4 | 129.3 | 59.1 | 71.4 | 2.61 |
| MTP depth 2 + n-gram | 99.7 | 50.5 | 119.6 | 44.3 | 70.6 | 2.61 |
| 4,096 context | 107.8 | 31.2 | 128.7 | 30.7 | 71.0 | 2.61 |
| 8,192 context | 108.2 | 31.6 | 129.4 | 31.1 | 71.4 | 2.61 |
| Uncapped, balanced | 151.1 | 85.1 | 165.9 | 70.1 | 95.4 | 4.45 |
| Uncapped, performance | 143.1 | 81.6 | 166.4 | 71.5 | 96.1 | 4.45 |
| Daily CPU clamp and strict affinity | 108.6 | 65.6 | 130.1 | 60.5 | 70.2 | 2.61 |

¹ Median of the sampled frequency for CPU policy 6. The temperature column is the highest CPU sensor reading sampled during the benchmark and its arithmetic check. Tests were sequential on one laptop. A difference of a few tenths of a token per second is within observed variation.

The explicit ARM target and BF16 dot-product patch improved prompt processing. The i8mm tile patch added another 12.5 input tokens/s on the ordinary prompt. The prefix bypass added less than one input token/s here. Across all three patches, prompt processing improved from 63.0 to 108.0 tokens/s (71%) and plain generation from 28.5 to 31.1 tokens/s (9%) at the matched power profile. The published prefix-bypass gain depends on the starting build and attention workload. [BF16 patch](https://github.com/ggml-org/llama.cpp/pull/33837) · [i8mm patch](https://github.com/ggml-org/llama.cpp/pull/33872) · [Sparse-attention patch](https://github.com/ggml-org/llama.cpp/pull/33873)

Eight generation threads lost throughput. All 18 cores also generated more slowly than the twelve fast cores. Using eight prompt threads reduced prefill from 108 to 76 tokens/s. Forcing flash attention on made little difference. The default uses 12/12 threads and automatic flash attention.

The raw ordinary-completion token sequences changed between stock, explicit ARM and BF16. The next two CPU patches preserved the BF16 sequence in this test. All five builds produced the same edit tokens and answered the arithmetic check correctly. N-gram speculation preserved the fully patched build's greedy sequences on both comparison prompts. These short checks cover selected workloads. They do not establish general model accuracy.

## First edits, repeated edits and changed edits

Each row started with a fresh server. The first code edit was the first inference. Then the same edit ran three more times. For the last column, the function and parameter names changed. Values are generated tokens/s on power-saver. The repeated column is a median. [Reproduction script](edit-speed.py)

| Configuration | First edit | Repeated edit | Changed edit |
|---|---:|---:|---:|
| Plain CPU | 31.7 | 31.6 | 31.7 |
| N-gram K=8 | 30.6 | 58.9 | 30.5 |
| N-gram min=2, max=8 | 31.3 | 60.1 | 31.5 |
| MTP depth 2 + n-gram | 26.5 | 46.7 | 26.7 |

The simple K=8 setting accepted 104 of 104 draft tokens on one repeated edit. The first and changed edits had zero accepted draft tokens. The two n-gram settings were close and both preserved the edit token sequence. The default uses the simpler published K=8 command. The MTP run loaded the verified extra model head, consumed about 1.86 GiB more locked memory, and ran slower here. [Plain CPU](results/cold-05-combined.json) · [K=8](results/cold-10-ngram.json) · [Minimum 2](results/cold-10b-ngram-min2.json) · [MTP](results/cold-11-mtp-ngram.json)

The public Snapdragon recipe reports 32.06 tokens/s plain generation, 55.9–57.7 tokens/s on warm code edits, and 184.38 tokens/s prefill on its asynchronous CPU/Hexagon workload. The figures here use our own prompts and CPU runtime. The hybrid prefill and vision results would require a separate accelerator setup. [Published recipe and measurements](https://kareemai.com/static/lab-recipes.json)

## Daily configuration and thermal choice

The installed service uses the patched CPU build, 8,192 context, n-gram K=8 and a scheduler utilization maximum of 560/1024. `uclampset` applies it only to the model process and its threads. Both thread pools use strict placement on cores 6–17. The host's original AC performance profile was restored. The capped comparison peaked at 70.2°C versus 96.1°C on the uncapped performance comparison. Uncapped execution processed fresh prompts faster. The installed setting favors sustained local use. [Exact settings](settings.example) · [Observed worker affinities](results/affinity.json)

An initial attempt using the clamp with only a process-wide mask was extremely slow (0.23 tokens/s on a four-token response), so that run was stopped. Pinning individual workers restored normal throughput. Keep the strict CPU settings when using this clamp on this A16. To reproduce the uncapped rows, clear `MAX_UTIL`, omit the strict flags, keep `taskset`, restart the server, then repeat the benchmark. The performance result is a short AC run.

For each intermediate build use the corresponding `prepare.sh` mode in the setup guide. For the optional MTP test use these arguments with the fully patched runtime. The MTP head is stored outside Git.

```bash
./prepare.sh mtp
# In settings for this trial, with the other experimental settings from the table:
EXTRA=(-md "$root/models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
       --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2
       --spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 2)
```

## Chat, memory and context checks

- An isolated Chromium session opened the local web UI, submitted a question, waited for the streaming response to finish and found 378 in the assistant message. The test blocked external page requests and observed none. The local API answered the same arithmetic question. A separate two-turn conversation recalled `FIR-482` correctly, and a generated Python function passed three arithmetic cases. [Browser output](results/browser.txt) · [API and locked memory](results/verify-final.json) · [Conversation and coding checks](results/quality-final.json)
- A fresh practical chat about staffing a library generated its first 320 output tokens at **31.5 tokens/s**. The next three requests had a median of **32.4 tokens/s**. This timed test used an explicit 320-token output cap and the first reply reached it during the fourth list item. Chat templates and natural prose give a more representative everyday speed than replaying a synthetic edit. [Request, replies and timings](results/daily-chat.json)
- In the 4,096-token configuration the model returned a marker from the beginning of a 3,585-token input in 29.6 seconds. At 8,192 context it returned the marker from a 7,189-token input in 63.8 seconds. The installed settings repeated the test in 63.7 seconds. Input counts precede the chat template. [4K check](results/12-4k-recall.json) · [8K check](results/13-8k-recall.json) · [Final settings](results/daily-recall.json)
- The kernel marked the entire 11,250,256 KiB lookup-file mapping for locking. Linux reported 11,250,256 KiB resident and locked at the beginning of the comparison runs. On a later live sample, both counters were 11,249,976 KiB, a 280 KiB difference (99.9975% of the mapping). The verifier checks that the complete mapping has an eager lock, reads the per-process RSS and Locked counters, and uses Linux fincore to verify that every file page is in RAM. Process RSS can fall slightly below the mapping size even while every file page remains resident. The server's total `VmLck` was 35,379,264 KiB (33.74 GiB). Stopping the service releases this memory. [First smaps sample](results/verify-first.json) · [Final smaps and file residency](results/verify-final.json)

## Sustained generation

The first sustained run used the original AC performance profile with the server-only utilization cap. It completed 178 requests in 724.5 seconds. The whole-system CPU sensor maximum reached 89.6°C, crossing the benchmark's 85°C stop threshold. The server continued serving and the cgroup recorded zero out-of-memory events or kills. Median repeated-output rates were 65.1 tokens/s on the synthetic prompt and 60.6 on the edit. The sensor readings include activity from all processes on the laptop. [Performance-profile load test](results/soak-performance.json)

To repeat the cooler test on AC, keep the daily service settings, then run the command below. It requests the system power-saver profile only for the duration of the benchmark. For a long interactive session, select Power Saver in the desktop power settings for the same system-wide limit.

```bash
powerprofilesctl launch -p power-saver -- python soak.py /tmp/qwen-soak-saver.json --seconds 900
```

The power-saver run completed **222 requests in 15.1 minutes**, with a peak of **74.1°C**. For the synthetic completion, the first three generations had a median of 65.1 tokens/s and the last three had a median of 65.0. For the edit, those figures were 60.6 and 60.5 tokens/s. The cgroup ended with 0 out-of-memory kills. The server's lookup-file mapping carried the lock flag at both the beginning and the end. [Sustained timings, memory counters and temperatures](results/soak.json)

After the tests, the global profile returned to **performance**. The service answered a fresh chat, listened on loopback and reported one slot with 8,192 context tokens. Linux accounted for all 2,812,564 lookup-file pages in RAM. The model process had 0 KiB swapped. During a 12-second idle sample, the service used 0.000388 seconds of CPU time. The weights stay locked while the service waits for another request. [Final service state](results/final-state.json) · [Final residency check](results/verify-final.json)
