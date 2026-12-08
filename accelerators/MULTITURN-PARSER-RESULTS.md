# Three-turn CPU coding benchmark on the Zenbook A16

K=8 shortened the session by a median 9.7% against drafting off. Packing the output projection saved another 2.3% against ordinary K=8. Keep the ordinary K=8 configuration for this workload. The incremental packing gain fell below the 5% threshold.

Measured December 8, 2026 on Qwen4-35B-A3B UD-IQ4_XS. Each session started with the same Python parser, then handled three different requests in a single conversation. The main metric is elapsed time from submission through automated checks, summed over the three turns. Model startup, an arithmetic warmup, and time between turns are excluded. A passing session must pass all three cumulative suites.

| CPU mode | Passing sessions | Median seconds to pass | Median seconds, all sessions |
|---|---:|---:|---:|
| Drafting off | 6/6 | 22.11 | 22.11 |
| K=8 | 6/6 | 20.00 | 20.00 |
| K=8 + packed output | 6/6 | 19.48 | 19.48 |

## Paired session results

Each round used a fresh model process for each mode. All six possible orders were used once. The decision set before testing was a median reduction of at least 5% in total time against K=8 with the same pass rate. Positive paired percentages below mean a faster passing session.

| Round | Drafting off, s | K=8, s | K=8 + packed output, s |
|---|---:|---:|---:|
| 1 | 22.13 | 19.99 | 19.47 |
| 2 | 22.08 | 19.85 | 19.49 |
| 3 | 21.95 | 20.03 | 19.58 |
| 4 | 22.16 | 20.01 | 19.46 |
| 5 | 22.12 | 19.94 | 19.46 |
| 6 | 22.10 | 20.03 | 19.60 |

Compared with K=8, Drafting off had a median paired time saving of -10.71% across 6 matched passing rounds and finished earlier in 0/6.

Compared with K=8, K=8 + packed output had a median paired time saving of +2.33% across 6 matched passing rounds and finished earlier in 6/6.

## Individual turns

Draft counts below are totals across six sessions per mode. Latencies are medians. Time to first token uses the first visible content in the streaming response. Elapsed time includes inference, extracting the replacement file and running its checks.

| Turn | Mode | Seconds to first token | Seconds through checks | Generated tokens, median | Draft tokens accepted/proposed |
|---|---|---:|---:|---:|---:|
| Escaped delimiters | Drafting off | 1.06 | 6.48 | 186 | 0/0 |
| Escaped delimiters | K=8 | 1.06 | 6.52 | 186 | 0/0 |
| Escaped delimiters | K=8 + packed output | 1.06 | 6.44 | 186 | 0/0 |
| Quoted fields | Drafting off | 1.19 | 7.67 | 217 | 0/0 |
| Quoted fields | K=8 | 1.19 | 6.55 | 217 | 648/720 |
| Quoted fields | K=8 + packed output | 1.19 | 6.30 | 217 | 648/720 |
| Extract cleanup helper | Drafting off | 1.11 | 7.90 | 223 | 0/0 |
| Extract cleanup helper | K=8 | 1.10 | 6.93 | 223 | 582/672 |
| Extract cleanup helper | K=8 + packed output | 1.10 | 6.76 | 223 | 582/672 |

Across all runs, the counts of distinct resulting parser files after turns one, two and three were 1, 1 and 2, respectively. The final K=8 files were byte-identical across both K=8 modes. Drafting off used the local variable name field in the cleanup helper where K=8 used tag. The files had no other difference.

## Method

Each assistant supplied a complete replacement for tags.py. The next turn retained the transcript, included feedback from the checks, and requested a change to the preceding implementation. The final suite checked earlier escape and quote handling, the cleanup helper directly, and its use by the public parser. The sandboxed checks were validated with a reference implementation and three deliberately incorrect controls. Each turn had one attempt and a 768-token budget. Conversation prefix caching was enabled in all three modes. Six rounds measured timing variation on this single task.

All modes used the same trace-free CPU experimental binary, 12 threads on cores 6–17, a 560/1024 utilization clamp, Power Saver, an 8,192-token context, F16 KV, flash attention, 512 MiB host cache, greedy decoding, seed 42 and thinking disabled. The ordinary modes used mapped weights. The experimental mode packed only the Q6_K vocabulary output projection using CPU_REPACK and kept the same K=8 drafting arguments. Loader placement was verified for every launch. The laptop used external power throughout.

Peak sampled CPU temperature was 67.9 °C. Across all scored sessions, the server recorded 0 bytes of storage reads, excluding model startup. The local harness and raw responses are in `~/local-ai/qwen4-cpu/multiturn-parser`. [Full measurements, exact prompts and checks](multiturn-parser-runs.json) · [CPU build and model settings](MATRIX-DECODE-RESULTS.md)
