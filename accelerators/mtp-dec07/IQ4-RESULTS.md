# Updated MTP versus K=8 on UD-IQ4_XS

CPU-only Qwen4-35B-A3B on the 48 GB ASUS Zenbook A16. Both modes used the original IQ4_XS target, matched b13056 CPU build, Power Saver, ordinary mmap and a 512 MiB prompt cache. The MTP arm used the updated external Q8_0 head at depth 3. [Test plan, pinned inputs and settings](IQ4-PLAN.md) · [Per-launch measurements](iq4-runs.json)

**Keep K=8 for mixed chat and editing.** Updated MTP generated the first edit 12% faster, but trimmed only 0.26 s (4.3%) from total time, below the planned 5% threshold. K=8 led updated MTP on both chat and repeated edits. A single warm speculation-off control also reached 34.89 tokens/s in chat. A broader first-edit comparison would need held-out prompts and complete, checked outputs.

## Three paired rounds

Individual values are listed in round order. Chat and edits each started in a separate process. Each repeated-edit value is itself the median of three requests in that process. Client elapsed time includes prompt processing and decoding.

| Workload | K=8 rounds | K=8 median | MTP rounds | MTP median |
|---|---|---:|---|---:|
| First-seen chat, output tokens/s | 34.65, 34.46, 34.57 | 34.57 | 18.72, 19.16, 19.08 | 19.08 |
| First-seen chat, elapsed s | 9.94, 9.98, 9.95 | 9.95 | 17.85, 17.45, 17.51 | 17.51 |
| First edit, output tokens/s | 34.55, 34.42, 34.36 | 34.42 | 39.21, 38.30, 38.51 | 38.51 |
| First edit, elapsed s | 5.98, 5.99, 5.99 | 5.99 | 5.66, 5.73, 5.74 | 5.73 |
| Repeated edit, output tokens/s | 56.58, 57.35, 57.29 | 57.29 | 37.63, 39.19, 38.18 | 38.18 |
| Renamed edit, output tokens/s | 33.90, 34.27, 33.79 | 33.90 | 37.62, 38.33, 36.82 | 37.62 |

## Correctness and resource use

The separate speculation-off control generated 320 chat tokens at 16.21 tokens/s and scored 12/12 exact answers. Output comparisons use this IQ4_XS control.

| Measure | K=8 | Updated MTP |
|---|---:|---:|
| Exact-answer checks per chat launch | 12/12, 12/12, 12/12 | 12/12, 12/12, 12/12 |
| Multi-turn recall and all three Python cases passed | 3/3 launches | 3/3 launches |
| Chat output tokens in each launch | 320, 320, 320 | 320, 320, 320 |
| Chat text matched control | 3/3 | 0/3 |
| First measured repeat of fixed 64-token output matched control | 0/3 | 3/3 |
| Chat reads from storage, MiB per launch | 0.035, 0.000, 0.000 | 0.000, 0.000, 0.000 |
| Draft acceptance during chat | No draft counts reported | 30.1%, 30.1%, 30.1% |
| Maximum CPU temperature, °C | 71.0 | 71.0 |
| Minimum Linux MemAvailable, GiB | 37.70 | 37.29 |

All six first-edit completions produced identical 128-token excerpts. This measures a fixed excerpt of an edit. The fresh-chat screen used one prompt and the renamed edit came after three repeated edits. Linux MemAvailable includes reclaimable mapped pages, so it measures system headroom under this load mode. Each server was stopped at the end of its workload.

With K=8, the first synthetic 64-token completion matched the control on all three launches. On its first repeated request the sequence diverged at token 10 in every round. With MTP the library chat diverged from the control after 33 characters, while the measured fixed output matched. The exact answers above provide a separate check on task correctness.

## Cold and warm speculation-off controls

The initial control read 2.96 GiB from storage during chat. After the paired runs, a fresh control process read 0.0 MiB during the same prompt and reached 34.89 tokens/s (9.87 s elapsed). Both controls produced identical chat text. The warmed control scored 12/12 exact answers.
