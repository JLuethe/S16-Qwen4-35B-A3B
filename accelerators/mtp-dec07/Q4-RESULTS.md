# Updated Qwen4 draft head on UD-Q4_K_XL

The updated external Q8_0 MTP head improved first-edit time on the Snapdragon X2 A16. Across three independent launches it returned the same 128 output tokens in 5.67 s versus 6.10 s with K=8 n-gram drafting. K=8 generated repeated edits faster and led both MTP heads on the fresh chat. This experiment used the original target weights in every arm.

## Runtime and draft-head comparison

One fresh 320-token chat per arm after an arithmetic smoke check. Repeated TG64 is the median of three measured completions after one warmup on the same synthetic prompt. Repeating an input can train the n-gram drafter. “Original” and “updated” below mean the standalone Q8_0 MTP head, depth three. The storage-read column counts bytes the inference process read from storage during the chat. Ordinary mmap allowed page residency to vary, especially in the first run.

| Runtime | Draft mode | Fresh chat tok/s | Chat elapsed s | Drafts accepted / proposed (chat) | Repeated TG64 tok/s | Exact answers | Chat storage reads MiB | Peak CPU °C |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| b12973 | plain | 32.05 | 10.68 | — | 32.07 | 12/12 | 0.0 | 70.6 |
| b12973 | k8 | 29.48 | 12.28 | — | 65.05 | 12/12 | 724.9 | 65.6 |
| b12973 | original | 18.23 | 18.21 | 150 / 505 (29.7%) | 30.76 | 12/12 | 459.9 | 70.6 |
| b12973 | updated | 19.25 | 17.30 | 158 / 481 (32.8%) | 37.68 | 12/12 | 0.0 | 71.0 |
| b13056 | plain | 31.34 | 10.83 | — | 30.07 | 12/12 | 0.0 | 72.2 |
| b13056 | k8 | 29.92 | 11.40 | — | 64.53 | 12/12 | 301.8 | 70.6 |
| b13056 | original | 20.22 | 16.52 | 161 / 474 (34.0%) | 31.15 | 12/12 | 0.0 | 70.6 |
| b13056 | updated | 20.15 | 16.64 | 164 / 462 (35.5%) | 38.58 | 12/12 | 0.0 | 70.6 |

All eight configurations passed the 12 exact short-answer checks, multi-turn recall and three Python cases. Every arm produced the same measured TG64 token hash. MTP changed the greedy chat text relative to speculation off on both runtimes. Peak CPU temperature across the screen was 72.2 °C. No PCIe errors were recorded on the root port at the end.

## Code edits on b13056

Each start ran a 272-token edit prompt with a 128-token output limit, three repeats of the same prompt, then a renamed variant. First-edit responses were byte-for-byte token-identical across the six K=8 and updated-MTP confirmation launches. The original head reached 33.51 tokens/s on the first edit in its single reference launch. These outputs are capped excerpts of the requested edit.

| Metric | K=8, each run | K=8 median | Updated MTP, each run | Updated MTP median |
|---|---|---:|---|---:|
| First edit, output tok/s | 31.72, 31.76, 31.53 | 31.72 | 37.02, 37.92, 36.51 | 37.02 |
| First edit, elapsed seconds | 6.10, 6.10, 6.14 | 6.10 | 5.67, 5.59, 5.71 | 5.67 |
| Repeated edit, output tok/s | 59.84, 59.96, 59.61 | 59.84 | 37.08, 36.67, 37.08 | 37.08 |
| Renamed edit, output tok/s | 31.37, 31.58, 31.23 | 31.37 | 37.75, 37.93, 38.13 | 37.93 |

## Reproduction

Use the pinned b12973 or b13056 CPU build with the three ARM patches and dedicated draft pool, original UD-Q4_K_XL target from Unsloth revision `85a51187`, and the chosen external Q8_0 head from `85a51187` or `400b9113`. Kernel 7.3.6-29-omarchy, external power, Power Saver, cores 6–17, strict affinity, 12 target and batch threads, utilization clamp 560/1024, CPU only, 8192 context, one slot, plain mmap, lazy mode off, no repacking, flash attention auto, 512 MiB host prompt cache. Fresh chat used greedy sampling, seed 42, thinking disabled and request caching disabled. The edit timing includes prompt evaluation. [Pinned versions and draft flags](../DEC07-MTP-PLAN.md) · [Edit client](../../edit-speed.py) · [Per-launch measurements](q4-runs.json)
