# Overnight CPU coding and expert-kernel tests on the Zenbook A16

## Is sharing the expert input faster?

The experiment applied the same activation and eight selected expert IDs to the original gate and up weights from layers 0, 20 and 39. Each start checked 917,504 FP32 output values against the two stock GGML operations. All four variants matched every checked value. The timing columns give the median percentage change in projection time across independent starts. A negative value means the candidate finished sooner.

| Candidate | Layer 0 | Layer 20 | Layer 39 | Independent starts per layer |
|---|---:|---:|---:|---:|
| Custom NEON gate/up kernel, shared Q8_K activation | −0.43% | +0.07% | +0.64% | 5 |
| Same kernel with software prefetch | +2.87% | +2.87% | +3.04% | 6 |
| Two stock row-dot functions, shared input packing and graph node | +9.35% | +7.51% | +9.46% | 6 |
| Merged gate/up rows per expert, one stock GGML operation | −4.52% | −4.11% | −4.65% | 6 |

Merging the rows reduced the projection from roughly 73 to 70 µs and won in **18 of 18** independent passes. The earlier model profile measured the two projections together at 3.47 ms per single-token graph. A proportional 4.5% reduction in that part alone would save about 0.16 ms on a 28.37 ms graph. The full-model comparison below measures the actual effect. [Previous CPU profile](../coding-profile/README.md)

## Does the merged model still compute the right result?

The separate b13056 build preserves the gated activation for the physically merged tensor. The converter compared the copied bytes against the originals across both shards. It replaced 80 main-layer gate and up tensors with 40 merged tensors in shard one. The stock build, the patched build with original weights, and the patched build with merged weights generated **the same 64 greedy token IDs on each of three prompts** with speculation disabled. An execution trace found the merged `MUL_MAT_ID` operation in **all 40 layers**. [Reproduction and activation patch](README.md#run-the-merged-layout-in-the-complete-model)

## Does drafting help on actual coding tasks?

On original weights, six matched pairs per task produced **72 first-attempt passes in 72 requests**. The table reports median seconds from sending the request through running its executable tests. An exact repeat used the same running server and prompt with explicit prompt-cache reuse disabled. Each first presentation used a new server.

| Task | First, draft off | First, K=8 | Repeat, draft off | Repeat, K=8 |
|---|---:|---:|---:|---:|
| Escape-aware tag parser | 6.15 | 6.16 | 6.16 | 4.88 |
| Pricing refactor | 4.49 | 4.53 | 4.50 | 3.65 |
| Three-file inventory ledger | 10.96 | 10.40 | 10.96 | 7.94 |

K=8 helped on all three exact repeats. The first two first-presentation times changed by at most 0.05 s. On the inventory task, the first presentation saved 0.55 s and the repeat saved 3.02 s. Across the six pairs, the two settings produced identical visible output on every comparison except the repeated parser. Both versions of every parser answer passed. A preliminary ledger prompt omitted an explicit instruction about trimming outer whitespace. The six published rounds all used the clarified specification and the same checks.

## How storage can affect the comparison

In a cold-switch pilot, the first parser request read **7.63 GiB** from storage on original weights and generated at **15.86 tok/s**. The corresponding merged-layout request read **9.29 GiB** and generated at **19.15 tok/s**. These were separate single observations. For the timed layout trials, cases rotated within each layout block, layout order alternated across rounds, and the harness read missing model pages before sending the prompt. The dataset includes server-ready time, cache preparation time, measured residency per start, and per-request disk reads. Cache preparation takes place outside the request timer.

## Does the layout speedup carry over to checked code?

Keep the original IQ4_XS layout for daily use. Across six matched pairs per task, both layouts passed all 36 requests on the first attempt and produced identical visible code for each stock/merged pair. With K=8 in both arms, the median of the six category-level paired changes was **−0.65%** in time to a passing answer. Among pairs with at most 64 MiB of disk reads per request, the median was **−0.48%**. This falls short of the selected 2% improvement threshold.

| Task | First presentation, merged time change | Exact repeat, merged time change | Low-I/O first / repeat |
|---|---:|---:|---:|
| Parser | +0.08% | −1.49% | +0.35% / −1.49% |
| Pricing | +0.95% | −0.81% | +1.81% / −0.51% |
| Inventory ledger | −1.89% | −0.50% | −1.40% / −0.44% |

Time changes are medians of paired ratios. Each category had six pairs in the full comparison and three to five in the low-I/O comparison. Switching layouts requires a second, approximately 30 GiB model installation. The separate runtime and conversion script are available for reproducing the experiment. [Per-request measurements](data/layout-edits.tsv.gz) · [Startup and residency measurements](data/layout-startups.tsv.gz)

## What happened during sustained coding?

The original IQ4_XS model on the tuned b13056 CPU build with K=8 ran for **66.4 minutes** on external USB power. One server handled 201 distinct first-presentation variants, their 201 exact repeats, and separate fixed parser checks. The scripts permitted up to one repair after a failed test. **177 of 201 first presentations and 178 of 201 repeats passed** within that allowance. The final failure counts were 39 with failed executable checks, 8 with invalid JSON. In 37 of the unsuccessful edits, the pricing test replaced the shared discount helper and found that at least one public function failed to use its result. All attempts on those unresolved edits finished before the output token limit. There were 1,259 temperature, memory and power samples.

| Window | First presentation, tok/s | Exact repeat, tok/s | Median seconds to pass, first / repeat | Hottest CPU sensor, median / max °C | Peak server RSS, GiB |
|---|---:|---:|---:|---:|---:|
| First ten minutes | 44.1 | 53.6 | 7.43 / 5.68 | 66.8 / 70.2 | 31.14 |
| Last ten minutes | 47.8 | 53.1 | 6.69 / 5.99 | 66.4 / 67.9 | 31.21 |
| Full run | 44.9 | 52.7 | 6.97 / 6.02 | 66.4 / 70.2 | 31.21 |

These are medians of server-reported generation speeds. Passing time includes prompt processing, generation, test execution and any repair. The minimum system memory available during the full run was **32.51 GiB**. RSS includes mapped model pages. The laptop used the power-saver profile throughout the benchmark setup. [Request records](data/sustained-requests.tsv.gz) · [Temperature, memory and USB-power samples](data/sustained-telemetry.tsv.gz)

![Generation rates for new and repeated tasks, CPU sensor temperature and server RSS over the sustained run.](data/sustained.png)

| Task | Presentation | Requests | Passed first attempt | Passed within two attempts | Median tok/s | Draft tokens accepted / proposed |
|---|---|---:|---:|---:|---:|---:|
| Parser | first | 67 | 58 | 64 | 44.9 | 11,525 / 13,304 |
| Parser | repeat | 67 | 58 | 66 | 56.8 | 14,255 / 15,120 |
| Refactor | first | 67 | 44 | 46 | 37.4 | 5,319 / 6,704 |
| Refactor | repeat | 67 | 42 | 47 | 45.0 | 7,668 / 9,064 |
| Ledger | first | 67 | 34 | 67 | 50.3 | 22,194 / 23,840 |
| Ledger | repeat | 67 | 45 | 65 | 53.7 | 21,396 / 22,720 |

The first presentation of each variant had a unique prompt digest. Variants shared source structure and ran in one server, which allowed drafting to benefit from earlier tasks. The 8 primed fixed-parser measurements ranged from **50.5 to 58.6 tok/s**. They produced 2 distinct visible-output hashes. This fixed task provides a repeatable check as temperatures change. The rotating workloads also reflect differences in task difficulty, output length and draft acceptance.

## Fresh-server checks after the long run

Two fresh server starts reset learned drafting state. Each received one of the original prompts after the endurance run. The reference column uses the matched original-layout first presentations from the layout experiment. Temperature is the first CPU sample with the new server ready.

| Task | Executable checks | After endurance, tok/s | Earlier median, tok/s | Request and checks, s | Starting CPU °C |
|---|---|---:|---:|---:|---:|
| Parser | Pass | 34.91 | 34.42 | 6.12 | 54.6 |
| Ledger | Pass | 36.88 | 36.43 | 10.34 | 55.0 |

## Does JSON output mode help a coding client?

For clients that expect a JSON object of replacement files, llama.cpp accepts `"response_format": {"type": "json_object"}` on the chat completions request. We compared it with asking for JSON in the prompt alone. Six distinct prompts each ran twice per mode, on fresh K=8 servers, with the mode order reversed on the second round. Three prompts were selected because they had failed during endurance. The other three were new variants. Each response went through the same JSON parser, filename checks and executable tests.

| Across 12 requests per mode | Prompt alone | JSON object mode |
|---|---:|---:|
| Malformed JSON on the initial attempt | 4 | 0 |
| Passed executable checks on the initial attempt | 6 | 8 |
| Passed within two attempts | 10 | 10 |
| Median elapsed time across all requests, including failures | 11.06 s | 8.02 s |
| Median time among passing requests | 8.29 s | 8.00 s |

The three new prompts passed in both modes in all six runs per mode. Among the previously failing prompts, JSON mode repaired the output format on parser variant 22 and pricing variant 4. Pricing variant 8 passed with the plain prompt in both rounds and failed the executable checks with JSON mode in both rounds. A coding client can use the setting to reduce parsing failures and should still run the generated code’s tests. This small, partly failure-selected sample measures these six prompts. [Per-request measurements](data/format-results.tsv) · [Reproduction commands](README.md#does-json-output-mode-improve-checked-edits)

## Recommendation

Keep the original Qwen4-35B-A3B UD-IQ4_XS shards with tuned b13056, 12 Prime CPU cores and K=8 drafting for coding on this A16. The verified merged layout is useful for kernel research. Its sub-percent median full-request gain did not justify switching the daily model. Exact-repeat speeds apply to edits the running server has already seen. [All measured results](data/results.json) · [Build and benchmark commands](README.md) · [SHA-256 of the two experimental shards](data/merged-weights.sha256)

## Next test

Target the pricing refactor first. It accounted for 37 of the 47 unresolved endurance edits where the shared-helper check failed. Compare the original prompt with one that explicitly says both public functions must use the value returned by `_discount`, even when the premium flag is false. Keep the model, K=8 settings and executable checks fixed. Use fresh servers, alternate prompt order, and include new pricing variants. Report first-attempt passes and elapsed time to a passing edit. This experiment is planned.
