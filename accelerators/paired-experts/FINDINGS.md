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
