# Qwen4 asynchronous prefill across 40 blocks

**Keep this experiment opt-in.** The [measurements](multi-results.json) show real overlap and clean shutdown but fail the accuracy and reproducibility targets. A 16-token prompt touches one projection in each selected layer. Other operations and generation stay on CPU.

## What changed

A persistent HTP0 worker allocates a graph and weight buffer per projection and releases the registry once after the session. The [GGUF inventory](multi-map.py) finds 30 recurrent Q8_0 gate projections (2,048 to 12,288) and ten regular attention query projections (2,048 to 8,192) on shard one. Block 40 is a separate prediction block using Q5_K and is excluded. The worker checks each selected tensor before dispatch.

Two anonymous shared slots replace socket transfers of full activation buffers. The socket carries tickets. Each active layer sends the final four rows as soon as its input is available and computes the first twelve rows on CPU. The host verifies the staged input, checks the CPU left the entire reserved region untouched and installs the result before consumers can run. Buffer staging and the final copy remain. A single graph has serial layer dependencies, so alternating slots does not provide two concurrently executing projections.

## Checks and timings

The initial two-thread smoke passes used the same observer for both runs. Depths 1, 4, 8, 16 and 40 each matched all five greedy IDs on one arithmetic prompt. The largest depth includes every compatible block. Tail NMSE compares to the separately executed all-CPU history, including the effects of earlier replacements. These CPU-first runs are unsuitable for speed claims.

The paired runs use six threads on cores 6–11 with uclamp maximum 380, HTP host on core 2, separate contexts and one unmeasured CPU prefill. The CPU context has no observer. Prompt order alternates which backend runs first. Both use lazy mapped weights, the private CPU library, and no extra weight buffers. This is a constrained local CPU control. A production CPU baseline and a page-resident comparison are outstanding.

| 40 layers, four prompts | CPU | Hybrid |
|---|---:|---:|
| Median prefill ms | 596.54 | 797.74 |
| Median request ms | 2113.60 | 1423.51 |
| Generated IDs by prompt | 8, 8, 8, 8 | 5, 8, 8, 8 |

Three continuations matched. CPU-first and hybrid-first runs have large opposing timing differences. Worker startup and loading are excluded. The controller measures submission to CPU completion and the subsequent join. Median joins cost 1.67 ms on recurrent projections and 1.03 ms on queries. For adaptive runs, after two probes of a class, skip HTP when cumulative join cost exceeds one third of the measured CPU prefix time. A skipped projection has zero worker time. This simple estimate assumes linear CPU scaling. It can lock in an early decision.

With adaptive dispatch at depth four, the first arithmetic pair matched 8/8. The long counting continuation matched the first 56 of 128 independently generated IDs. Each run offloaded blocks 0, 1 and 3. The long hybrid prefill took 655 ms versus 586 ms on CPU. Total wall times were 10.76 and 17.55 seconds respectively. Different continuations can route different experts and change paging. These numbers cannot support a 15% gain. All paired runs omit tail error scoring and record null for it.

## Expert dispatch

The [existing down projection measurements](BATCHED-EXPERT-RESULTS.md) give a useful lower bound. A two-expert block-zero NPU call took 207.4 µs versus 43.9 µs for CPU processing all eight with summation. Even with perfect overlap, the NPU leg would need a 4.7× speedup to break even at this batch size. Keep single-token experts on CPU. A batched prefill experiment would need new per-expert row histograms and timings.

## Reproduction

Use the environment from [the single-layer trial](SPLIT.md), pinned b12973 and two local model shards. Run from the repository root. Each guarded invocation refuses existing output. Check results before each escalation. All three switches below are enabled by presence. A clean results directory is required.

```bash
bash accelerators/multi.sh build
bash accelerators/multi.sh 1 1 8
bash accelerators/multi.sh 4 1 8
bash accelerators/multi.sh 8 1 8
bash accelerators/multi.sh 16 1 8
bash accelerators/multi.sh 40 1 8
X2_PAIRED=1 bash accelerators/multi.sh 40 4 8
X2_PAIRED=1 X2_ADAPT=1 bash accelerators/multi.sh 4 1 8
X2_PAIRED=1 X2_ADAPT=1 X2_LONG=1 bash accelerators/multi.sh 4 1 128
python3 accelerators/multi-report.py
```

## Leave-one-prompt-out timing screen

Run python3 accelerators/layer-policy.py to reproduce [the layer mask](layer-policy.json). The rule estimates four extra CPU rows as one third of the measured twelve-row CPU window. A layer is eligible only if that estimate exceeds the measured join on every training prompt. This is a conservative scheduling heuristic. The median join was 1,424.97 μs, including unfinished DSP work, synchronization and copying. It cannot be interpreted as isolated FastRPC latency.

Three folds selected no blocks. The remaining fold selected one and lost a predicted 2.77 ms on its held-out prompt. The four-prompt mask is empty. Per-layer accuracy was unavailable in these paired records. Retain CPU execution. True zero-copy and asynchronous shared experts need separate validation. The existing two-slot implementation covers projections only.

[Earlier DFlash2 evaluation](DFLASH2-RESULTS.md) favored K=8 on the reported fresh prose and repetitive edits. Keep IQ4 and Q5 trials separate. No fresh speculative benchmark is implied by this review.

## Independent RPC timing

A single read-only hardware query passed, followed by [50 calls](rpc-latency.csv) in a new persistent session on core 2. Median 62.892 µs, nearest-rank p95 70.209 µs, range 58.022–112.190 µs, peak 37.2°C in the 50-call run. The query returned 10 threads, 8 HVX, one HMX and 8 MiB VTCM every time. Initialization and shutdown are excluded. This measures synchronous FastRPC plus the DSP hardware query itself. Projection dispatch uses another protocol, so subtracting this number from the join would be misleading.

Use the multi-worker environment with the matching b12973 source, headers, FastRPC library and O pointing at the OpenCL lab. Run bash accelerators/rpc-latency.sh with build, then 1, then 50 after reviewing the smoke check. The script requires the exact host module digest. It uses private session layout and teardown routines in one isolated process. Do not transfer these assumptions to another build.

## Why the two-slot queue still copies data

Run python3 accelerators/copy-budget.py against V1. The [source audit](copy-budget.json) found async and event support, a null host-pointer import callback and no advertised fast async host input. The optional backend-owned host buffer is a different allocation. The existing memfd mapping cannot be handed directly to this backend using the public pointer-import API.

At four offloaded rows on all 40 projection blocks, input is 1.25 MiB and output 6.875 MiB per pass. CPU and worker each stage both directions, totaling 16.25 MiB of logical copies per pass. These figures exclude validation reads and any internal transfers. They are not a DRAM counter. A zero-copy design would require shared backend-owned allocations and explicit lifetime and fence handling across processes. Keep the existing copy checks.
