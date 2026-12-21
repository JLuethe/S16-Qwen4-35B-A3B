# Recurrent gate precision on Oryon

The four-layer split and optimized CPU agreed on only one of four short greedy continuations. We separated thread-count effects from device effects using the same UD-Q4_K_XL shards, b12973 (59b7165), cores 6–11 and utilization clamp 380. Each of four arithmetic prompts has 16 input tokens and five greedy output IDs.

## CPU controls

- The observation callback alone changed zero logits across 80 steps at fixed thread settings. Using two decode workers instead of six with six prefill workers also preserved every score.
- Switching only prefill from six to two workers changed the greedy answer on prompts 0 and 2 at zero-based positions 1 and 2. [Aligned scores](thread-logits.csv) stop after the first differing ID. Prompt 3 still needs separate device investigation.
- On prompt 0 the first differing contiguous tensor fingerprint was beta_alpha-0, a Q8_0 projection with input width 2048 and output width 64. Switching only that projection to generic single-row execution moved the first difference to beta_alpha-1. The default chunk sizes 32 and 11 selected two-row and one-row dot products respectively.
- Forcing one row on all beta_alpha projections matched [4,458 observed node fingerprints](beta.csv) on that prompt. Across all four prompts the full 248,320-score arrays matched byte for byte at 40/40 steps vs 0/40 originally. This includes both callback conditions for the same prompts. A zero denominator means the comparison was omitted.
- [One warmup and four alternating pairs](rows-time.csv) with two prefill and six decode threads gave a median prefill change of +0.825 ms (−0.499 to +5.617 ms) on a roughly 1.63 s prefill. Both modes include diagnostic logging. Peak 39.0°C. No speed claim.

## Model-free test

[q8-rows.c](q8-rows.c) links the pinned ARM i8mm ggml-cpu library. It compares the same 2048-element dot products against integer block sums rescaled in double precision. Fixed power-of-two scales matched exactly. With varying scales [875 of 1,024 outputs differed](q8-rows.csv), maximum absolute difference 8.58e-6. The single-row path was closer on 442 and the paired path on 433. This is consistent with different reduction orders. Neither is a universal accuracy oracle.

## Reproduction

Use a fresh private N directory, V1 pointing to the pinned source and build parent, H to the HexEngine lab and Q4_MODEL to the first XL shard. From this repository run bash accelerators/cpu-control.sh on the guarded X2. Run thread_logits.py and check-beta.py with N as their argument through the same isolated runner. The harness requires a CMake Makefiles build with compile_commands.json, existing objects and matching libraries. It writes diagnostic objects only in the new directory. The tensor-name condition is an experimental control. Keep production defaults unchanged until a matched-thread hybrid test and wider prompts pass.

## First split disagreements

The [paired host](https://github.com/JLuethe/S16-Qwen4-35B-A3B/blob/08a4c05/accelerators/multi-host.cpp) requested six threads for **both** contexts. Two-thread CPU prefill reproduced two changed sequences in a separate experiment. It cannot explain the cause of those changes in the six-thread comparison. All three disagreements need device isolation.

[Archived results](split-margins.csv) compare the first differing token only, before any change to input history. The replayed six-thread CPU IDs reproduced the paired CPU IDs in all four cases. The split chose the CPU runner-up each time it disagreed. The CPU winner led by 0.112 on prompt 0, 0.252 on prompt 2 and 1.075 on prompt 3. Prompt 1 matched for all five tokens. Relative to these CPU scores, changing the winner on prompt 3 requires at least one score to move by at least 0.538 logits (rounded). This bound follows because the two changes must bridge the gap. The original hybrid scores were never captured.

For offline reproduction, run split_margins.py with the private night directory as its argument under the isolated runner. It reads qt-paired and the two CPU controls. The check-split-margins.py script accepts the same argument and substitutes the two-thread CPU observer as a known divergent scorer. The comparison passed that check and rejected a truncated vector.

For supervised diagnosis after device clearance, use the rebuilt host with X2_PAIRED=1 and X2_LOGIT_DIR pointing at a fresh private case directory for the four-layer, four-prompt, five-step run. Keep the same settings and store out and exit there. Pass that directory via --live to split_margins.py alongside the original night directory. This adds a byte-level CPU replay gate and measures the split gap and maximum score shift through the first changed choice. File writes invalidate timing. The host compiled successfully. Live capture remains untested.

## Same-input projection checks

The four-layer host has an optional diagnostic to separate local HTP error from errors inherited from earlier blocks. It still sends four rows per layer. It also computes the entire 16-row CPU projection, verifies the staged input bytes, and compares the four CPU and HTP rows before choosing what enters the next layer. Each shadow line records ticket, layer, injection flag, element count, changed count, squared error divided by CPU energy, and maximum absolute difference. The ordinary projection timings in this mode include diagnostic work and cannot support speed claims.

For supervised use only after FastRPC and memory checks, build a separate host and select it with X2_MULTI_DIR alongside the matching worker and split library. Use paired mode, depth four, no adaptive skipping, and a fresh empty X2_LOGIT_DIR per case. X2_SHADOW_MASK is decimal. Start at 0 to retain CPU results throughout. Verify paired CPU logits first. If clean, masks 1, 2, 4 and 8 substitute only the indicated layer's HTP tail. Compare the first differing token on identical histories. Mask 15 substitutes all four tails while keeping the CPU on its full projection. Comparing that against the ordinary split can expose differences from changing CPU row dispatch. Unset the mask for ordinary split runs.

From accelerators, with H and V1 exported as in multi.sh, run `bash check-multi-shadow.sh FRESH_DIRECTORY` and run `python3 check-shadow-launch.py` under the isolated guard. The CPU-only fixture used real GGML host buffers and socket tickets with synthetic replies. It verified all 64 layer decisions across 16 masks, all output elements, expected normalized error 0.25 and peak 1, and the usual four reserved tails with no mask. Eight launcher checks intercepted descriptor creation and blocked subprocesses. Initial fixture failures involved buffer alignment, uninitialized reference storage and missing test environment configuration. All were corrected. Development peak 43.6°C. No model or accelerator was used. The three real continuation differences remain unresolved.

## Supervised queue preflight

The initial mask-zero launch on December 21 used the private FastRPC last-close build from the HexEngine experiment. It lacked this device's Queue Monitor changes. The HTP worker opened a legacy queue and logged 53 response timeouts. The service was terminated manually after 59.67 seconds, peak 50.5°C. There is no completed comparison. The five saved CPU logit arrays for prompt zero matched the six-worker archive byte for byte. No HTP tail was installed. Hardware testing stopped.

The earlier working four-layer run and this failed run both reported unsupported method 3 during probing. Only the working journal confirmed create_queue2 and Queue Monitor. The [bring-up notes](BRINGUP.md) record the same legacy timeout. The new [launcher check](queue_preflight.py) inspects the first CDSP library in the worker path before starting any process and rejects missing support or a disabled monitor. This is a check for this pinned build. Confirm actual selection in the device journal. The shadow host now limits each ticket read to two seconds after initialization.

The [private build script](build-queue-close.sh) combines the earlier local Queue Monitor patch and the two FastRPC listener patches from the HexEngine lab. Under its isolated guard supply H, LAB, LAB_LIB and CDSP_DIR as described in BRINGUP.md (LAB_LIB is HTP_LIB and CDSP_DIR is OEM_CDSP). Pass one fresh directory. It checks the upstream pin, patch digest and three queue sources against the prior working source. The four listener files were separately compared against the supervised ten-session build. The binary built privately at 42.8°C. Ten launcher fixtures, selection checks against three real libraries and the 16-mask CPU fixture passed. No combined device validation yet.

Next supervised check should use the combined library with mask zero, a fresh private logit directory, and the worker service journal including the .service suffix. Check queue negotiation and stop on the first response timeout. Keep timing disabled until all four CPU controls match. Different runs must use separate output directories.

## Supervised layer isolation and timing

December 21, Qwen4-35B-A3B UD-Q4_K_XL, b12973 Hexagon worker, patched six-thread CPU host on cores 6–11 with utilization cap 380, worker on core 2. The combined private FastRPC build included Queue Monitor and the last-close candidate. All 28 guarded sessions in this follow-up completed, peaking at 52.5°C. The earlier timeout remains recorded above.

**Keep CPU execution as the default.** With layers 1 and 3 split, all four 16-token continuations matched the CPU. Aggregate output throughput including prompt processing fell from **9.87 to 9.21 tokens/s**. The 15% gain remains open.

### Which layers change generation?

Each bit selects the last four rows of a 16-token prefill projection. Bits 0–2 select attn_qkv_gate at the corresponding block and bit 3 selects attn_q. Decode stays on CPU. The [shadow sweep](shadow-sweep.csv) evaluated both projection paths before choosing outputs. Mask zero preserved every CPU logit byte. All 256 device tickets reconciled. Every CPU reference matched the archived six-thread scores.

| Prompt | Minimal masks changing greedy output | First different token with all four layers |
|---|---|---|
| 27 × 14 | 1, 2, 4, 8 individually | second |
| 89 + 45 | none | none through five |
| 62 − 11 | 11 (layers 0, 1, 3) | third |
| 36 × 19 | 11 (layers 0, 1, 3) | second |

Only masks 7, 9, 10 and 13 among nonempty subsets matched all short continuations. Errors can cancel. These four prompts were also used for selection, so token agreement gives no independent estimate of answer quality.

The [actual split](split-validation.csv) skips the selected rows in the CPU kernel and checks for untouched NaN sentinels before installing the worker output. All 160 five-step logit vectors matched the corresponding shadow paths byte for byte. All four masks also matched CPU greedy IDs through 16 independently generated tokens per prompt. Aligned CPU versus split logit differences still reached 4.30. For mask 10, routing instrumentation preserved all 128 score vectors. Top-eight expert sets changed at 27, 65, 38 and 36 positions respectively among 157 tail layer-position pairs per prompt. No earlier position changed. First changed blocks were 2, 2, 8 and 5.

### Paired inference

[Three sessions](split-timing.csv) alternated CPU-first and split-first by prompt after a CPU warmup. Each side independently generated 16 identical IDs per prompt, with queue, route and score capture disabled. Intervals include prefill and generation, excluding model loading, initialization and context clearing. Both paths use the same host with extra buffer types disabled. This comparison does not establish performance against a fully tuned standalone CPU build.

Throughput changes by session were −14.81%, −2.27% and −1.49%. The median paired change was −1.16%. The aggregate −6.64% retains the first split interval of 2.774 s versus 1.628 s on CPU. The cause of that outlier is unknown. The two full CPU projection intervals in the shadow diagnostic had medians of 2.06 and 2.37 ms. Even eliminating both would save very little of a roughly 1.62 s request. Profile decode and larger operations before expanding this split.

### Rechecking captures

Run check-multi-shadow.sh with a fresh directory and check-shadow-launch.py before supervised tests. Use the guarded launcher with Queue Monitor journal checks and a fresh capture directory per case. Use multi.py with depth 4, four prompts, X2_PAIRED=1 and either X2_SHADOW_MASK or X2_SPLIT_MASK. Capture X2_TRACE_QUEUE and X2_LOGIT_DIR for comparisons, adding X2_TRACE_ROUTES only for the separate routing check. Omit all three for timing. Early termination before the requested length fails the fixed-length analysis.

From accelerators, with private case root ROOT and reference archive ARCHIVE, recheck using Python with NumPy.

```sh
python shadow_sweep.py "$ROOT" "$ARCHIVE"
python split_validation.py "$ROOT" "$ARCHIVE" 5 7 9 10 13
python split_validation.py "$ROOT" "$ARCHIVE" 16 7 9 10 13
python split_routes.py "$ROOT/route-10" "$ROOT/extended-10"
python split_timing.py "$ROOT" "$ARCHIVE"
```

The scripts use combined-MASK, real-MASK, extended-MASK, route-10 and timed-1 through timed-3 under ROOT. ARCHIVE contains cpu-logits-6-6 and qt-paired. Raw scores, journals and runtime libraries remain local.

## Operation-level CPU decode profile

The [initial profile](decode-profile.csv) and [repeat profile](decode-repeat.csv) rank the ten most expensive individual matrices first within the matrix group. The family rows aggregate by weight suffix across blocks. Each sample covers one call to llama_process after prefill. The host checks every greedy ID and all 40 captured score arrays per process against the prior six-thread CPU control. All three processes passed. Four arithmetic prompts, four decode steps each, b12973, UD-Q4_K_XL, CPU cores 6–11 with utilization ceiling 380. Sampled peaks 57.7°C, 44.9°C and 44.6°C in execution order.

| Median interval per decode step | Initial | Forward repeat |
|---|---:|---:|
| Graph call | 72.92 ms | 70.48 ms |
| Routed matrices | 15.13 ms | 14.47 ms |
| Shared matrices including gate | 2.30 ms | 2.26 ms |
| Other matrices | 44.14 ms | 44.20 ms |

In the repeat run, attention QKV gate projections together took 11.69 ms per step by median. The vocabulary output alone took 8.81 ms. These are larger targets than all shared-expert matrices. The shared group consumed 3.16% of summed graph time. Even perfect overlap of that entire group at zero cost would increase graph throughput by at most 3.27% on this fixture. A 15% gain needs at least 13.04% of total time removed. Investigate batching or reducing memory reads on larger projections before moving shared experts alone.

### First-request slowdown

[Initial](decode-steps.csv) prompt 0 routed matrices took 58.42–90.57 ms per step. [Reverse](decode-reverse.csv) order ran prompt 3 first, then 2, 1 and 0. Prompt 0 fell to 13.93–14.88 ms. In a [forward repeat](decode-forward.csv) prompt 0 ran first again at 14.29–14.74 ms. Neither repeat incurred a [major process page fault](decode-faults.csv) during these decode intervals. Faults were unavailable in the initial profile. Prompt identity and order alone did not reproduce the spike. These CPU-only traces cannot attribute the original CPU/NPU timing outlier.

### Reproduction

From accelerators, set H and V1 as for multi.sh. Use the existing first shard as MODEL, a private workspace ROOT and the existing CPU score capture as CONTROL. Each run creates a fresh directory and a private instrumented CPU library. Run one at a time.

```bash
set -e
bash decode-profile.sh "$ROOT/forward" "$MODEL"
X2_REVERSE=1 bash decode-profile.sh "$ROOT/reverse" "$MODEL"
for run in forward reverse; do
    d="$ROOT/$run"
    bash "$H/scripts/isolated-run.sh" "$d/report" 2 1 30 taskset -c 0 "$V1/.venv/bin/python" decode_profile.py "$d" "$CONTROL"
    bash "$H/scripts/isolated-run.sh" "$d/steps" 2 1 30 taskset -c 0 "$V1/.venv/bin/python" decode_profile.py "$d" "$CONTROL" --steps
done
```

The private build clocks thread zero from fusion detection through the existing inter-node barrier. Fused sequences charge time to the first op. The final graph barrier lies outside the last node interval. Each timing record is buffered until return. Recording overhead, worker skew and scheduler time limit attribution. Node intervals covered 98.38% of aggregate repeat graph time. The plain CPU path is timed, while a second CPU context provides a paired correctness check. These measurements exclude sampling, prefill and file writing. Use independent uninstrumented timing for speed claims.

### Where the 166 expert-set changes occur

[Slot audit](route-changes.csv) of the verified mask 10 capture. Block 39 evaluates only position 15. All 1,872 prefix pairs (four prompts, 12 positions, 39 blocks) retained identical ordered IDs. The four final positions cover 628 layer-position pairs. Of those, 363 had different ordered lists. In 197 cases only the order changed. Of the 166 membership changes, 149 replaced a single expert. Only 2 of 184 removed IDs occupied the first four slots in the CPU list.

Membership changed in 13 of 160 pairs at blocks 0–9, increasing to 73 of 148 at blocks 30–39. At the same position in consecutive blocks, 70 of 157 comparisons following a changed set also changed, versus 96 of 455 following an unchanged set. Depth and repeated observations within one prompt confound this comparison. The pattern is consistent with accumulated perturbations affecting later selections, but the capture does not include routing probabilities. Neither a margin at the selection boundary nor causal propagation is established. Capture the eighth and ninth router scores on the same hidden state before claiming a cause.

Run `python route_changes.py ROOT ARCHIVE` under the guard using the same verified private captures as the split validation. No additional device run is needed.
