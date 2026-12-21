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
