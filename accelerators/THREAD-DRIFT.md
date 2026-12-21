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
