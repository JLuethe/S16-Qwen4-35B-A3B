# Qwen4 coding follow-up on the Zenbook A16

Recorded December 8, 2026, before the first scored run. The goal is the shortest time to a patch that passes the same independent checks. The target in every arm is Qwen4-35B-A3B UD-IQ4_XS. [Earlier repair tests](REPAIR-CONTEXT-RESULTS.md)

| Order | Question | Comparison |
|---|---|---|
| 1 | Which drafter works better with targeted context? | Replay dispatch, ledger and schedule with the exact earlier four-file selection, prompts and checks. Compare n-gram K=8 and CPU DFlash2 Q8_0 depth 3. Run three paired rounds of each issue in fresh servers and alternate arm order. |
| 2 | What should a coding agent read after a failed check in a real project? | Use two historical, ordinary behavior regressions from an external open-source Python project, screened for context size before inference. Start from each pre-fix revision. Include a public entry point with an indirect dependency. Compare targeted context followed by one additional import or caller hop on failure, targeted followed by all project source on failure, and all project source from the start. Use the same issue, checks and edit format within each comparison. Hold DFlash2 at depth 3 for continuity with the earlier context experiment. Run two rounds with reversed arm order. |
| 3 | Can better assertion feedback fix the catalog failure on K=8? | Use the original two-file prompt, K=8, and identical acceptance checks. On a failed assertion, compare the original traceback with the same traceback plus the actual and expected strings shown by Python repr(). Run three paired rounds, reversing order on alternate rounds. |

## Measurement

Use the existing CPU harness, external power, Power Saver, 12 threads on cores 6–17, utilization clamp 560/1024, greedy seed 42, thinking off and one slot. Use 32,768 tokens for the four-file comparison and 8,192 for catalog. The historical source sizing and common Mido window are recorded below. Keep first requests uncached and allow one cached retry. For the historical project, supply production source, exclude tests and upstream patches from the prompt, and freeze the fixture and checks before scoring. Verify that each broken revision fails and each upstream fix passes. Treat a first-attempt success as a success under either retry policy. Report the number of actual retries, including cases where a comparison was never exercised.

Record both first-attempt and final success, seconds through the final check including context collection, and prompt tokens. Exclude server load and unrelated warmup. Keep failed cases in the results. Rank reliability first, then paired elapsed time among matching successful cases. Repeated deterministic sessions measure timing variation on these specific issues. Save local raw responses and publishable summaries separately. [Live results](REPAIR-FOLLOWUP-RESULTS.md)

## Historical fixtures and context sizing

Before any historical inference, the Mido parent revisions failed the hidden checks and their upstream fixes passed. The initial context contains the public module and the file defining the reported class. The expansion adds direct importers and imported modules. On both bugs the fix lives outside the initial set and inside the expanded set. The complete source arm includes all production Python files shipped under mido, including backends. Tests, docs and upstream fixes stay out of the prompts.

| Held-out Mido behavior | Full source | Files at first attempt → one hop → full | Reference |
|---|---:|---:|---|
| Empty SysEx text round-trip and malformed delimiters | 35,584 tokens | 2 → 15 → 35 | [Upstream fix](https://github.com/mido/mido/commit/aa9c0a077ca483ee44695241ed716a0d2382b9bf) |
| SMPTE frame-rate bits on MIDI file load and save | 33,348 tokens | 2 → 8 → 30 | [Upstream fix](https://github.com/mido/mido/commit/04743070cf45dee23222f9d1efa5568ec5ad6952) |

Both complete prompts exceeded the planned 32,768-token window before adding chat-template or response tokens. All Mido arms therefore use 40,960 tokens. Each request allows 768 output tokens. A retry includes the previous conversation and only newly selected source files. The model returns exact substring edits, which allow a small fix in a large file. “Held-out” means these issues were absent from our previous laptop benchmarks. Model training exposure is unknown.
