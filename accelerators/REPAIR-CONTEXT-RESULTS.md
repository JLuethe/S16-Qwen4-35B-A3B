# CPU code repair and repository context on the Zenbook A16

Measured December 8, 2026 with Qwen4-35B-A3B UD-IQ4_XS on the Snapdragon X2 CPU. All five tests used fresh processes, greedy decoding, sandboxed Python checks and at most one repair attempt per issue. Times include collecting the prompt, model processing, generation and checks. Model startup and the unrelated arithmetic warmup are excluded.

## Tests 1–2. Does the model recover from a failed check?

The catalog fixture was the known failure. Expiry and quota allocation were newly authored two-module fixtures. Within each issue, the configurations ran in opposite orders on the two repetitions. Each retry received its previous conversation and the failing assertion. The model was given identical prompts and file contents within each comparison.

| Issue | CPU mode | First try | After ≤1 retry | Median seconds through last check |
|---|---|---:|---:|---:|
| Catalog | K=8 | 0/2 | 0/2 | 9.72 |
| Catalog | DFlash2 depth 3 | 2/2 | 2/2 | 5.34 |
| Expiry | K=8 | 2/2 | 2/2 | 7.26 |
| Expiry | DFlash2 depth 3 | 2/2 | 2/2 | 7.88 |
| Quota | K=8 | 2/2 | 2/2 | 9.64 |
| Quota | DFlash2 depth 3 | 2/2 | 2/2 | 10.86 |

DFlash2 depth 3 was selected for tests 3–5. The preselected ranking was distinct issues solved, then successful runs, then total elapsed time across the suite. The catalog result was already known before this experiment. The seconds column includes the time spent on attempts that ultimately failed.

## Tests 3–5. Which repository files should the model receive?

The same separate, newly authored 13-file Python delivery-counter repository and the same failing checks were used for each context strategy on a given issue. Dispatch and ledger each contained a regression in the named module and one in its dependency. Schedule contained a date regression in the named module and relied on a calendar in another module. All starter snapshots failed the hidden tests. Reference fixes passed, and fixing the named file alone with its reference version failed on the two coordinated changes.

The one-file arm saw the named source file. The search arm extracted the named module, function names, and local imported symbols, then used ripgrep to find Python files containing those whole words. It found four files per issue: the named file, dependency, caller and public test. Full context included all 13 repository files, including the README and public tests. Hidden acceptance checks lived outside the repository. Every arm could return changes to any existing production module. Each issue used three rotations of the strategy order; each session started clean.

| Files supplied | First try | After ≤1 retry | Median seconds to passing patch | Median seconds, all runs | Median first prompt tokens | Median seconds to first token¹ | Median selection and prompt prep, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Named file | 3/9 | 3/9 | 4.65 | 13.76 | 210 | 2.34 | 0.27 |
| rg selection | 6/9 | 9/9 | 15.59 | 15.59 | 456 | 4.43 | 3.96 |
| Full repository | 9/9 | 9/9 | 21.86 | 21.86 | 1288 | 11.94 | 1.32 |

¹ First visible content on the first attempt, including file selection. Elapsed comparison among successful runs can favor a mode that passed only easier issues. The following table keeps the comparison matched by issue.

| Issue | Files supplied | First try | After ≤1 retry | Median seconds through last check | First prompt, tokens |
|---|---|---:|---:|---:|---:|
| Dispatch | Named file | 0/3 | 0/3 | 13.76 | 210 |
| Dispatch | rg selection | 0/3 | 3/3 | 18.81 | 501 |
| Dispatch | Full repository | 3/3 | 3/3 | 24.61 | 1284 |
| Ledger | Named file | 0/3 | 0/3 | 14.72 | 220 |
| Ledger | rg selection | 3/3 | 3/3 | 15.59 | 443 |
| Ledger | Full repository | 3/3 | 3/3 | 21.86 | 1288 |
| Schedule | Named file | 3/3 | 3/3 | 4.65 | 173 |
| Schedule | rg selection | 3/3 | 3/3 | 8.13 | 456 |
| Schedule | Full repository | 3/3 | 3/3 | 15.25 | 1290 |

## Time to solve all three context issues

| Context strategy | Rounds with all three issues solved | Median total seconds for a passing round |
|---|---:|---:|
| Named file | 0/3 | — |
| rg selection | 3/3 | 42.39 |
| Full repository | 3/3 | 61.77 |

On this project, sending four related files took a median 30.9% less time across matched complete rounds than sending the entire repository. This includes the dispatch retry and the file-selection cost.

## Conditions and evidence

The repair comparison used an 8,192-token slot. The context experiment used 32,768 for every strategy. Every completion had a 768-token allowance. The first request disabled prompt caching. A retry enabled conversation prefix reuse and supplied up to 850 trailing characters of the failing check. Greedy seed 42 and thinking disabled were used throughout. CPU setup was 12 threads pinned to cores 6–17, utilization capped at 560/1024, Power Saver, F16 KV, flash attention on, mmap, no repack, and a 512 MiB host cache. K=8 used ngram-mod; DFlash2 used the Q8_0 drafter at depth 3 on the CPU. [Pinned target, drafter and build](DFLASH2-PLAN.md)

All 39 sessions ran on external power. Peak sampled CPU temperature was 67.2 °C. These are six unique issues. Repetition measures timing consistency on the same inputs. The full-project context is small enough to fit well below the configured 32K limit.

The JSON includes the input snapshots, issues, hidden checks, selected filenames, output hashes, token counts, draft acceptance, failure details and timings for each attempt. The raw conversations and local harness are under `~/local-ai/qwen4-cpu/repair-context-lab`. [Per-attempt measurements and fixtures](repair-context-runs.json)

## Next experiments

1. Repeat the four-file selection arm with K=8 on the exact three context issues. The context sweep held DFlash2 fixed, so these results cannot rank the drafters under targeted retrieval. Keep the same prompts, checks, and retry budget.
2. Run the context strategies on held-out bugs from a real project with a larger dependency graph. Include a case with an indirect caller that a single symbol-search pass misses. On a failed check, compare expanding by one import or caller hop versus sending the full repository. Measure time through a passing patch.
3. For the catalog failure, send the actual and expected strings using their Python repr on the retry. This exposes the surrounding spaces. Compare K=8 with the existing assertion-only feedback and score whether it repairs the patch.
