# Coding follow-up measurements on the Zenbook A16

Complete. 36 of 36 fresh-process sessions have saved results. Times include collecting context and checking the proposed patch. Server startup and arithmetic warmup are excluded. [Experiment design](REPAIR-FOLLOWUP-PLAN.md) · [Per-attempt measurements](repair-followup-runs.json)

## Four-file repairs

| Configuration | Sessions | First-attempt passes | Final passes | Median seconds, all runs | Median seconds, passing runs |
|---|---:|---:|---:|---:|---:|
| K=8 | 9/9 | 6 | 9 | 12.77 | 12.77 |
| DFlash2 depth 3 | 9/9 | 6 | 9 | 15.93 | 15.93 |

K=8 used a median 19.4% less elapsed time across 3 fully passing paired rounds. Median three-issue totals were 36.29 s with K=8 and 44.56 s with DFlash2.

## Historical Mido bugs

| Configuration | Sessions | First-attempt passes | Final passes | Median seconds, all runs | Median seconds, passing runs |
|---|---:|---:|---:|---:|---:|
| Targeted → one hop | 4/4 | 0 | 0 | 238.21 | — |
| Targeted → full source | 4/4 | 0 | 2 | 536.90 | 534.83 |
| Full source first | 4/4 | 0 | 2 | 519.40 | 542.10 |

All 12 Mido sessions used their retry. With the benchmark’s strict edit parser, both full-source strategies repaired the SysEx text bug on both repetitions. None of the three strategies produced a passing MIDI timecode patch.

### Replaying the saved responses

After scoring, we extracted a JSON edit list only when a response contained one unambiguous fenced JSON block. We applied the existing filename and exact-text checks and reran the same acceptance tests on the original revision. On the SysEx bug, both one-hop retries contained a passing patch, as did both first attempts given the full source. The original parser had rejected the surrounding prose. On the timecode bug, every extracted edit failed the acceptance checks. The table above preserves the original scores and timings. The replay used existing responses and generated no additional tokens.

## Catalog feedback

| Configuration | Sessions | First-attempt passes | Final passes | Median seconds, all runs | Median seconds, passing runs |
|---|---:|---:|---:|---:|---:|
| K=8, original assertion | 3/3 | 0 | 0 | 9.89 | — |
| K=8, assertion plus repr | 3/3 | 0 | 3 | 9.79 | 9.79 |

The extra diagnostic showed `actual=' strasse a b '` and `expected='strasse a b'`. The same model and prompt produced a passing repair on all three retries once the whitespace was visible.

Each repetition uses the same issue and greedy settings. A passing patch satisfies the fixture checks. A larger project or different issues may change the ranking.
