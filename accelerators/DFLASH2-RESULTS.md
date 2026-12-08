# Qwen4 DFlash2 on the Snapdragon X2 Zenbook

**Keep CPU UD-IQ4_XS with K=8 for everyday use.** It reached 34.36 output tokens/s on fresh prose and 57.24 on repeated edits. IQ4 DFlash2 depth 3 preserved whitespace trimming on the two-file catalog task in all three rounds. K=8 failed that task each round, but delivered both other passing patches sooner. DFlash2 depth 5 completed the first fixed-length IQ4 edit in 5.11 s, measured once. These are three unique coding tasks, with fresh processes for repeats.

The 39.47 GiB UD-Q5_K_M target ran with its matching lookup shard. On the later fresh-server prose control, Q5 gave 30.41 tokens/s with speculation off, 29.10 with K=8 and 19.78 with DFlash2 depth 3. The first Q5 plain process read at least 91.72 GiB from the SSD across startup and its test suite. Q5 reached the same pass counts as IQ4 on these fixtures. Its heavier storage use and slower responses gave no reason here to switch the everyday target.

The 32K-window test returned every requested value in both modes. A fresh 32,251-token document took 7 min 17 s with K=8 and 7 min 26 s with DFlash2 depth 3 before the first visible answer. Both follow-ups started within 0.60 s. The preselected fresh-prompt budget was 180 s, so the tests stopped at 32K. A 256K context and the reported Mac throughput are outside the measured results.

## Build and test conditions

Tested December 7, 2026. Release build with GGML_NATIVE=OFF, GGML_CPU_KLEIDIAI=ON and GGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod. The same candidate binary served all arms. Target and drafter revisions, upstream patches and launch options are recorded in the [experiment plan](DFLASH2-PLAN.md).

Qwen4-35B-A3B on the A16 CPU running Omarchy kernel 7.3.6-29. The target, draft, and KV cache used CPU memory. The candidate is b13056 with three ARM patches, the dedicated draft thread pool extended to DFlash2, and PR #33695. The live runtime reported attn_mix at GGUF layers 20, 24, 28, 32 and 36. These correspond to RadixArk source layer IDs 19, 23, 27, 31 and 35. All short comparisons use the same candidate runtime, 8,192 context, a 512 MiB host prompt cache, plain mmap, flash attention on, F16 KV, 12 pinned threads on cores 6–17 and a 560/1024 utilization clamp. Downloads were paused during scored IQ4 requests. Both Q5 files passed SHA-256 verification before the Q5 trials.

The correctness screen uses 12 arithmetic and copy prompts plus multi-turn recall and three Python checks. Each short-edit round starts a fresh server and runs the initial edit, three repeats, and a renamed variant in that process with a 128-token output cap. Each held-out coding fixture ran from a fresh server after an unrelated arithmetic smoke check, with identical source files and a one-shot 768-token response budget. The checks ran in an isolated, read-only sandbox. Time starts at submission and ends after the checks finish. Model startup is excluded. This is a single-turn patch benchmark, without an autonomous agent loop.

Chat and coding used greedy decoding, seed 42 and thinking disabled. Fresh prose used a 320-token output cap. The short edit used a 272-token input and a 128-token completion. The target and drafter ran entirely on the CPU.

## UD-IQ4_XS

| CPU configuration | Chat output tok/s | Chat seconds | Exact | Chat draft acceptance | First edit, s | Repeated edit, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Speculation off | 34.17 | 10.07 | 12/12 | — | 6.06 | 34.26 |
| K=8 | 34.36 | 10.02 | 12/12 | — | 6.04 | 57.24 |
| DFlash2 depth 3 | 20.45 | 16.40 | 12/12 | 155/489 | 5.55 | 42.46 |
| DFlash2 depth 5 | 15.32 | 21.59 | 12/12 | 148/847 | 5.11 | 48.70 |

Chat values use one fresh prose request per arm. Each edit column reports the median across available starts.

| Configuration | Parser passed, median s | Two-module change passed, median s | Refactor passed, median s |
|---|---:|---:|---:|
| Speculation off | 1/1, 6.20 | 0/1, — | 1/1, 4.54 |
| K=8 | 3/3, 6.23 | 0/3, — | 3/3, 4.62 |
| DFlash2 depth 3 | 3/3, 7.51 | 3/3, 5.36 | 3/3, 5.13 |
| DFlash2 depth 5 | 1/1, 7.07 | 0/1, — | 1/1, 5.45 |

Against the plain control, the following pairs give chat-text and fixed 64-token output parity, respectively. K=8 (match/match), DFlash2 depth 3 (differs/match), DFlash2 depth 5 (differs/match).

## UD-Q5_K_M

| CPU configuration | Chat output tok/s | Chat seconds | Exact | Chat draft acceptance | First edit, s | Repeated edit, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Speculation off | 18.62 | 27.89 | 12/12 | — | 7.10 | 31.06 |
| K=8 | 24.08 | 15.58 | 12/12 | — | 7.27 | 56.07 |
| DFlash2 depth 3 | 15.23 | 19.49 | 12/12 | 133/423 | 8.18 | 39.67 |

Chat values use one fresh prose request per arm. Each edit column reports the median across available starts.

| Configuration | Parser passed, median s | Two-module change passed, median s | Refactor passed, median s |
|---|---:|---:|---:|
| Speculation off | 1/1, 9.04 | 0/1, — | 1/1, 5.76 |
| K=8 | 1/1, 8.97 | 0/1, — | 1/1, 5.88 |
| DFlash2 depth 3 | 1/1, 9.72 | 1/1, 7.66 | 1/1, 6.17 |

Against the plain control, the following pairs give chat-text and fixed 64-token output parity, respectively. K=8 (match/match), DFlash2 depth 3 (differs/match).

## Long-context repository retrieval

Each request includes real source excerpts and three manifest records, with different fields requested on the first and second turns. The context window reserves space for output. Fresh latency measures the first visible answer. The follow-up also checks the other three values.

| IQ4 mode | Input tokens before template | Fresh first token, s | Cached first token, s | Exact (fresh / follow-up) |
|---|---:|---:|---:|---|
| DFlash2 depth 3 | 7669 | 77.71 | 0.52 | True / True |
| K=8 | 7669 | 76.03 | 0.51 | True / True |
| DFlash2 depth 3 | 32251 | 446.10 | 0.60 | True / True |
| K=8 | 32251 | 436.90 | 0.56 | True / True |

Maximum sampled CPU temperature was 72.2 °C. Minimum system MemAvailable was 36.43 GiB (including reclaimable file pages). The benchmark cgroup recorded 0 OOM kills during sampled launches.

## Memory and storage at 8K

Peak process RSS includes file-backed weights. Linux counts reclaimable file cache in system MemAvailable. The storage column is the maximum sampled kernel read_bytes for one server process, including startup. Filesystem cache was left in its natural state between launches. Storage observations are partial for some early IQ4 runs.

| Target | CPU mode | Peak sampled server RSS, GiB | Lowest system MemAvailable, GiB | Peak sampled server swap, MiB | Largest storage read per process, GiB |
|---|---|---:|---:|---:|---:|
| IQ | Off | 30.82 | 37.50 | 0.0 | 0.00 |
| IQ | K=8 | 31.10 | 37.36 | 0.0 | 0.00 |
| IQ | DFlash2 depth 3 | 31.42 | 37.30 | 0.0 | 0.00 |
| IQ | DFlash2 depth 5 | 31.66 | 37.10 | 0.0 | 0.00 |
| Q5 | Off | 39.86 | 38.54 | 109.1 | 91.72 |
| Q5 | K=8 | 39.85 | 38.60 | 0.0 | 25.54 |
| Q5 | DFlash2 depth 3 | 40.33 | 38.54 | 0.0 | 6.96 |

## Fresh chat prompt and output lengths

| Target | CPU mode | Input tokens processed | Input tok/s | First visible token, s | Output tokens |
|---|---|---:|---:|---:|---:|
| IQ | Off | 62 | 84.64 | 0.74 | 320 |
| IQ | K=8 | 62 | 85.27 | 0.73 | 320 |
| IQ | DFlash2 depth 3 | 62 | 78.08 | 0.80 | 320 |
| IQ | DFlash2 depth 5 | 62 | 81.83 | 0.76 | 320 |
| Q5 | Off | 62 | 5.77 | 10.75 | 320 |
| Q5 | K=8 | 62 | 26.60 | 2.34 | 320 |
| Q5 | DFlash2 depth 3 | 62 | 39.64 | 1.57 | 274 |

The two short editing tests and the held-out fixtures have different scoring. The 128-token edit compares a bounded completion. Each reported held-out success requires a full replacement for each source file and passing hidden assertions.

The drafter and target GGUFs have byte-identical token tables, token types and merge tables. Both use EOS ID 248046 and padding ID 248044. Their pre-tokenizer labels differ (qwen35 for the drafter, qwen4 for the target). The drafter declares mask token 248077. The target handles the input text.

IQ DFlash2 depth 3 prose first differed from the plain control at character 97. The local excerpts were “ff member work there all morning, p” (plain) and “ff member stationed there all morni” (draft).

IQ DFlash2 depth 5 prose first differed from the plain control at character 68. The local excerpts were “trance.** Have your first staff mem” (plain) and “trance.** Staff member A stays at t” (draft).

Q5 DFlash2 depth 3 prose first differed from the plain control at character 6. The local excerpts were “1. **Designate one staff membe” (plain) and “1. **Sort and shelve — Staff M” (draft).

## Q5 weight-cache control

After the Q5 coding rounds, each configuration got its own fresh server and two identical prose requests with prompt caching disabled. Storage reads use per-request Linux process counters. The 320-token output cap matched the earlier prose test. File-backed weights could remain in the Linux page cache between launches and calls. A repeated request can also warm n-gram drafting state.

| CPU mode | Request | Input tokens processed | Cached prompt tokens | First visible token, s | Output tok/s | Process storage reads, MiB |
|---|---:|---:|---:|---:|---:|---:|
| Off | 1 | 62 | 0 | 0.86 | 30.41 | 54.52 |
| Off | 2 | 62 | 0 | 0.86 | 31.60 | 0.00 |
| K=8 | 1 | 62 | 0 | 0.94 | 29.10 | 218.76 |
| K=8 | 2 | 62 | 0 | 0.91 | 28.61 | 389.69 |
| DFlash2 depth 3 | 1 | 62 | 0 | 0.93 | 19.78 | 156.45 |
| DFlash2 depth 3 | 2 | 62 | 0 | 1.00 | 19.92 | 0.01 |

## Reproducibility

Fixture repository commit was `d1e30ae9af114d8b82996858fecef2a425fe5696`. Within the experiment directory, each run retained its launch arguments, prompts or test fixtures, model output, checks, timings and memory samples. The chat quality screen used the same 12 exact answers, multi-turn marker and three Python inputs on each model.

| Verified item | SHA-256 |
|---|---|
| Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf | `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` |
| Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| dflash2-Qwen4-35B-A3B-Q8_0.gguf | `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a` |
| llama-server | `433c30f3758fd882fe0090c9265d2fee2cf195bdda4ee06c185120ec2ba490b5` |
| libllama.so.1 | `647a6d92738129fdfaf67d688e01b035c59fcab97fc4feeace9339fc3fb384df` |
| libllama-common.so.1 | `df14f0a231ff1c8d2e47e9ca807eb695b7d2ebc85540ebbf3109bdfcffa6c884` |
| libggml-cpu.so.1 | `abc971f96ce5c78add0eb4f58514d93feba6fb98b645696fc991262eb91eb480` |
