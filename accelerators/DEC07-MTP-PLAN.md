# Test the December 7 Qwen4 weights and llama.cpp on Snapdragon X2

**First experiment.** Keep the original `UD-Q4_K_XL` target and lookup table, swap only the external Q8_0 MTP draft head, and repeat on both llama.cpp versions. This takes one new 1.87 GiB weight file. It answers whether the new head helps on the A16, whether it needs the new runtime, and how close either combination comes to the existing CPU configuration. Then test the updated built-in heads on both quantizations before drawing conclusions about everyday use.

The prior Q4_K_XL CPU run generated 32.62 tokens/s in ordinary chat with K=8 n-gram drafting, 19.80 with MTP alone, and 21.23 with both. The IQ4_XS K=8 profile reached 34.86 tokens/s in the prior chat harness. Unsloth found that the updated Q8_0 head improved acceptance at draft positions two and three on an NVIDIA B200. Snapdragon has a different cost per draft and verification, so measure both acceptance and elapsed time. [Local MTP results](RESEARCH-LEADS.md#cpu-multi-token-prediction-on-a-first-edit) · [CPU controls](FOLLOWUP-RESULTS.md) · [Publisher's experiment and weights](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/400b9113d44de8dfb8541a690aebbeaf8f597d3b/MTP/README.md)

The short CPU screen used ordinary mmap across all arms. The [IQ4_XS follow-up](mtp-dec07/IQ4-PLAN.md) uses the same load mode for a matched comparison.

## 1. Pin the inputs and hold the machine constant

| Input | Original | Candidate |
|---|---|---|
| llama.cpp, source build | [b12973, 59b71652](https://github.com/ggml-org/llama.cpp/tree/59b716523f1ba73be12a9f0f51eb4c072b7fa523) | [b13056, d7e1e799](https://github.com/ggml-org/llama.cpp/releases/tag/b13056), December 7 prerelease |
| Unsloth GGUF revision | [85a51187](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c) | [400b9113](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/400b9113d44de8dfb8541a690aebbeaf8f597d3b), from the [updated Qwen weights](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) |
| CPU build additions | ARM patches #33837, #33872, #33873 and local draft thread-pool patch | Same four patches in the same order. The three ARM patches, the draft-pool patch and the optional Hexagon handoff patch applied cleanly in a source-only check on b13056. The CPU build completed the [Q4_K_XL screen](mtp-dec07/Q4-RESULTS.md). Accelerator compatibility still needs runtime validation. |

Use separate source, build, library, model and result directories for each version. Record the full Git SHA, patch hashes, binary and loaded library hashes, compiler and CMake cache. The release is 83 commits ahead of the control. A speed difference between tags measures the whole release. Step 4 isolates the two MTP fixes. [Release comparison](https://github.com/ggml-org/llama.cpp/compare/b12973...b13056) · [Original build recipe](../prepare.sh) · [Draft-pool patch](research-leads-dec06/mtp-draft-threadpool.patch)

Download the external head first. The following commands are for the experiment, run from the project checkout. Keep the original models in place.

```bash
root="$HOME/local-ai/qwen4-cpu"
trial="$root/dec07-mtp-update"
repo=unsloth/Qwen4-35B-A3B-GGUF
rev=400b9113d44de8dfb8541a690aebbeaf8f597d3b
new="$trial/models/$rev"
headfile=MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
hf download "$repo" "$headfile" --revision "$rev" --local-dir "$new"
echo "09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6  $new/$headfile" | sha256sum -c -
```

For the built-in comparison in step 3, download updated shard 1 for each quant. Both releases and both quants have byte-identical lookup shards. Verify the old lookup and hard-link it into the corresponding new directory on the same filesystem. Use an ordinary copy if the directories are on different filesystems. An alternative for slow network connections is the publisher's pinned `graft_mtp.py` on an independent copy of each old first shard. It edits in place, so use a fresh inode and verify the result against the same hashes.

```bash
(
  set -eu
  for quant in UD-Q4_K_XL UD-IQ4_XS; do
    base="Qwen4-35B-A3B-$quant"
    first="$quant/$base-00001-of-00002.gguf"
    second="$quant/$base-00002-of-00002.gguf"
    case "$quant" in
      UD-Q4_K_XL) digest=df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6 ;;
      UD-IQ4_XS) digest=9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832 ;;
    esac
    hf download "$repo" "$first" --revision "$rev" --local-dir "$new"
    echo "$digest  $new/$first" | sha256sum -c -
    echo "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  $root/models/$second" | sha256sum -c -
    if [ ! -e "$new/$second" ]; then ln "$root/models/$second" "$new/$second"; fi
    cmp --silent "$root/models/$second" "$new/$second"
  done
)
```

Build both experimental CPU servers from their pinned source with the same flags as the tuned build. Use Release, Ninja, `GGML_NATIVE=OFF`, `GGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod`, `GGML_CPU_KLEIDIAI=ON` and OpenMP, Vulkan, OpenCL and CUDA off. Point `LD_LIBRARY_PATH` at each build's own `build/bin`. Verify the resolved paths in the running process map. The old MTP run needed a dedicated draft pool to avoid a timeout under strict affinity. Check the draft workers' CPU masks and run a short completion on both builds before timing.

Use AC power, Power Saver, core range 6–17, 12 target and batch threads, utilization clamp 560/1024, 8,192 context, one slot, eager `mmap+mlock`, a 40 GiB memlock allowance and no repacking. Use the same kernel, Mesa, firmware, prompt cache size (explicitly 512 MiB in the primary matrix), flash-attention setting (auto), and server alias in each arm. Record resolved backend/settings from logs. Begin below 55 °C and pause on loss of AC or at 85 °C. Run one model server at a time. [Working target launch arguments](followup-dec06/D2/launch.json)

## 2. Run the smallest informative CPU matrix

Keep the original Q4_K_XL target in all four cells below. Start with MTP only at draft depth 3, greedy sampling, seed 42 and thinking off. The old Q8_0 head's SHA-256 is `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`.

| CPU runtime | Original external Q8_0 head | Updated external Q8_0 head |
|---|---|---|
| b12973 + local patches | A. Reproduce the old behavior at depth 3 | B. Weight change alone |
| b13056 + same local patches | C. Runtime change alone | D. Combined update |

On **each runtime**, also run the same original target with speculation off and with the existing K=8-only configuration. Those two controls tell us whether ordinary CPU generation changed and whether enabling MTP actually saves time over the current choice. Record any unsupported combination or timeout explicitly. Confirm in the startup log that the requested external file was loaded and the draft backend is CPU.

Append these options to the matched CPU launch for the external-head cells. Set `head_path` to the old or updated file. For each built-in-head test in step 3, omit `-md "$head_path"`.

```bash
mtp=(--spec-type draft-mtp -md "$head_path" --spec-draft-n-max 3
     --spec-draft-threads 12 --spec-draft-threads-batch 12
     --spec-draft-cpu-range 6-17 --spec-draft-cpu-mask-batch 0x3ffc0
     --spec-draft-cpu-strict 1 --spec-draft-cpu-strict-batch 1)
```

Use `--spec-type ngram-mod --spec-ngram-mod-n-max 8` for the existing K=8 control. For speculation off, omit the speculative flags and confirm the effective mode. For the combined test use `--spec-type draft-mtp,ngram-mod` in place of `draft-mtp` and add `--spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 2`. Add a K=8-only arm with that same minimum when attributing the combined result.

## 3. Test what someone would actually install

1. On b13056 run original and updated **Q4_K_XL** shard sets with built-in MTP and no external file, first at depth 3. Include speculation-off and K=8-only runs with both releases. Compare updated built-in against the updated external head on the same target. Log the actual draft tensor precision and memory use. These two loading methods may use different quantizations.
2. Repeat that comparison on **IQ4_XS**, the everyday CPU choice, including the updated external Q8_0 head on the updated target. Compare each quant to its own matched baseline. Also rerun the old-runtime/original-IQ4_XS K=8 profile so the upgrade decision has a same-day reference.
3. On the most promising combination, sweep MTP depths **1, 2, 3** and test **4** only if depth 3 still improves elapsed time. Repeat the best depth with K=8 enabled. If a large head raises memory pressure or improves acceptance without improving speed, try **Q6_K**, then **Q4_K** at the same depth, against Q8_0 and the built-in head. Select by time to a correct answer.
4. Validate the winner under the settings people actually use. For the multi-document IQ4_XS CPU profile repeat ordinary `mmap` with `--cache-ram 1536` and measure three-document revisits. Retain the separate locked-table result. Changing prompt-cache capacity or the model load mode in the same comparison would obscure the cause.

## 4. Isolate the two llama.cpp fixes

Use the same updated Q8_0 head, original Q4_K_XL target, depth 3 and b13056 source for all four builds. Keep all local ARM and thread-pool changes identical. Build separate worktrees with **both fixes**, **full-width normalization only**, **single projection only**, and **neither**. Start with both and remove the applicable upstream diffs in reverse merge order. If a revert needs dependent code changes, record the diff and qualify the attribution. Compare the four builds on the identical token sequence, acceptance by position, timing and correctness. The normalization change can improve draft agreement. The single projection can reduce computation even at unchanged agreement. [Full-width hidden normalization, #33778](https://github.com/ggml-org/llama.cpp/commit/0a069810e605f3d5486bfea489164dba46647614) · [Single MTP projection, #33702](https://github.com/ggml-org/llama.cpp/commit/a105b192467c08611c1a00aec4f322bb947275ee)

## 5. Measure fresh work, repeated work and correctness separately

- **Fresh chat.** Restart the server before the library-staff prompt. Capture the first answer and its output tokens/s. The existing chat script sends the same prompt four times and reports the median of the last three. Extract the `first` entry across independent starts for the fresh result. Keep the subsequent three as a separate repeat metric.
- **Code edits.** Restart again before running the existing edit script. Report the first edit, the median of three repeats, and the renamed edit separately. Include a held-out open-ended coding prompt and a small, fixed set of prose and arithmetic prompts. Reusing a process can train the n-gram history even when request-level prompt caching is off.
- **Long input.** Measure 214-token prefill and 64-token decode, then first visible answer and end-to-end time on 214-, 2,048- and roughly 7,000-token retrieval requests. Save actual token counts. Check all nine identifiers. Also run the established 12 exact short answers, multi-turn recall and three Python cases. Compare greedy output tokens against speculation-off on the same runtime and quant. Inspect the first divergence and rerun before accepting an apparent win.
- **Speculation.** Save draft tokens proposed and accepted, acceptance at positions 1/2/3, and accepted draft tokens per verification step, with the denominator and any bonus token explicitly identified. If the server exposes only totals, label them as such. Use a separate instrumented run for per-position counts if necessary. For MTP + K=8 distinguish the proposer when the instrumentation permits it.
- **Fair timing.** Warm model pages consistently without training the measured workload. Alternate control/candidate order, screen each combination, then run finalists from at least three independent process starts in paired order. Report individual runs, medians and spread. Record visible first-token latency, total response time, output length, output tokens/s, minimum MemAvailable, peak RSS, swap activity, full lookup residency and peak temperature. Check unit memory events and store raw outputs and commands alongside summaries.

Example clients from the repo root, with `out` set to a new per-run directory. Restart the matched research server between the first two commands that issue inference. Use port 8080 and alias `qwen4-cpu`.

```bash
mkdir -p "$out"
python3 chat-speed.py "$out/chat.json"
# Restart the same configuration here for the first-edit measurement.
python3 edit-speed.py "$out/edit.json"
python3 benchmark.py "$out/benchmark.json" --repeats 3
python3 quality.py > "$out/quality.json"
python3 accelerators/time-first-token.py 214 2048 7000 > "$out/retrieval.jsonl"
```

For the final 15-minute soak use the actual research unit and PID. Select the verifier for the chosen quant's second-shard filename. On this laptop the follow-up harness accepts `TRIAL_TABLE_NAME`; the repo's original verifier assumes Q4_K_XL. Record page residency separately from locked memory for ordinary mmap. [Prior exact-answer reference](research-leads-dec06/cpu-reference-exact/exact-suite.json) · [Previous soak and residency evidence](research-leads-dec07/)

## 6. Additional experiments in priority order

| Priority | Experiment | Decision it supports |
|---|---|---|
| 1 | Rerun the updated Q4_K_XL **wide NPU prefill + CPU decode** profile with K=8, 512 MiB host prompt cache and `LLAMA_UNIFIED_CPU_DECODE=1`. Confirm 412 Q8_0 tensors and about 1,793 MiB on HTP0. Compare the best CPU MTP setting on/off with this placement only after correct K=8 output. | Can we retain the previous roughly 41 s first answer at 7k and improve the subsequent reply? Measure both phases and minimum RAM. |
| 2 | On IQ4_XS test the known-correct **70 Q8_0 tensors** first. Then separately try a supported mixed-quant placement in the updated Hexagon runtime. Keep host and DSP libraries matched to the build and verify dispatch and 12/12 answers. | Does the newer backend expand usable offload without reproducing the prior wrong-answer failure? [IQ4_XS placement results](FOLLOWUP-RESULTS.md) |
| 3 | Compare the previous and updated Vulkan builds on `gpu-dense` with the same Mesa/Turnip, placement and model. Log all `GGML_VK_*` settings and device selection. Screen flash attention auto/on/off, 214/64, then a 7k document if it improves. | Does the merged Vulkan attention change improve an actual Adreno workload? [Vulkan change #33267](https://github.com/ggml-org/llama.cpp/pull/33267) |
| 4 | Test lookup-table changes in separate experimental worktrees. For each patch, compare patched/unpatched with the same lazy setting, then compare against the normal eager configuration. Record load time, first answer, major page faults, table residency, recall and RAM. | Could a lower-memory configuration be worth a slower first response? [Hot lookup rows #33976](https://github.com/ggml-org/llama.cpp/pull/33976) · [Deferred PLE gather #34015](https://github.com/ggml-org/llama.cpp/pull/34015) |
| 5 | For the two CPU finalists, measure a fixed amount of generated output across a 15-minute session. If an external power meter or reliable platform counter is available, report joules per output token alongside temperature and sustained speed. Keep charge state and display load matched. | Does the faster setting stay faster once warm, and what does it cost in power on this laptop? |

## December 7 upstream follow-up

- **Before sustained runs, check SSD stability.** On this A16 both the NVMe endpoint and its root port reported 16.0 GT/s (Gen4) on December 7. The upstream Gen3 service was absent. Omarchy reproduced resets on the UX3607OA under simultaneous disk, CPU and Wi-Fi load. Prioritize the normal stability migration before long unattended builds or soaks. After it is applied, record the service status and confirm 8.0 GT/s using `/sys/bus/pci/devices/0005:01:00.0/current_link_speed`. Repeat the control after any system update so each comparison runs on the same software and link speed. [A16 NVMe fix and measurements](https://github.com/omacom/omarchy/pull/22132)
- **Optional CPU boost comparison after a kernel update.** This machine reported `7.3.6-29-omarchy` and CPU boost off. Once kernel 7.3.6-40 or later and the updated power-profile daemon are installed, compare Power Saver and Performance on the same boot using the winning CPU configuration. Keep the 560 utilization clamp, core range and thread count identical. Record the actual boost switch, clock frequencies under load, fresh chat, first edit, temperature and available power readings. Treat the result as a profile comparison. The upstream 12-thread OpenSSL result was +0.6% throughput at +1.7 W on an X1. [Snapdragon profile change](https://github.com/omacom/omarchy-pkgs/pull/5079)
- **Retain the existing NPU controls.** Wide placement produced 182.96 and 183.32 prompt tokens/s but changed the greedy output sequence and generated about 28.7 tokens/s. It passed 12/12 short checks and 9/9 document lookups. Compare correctness and first visible answer time against the narrow control. Treat Kobo's 184.38 result as a separate implementation pending reproducible code. [Local placement results](RESEARCH-LEADS.md#hexagon-q8_0-placement) · [Kobo's recipe](https://kareemai.com/en/lab/qwen4-35b-a3b.html)
- **Limit device-specific follow-ups.** Mesa #5113 targets Adreno X2-45. Keep the existing X2-90 Vulkan experiment. Hexagon #34016 merged after b13056 and corrects F16-to-F32 copies with partial rows. The upstream reproduction used Qwen4's vision projector on an SM8750. If testing image input later, compare the same 320×320 image on CPU and HTP before and after the fix. For text, revisit only if a trace shows the affected copy and shape. [Mesa X2-45 change](https://github.com/omacom/omarchy-pkgs/pull/5113) · [Hexagon correctness fix](https://github.com/ggml-org/llama.cpp/pull/34016)

## Decision rule

Propose a new daily default only if it passes correctness and the 15-minute soak without stalls or OOM, improves median fresh-chat output speed or time to a correct first edit by **at least 5%** over the matched current choice, and the gain exceeds observed run-to-run variation. Check that the other everyday workload and memory headroom remain acceptable. If only repeated edits, long prompts or document revisits improve, publish the winner for that workload, with its settings and tradeoff. If MTP accepts more tokens and still loses on elapsed time, retain K=8 for everyday use and publish the acceptance result separately.
