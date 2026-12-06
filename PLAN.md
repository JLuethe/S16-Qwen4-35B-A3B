# Original test plan for Qwen4 on the Zenbook A16

Run Qwen4-35B-A3B locally on the Snapdragon X2 Elite Extreme CPU, keep the lookup table in physical RAM, and measure how quickly the laptop processes prompts and generates replies. The first milestone is a private chat server that works offline after the initial downloads. The second is a repeatable benchmark that justifies each tuning change.

This document records the original experiment design. The [installation guide](README.md) and [measured results](RESULTS.md) describe the tested service and its daily settings.

These are proposed commands for Bash on Omarchy. Run the numbered steps in order in the same terminal. The model, build, and benchmark outputs live outside this Git repository.

## 1. Check resources and tools

Plug in the charger for the build and performance comparisons. This A16 has 46.5 GiB of Linux-visible RAM. The two model files total 33.75 GiB, including 10.73 GiB for the lookup table. Context, compute buffers, services, and desktop apps need additional memory. About 40 GiB available is a useful initial target. Check again after the build. Allow roughly 45 GiB of free disk for the download and build.

```bash
free -h
df -h "$HOME"
swapon --show
lscpu -e=CPU,ONLINE,MAXMHZ
powerprofilesctl get
for tool in git cmake ninja c++ curl jq taskset systemd-run; do command -v "$tool"; done
```

If build tools are missing, install the dependencies with `sudo pacman -S --needed base-devel cmake ninja git curl jq`.

## 2. Build a reproducible CPU runtime

Start with upstream tag `b12973`, which supports Qwen4. Use native ARM instructions and enable KleidiAI. Record the commit so a later comparison can use the same baseline. The six build workers below control compilation only. [Pinned release](https://github.com/ggml-org/llama.cpp/releases/tag/b12973) · [ARM build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

```bash
AI_ROOT="$HOME/local-ai/qwen4-cpu"
SRC="$AI_ROOT/llama.cpp"
BIN="$SRC/build/bin/llama-server"
WEIGHTS="$AI_ROOT/models/UD-Q4_K_XL"
RESULTS="$AI_ROOT/results"
mkdir -p "$WEIGHTS" "$RESULTS"

git clone --depth 1 --branch b12973 https://github.com/ggml-org/llama.cpp.git "$SRC"
git -C "$SRC" rev-parse HEAD | tee "$RESULTS/baseline-commit.txt"
cmake -S "$SRC" -B "$SRC/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CPU_KLEIDIAI=ON \
  -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF -DGGML_CUDA=OFF
cmake --build "$SRC/build" --target llama-server --parallel 6
"$BIN" --version
"$BIN" --help | grep -A4 -E -- '--lazy-mode|--load-mode|--no-repack'
```

## 3. Download and verify the two model shards

The pinned Unsloth revision supplies both the main weights and the separate per-layer embedding table. Give the server the first file and it discovers the second by name. The curl commands support resuming an interrupted download. Proceed after both checksums print `OK`. [Model files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL)

```bash
REV=85a51187d937d87d799be9a10fa30732ee31432c
BASE_URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV/UD-Q4_K_XL"
MAIN=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
TABLE=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf

for shard in "$MAIN" "$TABLE"; do
  curl --fail --location --retry 4 --continue-at - \
    --output "$WEIGHTS/$shard" "$BASE_URL/$shard" || break
done
(cd "$WEIGHTS" && sha256sum --check <<SUMS
c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8  $MAIN
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  $TABLE
SUMS
)
```

## 4. Launch the baseline

Start with cores 6–17, the twelve highest-frequency cores on this laptop. Use 12 threads for both generation and prompt processing, one conversation slot, a 2,048-token context, and disabled weight repacking. These settings give a useful comparison with published A16 measurements. Keep the power profile constant and record it. [A16 benchmark recipe](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

The service runs as your user and listens on loopback. Its 40 GiB lock allowance permits the process to pin the model. `--lazy-mode off` disables on-demand reads of embedding rows. `--load-mode mmap+mlock` requests residency under memory pressure. [Runtime option definitions](https://github.com/ggml-org/llama.cpp/blob/b12973/common/arg.cpp)

```bash
QWEN_EXTRA_ARGS=()
start_qwen() {
  local threads=${1:-12} batch_threads=${2:-12} context=${3:-2048} cores=${4:-6-17}
  sudo systemd-run --unit=qwen4-cpu --collect \
    --property="User=$(id -un)" --property="Group=$(id -gn)" \
    --property=LimitMEMLOCK=40G \
    /usr/bin/taskset -c "$cores" "$BIN" \
    --model "$WEIGHTS/$MAIN" --alias qwen4-cpu \
    --device none --n-gpu-layers 0 --lazy-mode off --load-mode mmap+mlock \
    --threads "$threads" --threads-batch "$batch_threads" --no-repack \
    --ctx-size "$context" --parallel 1 --host 127.0.0.1 --port 8080 "${QWEN_EXTRA_ARGS[@]}"
}
free -h
start_qwen
journalctl -u qwen4-cpu -f
```

When the server is listening, leave the log viewer with Ctrl+C and check `curl -fsS http://127.0.0.1:8080/health`. If startup fails, inspect `journalctl -b -u qwen4-cpu -n 100` for a shard error, memory allocation failure, lock failure, or port conflict.

## 5. Prove the table is locked and chat works

Check the second shard's mapping directly. The expected result is about **10.7 GiB resident and 10.7 GiB locked**. CPU affinity should show `6-17`. A small rounding difference is normal. A much smaller result calls for checking lock warnings and available RAM before benchmarking.

```bash
PID=$(systemctl show qwen4-cpu --property=MainPID --value)
grep -E 'VmRSS|VmLck|VmSwap|Cpus_allowed_list' "/proc/$PID/status"
sudo awk -v shard="$TABLE" '
  /^[0-9a-f]+-[0-9a-f]+ / { table = index($0, shard) > 0 }
  table && /^Rss:/    { rss += $2 }
  table && /^Locked:/ { locked += $2 }
  END { printf "Table resident %.2f GiB, locked %.2f GiB\n", rss/1048576, locked/1048576 }
' "/proc/$PID/smaps"
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-cpu","messages":[{"role":"user","content":"What is 27 times 14? Give just the answer."}],"temperature":0,"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}' |
  jq -e '.choices[0].message.content'
```

Expect **378**. Then open `http://127.0.0.1:8080` in the browser for an interactive chat, or use the API above for a task you actually care about. Keep one such prompt and its expected result for later correctness checks.

## 6. Establish a measured baseline

Warm up once, then save three measured replies. Use the same prompt, seed, output cap, build, and power profile for each comparison. The repeated sample text gives a longer input than the arithmetic smoke test. Record input speed, output speed, and the actual token counts. Check that the full prompt was evaluated on each measured run.

```bash
bench_qwen() {
  local label=$1
  local prompt
  prompt=$(printf 'The test laptop has 48 GB of shared memory and twelve prime CPU cores. %.0s' {1..18})
  jq -n --arg p "$prompt Explain the tradeoffs of using these cores for inference." \
    '{prompt:$p,n_predict:128,temperature:0,seed:42,cache_prompt:false}' \
    > "$RESULTS/$label-request.json"
  powerprofilesctl get > "$RESULTS/$label-power.txt"
  for run in warmup 1 2 3; do
    curl -fsS http://127.0.0.1:8080/completion \
      -H 'Content-Type: application/json' -d @"$RESULTS/$label-request.json" \
      -o "$RESULTS/$label-$run.json" || return 1
  done
  jq -s '{
    prompt_counts: map(.timings.prompt_n),
    generated_counts: map(.timings.predicted_n),
    median_prompt_tok_s: (map(.timings.prompt_per_second) | sort | .[1]),
    median_reply_tok_s: (map(.timings.predicted_per_second) | sort | .[1])
  }' "$RESULTS/$label-"{1,2,3}.json
}
bench_qwen baseline
```

The published A16 result of roughly **24 to 31 generated tokens/s** compares two builds on a short reasoning test. It is a reference for the scale of performance. The **184 tokens/s** result uses a hybrid CPU/NPU path to process a prompt. Our own baseline and workload determine whether a change helps. [CPU measurements](https://github.com/ggml-org/llama.cpp/pull/33873) · [Hybrid measurements](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

## 7. Improve one variable at a time

Before each new launch, stop the current instance with `sudo systemctl stop qwen4-cpu`. Wait for the new server to become healthy, then run the smoke test, table residency check, and benchmark again. Give each result a unique label. Keeping the previous configuration makes rollback a single restart.

| Order | Experiment | Decision |
|---|---|---|
| 1 | Run `start_qwen 8 12 2048 6-17`, then `bench_qwen threads8`. Compare with the 12-thread baseline. | Prefer the better median reply speed. If the difference is within run-to-run variation, repeat the test. |
| 2 | With the winning generation count, compare 8 and 12 prompt threads. | Prefer the faster prompt processing on representative inputs. |
| 3 | Keep the winning thread settings and try 4,096 context, then 8,192 if useful. Use a long prompt that exercises the extra context. | Pick the smallest context that handles your normal conversation. Check available RAM, table locking, and responsiveness after each increase. |
| 4 | Compare balanced and power-saver on AC with the same settings. Record the original profile with `powerprofilesctl get`, change it with `powerprofilesctl set PROFILE`, and restore the original afterward. | Use a sustained run to compare throughput, temperature and fan noise. |
| 5 | Only after the baseline is repeatable, compare upstream CPU changes for BF16 dot products, MoE integer math and sparse attention. Build each candidate in a separate worktree, record its commit and compiler flags, and point `BIN` at its server for the trial. | Retain a candidate when it improves the target workload, preserves answer correctness and keeps the lookup table resident. |

For the build comparison, record whether each change has merged into the candidate revision. Compare the unmodified candidate with its patched version to isolate the effect. Check the same deterministic replies and a real chat or coding task after every change. [BF16 dot products](https://github.com/ggml-org/llama.cpp/pull/33837) · [MoE integer math](https://github.com/ggml-org/llama.cpp/pull/33872) · [Sparse attention](https://github.com/ggml-org/llama.cpp/pull/33873)

### Compare against the published A16 speed tests

Use the same quant, locked lookup table, context, core affinity and power profile across trials. Record the effective CPU frequency, peak temperature, observed prompt and output token counts, model revision, and build commit. The author's accepted runs used power-saver at about 2.61 GHz. Setting the profile alone does not guarantee that clock on this machine. [A16 results and settings](https://kareemai.com/en/lab/qwen4-35b-a3b.html)

| Test | Trials to compare | Published reference |
|---|---|---|
| Read a fresh prompt | Time full prompt evaluation on approximately 214 input tokens. Adjust the test prompt using the server's reported token count. Compare the baseline, then the BFDOT and i8mm CPU build changes. Also try the author's ARM target flags for C and C++ (`-march=armv8.6-a+i8mm+bf16+dotprod`) and flash attention on versus auto. | The author's optimization sequence already used Hexagon for dense projections at 101.48 tokens/s. The later 157.56 and 166.73 steps added CPU kernels on that path. The final 184.38 used asynchronous CPU/NPU execution. |
| Write an ordinary reply | Use a fixed reasoning prompt, greedy sampling and 64 output tokens. Save the baseline tokens and compare every candidate's token sequence. Measure plain generation, sparse-attention prefix bypass, then n-gram speculation at K=8. | The isolated CPU prefix-bypass test went from 24.34 to 30.69 tokens/s. The full lab recipe reported 32.06 plain and 32.11 with n-grams on its reasoning test. |
| Write a repetitive code edit | Use the same source snippet and edit instruction every time. Restart the server before the first request. Record that cold result, then repeat on the running server and save three warm results. Record prompt evaluation, reply generation and output equality separately. Compare plain, n-gram only and, on a build with confirmed Qwen4 multi-token prediction (MTP) support, MTP plus n-gram. | The author reports 38.61 cold and 55.9–57.7 warm with MTP plus n-gram. The published launch command specifies n-grams only. Confirm the matching MTP head, build, flags and workload before describing a run as a reproduction. |

For an n-gram trial, stop the existing server first. Leave the model loaded for all warm repetitions. Clear the extra options before the next plain trial.

```bash
sudo systemctl stop qwen4-cpu
QWEN_EXTRA_ARGS=(--spec-type ngram-mod --spec-ngram-mod-n-max 8)
start_qwen 12 12 2048 6-17
# After /health is ready, run the reasoning and code-edit trials above.
QWEN_EXTRA_ARGS=()
```

The author reports that CPU MTP depth 2 slowed ordinary generation in a separate trial. Benchmark each workload before choosing a default. The public recipe does not supply an exact prompt for every headline result or verify that its lookup table was locked. Preserve these distinctions when comparing scores. [Author's benchmark data](https://kareemai.com/static/lab-recipes.json) · [Isolated CPU prefix-bypass test](https://github.com/ggml-org/llama.cpp/pull/33873)

## 8. Validate the daily configuration

Run a 15-minute chat or coding session with the winning settings while plugged in. Check the beginning and end for memory pressure, table residency, and a sustained slowdown. Save the launch arguments, runtime commit, model revision, power profile and median speeds alongside the results. The final configuration should pass the arithmetic and real-task checks, keep both the API and desktop responsive, and retain the locked table throughout.

```bash
free -h
journalctl -b -u qwen4-cpu --no-pager | tail -50
sudo systemctl stop qwen4-cpu
free -h
```

Stopping the transient service releases the locked RAM. The verified weights remain available for the next local session.
