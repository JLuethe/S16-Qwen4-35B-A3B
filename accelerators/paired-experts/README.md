# Paired gate/up CPU experiment

These tests use the original Qwen4-35B-A3B UD-IQ4_XS shards on the 48 GB Snapdragon X2-90 A16. The model routes one token to eight of 256 experts. In each selected expert, two independent 2,048-by-512 projections receive the same input. The paired CPU graph quantizes that input to Q8_K once. Its NEON dot-product kernel loads each 32-value activation group once, applies both IQ4_XS lookup tables and scales, and returns separate FP32 gate and up rows.

## Reproduce

Build the b13056 CPU document runtime and retain the same `AI_ROOT`. The coding tests use Python, Bubblewrap and util-linux. Run the commands from the guide root on USB power with the lid open. Pick a new output directory. The programs use private ports and run one server at a time. [CPU setup](../x2-kernels/PROMPT-PATHS.md#run-the-cpu-document-profile)

```bash
out="$AI_ROOT/overnight-trial"
suite=accelerators/paired-experts
PAIR_ROUNDS=5 "$suite/run-screen" "$out/independent"
PAIR_VARIANT=prefetch PAIR_ROUNDS=6 "$suite/run-screen" "$out/prefetch"
PAIR_VARIANT=native PAIR_ROUNDS=6 "$suite/run-screen" "$out/native"
PAIR_VARIANT=merged PAIR_ROUNDS=6 "$suite/run-screen" "$out/merged"
"$suite/run-edits" "$out/qualified-edits"
python "$suite/choose.py" "$out/qualified-edits" > "$out/choice.json"

```

Each microbenchmark start loads real weights for one layer. A 12-worker pinned pool runs both the two-node stock GGML graph and the paired graph. The test compares both outputs for every row on 112 changing activation and expert selections. A second set of passes times each arm separately, rotating through all expert IDs. Each pass has 16 warm-up calls and 256 measured calls. The timer includes graph execution and synchronization. One-time loading, graph planning, and any rearrangement of weights occur before it. Pass order alternates between independent starts.

The `dual` variant computes both rows with Arm NEON dot products. `prefetch` adds software prefetches. `native` uses two stock ggml row dots with one shared input pack. `merged` lays out each expert's unchanged gate rows followed by its up rows and uses one stock GGML matrix operation. This last comparison measures the potential of changing the weight layout.

The coding comparison alternates K=8 and speculation off on fresh servers with warm filesystem cache. Each handles one checked task and an exact repeat. The ledger task spans three source files. A failure gets one repair attempt with the sandbox's diagnostic. Request time runs through the last model response. Time to a passing answer also includes executing the checks. Configurations are ranked by checked completions, first-attempt passes and then the sum of median passing times for the six case/repeat combinations.

The endurance test keeps one process resident. Each pair consists of a previously unseen prompt variant and its exact repeat. It rotates the parser delimiter, the pricing divisor, the ledger cutoff and public identifiers. Variants reuse task families. A fixed parser request is primed and measured every ten minutes and at the end. The model uses greedy decoding, seed 42, thinking disabled and explicit prompt-cache reuse disabled. The harness records draft counters from the server and samples maximum CPU-sensor temperature, process RSS, available system memory and external USB power every three seconds.

## Run the merged layout in the complete model

The separate b13056 build preserves Qwen4's SwiGLU gate-times-up activation when the loader supplies both projections as views of one merged tensor. In the pinned original code, the SwiGLU branch tests for a separate gate tensor. That pointer is empty with physically merged weights. The Qwen4-specific patch also retains the original per-layer clamping logic.

The converter combines the 40 main layers. For each of the 256 experts it copies its 512 gate rows followed by its 512 up rows, preserving the IQ4_XS blocks. It compares every copied payload against its source, including the untouched tensors and the Engram table. It updates both split headers and writes separate model files under the install root. Allow approximately 30 GiB for the two new shards. The original files remain available for paired comparisons.

After the kernel and drafting screens, run the following before the endurance command. The diagnostic stage needs the separate [CPU profiler build](../coding-profile/README.md#reproduce). The layout trials use K=8 in both arms and six fresh starts per case and layout. The three cases run as a block for each layout. The first layout alternates by round, and the case order rotates. The harness reads uncached model pages before each timed layout case, records both shards’ measured page residency, and counts server storage reads and major faults during each request.

```bash
./accelerators/coding-profile/build-profiler
"$suite/prepare-merged"
python "$suite/layout-check.py" "$out/layout-check"
"$suite/run-layout-edits" "$out/layout-edits"
python "$suite/choose-layout.py" "$out/layout-edits" "$out/layout-check/check.json" > "$out/layout-choice.json"
```

Run the selected configuration for 66 minutes, then export the measurements.

```bash
layout=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$out/layout-choice.json")
flags=()
if [[ $layout == merged ]]; then flags=(--merged); fi
export X2_NGRAM_K=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$out/choice.json")
python "$suite/coding.py" "$out/sustained" --minutes 66 "${flags[@]}"
"$suite/post-check" "$out"
python "$suite/report.py" "$out" "$out/report"
# Optional figure, using a Python environment with matplotlib.
python "$suite/plot.py" "$out/report"
```

Pass `--merged` to the endurance command only if `layout-choice.json` selects it. The selection requires matching greedy token IDs on all three fixed prompts, at least as many checked and first-attempt passes, a median paired request-time improvement of at least 2% across the six case/repeat categories, and at most a 2% regression on any first presentation. The trace build checks CPU dispatch on the merged expert weights in all 40 layers. All timed requests use release libraries.

The CPU launcher sets 12 generation and batch workers on logical CPUs 6–17 with strict affinity. The configuration JSON field `cpus` records the affinity of the server’s main thread. During the endurance run Linux showed a thread pinned individually to each CPU from 6 through 17.

Generation speed follows the llama.cpp timer. The first output token comes from prompt processing, so each attempt contributes its remaining output tokens and its measured decode time. For an edit that needs a repair, the report sums those counts and times across both attempts. The request tables include the decode steps, milliseconds, number of attempts and finish reasons so readers can recompute throughput and identify output limits.

The layout decision also checks the same timing thresholds on pairs where each server read at most 64 MiB during the request. At least three such matched pairs per case and request type are required for promotion. The quoted end-to-end timings retain all qualified runs, including page faults.

To launch the experimental model manually using the same single-slot CPU settings, select both the patched runtime and its matching shard. The first shard locates the second in the same directory.

```bash
X2_CPU_BIN="$AI_ROOT/paired-layout/bin" \
X2_MODEL="$AI_ROOT/paired-layout/model/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
PORT=8080 ./accelerators/x2-kernels/run-sme-document
```

## Does JSON output mode improve checked edits?

Run the six-prompt comparison after the main benchmark. It uses fresh instances of the selected stock build with K=8. Three variants had failures during endurance, and three were reserved for this comparison. Each prompt runs twice per arm in opposite order. The only request change is `response_format={"type":"json_object"}` on both initial and repair attempts. The checks validate the returned file paths, run the generated Python, and exercise the same behavior in each arm.

```bash
python accelerators/paired-experts/format-check.py "$out/format"
```
