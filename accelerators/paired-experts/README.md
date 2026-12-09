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
X2_NGRAM_K=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$out/choice.json") \
  python "$suite/coding.py" "$out/sustained" --minutes 66
python "$suite/report.py" "$out" "$out/report"
```

Each microbenchmark start loads real weights for one layer. A 12-worker pinned pool runs both the two-node stock GGML graph and the paired graph. The test compares both outputs for every row on 112 changing activation and expert selections. A second set of passes times each arm separately, rotating through all expert IDs. Each pass has 16 warm-up calls and 256 measured calls. The timer includes graph execution and synchronization. One-time loading, graph planning, and any rearrangement of weights occur before it. Pass order alternates between independent starts.

The `dual` variant computes both rows with Arm NEON dot products. `prefetch` adds software prefetches. `native` uses two stock ggml row dots with one shared input pack. `merged` lays out each expert's unchanged gate rows followed by its up rows and uses one stock GGML matrix operation. This last comparison measures the potential of changing the weight layout.

The coding comparison alternates K=8 and speculation off on fresh servers with warm filesystem cache. Each handles one checked task and an exact repeat. The ledger task spans three source files. A failure gets one repair attempt with the sandbox's diagnostic. Request time runs through the last model response. Time to a passing answer also includes executing the checks. Configurations are ranked by checked completions, first-attempt passes and then the sum of median passing times for the six case/repeat combinations.

The endurance test keeps one process resident. Each pair consists of a previously unseen prompt variant and its exact repeat. It rotates the parser delimiter, the pricing divisor, the ledger cutoff and public identifiers. Variants reuse task families. A fixed parser request is primed and measured every ten minutes and at the end. The model uses greedy decoding, seed 42, thinking disabled and explicit prompt-cache reuse disabled. The harness records draft counters from the server and samples maximum CPU-sensor temperature, process RSS, available system memory and external USB power every three seconds.
