#!/usr/bin/env bash
# H HexEngine lab, V1 pinned b12973 tree, N private working folder, Q4_MODEL first XL shard.
set -euo pipefail
b="$V1/build/bin"
mkdir -p "$N/ts"
bash "$H/scripts/isolated-run.sh" "$N/build-logits" 3 1 45 taskset -c 0 c++ -O2 -Wall -std=c++17 -DX2_PARTITION -rdynamic \
    -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" accelerators/multi-host.cpp \
    -L"$b" -Wl,-rpath,"$b" -lllama -lggml-base -lggml -o "$N/ts/logits"
for batch in 6 2; do for decode in 6 2;do
 opts=()
 if [[ $batch == 2 ]];then opts+=(X2_TWO_BATCH=1);fi
 if [[ $decode == 2 ]];then opts+=(X2_TWO_DECODE=1);fi
 d="$N/cpu-logits-$batch-$decode"
 bash "$H/scripts/isolated-run.sh" "$d" 29 1 150 taskset -c 6-11 uclampset -m 0 -M 380 \
    env LD_LIBRARY_PATH="$b" X2_OBSERVER_CONTROL=1 X2_LOGIT_DIR="$d" X2_PAIRED=1 DEPTH=4 STEPS=5 "${opts[@]}" "$N/ts/logits" "$Q4_MODEL" 4
done;done
run_case() {
    local label=$1 batch=$2 count=$3 steps=$4 lib=$5
    shift 5
    local opts=()
    if [[ $batch == 2 ]];then opts+=(X2_TWO_BATCH=1);fi
    bash "$H/scripts/isolated-run.sh" "$N/$label" 29 1 150 taskset -c 6-11 uclampset -m 0 -M 380 \
        env LD_LIBRARY_PATH="$lib" X2_OBSERVER_CONTROL=1 X2_PAIRED=1 DEPTH=4 STEPS="$steps" \
        "${opts[@]}" "$@" "$N/ts/logits" "$Q4_MODEL" "$count"
}
mod="$N/rows-module"
bash "$H/scripts/isolated-run.sh" "$N/rows-build" 3 1 60 taskset -c 0 env V1="$V1" python3 accelerators/beta-control.py "$mod"
for batch in 6 2; do
    run_case "fingerprint-$batch" "$batch" 1 1 "$b" X2_FINGERPRINT=1
    run_case "original-$batch" "$batch" 1 1 "$mod" X2_BETA_ALL=1
    run_case "beta-$batch" "$batch" 1 1 "$mod" X2_FINGERPRINT=1 X2_BETA_GENERIC=1
    run_case "beta2-$batch" "$batch" 1 1 "$mod" X2_FINGERPRINT=1 X2_BETA_GENERIC=1 X2_BETA_ALL=1
    run_case "rows-$batch" "$batch" 1 1 "$mod" X2_FINGERPRINT=1 X2_SINGLE_ROW=1 X2_BETA_ALL=1
    run_case "generic-logits-$batch-6" "$batch" 4 5 "$mod" X2_LOGIT_DIR="$N/generic-logits-$batch-6" X2_BETA_GENERIC=1 X2_BETA_ALL=1
    run_case "nrc-logits-$batch-6" "$batch" 4 5 "$mod" X2_LOGIT_DIR="$N/nrc-logits-$batch-6" X2_SINGLE_ROW=1 X2_BETA_ALL=1
done
run_case rows-comparison 2 4 5 "$mod" X2_BETA_ALL=1 X2_COMPARE_ROWS=1
