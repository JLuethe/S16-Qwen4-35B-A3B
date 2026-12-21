#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
model=${2:?Qwen4 UD-Q4_K_XL first shard}
[[ $d = /* && -f $model ]]
mkdir "$d" "$d/scores"
b="$V1/build/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" "$2" 1 120 "${@:3}"; }
build(){ run "$1" 2 taskset -c 0 uclampset -m 0 -M 380 "${@:2}"; }
build backend env V1="$V1" python3 split-backend.py "$d" --profile
build host-build c++ -std=c++17 -O2 -Wall -Werror -rdynamic -DX2_PARTITION -DX2_PROFILE \
    -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" multi-host.cpp \
    -L"$b" -Wl,-rpath,"$b" -lllama -lggml-base -lggml -o "$d/host"
run profile 29 taskset -c 6-11 uclampset -m 0 -M 380 env ${X2_REVERSE:+X2_REVERSE=1} LD_LIBRARY_PATH="$d:$b" \
    X2_OBSERVER_CONTROL=1 X2_LOGIT_DIR="$d/scores" X2_PAIRED=1 DEPTH=4 STEPS=5 "$d/host" "$model" 4
test "$(grep -c '^wall ' "$d/profile/out")" = 16
