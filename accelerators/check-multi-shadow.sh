#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 45 taskset -c 0 uclampset -m 0 -M 380 "${@:2}"; }
for src in multi-host check-multi-shadow;do
    run "$src" c++ -std=c++17 -O2 -Wall -Werror -rdynamic -DX2_PARTITION \
        -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$src.cpp" \
        -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/$src.bin"
done
run cases "$d/check-multi-shadow.bin"
awk '$1=="shadow" {if ($2!=n%4 || $3!=$2 || $4!=int(n/4/2^$3)%2 || $5!=($3==3?32768:49152) || $6!=$5 || $7!=0.25 || $8!=1) exit 1; n++} END{if(n!=64) exit 1}' "$d/cases/out"
