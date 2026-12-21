#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
test "$(sha256sum "$LAB_LIB/libggml-hexagon.so" | cut -d' ' -f1)" = 91efbce4925812924cd9b612b11e65a8fc55b70adbb45af076e89e61607dd408
d="$H/local/multi"
run(){ bash "$O/probe-guard.sh" taskset -c 2 "$@"; }
if [[ $1 == build ]];then
    run c++ -O2 -Wall -std=c++17 -I"$V1/llama.cpp/ggml/src" -I"$LAB_LIB/../include" accelerators/rpc-latency.cpp \
        -L"$LAB_LIB" -Wl,-rpath,"$LAB_LIB" -lggml -lggml-base -lggml-cpu -ldl -o "$d/query"
    exit
fi
[[ $1 == 1 || $1 == 50 ]]
test ! -e "$d/query-$1.err"
run env LD_LIBRARY_PATH="$LAB_LIB:$RPC" ADSP_LIBRARY_PATH="$LAB_LIB" "$d/query" "$1" >"$d/query-$1.csv" 2>"$d/query-$1.err" || { tail -6 "$d/query-$1.err";exit 1; }
grep '^worker registry released' "$d/query-$1.err"
test "$(wc -l <"$d/query-$1.csv")" -eq $(($1+1))
tail -1 "$d/query-$1.err"
tail -1 "$d/query-$1.csv"
