#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
: "${H:?}" "${V1:?}" "${LAB_LIB:?}" "${Q4_MODEL:?}" "${RPC:?}"
d="$H/local/live"
run() { python3 "$H/scripts/guard.py" --stop-c 75 --seconds 240 --growth-gib 1 -- "$@"; }
if [[ $1 == build ]]; then
    mkdir "$d"
    run taskset -c 0 c++ -O2 -Wall -std=c++17 -I"$LAB_LIB/../include" accelerators/async-tail.cpp \
      -L"$LAB_LIB" -Wl,-rpath,"$LAB_LIB" -lggml -lggml-base -lggml-cpu -o "$d/worker"
    run taskset -c 0 c++ -O2 -Wall -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" \
      accelerators/live-tail.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/host"
    exit
fi
[[ $1 == 1 || $1 == 4 ]]
if [[ $1 == 4 ]]; then test -e "$d/1.ok"; fi
test ! -e "$d/$1.err"
test "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -gt 36000000
run python3 accelerators/live-tail.py "$1" >"$d/$1.log" 2>"$d/$1.err" || { tail -12 "$d/$1.err"; exit 1; }
test "$(grep -c '^worker_us' "$d/$1.err")" -eq "$1"
test "$(wc -l <"$d/$1.log")" -eq "$((2*$1))"
touch "$d/$1.ok"
tail -1 "$d/$1.err"
