#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
: "${H:?}" "${V1:?}" "${LAB_LIB:?}" "${Q4_MODEL:?}" "${RPC:?}"
d="$H/local/split"
test "$(sha256sum "$LAB_LIB/libggml-hexagon.so" | cut -d' ' -f1)" = 91efbce4925812924cd9b612b11e65a8fc55b70adbb45af076e89e61607dd408
run() { python3 "$H/scripts/guard.py" --stop-c 75 --seconds 300 --growth-gib 1 -- "$@"; }
if [[ $1 == build ]]; then
    mkdir "$d"
    run taskset -c 0 python3 accelerators/split-backend.py "$d"
fi
if [[ $1 == build || $1 == host ]]; then
    test ! -e "$d/host"
    run taskset -c 0 c++ -O2 -Wall -std=c++17 -DX2_RELEASE_WORKER -I"$V1/llama.cpp/ggml/src" -I"$LAB_LIB/../include" accelerators/async-tail.cpp \
      -L"$LAB_LIB" -Wl,-rpath,"$LAB_LIB" -lggml -lggml-base -lggml-cpu -o "$d/worker"
    run taskset -c 0 c++ -O2 -Wall -std=c++17 -DX2_PARTITION -rdynamic -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" \
      accelerators/live-tail.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/host"
    LD_LIBRARY_PATH="$d" ldd "$d/host" | grep -F "$d/libggml-cpu.so.1"
    exit
fi
[[ $1 == 1 || $1 == 4 ]]
if [[ $1 == 4 ]]; then test -e "$d/1.ok"; fi
test ! -e "$d/$1.err"
test "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -gt 16777216
run env X2_PARTITION=1 python3 accelerators/live-tail.py "$1" >"$d/$1.log" 2>"$d/$1.err" || { tail -12 "$d/$1.err"; exit 1; }
grep -q '^worker registry released' "$d/$1.err"
test "$(grep -c '^worker_us' "$d/$1.err")" -eq "$1"
test "$(grep -c '^partition .*cpu=12 npu=4 untouched=49152 prefix_exact=1' "$d/$1.err")" -eq "$1"
test "$(wc -l <"$d/$1.log")" -eq "$((2*$1))"
python3 accelerators/split-report.py "$d" --count "$1" --verify >"$d/$1.json"
touch "$d/$1.ok"
tail -1 "$d/$1.err"
