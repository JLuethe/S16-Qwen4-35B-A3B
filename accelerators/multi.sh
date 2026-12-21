#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d="${H:?}/local/multi"
run(){ python3 "$H/scripts/guard.py" --seconds 240 --stop-c 72 --growth-gib 1 -- "$@"; }
if [[ $1 == build ]]; then
    mkdir -p "$d"
    test "$(sha256sum "$LAB_LIB/libggml-hexagon.so" | cut -d' ' -f1)" = 91efbce4925812924cd9b612b11e65a8fc55b70adbb45af076e89e61607dd408
    if [[ ! -f $d/libggml-cpu.so.1 ]]; then run taskset -c 0 python3 accelerators/split-backend.py "$d"; fi
    run taskset -c 0 c++ -O2 -Wall -std=c++17 -I"$V1/llama.cpp/ggml/src" -I"$LAB_LIB/../include" accelerators/multi-worker.cpp \
      -L"$LAB_LIB" -Wl,-rpath,"$LAB_LIB" -lggml -lggml-base -lggml-cpu -o "$d/worker"
    run taskset -c 0 c++ -O2 -Wall -std=c++17 -DX2_PARTITION -rdynamic -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" \
      accelerators/multi-host.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/host"
    LD_LIBRARY_PATH="$d" ldd "$d/host" | grep -F "$d/libggml-cpu.so.1"
    exit
fi
f="$d/${X2_ADAPT:+adaptive-}${X2_PAIRED:+paired-}${X2_LONG:+long-}$1-$2-$3"
test ! -e "$f.err"
test "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -gt 16777216
run python3 accelerators/multi.py "$@" >"$f.log" 2>"$f.err" || { tail -14 "$f.err"; exit 1; }
grep -q '^worker registry released' "$f.err"
test "$(grep -c '^projection ' "$f.log")" -eq "$(($1*$2))"
test "$(grep -c '^sequence ' "$f.log")" -eq "$((2*$2))"
touch "$f.ok"
tail -1 "$f.err"
cat "$f.log"
