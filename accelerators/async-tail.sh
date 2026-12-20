#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
: "${H:?lab directory}" "${LAB_LIB:?b12973 libs}" "${RPC:?runtime}" "${Q4_MODEL:?first UD-Q4_K_XL shard}"
d=$H/local/tail-q4
if [[ ${REVERSE:-0} == 1 ]]; then d=$H/local/tail-q4-reverse; fi
mkdir -p "$d"
if [[ -n ${Q4_CAPTURE:-} ]]; then d=$H/local/tail-live; fi
guard() { python3 "$H/scripts/guard.py" --seconds 45 --growth-gib 1 -- "$@"; }
if [[ $1 == build ]]; then
    test ! -e "$d/probe"
    guard taskset -c 0 c++ -O2 -std=c++17 -Wall -Wextra -I"$LAB_LIB/../include" accelerators/async-tail.cpp \
        -L"$LAB_LIB" -Wl,-rpath,"$LAB_LIB" -lggml -lggml-base -lggml-cpu -o "$d/probe"
    exit
fi
for name in "$@"; do
    [[ $name =~ ^(cpu|htp)-[0-3]-(4|8|16|32)$ ]] || exit 2
    IFS=- read -r device index rows <<<"$name"
    if [[ $device == htp ]]; then
        test -e "$d/cpu-$index-4.ok"
        if [[ $rows != 4 ]]; then test -e "$d/htp-$index-4.ok"; fi
    fi
    test ! -e "$d/$name.err"
    guard taskset -c 0,1 env LD_LIBRARY_PATH="$LAB_LIB:$RPC" ADSP_LIBRARY_PATH="$LAB_LIB" \
        GGML_HEXAGON_MM_SELECT=2 "$d/probe" "$Q4_MODEL" "$device" "$index" "$rows" "$d/$name.bin" 12 \
        >"$d/$name.csv" 2>"$d/$name.err" || { tail -8 "$d/$name.err"; exit 1; }
    guard taskset -c 0 python3 accelerators/async-tail.py "$d" "$name" >"$d/$name.summary"
    tail -1 "$d/$name.summary"
    touch "$d/$name.ok"
    sleep 3
done
