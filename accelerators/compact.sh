#!/usr/bin/env bash
# Same-weight and same-width transfer comparison using async-tail's setup.
set -euo pipefail
ulimit -c 0
: "${H:?}" "${LAB_LIB:?}" "${RPC:?}" "${Q4_MODEL:?}"
d="$H/local/compact"
mkdir -p "$d"
run() { python3 "$H/scripts/guard.py" --seconds 45 --stop-c 75 --growth-gib 1 -- taskset -c 0,1 "$@"; }
if [[ $1 == build ]]; then
    test ! -e "$d/probe"
    run c++ -O2 -std=c++17 -Wall -Wextra -I"$LAB_LIB/../include" accelerators/async-tail.cpp \
        -L"$LAB_LIB" -Wl,-rpath,"$LAB_LIB" -lggml -lggml-base -lggml-cpu -o "$d/probe"
    exit
fi
for name in "$@"; do
    [[ $name =~ ^(cpu|htp)-[0-3]-(4|8|16|32)$ ]] || exit 2
    IFS=- read -r device index rows <<<"$name"
    if [[ $device == htp ]]; then
        test -f "$d/cpu-$index-$rows.ok"
        if ((rows>4)); then test -f "$d/htp-$index-4.ok"; fi
    fi
    test ! -e "$d/$name.err"
    run env LD_LIBRARY_PATH="$LAB_LIB:$RPC" ADSP_LIBRARY_PATH="$LAB_LIB" Q4_COMPACT_AB=1 \
        GGML_HEXAGON_MM_SELECT=2 "$d/probe" "$Q4_MODEL" "$device" "$index" "$rows" "$d/$name.bin" 30 \
        >"$d/$name.csv" 2>"$d/$name.err" || { tail -8 "$d/$name.err"; exit 1; }
    test "$(wc -l <"$d/$name.csv")" -eq 61
    if [[ $rows == 4 && -n ${Q4_CAPTURE:-} ]]; then cmp "$d/$name.bin" "$H/local/tail-live/$name.bin"; fi
    tail -1 "$d/$name.err"
    touch "$d/$name.ok"
    sleep 2
done
