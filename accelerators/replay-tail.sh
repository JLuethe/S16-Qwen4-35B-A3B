#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
: "${H:?HexEngine lab}" "${V1:?CPU build}" "${Q4_MODEL:?first UD-Q4_K_XL shard}"
d=$H/local/tail-live
base=$d
if [[ -n ${Q4_TRACE_ROUTES:-} ]]; then d=$H/local/tail-routed; fi
mkdir -p "$d"
guard() { python3 "$H/scripts/guard.py" --seconds "$1" --growth-gib 1 -- taskset -c "$2" "${@:3}"; }
if [[ $1 == build ]]; then
    test ! -e "$d/replay"
    guard 30 0 c++ -std=c++17 -O2 -Wall -Wextra -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" \
        accelerators/replay-tail.cpp -L"$V1/build/bin" -Wl,-rpath,"$V1/build/bin" -lllama -lggml-base -lggml -o "$d/replay"
    exit
fi
for label in "$@"; do
    args=()
    case "$label" in
        ref) ;;
        identity) args=("$d/ref.cpu") ;;
        cpu-1-4|htp-1-4|htp-1-8) test -f "$base/$label.ok"; args=("$base/$label.bin") ;;
        *) exit 2 ;;
    esac
    prefix=$d/$label-replay
    if [[ $label == ref ]]; then prefix=$d/ref; fi
    test ! -e "$prefix.err"
    test "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -gt 37500000
    guard 150 0,1 "$d/replay" "$Q4_MODEL" "$prefix" "${args[@]}" >"$prefix.log" 2>"$prefix.err" || { tail -4 "$prefix.err"; exit 1; }
    grep 'hits=1 tokens=16' "$prefix.log"
    tail -1 "$prefix.err"
    cmp "$d/ref.input" "$prefix.input"
    cmp "$d/ref.cpu" "$prefix.cpu"
    if [[ $label == identity ]]; then cmp "$d/ref.logits" "$prefix.logits"; fi
    sleep 4
done
