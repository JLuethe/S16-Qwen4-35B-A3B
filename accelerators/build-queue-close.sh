#!/usr/bin/env bash
# Offline only. Invoke under the isolated guard from the Qwen checkout.
set -euo pipefail
d=$(realpath -m "${1:?new private directory}")
patchfile="${LAB:?}/downloads/queue-monitor.patch"
printf '%s  %s\n' 1d14621a97caadb3ce88f416bcd5dcfdf285fddd87638349d9c0c37de37d03c5 "$patchfile" | sha256sum -c -
test -r "$CDSP_DIR/fastrpc_shell_unsigned_3"
test -r "$LAB_LIB/libggml-hexagon.so"
mkdir -m 700 "$d"
git -C "$LAB/fastrpc-src" archive cee3789f0dad7238908acf3c6fded7d17a71ba6a | tar -xf - -C "$d"
for p in "$patchfile" "$H/patches/listener-deinit.patch" "$H/patches/listener-last-close.patch"; do
    patch -s --fuzz=0 -d "$d" -p1 < "$p"
done
cd "$d"
python3 - "$CDSP_DIR" "$LAB_LIB" <<'PY'
from pathlib import Path
import sys
for path, old, new in [
    ('src/dspqueue/dspqueue_cpu.c','struct dspqueue_domain_queues *dq = queues->domain_queues[q->domain];',
     'struct dspqueue_domain_queues *dq = dspqueue_domain_queues_lookup(q->domain);\n  if (!dq) return NULL;'),
    ('src/Makefile.am',';/usr/lib/rfsa/adsp;/usr/lib/dsp;',f';{sys.argv[1]};{sys.argv[2]};/usr/lib/rfsa/adsp;/usr/lib/dsp;'),
    ('src/listener_android.c','FARF(RUNTIME_HIGH, "Listener stopping during deinit',
     'FARF(ALWAYS, "Listener stopping during deinit')]:
    p = Path(path)
    text = p.read_text()
    if text.count(old) != 1:
        raise ValueError(path)
    p.write_text(text.replace(old,new))
PY
for f in inc/dspqueue_rpc.h src/dspqueue/{dspqueue_cpu,dspqueue_rpc_stub}.c; do
    cmp "$f" "$LAB/fastrpc-src/$f"
done
autoreconf -fi
./configure --prefix="$d/private" CFLAGS="-O2 -Wall -pipe -g"
make -C src -j2 libcdsprpc.la
sha256sum src/.libs/libcdsprpc.so
