"""Preserve paired timings and agreement without publishing prompts or token sequences."""
from pathlib import Path
import csv
import json
import statistics
import sys

root = Path(sys.argv[1])
assert (root/'exit').read_text().strip() == '0'
lines = [line.split() for line in (root/'out').read_text().splitlines() if line.startswith('sequence ')]
assert len(lines) == 8
pairs = []
for case in range(4):
    a,b = lines[2*case:2*case+2]
    assert a[1:3] == [str(case),'0'] and b[1:3] == [str(case),'1']
    assert len(a)==len(b)==10
    prefix = next((i for i in range(5) if a[5+i]!=b[5+i]),5)
    pairs.append(dict(case=case, common_prefix=prefix, cpu_ms=float(a[4])/1000,
                      split_ms=float(b[4])/1000, cpu_pp_ms=float(a[3])/1000,
                      split_pp_ms=float(b[3])/1000))
rows=list(csv.DictReader((root/'timing.csv').open()))
assert len(rows)==16
medians={k:round(statistics.median(float(r[k]) for r in rows),3)
         for k in rows[0] if k.endswith('_us')}
print(json.dumps(dict(samples=pairs, median_us=medians,
                      median_delta_ms=statistics.median(p['split_ms']-p['cpu_ms'] for p in pairs)),
                 indent=2))
