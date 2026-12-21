"""Recover the first edit's draft and residual costs from a single-stream MTP-only run."""
import csv
from pathlib import Path
import re
import sys
from draft_positions import stats

log=Path(sys.argv[1]).read_text()
first=stats.search(log)
assert first and first[1]=='draft-mtp' and int(first[2])==1
calls=int(first[3])
assert calls==int(first[4])==int(first[5]) and int(first[7])==2*calls
rates=list(map(float,first[10].split(',')))
assert len(rates)==2
draft=float(first[11])/calls
timings=re.findall(r'\|\s+eval time =\s*([\d.]+) ms /\s+(\d+) tokens',log[:first.start()])
assert len(timings)==1 and int(timings[0][1])==128
total=float(timings[0][0])/calls
other=total-draft
assert other>0
# Compare to documented daily K8 first-edit median. Include acceptance and scheduling in residual.
ms=1000/31.81
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('depth calls draft_ms residual_ms target_ms_per_token needed_accepted observed_accepted_proxy'.split())
for depth in (1,2):
    cost=draft*depth/2
    out.writerow([depth,calls,cost,other,ms,(cost+other)/ms-1,sum(rates[:depth])])
