"""Check overlap using host and worker CLOCK_MONOTONIC timestamps (Linux)."""
import json
from pathlib import Path
import re
import sys

root=Path(sys.argv[1])
assert (root/'4.ok').is_file()
log=(root/'4.err').read_text(errors='replace')
events=re.findall(r'^worker_us ([\d.]+) ([\d.]+)$',log,re.M)
rows={}
for line in (root/'4.log').read_text().splitlines():
    i,h,pp,total,start,end,recv,error,*ids=line.split()
    key=(int(i),int(h))
    assert key not in rows
    rows[key]=(float(pp),float(total),float(start),float(end),float(recv),float(error),ids)
assert len(rows)==8 and len(events)==4
out=[]
for i,(a,b) in enumerate(events):
    a,b=float(a),float(b)
    pp0,total0,_,_,_,_,ref=rows[i,0]
    pp,total,start,end,recv,error,ids=rows[i,1]
    assert a<b<=recv and start<end<recv
    shared=max(0,min(b,end)-max(a,start))
    out.append(dict(case=i,cpu_tokens=len(ref),hybrid_tokens=len(ids),identical=ids==ref,
                    cpu_ms=total0/1000,hybrid_ms=total/1000,cpu_prefill_ms=pp0/1000,
                    hybrid_prefill_ms=pp/1000,nmse=error,worker_us=round(b-a,2),
                    overlap_us=round(shared,2),receive_and_copy_us=round(recv-end,2)))
print(json.dumps(dict(peak_c=float(re.search(r'Sampled peak ([\d.]+)',log)[1]),samples=out),indent=2))
