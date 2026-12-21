"""Check actual row skips against paired CPU and the matching shadow capture."""
import csv
from pathlib import Path
from statistics import median
import sys

from queue_trace import entries, durations
from shadow_report import session, audit
from split_margins import sequences, vector


def validate(root, archive, mask, steps):
    if not 0 < mask <= 15 or not 5 <= steps <= 128:
        raise ValueError('invalid mask or length')
    case = root/f'real-{mask}' if steps==5 else root/f'extended-{mask}'
    shadow = root/f'combined-{mask}'
    if any(row[2]!=5 for row in audit(shadow, archive/'cpu-logits-6-6', mask)):
        raise ValueError('failed short shadow comparison')
    session(case)
    seq = sequences(case, steps)
    if 'worker registry released' not in (case/'log').read_text() or len(list((case/'logits').iterdir()))!=8*steps:
        raise ValueError('incomplete capture')
    events = list(durations(entries(case/'out','host_us',7),entries(case/'log','worker_ticket',5)))
    if [(r[0],r[1]) for r in events]!=[(j,j%4) for j in range(16) if mask & (1<<(j%4))]:
        raise ValueError('unexpected partition')
    for i in range(4):
        a,b = seq[i,0],seq[i,1]
        first = next((k for k in range(steps) if a[k]!=b[k]),steps)
        peak = 0
        for k in range(steps):
            x,y = [vector(case/'logits',i,h,k,seq[i,h][k]) for h in range(2)]
            if k<5:
                for h,v in enumerate((x,y)):
                    if v.tobytes()!=vector(shadow/'logits',i,h,k,seq[i,h][k]).tobytes():
                        raise ValueError('split differs from shadow')
            if k<=first:
                peak=max(peak,float(abs(x.astype('f8')-y).max()))
        waits=[r[10] for r in events if r[0]//4==i]
        yield mask,steps,i,first,peak,len(waits),round(median(waits),2)


if __name__=='__main__':
    root, archive, steps, *masks=sys.argv[1:]
    rows=[row for m in masks for row in validate(Path(root),Path(archive),int(m),int(steps))]
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('mask steps prompt matching_prefix aligned_peak tickets median_join_us'.split())
    out.writerows(rows)
