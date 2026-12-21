"""Aggregate validated projection substitutions without exporting IDs or logits."""
import csv
from pathlib import Path
import re
from statistics import median
import sys

from queue_trace import entries, durations
from shadow_report import audit
from split_margins import sequences


def summarize(root, archive):
    scores, waits, temps = [], [], []
    for mask in range(16):
        case = root/f'combined-{mask}'
        scores.extend(audit(case,archive/'cpu-logits-6-6',mask))
        if mask==15 and sequences(case)!=sequences(archive/'qt-paired'):
            raise ValueError('all-layer sequences differ from saved split')
        log=(case/'log').read_text()
        peak,=re.findall(r'Sampled peak ([0-9.]+) C',log)
        temps.append(float(peak))
        if 'worker registry released' not in log or len(list((case/'logits').glob('*.f32')))!=40:
            raise ValueError('incomplete session')
        events=list(durations(entries(case/'out','host_us',7),entries(case/'log','worker_ticket',5)))
        if [(r[0],r[1]) for r in events]!=[(j,j%4) for j in range(16)]:
            raise ValueError('missing queue events')
        waits.extend(events)
    for prompt in range(4):
        bad=[m for m,i,n,*_ in scores if i==prompt and n!=5]
        minimal=[m for m in bad if not any(s!=m and s&m==s for s in bad)]
        print('prompt',prompt,'changed',bad,'minimal',minimal,file=sys.stderr)
    for l in range(4):
        rows=[r for r in waits if r[1]==l]
        print('layer',l,'CPU, exposed join, worker submit, device wait, download (us)',
              *(round(median(r[j] for r in rows),2) for j in (9,10,6,7,8)),file=sys.stderr)
    print('peak',max(temps),'tickets',len(waits),'passed masks',
          [m for m in range(16) if all(r[2]==5 for r in scores if r[0]==m)],file=sys.stderr)
    return scores


if __name__=='__main__':
    scores=summarize(*map(Path,sys.argv[1:]))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('mask prompt matching_prefix first_peak aligned_peak nmse_0 nmse_1 nmse_2 nmse_3'.split())
    out.writerows(scores)
