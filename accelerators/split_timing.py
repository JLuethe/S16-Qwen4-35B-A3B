"""Summarize paired warm inference intervals for the validated layers 1 and 3."""
import csv
from pathlib import Path
from statistics import median
import sys

from shadow_report import session
from split_margins import sequences
from split_routes import compare
from split_validation import validate
from contextlib import redirect_stdout


def pairs(root,archive):
    if any(r[3]!=16 for r in validate(root,archive,10,16)):
        raise ValueError('accuracy gate')
    baseline=root/'extended-10'
    with redirect_stdout(sys.stderr):
        compare(root/'route-10',baseline)
    for run in range(1,4):
        case=root/f'timed-{run}'
        session(case)
        if sequences(case,16)!=sequences(baseline,16) or any((case/'logits').iterdir()):
            raise ValueError('token drift or score capture')
        lines=(case/'out').read_text().splitlines()
        projections=[s.split() for s in lines if s.startswith('projection ')]
        if ([(int(r[1]),float(r[4])>0) for r in projections]!=[(j%4,bool(j%2)) for j in range(16)]
                or any(s.startswith(('host_us ','route ','shadow ')) for s in lines)
                or 'worker registry released' not in (case/'log').read_text()):
            raise ValueError('wrong partition or instrumentation')
        times={}
        for s in lines:
            if s.startswith('sequence '):
                _,i,h,first,total,*_=s.split()
                if not 0<float(first)<float(total)<110e6:
                    raise ValueError('invalid interval')
                times[int(i),int(h)]=float(first),float(total)
        for i in range(4):
            yield run,i,*times[i,0],*times[i,1]


if __name__=='__main__':
    rows=list(pairs(*map(Path,sys.argv[1:])))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('run prompt cpu_first_us cpu_total_us split_first_us split_total_us'.split())
    w.writerows(rows)
    for group in [rows]+[rows[j:j+4] for j in range(0,12,4)]:
        a,b=[sum(r[j] for r in group) for j in (3,5)]
        print('total throughput change %',100*(a/b-1),'median paired %',
              100*median(r[3]/r[5]-1 for r in group),'tokens/s',
              *(16e6*len(group)/t for t in (a,b)),file=sys.stderr)
