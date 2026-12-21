"""Audit one guarded split run. Optional reference is the previous shadow run."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

def read(folder,count=4,verify=False):
    if not verify and not (folder/f'{count}.ok').exists():
        raise ValueError('run did not complete successfully')
    rows={}
    for line in (folder/f'{count}.log').read_text().splitlines():
        i,h,pp,total,start,end,recv,error,*ids=line.split()
        key=(int(i),int(h))
        if key in rows or not ids:
            raise ValueError('missing or repeated sample')
        rows[key]=(float(pp),float(total),float(start),float(end),float(recv),float(error),ids)
    if set(rows)!={(i,h) for i in range(count) for h in (0,1)}:
        raise ValueError('unexpected cases')
    return rows

def report(root,shadow=None,count=4,verify=False):
    samples=read(root,count,verify)
    prior=read(shadow,count) if shadow else None
    text=(root/f'{count}.err').read_text(errors='replace')
    events=re.findall(r'^worker_us ([\d.]+) ([\d.]+)$',text,re.M)
    cases=re.findall(r'^partition case=(\d+) cpu=12 npu=4 untouched=49152 prefix_exact=1$',text,re.M)
    if len(events)!=count or cases!=list('0123'[:count]) or text.count('worker registry released')!=1:
        raise ValueError('incomplete partition or cleanup')
    results=[]
    for i,(a,b) in enumerate(events):
        a,b=float(a),float(b)
        cpu,split=(samples[i,h] for h in (0,1))
        pp,total,start,end,recv,error,ids=split
        if not (a<b<=recv and start<end<=recv and 0<=error<0.001 and cpu[6]==ids):
            raise ValueError(f'wrong result or event sequence for case {i}')
        row=dict(case=i,matched_ids=len(ids),nmse=error,
                 cpu_total_ms=round(cpu[1]/1000,3),split_total_ms=round(total/1000,3),
                 cpu_prefill_ms=round(cpu[0]/1000,3),split_prefill_ms=round(pp/1000,3),
                 cpu_projection_us=round(cpu[3]-cpu[2],2),split_cpu_us=round(end-start,2),
                 split_join_us=round(recv-start,2),worker_us=round(b-a,2),
                 overlap_us=round(max(0,min(b,end)-max(a,start)),2))
        if prior:
            old=prior[i,1]
            if old[6]!=ids or old[5]!=error:
                raise ValueError('shadow output or reported NMSE changed')
            row['prior_shadow_cpu_us']=round(old[3]-old[2],2)
        results.append(row)
    medians={k:round(median(r[k] for r in results),4) for k in results[0] if k.endswith(('_us','_ms'))}
    return dict(peak_c=float(re.search(r'Sampled peak ([\d.]+)',text)[1]),medians=medians,samples=results)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('shadow',type=Path,nargs='?')
    parser.add_argument('--count',type=int,choices=(1,4),default=4)
    parser.add_argument('--verify',action='store_true',help='check a fresh run before writing its marker')
    args=parser.parse_args()
    print(json.dumps(report(**vars(args)),indent=2,allow_nan=False))
