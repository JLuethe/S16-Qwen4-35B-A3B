"""Describe CPU/hybrid samples without publishing generated continuations."""
from pathlib import Path
import json
import os
import re

root=Path(os.environ['H'])/'local/multi'
def load(name):
    assert (root/(name+'.ok')).is_file()
    err=(root/(name+'.err')).read_text()
    assert err.count('worker registry released')==1
    depth,count,limit=map(int,name.split('-')[-3:])
    result={'peak_c':float(re.search(r'Sampled peak ([\d.]+)',err)[1]),'samples':[]}
    projections=[]
    pairs=[]
    for line in (root/(name+'.log')).read_text().splitlines():
        fields=line.split()
        if fields[0]=='history':
            result['input_ids']=list(map(int,fields[1:]))
        elif fields[0]=='projection':
            _,l,cpu,join,device,error=fields
            assert int(l)==len(projections)
            projections.append(dict(layer=int(l),cpu_window_us=float(cpu),join_us=float(join),
                worker_us=float(device),tail_nmse=float(error) if float(error)>=0 else None))
        elif fields[0]=='sequence':
            _,i,h,prefill,total,*ids=fields
            assert int(i)==len(result['samples']) and int(h)==len(pairs) and 1<=len(ids)<=limit
            pairs.append((dict(pp_ms=float(prefill)/1000,wall_ms=float(total)/1000,length=len(ids)),ids))
            if len(pairs)==2:
                assert len(projections)==depth
                (a,x),(b,y)=pairs
                shared=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
                result['samples'].append(dict(cpu=a,hybrid=b,exact=x==y,prefix=shared,projections=projections))
                projections=[]
                pairs=[]
        else:
            raise ValueError(line)
    assert len(result['samples'])==count and not projections and not pairs
    return result

runs={name:load(name) for name in ['1-1-8','4-1-8','8-1-8','16-1-8','40-1-8','paired-40-4-8',
                                   'adaptive-paired-4-1-8','adaptive-paired-long-4-1-128']}
print(json.dumps(runs,indent=2,allow_nan=False))
