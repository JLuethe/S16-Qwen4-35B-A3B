"""CPU graph timing audit with paired and archived score verification."""
from collections import Counter
import csv
from math import isfinite
from pathlib import Path
import re
from statistics import median
import sys

from split_margins import sequences, vector


def verify(root, archive):
    tokens = sequences(root/'profile')
    control = sequences(archive)
    for i in range(4):
        for h in range(2):
            if tokens[i,h]!=control[i,0]:
                raise ValueError('token drift')
            for k,token in enumerate(tokens[i,h]):
                a=vector(root/'scores',i,h,k,token)
                b=vector(archive,i,0,k,token)
                if a.tobytes()!=b.tobytes():
                    raise ValueError('score drift')


def read(lines):
    iterator=iter(lines)
    samples={}
    for line in iterator:
        if line.startswith('op '):
            raise ValueError('orphan operation')
        if not line.startswith('wall '):
            continue
        _,i,k,wall,count=line.split()
        key=int(i),int(k)
        wall=float(wall)
        if key in samples or not 0<wall<120e6 or not 0<int(count)<=32768:
            raise ValueError('bad graph header')
        values=Counter()
        for _ in range(int(count)):
            tag,op,name,fused,elapsed=next(iterator).split()
            us=float(elapsed)
            if tag!='op' or not isfinite(us) or us<0 or int(fused)<0:
                raise ValueError('bad node')
            values['total','nodes']+=us
            values['op',op+(' fused' if int(fused) else '')]+=us
            if op in ('MUL_MAT','MUL_MAT_ID'):
                if name=='-':
                    raise ValueError('missing matrix name')
                values['matrix',name]+=us
                values['family',re.sub(r'^blk\.\d+\.','',name)]+=us
                group='routed' if op=='MUL_MAT_ID' else 'shared' if '_shexp' in name else 'other'
                values['matrices',group]+=us
        if not 0<values['total','nodes']<=wall+1:
            raise ValueError('invalid graph coverage')
        values['total','wall']=wall
        samples[key]=values
    if set(samples)!={(i,k) for i in range(4) for k in range(1,5)}:
        raise ValueError('incomplete profiles')
    return samples


def report(samples):
    total=sum(s['total','wall'] for s in samples.values())
    rows=[]
    for kind,name in set().union(*samples.values()):
        v=[s[kind,name] for s in samples.values()]
        rows.append((kind,name,round(median(v),3),round(sum(v)*100/total,4),round(min(v),3),round(max(v),3)))
    return sorted(rows,key=lambda r:(r[0],-r[2],r[1]))


if __name__=='__main__':
    root,archive=map(Path,sys.argv[1:3])
    verify(root,archive)
    samples=read((root/'profile/out').read_text().splitlines())
    if sys.argv[3:]==['--steps']:
        out=csv.writer(sys.stdout,lineterminator='\n')
        out.writerow('prompt step wall_us routed_us shared_us other_matrix_us'.split())
        for (i,k),v in sorted(samples.items()):
            out.writerow([i,k,round(v['total','wall'],3),*[round(v['matrices',g],3) for g in ('routed','shared','other')]])
        sys.exit()
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('group name median_us share_wall_pct min_us max_us'.split())
    out.writerows(report(samples))
