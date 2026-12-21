"""Check top-eight prefill sets without exporting routing histories."""
from pathlib import Path
import sys
from shadow_report import session
from split_margins import sequences


def compare(case, reference):
    session(case)
    if sequences(case,16)!=sequences(reference,16):
        raise ValueError('observer changed tokens')
    expected={f'{i}-{side}-{k}.f32' for i in range(4) for side in range(2) for k in range(16)}
    if {p.name for p in (case/'logits').iterdir()}!=expected:
        raise ValueError('missing scores')
    for name in expected:
        if (case/'logits'/name).read_bytes()!=(reference/'logits'/name).read_bytes():
            raise ValueError('observer changed logits')
    routes={}
    for line in (case/'out').read_text().splitlines():
        if line.startswith('route '):
            i,h,l,p,*ids=map(int,line.split()[1:])
            if (i,h,l,p) in routes or len(ids)!=8 or len(set(ids))!=8 or min(ids)<0 or max(ids)>=256:
                raise ValueError('invalid route')
            routes[i,h,l,p]=set(ids)
    keys=[(l,p) for l in range(40) for p in range(16) if l<39 or p==15]
    if set(routes)!={(i,h,l,p) for i in range(4) for h in range(2) for l,p in keys}:
        raise ValueError('incomplete prefill')
    for i in range(4):
        changes=[(l,p) for l,p in keys if routes[i,0,l,p]!=routes[i,1,l,p]]
        if any(p<12 for l,p in changes):
            raise ValueError('prefix drift')
        print(i,len(changes),changes[:1])


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
