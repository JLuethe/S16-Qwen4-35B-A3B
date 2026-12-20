"""Measure changes in the eight selected experts after a single substitution."""
from pathlib import Path
import json
import sys

def read(path):
    routes={}
    for line in path.read_text().splitlines():
        layer,pos,*ids=map(int,line.split())
        assert (layer,pos) not in routes and len(ids)==len(set(ids))==8
        assert min(ids)>=0 and max(ids)<256
        routes[layer,pos]=set(ids)
    assert set(routes)=={(l,p) for l in range(39) for p in range(16)}|{(39,15)}
    return routes

def report(folder):
    ref=read(folder/'ref.routes')
    out={}
    for name in ('cpu-1-4','htp-1-4','htp-1-8'):
        prefix=name+'-replay'
        other=read(folder/(prefix+'.routes'))
        assert all(ref[key]==other[key] for key in ref if key[1]<12)
        for ext in ('input','cpu'):
            assert (folder/(prefix+'.'+ext)).read_bytes()==(folder/('ref.'+ext)).read_bytes()
        if name!='cpu-1-4':
            for base in ('ref',prefix):
                assert (folder/(base+'.logits')).read_bytes()==(folder.parent/'tail-live'/(base+'.logits')).read_bytes()
        changed=[(l,p,len(ref[l,p]-other[l,p])) for l,p in sorted(ref) if ref[l,p]!=other[l,p]]
        out[name]=dict(total_tail_sets=sum(p>=12 for l,p in ref),changed_sets=len(changed),
                       first_change=changed[0] if changed else None,replacements=sum(n for _,_,n in changed),
                       changed_by_layer=[sum(l==i for l,_,_ in changed) for i in range(40)])
    return out

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=2))
