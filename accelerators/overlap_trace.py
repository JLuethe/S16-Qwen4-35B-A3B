"""Bound the effect of hiding Q8 projection time in a profiled historical prompt."""
import json
import re
from collections import Counter
from pathlib import Path
import sys

def replay(path):
    text=path.read_text()
    rows=[]
    for line in text.splitlines():
        if 'profile-op MUL_MAT|blk.' not in line:
            continue
        parts=line.split('|')
        layer,name=parts[1].split('.')[1:3]
        k,n,k2,m,n2,m2=map(int,re.fullmatch(r'(\d+):(\d+) x (\d+):(\d+) -> (\d+):(\d+)',parts[2]).groups())
        if m not in (4,13,22):
            continue
        assert (k,n,m)==(k2,n2,m2) and parts[3] in ('q8_0 x f32 -> f32','q8_0 x f32 -> f16')
        us=int(re.search(r'usec (\d+)',parts[-1])[1])
        rows.append(dict(layer=int(layer),op=name,width=m,us=us,
                         inputs=k*m*4,outputs=n*m*(2 if parts[3].endswith('f16') else 4),
                         implementation=parts[5].split()[0]))
    timing,=re.findall(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens',text)
    ms=float(timing[0])
    assert int(timing[1])==13+22+4
    assert len(rows)==240 and len({(r['layer'],r['op'],r['width']) for r in rows})==240
    groups={}
    for width in (13,22,4):
        block=[r for r in rows if r['width']==width]
        counts=Counter(r['op'] for r in block)
        assert counts==dict(attn_qkv_gate=30,ssm_out=30,attn_q=10,attn_output=10)
        groups[width]=dict(ops=counts,kernels=Counter(r['implementation'] for r in block),
            total_us=sum(r['us'] for r in block),
            logical_io_bytes=sum(r['inputs']+r['outputs'] for r in block))
    total=sum(r['us'] for r in rows)/1000
    bound={}
    for hidden in (0.25,0.5,1.0):
        bound[hidden]=dict(ideal_prompt_ms=ms-total*hidden,
                           max_extra_us_per_projection=total*1000*hidden/len(rows))
    return dict(prompt_ms=ms,projection_ms=total,fraction=total/ms,
                by_width=groups,overlap=bound,trace=rows)

if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
