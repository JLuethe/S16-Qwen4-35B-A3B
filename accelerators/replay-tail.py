"""Compare one counterfactual projection with an untouched CPU continuation."""
from pathlib import Path
import json
import re
import sys
import numpy as np

def report(folder):
    def read(name,n):
        a=np.fromfile(folder/name,'<f4').astype(float)
        assert len(a)==n and np.isfinite(a).all()
        return a
    def distribution(a):
        x=a-a.max()
        return x-np.log(np.exp(x).sum())
    def nmse(a,b):
        return float(np.sum((a-b)**2)/np.sum(a*a))
    def peak(name):
        return float(re.search(r'Sampled peak ([\d.]+)',(folder/name).read_text(errors='replace'))[1])

    width=248320
    rows=4*12288
    base=read('ref.logits',width)
    target=read('ref.cpu',rows)
    x=read('ref.input',4*2048)
    p=distribution(base)
    out=dict(reference_winner=int(p.argmax()),reference_peak=peak('ref.err'),
             standalone_cpu_nmse=nmse(target,read('cpu-1-4.bin',rows)),cases={})
    for name,m in [('identity',4),('htp-1-4',4),('htp-1-8',8)]:
        prefix=name+'-replay'
        assert np.array_equal(x,read(prefix+'.input',len(x)))
        assert np.array_equal(target,read(prefix+'.cpu',rows))
        a=read(prefix+'.logits',width)
        b=target if name=='identity' else read(name+'.bin',12288*m)[:rows]
        if name=='identity':
            assert np.array_equal(base,a)
        q=distribution(a)
        top=lambda x:set(np.argpartition(x,-10)[-10:])
        out['cases'][name]=dict(winner=int(q.argmax()),top10_common=len(top(p)&top(q)),
            kl_nats=float(np.exp(p)@(p-q)),logit_nmse=nmse(base,a),
            peak_c=peak(prefix+'.err'),projection_nmse=nmse(target,b),
            max_logit_change=float(abs(base-a).max()))
    return out

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
