"""Compare generated IDs and prefix-aligned logits from the CPU controls."""
import csv
from pathlib import Path
import sys
import numpy as np


def analyze(root):
    cases = {}
    for batch in [6,2]:
        for decode in [6,2]:
            d = root/f'cpu-logits-{batch}-{decode}'
            assert (d/'exit').read_text().strip() == '0'
            lines = [line.split() for line in (d/'out').read_text().splitlines()
                     if line.startswith('sequence ')]
            assert len(lines) == 8
            for row in lines:
                _, case, obs, _, _, *ids = row
                assert len(ids) == 5
                arrays = []
                for pos, token in enumerate(ids):
                    logits = np.fromfile(d/f'{case}-{obs}-{pos}.f32', dtype='<f4')
                    assert logits.size == 248320 and np.isfinite(logits).all()
                    assert logits.argmax() == int(token)
                    arrays.append(logits)
                cases[batch,decode,int(case),int(obs)] = arrays
    for (batch,decode,case,obs), vectors in cases.items():
        if not obs and batch == decode == 6:
            continue
        base = cases[batch,decode,case,0] if obs else cases[6,6,case,0]
        for position, (x,y) in enumerate(zip(base,vectors)):
            first,second = int(x.argmax()),int(y.argmax())
            delta = y.astype('f8')-x
            yield (batch,decode,case,obs,position,int(first==second),
                   int(np.count_nonzero(delta)),float(np.max(np.abs(delta))),
                   float((delta@delta)/(x.astype('f8')@x)),float(x[first]-x[second]),
                   float(y[second]-y[first]))
            if first!=second:
                break


if __name__=='__main__':
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('batch decode prompt observer step same_id changed max_abs nmse ref_gap alt_gap'.split())
    w.writerows(analyze(Path(sys.argv[1])))
