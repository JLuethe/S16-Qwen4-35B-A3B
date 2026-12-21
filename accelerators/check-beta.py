"""Check CPU precision controls without storing raw logits in Git."""
from pathlib import Path
import csv
import sys

root = Path(sys.argv[1])
w=csv.writer(sys.stdout, lineterminator='\n')
w.writerow('mode first_difference matched_nodes total_nodes equal_logit_arrays arrays'.split())
for mode, arrays in [('fingerprint','cpu'), ('beta',None), ('beta2','generic'), ('rows','nrc')]:
    def ops(n):
        d=root/f'{mode}-{n}'
        assert (d/'exit').read_text().strip()=='0'
        return [line.rsplit(' ',1) for line in (d/'out').read_text().splitlines() if line.startswith('op ')]
    a,b=ops(6),ops(2)
    assert len(a)==len(b)>0 and all(x[0]==y[0] for x,y in zip(a,b))
    mismatch=[x[0] for x,y in zip(a,b) if x[1]!=y[1]]
    total=equal=0
    if arrays:
        for i in range(4):
            for obs in range(2):
                for j in range(5):
                    def load(n):
                        folder=root/f'{arrays}-logits-{n}-6'
                        assert (folder/'exit').read_text().strip()=='0'
                        buf=(folder/f'{i}-{obs}-{j}.f32').read_bytes()
                        assert len(buf)==248320*4
                        return buf
                    total+=1
                    equal+=load(6)==load(2)
    w.writerow([mode,mismatch[0] if mismatch else 'none',len(a)-len(mismatch),len(a),equal,total])
