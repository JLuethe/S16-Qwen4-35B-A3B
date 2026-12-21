"""Select an experimental layer mask from archived paired projection windows."""
from pathlib import Path
import json,math,statistics
base=Path(__file__).resolve().parent
runs=json.loads((base/'multi-results.json').read_text())['paired-40-4-8']['samples']
assert len(runs)==4
def window(row):
    # 12 CPU rows observed. Approximate cost of four more, less final wait and copy.
    return row['cpu_window_us']/3-row['join_us']
def select(train):
    chosen=[]
    for layer in range(40):
        observations=[r['projections'][layer] for r in train]
        assert all(p['layer']==layer and all(math.isfinite(x) and x>=0 for k,x in p.items() if k!='tail_nmse') for p in observations)
        if min(map(window,observations))>0:
            chosen.append(layer)
    return chosen
out=[]
for i,test in enumerate(runs):
    chosen=select(runs[:i]+runs[i+1:])
    rows=[test['projections'][j] for j in chosen]
    out.append(dict(held_out=i,layers=chosen,positive=sum(window(p)>0 for p in rows),
        estimated_saved_us=sum(map(window,rows)),missing_error=sum(p['tail_nmse'] is None for p in rows)))
candidate=select(runs)
report=dict(timing_candidate=candidate,mask=hex(sum(1<<i for i in candidate)),validation=out,
    full_depth_exact=sum(r['exact'] for r in runs),median_join_us=statistics.median(
        p['join_us'] for r in runs for p in r['projections']))
print(json.dumps(report,indent=2,allow_nan=False))
