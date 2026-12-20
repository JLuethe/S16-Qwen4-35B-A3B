"""Fit fresh request times and replay mixes of measured requests. Offline only."""
from pathlib import Path
import json
from itertools import product
from statistics import median, linear_regression

root=Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_text())
gpu=data['placements']['gpu-dense40']['trials'][1:]
assert {(t['prompt_n'],t['generated_n']) for t in gpu}=={(214,64)}
summary={'system':data['system'],'selective_vulkan_214_64':
         {key:median(x[key] for x in gpu) for key in ('prompt_tps','reply_tps')}}
fresh={}
for label in ('daily','unified-final'):
    rows=data['streaming'][label]
    fresh[label]={}
    for n in sorted({r['tokens'] for r in rows}):
        group=[r for r in rows if r['tokens']==n]
        assert len(group)==3 and all(r['correct'] and r['timings']['cache_n']==0 for r in group)
        actual={r['timings']['prompt_n'] for r in group}
        assert len(actual)==1
        fresh[label][n]=dict(prompt_tokens=actual.pop(),first_s=median(r['ttft'] for r in group),
            prompt_s=median(r['timings']['prompt_ms']/1000 for r in group),
            residual_s=median(r['ttft']-r['timings']['prompt_ms']/1000 for r in group))
summary['fresh']=fresh
cpu,npu=fresh.values()
assert cpu.keys()==npu.keys()
assert all(cpu[n]['prompt_tokens']==npu[n]['prompt_tokens'] for n in cpu)
savings=[cpu[n]['first_s']-npu[n]['first_s'] for n in cpu]
slope,intercept=linear_regression(list(cpu),savings)
summary['fit']=dict(slope=slope,intercept=intercept,extrapolated_zero=-intercept/slope,
                    observed_crossing=min(savings)<=0<=max(savings))
times={}
for mode in ('tuned-followup','unified-final-followup'):
    trials=data['followups'][mode]
    assert all(t['followup']['timings']['cache_n']==2062 and t['fresh']['timings']['prompt_n']==2056 for t in trials)
    times[mode]=[median(t[phase]['ttft'] for t in trials) for phase in ('fresh','followup')]
a,b=times.values()
summary['followup_medians_s']=times
summary['expected_savings_s_by_fresh_percent']={n:(n*(a[0]-b[0])+(100-n)*(a[1]-b[1]))/100 for n in (0,1,5,25,50,100)}
summary['break_even_fresh_fraction']=(b[1]-a[1])/(a[0]-b[0]+b[1]-a[1])
summary['placement_matrix']=[dict(placement=p,prompt=n,generation=g) for p,n,g in product(
    ('cpu','hexagon-handoff','vulkan-projections','vulkan-full'),(214,512),(64,128))]
def drafts(x):
    if isinstance(x,list):
        for child in x:
            yield from drafts(child)
    elif isinstance(x,dict):
        if x.get('draft_proposed'):
            yield dict(mode=x['draft_mode'],runtime=x['runtime'],accepted=x['draft_accepted'],
                       proposed=x['draft_proposed'],fraction=x['draft_accepted']/x['draft_proposed'])
        for child in x.values():
            yield from drafts(child)
summary['aggregate_draft_counts']={k:list(drafts(json.loads((root/f'mtp-dec07/{k}-runs.json').read_text()))) for k in ('q4','iq4')}
print(json.dumps(summary,indent=2))
