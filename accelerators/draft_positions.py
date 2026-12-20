"""Recover cumulative server statistics, keeping one terminal row per algorithm."""
import argparse
import re
import json
from pathlib import Path

stats=re.compile(r'statistics\s+(\S+): #calls\(b,g,a\) =\s+(\d+)\s+(\d+)\s+(\d+), '
    r'#gen drafts =\s+(\d+), #acc drafts =\s+(\d+), #gen tokens =\s+(\d+), #acc tokens =\s+(\d+), '
    r'#mean acc len = ([\d.]+), #acc rate/pos = \(([^)]+)\), dur\(b,g,a\) = [\d.]+, ([\d.]+),')

def extract(path):
    series={}
    for m in stats.finditer(path.read_text()):
        method=m[1]
        requests,calls,verified,generated,accepted,tokens,kept=map(int,m.groups()[1:8])
        rates=list(map(float,m[10].split(',')))
        if not (0<verified==generated<=calls and 0<=accepted<=verified and 0<=kept<=tokens):
            raise ValueError('invalid counters')
        if any(not 0<=x<=1 for x in rates) or rates!=sorted(rates,reverse=True):
            raise ValueError('invalid positional rates')
        if abs(sum(rates)-kept/verified)>.00051*len(rates) or abs(1+kept/verified-float(m[9]))>.0051:
            raise ValueError('rounded rates disagree with counters')
        if series.get(method,{}).get('calls',0)>calls:
            raise ValueError('server restart or concurrent slots')
        series[method]=dict(requests=requests,calls=calls,verified=verified,tokens=tokens,kept=kept,
            rates=rates,accepted_per_call=kept/calls,tokens_per_verification=1+kept/verified,
            draft_ms_per_call=float(m[11])/calls)
    if not series:
        raise ValueError(path)
    return series

def startup(path):
    def seconds(marker):
        line,=[line for line in lines if marker in line]
        minute,sec,ms,us=map(int,line.split()[0].split('.'))
        return 60*minute+sec+ms/1000+us/1000000
    lines=path.read_text().splitlines()
    start=seconds('load_model: loading model ')
    warm=seconds('warming up the model')
    ready=seconds('server_run_i: model loaded')
    assert start<warm<ready
    return dict(before_load_s=start,load_to_warmup_s=warm-start,warmup_and_init_s=ready-warm,
                ready_s=ready,lookup_only_s=None)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    data={name:extract(root/'followup-dec06'/name/'server.log') for name in
        ['B-trace','B1','B2','grok-trials/npu-wide-docs-k8','grok-trials/mtp-pool-only','grok-trials/mtp-pool-ngram']}
    data['unified-final']=startup(root/'accel-research/logs/unified-final-server.log')
    print(json.dumps(data,indent=2))
