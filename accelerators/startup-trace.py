"""Bound the historical two-shard loader phases using only timestamped events."""
import json
from pathlib import Path
import re
import sys

def time_us(line):
    m=re.match(r'^(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) ',line)
    if m is None:
        raise ValueError('missing server clock')
    minutes,seconds,ms,us=map(int,m.groups())
    if seconds>=60:
        raise ValueError('invalid seconds')
    return ((minutes*60+seconds)*1000+ms)*1000+us

def decode(text):
    events=[
        ('begin','load_model: loading model '),
        ('metadata','additional 1 GGUFs metadata loaded'),
        ('tensors','loading model tensors, this can take a while'),
        ('lookup_buffer_report','CPU_Mapped model buffer size = 10986.57 MiB'),
        ('context','constructing llama_context'),
        ('warmup','warming up the model with an empty run'),
        ('ready','listening on http'),
    ]
    clock={}
    for name,key in events:
        lines=[line for line in text.splitlines() if key in line]
        if len(lines)!=1:
            raise ValueError('ambiguous or missing '+name)
        clock[name]=time_us(lines[0])
    if sorted(clock.values())!=list(clock.values()):
        raise ValueError('clock order')
    spans={b+'_to_'+e:(clock[e]-clock[b])/1000 for b,e in zip(clock,list(clock)[1:])}
    return dict(events_us=clock,elapsed_ms=spans,lookup_map_only_ms=None,lookup_lock_only_ms=None)

def join(text,stream):
    server=[(int(n),float(t)) for t,n in re.findall(
        r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens',text)]
    rows=[]
    prev=-1
    for sample in stream:
        timing=sample['timings']
        n=timing['prompt_n']
        prompt=timing['prompt_ms']
        matches=[i for i,(length,ms) in enumerate(server) if length==n and abs(ms-prompt)<=0.00501]
        if len(matches)!=1 or matches[0]<=prev:
            raise ValueError('server timing match not unique and ordered')
        prev=matches[0]
        first=sample['ttft']*1000
        rows.append(dict(server_request_index=prev,prompt_tokens=n,prompt_ms=prompt,
                         ttft_ms=round(first,6),residual_ms=round(first-prompt,6)))
    return rows

def audit(root):
    base=root/'accel-research/logs'
    text=(base/'unified-final-server.log').read_text(errors='replace')
    assert 'load_mode = mmap+mlock' in text
    stream=[json.loads(line) for line in (base/'unified-final-stream.jsonl').read_text().splitlines()]
    report=decode(text)
    report['requests']=join(text,stream)
    stats=dict(files=0,bytes=0,buffer_reports=0,lookup_duration_lines=0,second_shard_name_lines=0)
    for path in sorted(root.rglob('*server*.log')):
        raw=path.read_bytes()
        stats['files']+=1
        stats['bytes']+=len(raw)
        stats['buffer_reports']+=int(b'CPU_Mapped model buffer size = 10986.57 MiB' in raw)
        for line in raw.splitlines():
            if b'00002-of-00002' in line:
                stats['second_shard_name_lines']+=1
            if re.search(rb'(?i)\b(lookup|ple|per_layer_tok_embd|00002-of-00002)\b',line) and re.search(
                    rb'(?i)\d\s*(ms|us|seconds?|milliseconds?)\b',line):
                stats['lookup_duration_lines']+=1
    report['inventory']=stats
    return report

if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
