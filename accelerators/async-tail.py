"""Validate four real rows and summarize paired submission measurements."""
import csv
import math
import re
from pathlib import Path
from statistics import median
import struct
import sys

def read(path, count):
    raw=path.read_bytes()
    data=struct.unpack(f'<{count}f',raw)
    if not all(map(math.isfinite,data)):
        raise ValueError('nonfinite projection')
    return data

def compare(folder,name):
    device,index,m=name.split('-')
    m,index=int(m),int(index)
    k,n=[(4096,2048),(2048,12288),(2048,8192),(4096,2048)][index]
    ref=read(folder/f'cpu-{index}-4.bin',4*n)
    test=read(folder/(name+'.bin'),m*n)
    if any(test[4*n:]):
        raise ValueError('nonzero padding')
    errors=[]
    for i in range(4):
        a,b=ref[i*n:(i+1)*n],test[i*n:(i+1)*n]
        errors.append(sum((x-y)**2 for x,y in zip(a,b))/sum(x*x for x in a))
    log=(folder/(name+'.err')).read_text(errors='replace')
    peak=float(re.search(r'Sampled peak ([\d.]+)',log)[1])
    if peak>=80 or (device=='htp' and 'device 0: HTP0' not in log):
        raise ValueError('telemetry or placement')
    with (folder/(name+'.csv')).open() as f:
        samples=list(csv.DictReader(f))
    if not samples or len(samples)%2:
        raise ValueError('incomplete samples')
    by_mode=[[],[]]
    for i in range(0,len(samples),2):
        pair=samples[i:i+2]
        assert {int(s['overlap']) for s in pair}=={0,1}
        assert pair[0]['checksum']==pair[1]['checksum']
        for s in pair:
            assert s['device']==('CPU' if device=='cpu' else 'HTP0')
            assert int(s['shape'])==index and int(s['width'])==m and int(s['round'])==i//2
            assert int(s['input_bytes'])==k*m*4 and int(s['output_bytes'])==n*m*4
            assert all(0<=float(x)<math.inf for key,x in s.items() if key.endswith('_us'))
            by_mode[int(s['overlap'])].append(s)
    row=dict(case=name,async_cap=int(samples[0]['async_cap']),pairs=len(samples)//2,
             bytes=4*(k+n)*m,worst_nmse=max(errors),peak_c=peak)
    for i,label in enumerate(('serial','overlap')):
        for key in ('upload_us','submit_us','cpu_us','wait_us','read_us','total_us'):
            row[label+'_'+key]=round(median(float(s[key]) for s in by_mode[i]),3)
    delta=[float(a['total_us'])-float(b['total_us']) for a,b in zip(*by_mode)]
    row['median_saved_us']=round(median(delta),3)
    row['faster_pairs']=sum(x>0 for x in delta)
    return row

if __name__=='__main__':
    folder=Path(sys.argv[1])
    names=sys.argv[2:] or [f'{device}-{index}-{m}' for index in range(4)
                            for device in ('cpu','htp') for m in ((4,) if device=='cpu' else (4,8,16,32))]
    rows=[compare(folder,n) for n in names]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if any(r['worst_nmse']>=0.001 for r in rows):
        raise ValueError('projection exceeds diagnostic error threshold')
