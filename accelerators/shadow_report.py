"""Validate Qwen4 shadow captures. Compare logits only along a shared history."""
import csv
import math
from pathlib import Path
import re
import sys
from split_margins import sequences, vector, np

def session(case):
    journal = (case/'journal').read_text()
    markers = ['Queue Monitor supported on DSP (create_queue2 succeeded)', 'num of open handles: 0',
               'listener thread exiting', 'domain_deinit done', 'fastrpc_apps_user_deinit done']
    if any(journal.count(m)!=1 for m in markers) or [journal.index(m) for m in markers] != sorted(journal.index(m) for m in markers):
        raise ValueError('incomplete session')
    for line in journal.splitlines():
        if re.search('error|failed|fatal|device lost|restart|panic|wait_signal_locked',line,re.I):
            if not re.search(r'Error 0x80000414: remote_handle64_invoke failed for module libdspqueue_rpc_skel\.so, handle 0x[0-9a-f]+, method 3 on domain 100000 ',line):
                raise ValueError('unexpected device error')
    if any(int(s.split()[1]) for s in (case/'memory-events').read_text().splitlines()):
        raise ValueError('memory pressure')

def audit(case, baseline, mask):
    session(case)
    seq = sequences(case)
    controls = sequences(baseline)
    shadow = [s.split()[1:] for s in (case/'out').read_text().splitlines() if s.startswith('shadow ')]
    if len(shadow)!=16 or not 0<=mask<=15:
        raise ValueError('mask or ticket count')
    for t,row in enumerate(shadow):
        ticket,layer,inject,n,changed = map(int,row[:5])
        if (ticket,layer,inject,n)!=(t,t%4,(mask>>(t%4))&1,32768 if t%4==3 else 49152):
            raise ValueError('unexpected layer selection')
        if not 0<=changed<=n or len(row)!=7 or not all(math.isfinite(float(v)) and float(v)>=0 for v in row[5:]):
            raise ValueError('invalid projection metrics')
    for i in range(4):
        a,b = seq[i,0],seq[i,1]
        if a != controls[i,0]:
            raise ValueError('CPU token drift')
        first=next((k for k in range(5) if a[k]!=b[k]),5)
        peaks=[]
        for k in range(5):
            x=vector(case/'logits',i,0,k,a[k])
            y=vector(case/'logits',i,1,k,b[k])
            if x.tobytes()!=vector(baseline,i,0,k,a[k]).tobytes():
                raise ValueError('CPU score drift')
            if not mask and x.tobytes()!=y.tobytes():
                raise ValueError('shadow control drift')
            if k<=first:
                peaks.append(float(abs(x.astype('f8')-y).max()))
        yield [mask,i,first,peaks[0],max(peaks),*[float(row[5]) for row in shadow[4*i:4*i+4]]]

if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('mask prompt matching_prefix first_peak aligned_peak nmse_0 nmse_1 nmse_2 nmse_3'.split())
    out.writerows(audit(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])))
