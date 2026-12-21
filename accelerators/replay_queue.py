"""Projection replay with chronological holdout and a separate expert sensitivity model."""
import csv
import json
import math
from pathlib import Path
import sys

root=Path(__file__).parent


def layer(start, route_cpu, shared_cpu, device, stage, install):
    """Independent experts start after their common input is ready. Join before next layer."""
    costs=(start,route_cpu,shared_cpu,device,stage,install)
    if any(x<0 or not math.isfinite(x) for x in costs):
        raise ValueError('invalid duration')
    cpu=start+route_cpu+shared_cpu
    split=start+stage+max(route_cpu,device)+install
    return cpu,split


def policy(history):
    # Split only when each training case wins on latency and the complete trajectory is verified.
    return len(history)>=2 and all(exact and split<cpu for cpu,split,exact in history)


def project(rows):
    total=0
    serial=0
    copies=0
    for l,r in enumerate(rows):
        if r['layer']!=l:
            raise ValueError('layer dependency')
        staging=r['stage_us']+r['send_us']
        cpu=r['cpu_interval_us']
        wait=r['exposed_wait_us']
        install=r['install_us']
        if not math.isclose(staging+cpu+wait+install,r['wall_us'],abs_tol=.01):
            raise ValueError('ticket mismatch')
        # Linear counterfactual for four of sixteen rows, excluding callbacks.
        serial+=cpu*4/3
        total+=r['wall_us']
        copies+=2*4*4*(2048+(8192 if l%4==3 else 12288))
    return serial,total,copies


def main():
    pairs=json.loads((root/'queue-pairs.json').read_text())['samples']
    with (root/'queue-timing.csv').open() as f:
        rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    assert [r['ticket'] for r in rows]==list(range(16))
    assert [p['case'] for p in pairs]==list(range(4))
    estimates=[project(rows[i:i+4]) for i in range(0,16,4)]
    training=[(a,b,pairs[i]['common_prefix']==5) for i,(a,b,_) in enumerate(estimates[:2])]
    use=policy(training)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('id cohort copy_bytes cpu_projection_est_us split_projection_us measured_cpu_pp_ms measured_split_pp_ms estimated_split_pp_ms policy measured_policy_pp_ms'.split())
    for i,((a,b,size),p) in enumerate(zip(estimates,pairs)):
        cpu=p['cpu_pp_ms']
        split=p['split_pp_ms']
        out.writerow([i,'train' if i<2 else 'test',size,a,b,cpu,split,cpu+(b-a)/1000,
                      '' if i<2 else 'split' if use else 'cpu','' if i<2 else split if use else cpu])
    # No expert timings are present. Vary CPU work relative to projection service cost.
    for ratio in (.25,1,2):
        serial=split=0
        for r in rows[8:]:
            device=sum(r[k+'_us'] for k in ('receive_from_copy','upload','submit','wait_device','download'))
            shared=r['cpu_interval_us']/3
            a,b=layer(0,ratio*r['cpu_interval_us'],shared,device,r['stage_us']+r['send_us'],r['install_us'])
            serial+=a
            split+=b
        print('expert proxy route factor',ratio,'serial_us',serial,'split_us',split,file=sys.stderr)


if __name__=='__main__':
    assert layer(10,20,10,15,2,1)==(40,33)
    assert layer(33,20,10,40,2,1)==(63,76)
    assert not policy([(2,1,True),(2,1,False)])
    assert not policy([(2,1,True),(2,3,True)])
    assert policy([(2,1,True)]*2)
    main()
