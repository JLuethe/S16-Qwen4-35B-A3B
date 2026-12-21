"""Launch a bounded, single-context HTP session and its CPU peer."""
import os
from pathlib import Path
import socket
import subprocess
import sys
from queue_preflight import queue_runtime

env=os.environ
root=Path(env.get('X2_MULTI_DIR',Path(env['H'])/'local/multi'))
depth,count,steps=map(int,sys.argv[1:])
assert 1<=depth<=40 and 1<=count<=4 and 1<=steps<=128
if 'X2_SHADOW_MASK' in env:
    if (env['X2_SHADOW_MASK'] not in {str(i) for i in range(16)} or depth != 4
            or 'X2_PAIRED' not in env or 'X2_ADAPT' in env or 'X2_OBSERVER_CONTROL' in env
            or not env.get('X2_LOGIT_DIR') or not Path(env['X2_LOGIT_DIR']).is_dir()
            or any(Path(env['X2_LOGIT_DIR']).iterdir())):
        raise ValueError('shadow comparison requires depth four, paired mode, mask 0..15 and an empty logit directory')
queue_runtime(env)
fd=os.memfd_create('x2-activation')
os.ftruncate(fd,512*1024)
common=dict(env,Q4_MAP_FD=str(fd),DEPTH=str(depth),STEPS=str(steps))
a,b=socket.socketpair()
with a,b:
    device=dict(common,LD_LIBRARY_PATH=env['LAB_LIB']+':'+env['RPC'],ADSP_LIBRARY_PATH=env['LAB_LIB'],
                GGML_HEXAGON_MM_SELECT='2',Q4_LIVE_FD=str(b.fileno()))
    worker=subprocess.Popen(['taskset','-c','2',root/'worker',env['Q4_MODEL'],str(depth),str(count)],
                            env=device,pass_fds=(fd,b.fileno()))
    b.close()
    try:
        subprocess.run((['uclampset','-m','0','-M','380','taskset','-c','6-11'] if "X2_PAIRED" in env else ['taskset','-c','0,1'])+[root/'host',env['Q4_MODEL'],str(count)],
                       env=dict(common,LD_LIBRARY_PATH=str(root),Q4_LIVE_FD=str(a.fileno())),
                       pass_fds=(fd,a.fileno()),check=True)
    finally:
        a.close()
        status=worker.wait(timeout=10)
    if status:
        raise RuntimeError(f'HTP worker exited with status {status}')
