"""Run the CPU host and one persistent HTP worker inside the same guard."""
from pathlib import Path
import os
import socket
import subprocess
import sys

env=os.environ
split=env.get('X2_PARTITION')=='1'
root=Path(env['H'])/'local'/('split' if split else 'live')
host_env=dict(env)
if split:
    host_env['LD_LIBRARY_PATH']=str(root)
count=int(sys.argv[1])
assert 1<=count<=4
a,b=socket.socketpair()
with a,b:
    device=dict(env,LD_LIBRARY_PATH=env['LAB_LIB']+':'+env['RPC'],ADSP_LIBRARY_PATH=env['LAB_LIB'],
                GGML_HEXAGON_MM_SELECT='2',Q4_LIVE_FD=str(b.fileno()))
    worker=subprocess.Popen(['taskset','-c','2',root/'worker',env['Q4_MODEL'],'htp','1','4','unused',str(count)],
                            env=device,pass_fds=(b.fileno(),))
    b.close()
    try:
        subprocess.run(['taskset','-c','0,1',root/'host',env['Q4_MODEL'],str(count)],
                       env=dict(host_env,Q4_LIVE_FD=str(a.fileno())),pass_fds=(a.fileno(),),check=True)
    finally:
        a.close()
        status=worker.wait(timeout=10)
    if status:
        raise RuntimeError(f'HTP worker exited with status {status}')
