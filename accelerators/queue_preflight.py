"""Check the pinned X2 HTP runtime without loading it or opening a device."""
from pathlib import Path


def queue_runtime(env):
    if 'DSPQUEUE_DISABLE_QM' in env:
        raise ValueError('Queue Monitor disabled')
    if any(not env.get(k) or ':' in env[k] or not Path(env[k]).is_absolute()
           for k in ('LAB_LIB','RPC')):
        raise ValueError('expected absolute HTP and FastRPC directories')
    # multi.py puts LAB_LIB before RPC in the worker search path.
    choices = [Path(env[k])/'libcdsprpc.so' for k in ('LAB_LIB','RPC')]
    library = next((p for p in choices if p.is_file()), None)
    if not library or library.stat().st_size > 32*1024*1024:
        raise ValueError('missing or oversized CDSP driver')
    data = library.read_bytes()
    if not all(s in data for s in (b'DSPQUEUE_DISABLE_QM', b'Queue Monitor supported on DSP')):
        raise ValueError('pinned X2 Queue Monitor support absent')
    return library.resolve()
