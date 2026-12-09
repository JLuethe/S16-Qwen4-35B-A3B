"""Read missing GGUF pages before comparing two model layouts on a 48 GB machine."""
import ctypes
import mmap
import os
from pathlib import Path
from time import monotonic

PAGE = os.sysconf('SC_PAGE_SIZE')
LIBC = ctypes.CDLL(None,use_errno=True)
LIBC.mincore.argtypes = [ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
LIBC.mincore.restype = ctypes.c_int


def cached(file):
    size = os.fstat(file.fileno()).st_size
    pages = bytearray((size + PAGE-1)//PAGE)
    vector = (ctypes.c_ubyte * len(pages)).from_buffer(pages)
    with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as region:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(region))
        if LIBC.mincore(addr,size,vector):
            raise OSError(ctypes.get_errno(), 'mincore')
    return pages


def warm(shards):
    start = monotonic()
    buffer = bytearray(2 << 20)
    chunk_pages = len(buffer)//PAGE
    before = {}
    after = {}
    for attempt in range(3):
        for shard in shards:
            with shard.open('rb',buffering=0) as file:
                pages = cached(file)
                before.setdefault(shard.name, pages.count(1)/len(pages))
                for pos in range(0,len(pages),chunk_pages):
                    if 0 in pages[pos:pos+chunk_pages]:
                        file.seek(pos*PAGE)
                        file.readinto(buffer)
        for shard in shards:
            with shard.open('rb') as file:
                pages = cached(file)
                after[shard.name] = pages.count(1)/len(pages)
        if min(after.values()) >= .999:
            break
    return dict(before=before, after=after, elapsed_s=monotonic()-start)
