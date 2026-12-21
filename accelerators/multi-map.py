"""Read only GGUF metadata, without paging in weights."""
from pathlib import Path
import os
import sys
sys.path.insert(0,os.environ['V1']+'/llama.cpp/gguf-py')
from gguf import GGUFReader

path=Path(os.environ['Q4_MODEL'])
for i in (1,2):
    gg=GGUFReader(str(path).replace('00001-of',f'{i:05}-of'))
    for t in gg.tensors:
        if t.name.endswith(('.attn_qkv_gate.weight','.attn_q.weight')):
            print(i,t.name,t.tensor_type.name,*t.shape)
