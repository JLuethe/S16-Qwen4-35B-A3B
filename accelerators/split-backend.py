"""Build a private CPU backend from pinned ggml sources and existing build objects."""
from pathlib import Path
import json
import os
import shlex
import subprocess
import sys

root=Path(os.environ['V1'])
src=root/'llama.cpp'
out=Path(sys.argv[1]).resolve()
pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
if pin!='59b716523f1ba73be12a9f0f51eb4c072b7fa523':
    raise ValueError(pin)
unit=src/'ggml/src/ggml-cpu/ggml-cpu.c'
entry,=[r for r in json.loads((root/'build/compile_commands.json').read_text()) if Path(r['file'])==unit]
cwd=Path(entry['directory'])
text=unit.read_text()
needle='                ggml_compute_forward_mul_mat(params, tensor);'
if text.count(needle)!=1:
    raise ValueError('unexpected CPU dispatch')
replacement=r"""
                extern int x2_prefix_rows(const struct ggml_tensor *, int);
                const int prefix = x2_prefix_rows(tensor, params->ith);
                if (prefix == 0) {
                    ggml_compute_forward_mul_mat(params, tensor);
                } else {
                    // Thread-local descriptors keep graph extents and storage intact.
                    struct ggml_tensor input = *tensor->src[1], output = *tensor;
                    GGML_ASSERT(prefix == 12 && input.ne[1] == 16 && output.ne[1] == 16);
                    if (params->ith == 0) {
                        float *tail = (float *)output.data + prefix*output.ne[0];
                        for (int j=0; j<4*output.ne[0]; j++) tail[j]=NAN;
                    }
                    input.ne[1] = output.ne[1] = prefix;
                    input.nb[2] = input.nb[3] = prefix*input.nb[1];
                    output.nb[2] = output.nb[3] = prefix*output.nb[1];
                    output.src[1] = &input;
                    ggml_compute_forward_mul_mat(params, &output);
                }"""
if sys.argv[2:]==['--profile']:
    before="        const int n_fused = ggml_cpu_try_fuse_ops"
    after="        if (node_n + 1 < cgraph->n_nodes) {\n            ggml_barrier(state->threadpool);\n        }"
    if text.count(before)!=1 or text.count(after)!=1:
        raise ValueError("unexpected graph loop")
    text=text.replace(before, """        extern void x2_record(const struct ggml_tensor *,int,double);
        struct timespec x2_start, x2_end;
        if (!state->ith) clock_gettime(CLOCK_MONOTONIC,&x2_start);
"""+before).replace(after,after+"""
        if (!state->ith) {
            clock_gettime(CLOCK_MONOTONIC,&x2_end);
            x2_record(node,n_fused,1e6*(x2_end.tv_sec-x2_start.tv_sec)+(x2_end.tv_nsec-x2_start.tv_nsec)*.001);
        }""")
elif sys.argv[2:]:
    raise ValueError("unexpected option")
copy=out/'ggml-cpu.c'
copy.write_text(text.replace(needle,replacement))
cc=shlex.split(entry['command'])
obj=cc[cc.index('-o')+1]
cc[cc.index('-o')+1]=str(out/'prefix.o')
cc[cc.index(str(unit))]=str(copy)
subprocess.run(cc,cwd=cwd,check=True)
ld=shlex.split((cwd/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
ld[ld.index(obj)]=str(out/'prefix.o')
ld[ld.index('-o')+1]=str(out/'libggml-cpu.so.1')
ld=[arg for arg in ld if not arg.startswith('-Wl,--dependency-file=')]
subprocess.run(ld,cwd=cwd,check=True)
