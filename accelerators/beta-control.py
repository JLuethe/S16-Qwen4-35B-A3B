"""Private b12973 probe for the recurrent beta/alpha projection dispatch."""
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
out.mkdir()
i=text.index('void ggml_compute_forward_mul_mat(')
j=text.index('// ggml_compute_forward_mul_mat_id',i)
part=text[i:j]
needle='    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {'
assert part.count(needle)==1
part=part.replace(needle,'''    const bool beta=strncmp(dst->name,"beta_alpha-",11)==0 && (getenv("X2_BETA_ALL") || strcmp(dst->name,"beta_alpha-0")==0);
    const bool narrow=beta && getenv("X2_BETA_GENERIC");
    if (beta && !params->ith) fprintf(stderr,"beta_control threads=%d generic=%d\\n",params->nth,(int)narrow);
    if (!narrow && ggml_compute_forward_mul_mat_tiled(params, dst)) {
        if (beta && !params->ith) fprintf(stderr,"beta_tiled\\n");''')
part=part.replace('if (!params->use_ref && src1_cont)', 'if (!narrow && !params->use_ref && src1_cont)')
part=part.replace('if (!params->use_ref && src1->type != vec_dot_type)', 'if (!narrow && !params->use_ref && src1->type != vec_dot_type)')
part=part.replace('int64_t num_rows_per_vec_dot = vec_dot_num_rows;', 'int64_t num_rows_per_vec_dot = narrow?1:vec_dot_num_rows;')
assert part.count('!narrow')==3 and 'narrow?1' in part
needle='        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot,'
assert part.count(needle)==1
part=part.replace(needle, r'''        if (beta && getenv("X2_SINGLE_ROW")) num_rows_per_vec_dot = 1;
        if (beta && !ith && !strcmp(dst->name, "beta_alpha-0"))
            fprintf(stderr, "beta_rows %ld chunk %ld\n", (long)num_rows_per_vec_dot, (long)(ir0_end-ir0_start));
'''+needle)
text=text[:i]+part+text[j:]
copy=out/'ggml-cpu.c'
copy.write_text(text)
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
