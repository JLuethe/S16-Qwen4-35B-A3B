"""Audit b12973 HTP import support and the upper bound on one full projection pass."""
import json,os,re,subprocess
from pathlib import Path
root=Path(os.environ['V1'])/'llama.cpp'
sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
assert sha=='59b716523f1ba73be12a9f0f51eb4c072b7fa523'
text=subprocess.check_output(['git','show','HEAD:ggml/src/ggml-hexagon/ggml-hexagon.cpp'],cwd=root,text=True)
caps={k:v=='true' for k,v in re.findall(r'/\* \.(\w+)\s*= \*/ (true|false),',text[text.rindex('static void ggml_backend_hexagon_device_get_props'):].split('};',1)[0])}
assert caps['async'] and caps['events'] and not caps['buffer_from_host_ptr']
assert re.search(r'\.buffer_from_host_ptr\s*= \*/ NULL',text)
base=Path(__file__).parent
assert 'int columns(int i){ return i%4==3?8192:12288; }' in (base/'multi-link.h').read_text()
worker=(base/'multi-worker.cpp').read_text()
host=(base/'multi-host.cpp').read_text()
assert 'ggml_backend_tensor_set(job.x,slot.input' in worker and 'ggml_backend_tensor_get(job.y,slot.output' in worker
assert 'ggml_backend_tensor_get(t,slot.input' in host and 'std::memcpy(p,slot.output' in host
inputs=40*4*2048*4
outputs=(30*12288+10*8192)*4*4
print(json.dumps(dict(source=sha,caps=caps,layers=40,rows=4,input_bytes=inputs,
    output_bytes=outputs,staged_copy_payload=2*(inputs+outputs)),indent=2))
