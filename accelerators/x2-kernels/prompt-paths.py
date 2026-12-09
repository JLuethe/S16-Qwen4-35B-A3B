"""Fresh full-model trials. Each arm uses the same CPU graph and pinned build within its series."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("adreno_model",here/"adreno-model.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
lab=base.lab
sys.path.insert(0,str(lab/"dflash2-stage/experiment"))
import bench


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False).encode()).hexdigest()


def state():
    values=dict(re.findall(r"^(MemAvailable|SwapFree):\s+(\d+)",Path("/proc/meminfo").read_text(),re.M))
    online=[int(p.read_text()) for p in Path("/sys/class/power_supply").glob("*/online")]
    return dict(available_kib=int(values["MemAvailable"]),swap_free_kib=int(values["SwapFree"]),
                ac=any(online) if online else Path("/sys/class/power_supply/qcom-battmgr-bat/status").read_text().strip()!="Discharging")


def coding_chat(prompt,limit):
    reply=base.stream(prompt,limit)
    return dict(text=reply["answer"],ttft=reply["ttft_s"],seconds=reply["seconds"],timings=reply["timings"])


def answer_key(log,arm):
    # Padding makes all twelve prompts large enough to exercise the batch kernel.
    prefix=("This is a library inventory audit. The staff verified every entry on the sheet. "*4)
    questions=[
        ("27 × 14","378"),("13 × 17","221"),("42 × 15","630"),("7 × 81","567"),
        ("49 + 68","117"),("836 − 479","357"),("38 × 0","0"),("144 ÷ 12","12"),
    ]
    pairs=[(f"What is {q}? Answer with only the integer.",a) for q,a in questions]
    for key in ("CEDAR-491","FIR-382","NOVA-806","COPPER-704"):
        pairs.append((f"Tray A has ticket {key}. Tray B has ZINC-972. Give just tray A's ticket.",key))
    rows=[]
    for index,(prompt,expected) in enumerate(pairs):
        start=log.stat().st_size
        r=base.stream(f"Audit {index}. "+prefix+prompt,48)
        with log.open("rb") as f:
            f.seek(start)
            dispatched=f"x2-prompt {arm} ".encode() in f.read()
        if arm!="cpu" and not dispatched: raise ValueError(f"answer {index} bypassed {arm}")
        rows.append(dict(expected=expected,actual=r["answer"].strip(),prompt_n=r["timings"]["prompt_n"],
                         dispatched=dispatched))
    if min(r["prompt_n"] for r in rows)<64: raise ValueError("answer key bypassed batch threshold")
    return rows


def trial(work,build,arm,rep,layers,daily,cold_min,q8_npu):
    tag=f"{build}-{arm}-{layers}-r{rep}"+("-daily" if daily else "")
    if cold_min!=64: tag+=f"-cold{cold_min}"
    if q8_npu: tag+="-htp"
    lib=lab/("dec07-mtp-update/build/bin" if build=="b13056" else "accel-research/unified-build/bin")
    hook=work/f"prompt-{build}.so"
    args=["uclampset","-m","0","-M","560","taskset","-c","6-17"]
    if arm!="cpu":
        args+=["env",f"LD_PRELOAD={hook}",f"X2_PROMPT_ENGINE={arm}",f"X2_PROMPT_LAYERS={layers}",f"X2_PROMPT_COLD_MIN={cold_min}"]
    args += [str(lib/"llama-server"),"-m",str(base.model),"--alias","qwen4-cpu","--host","127.0.0.1",
             "--port",str(base.port),"-t","12","-tb","12","--cpu-range","6-17","--cpu-range-batch","6-17",
             "--cpu-strict","1","--cpu-strict-batch","1","-np","1","-c","8192","--load-mode","mmap",
             "--lazy-mode","off","--no-repack","-fa","on","-ctk","f16","-ctv","f16","--cache-ram","0",
             "--no-op-offload","-ngl","0","--device","none","-lv","4"]
    if daily:
        args[args.index("--cache-ram")+1]="512"
        args+=["--spec-type","ngram-mod","--spec-ngram-mod-n-max","8"]
    env=dict(os.environ,LD_LIBRARY_PATH=str(lib))
    if build=="b12973" or arm=="vulkan":
        env["GGML_BACKEND_PATH"]=str(base.plugin if build=="b12973" else work/"stock-vulkan/bin/libggml-vulkan.so")
    else:
        env.pop("GGML_BACKEND_PATH",None)
    if q8_npu:
        plugin_dir=base.gpu/"tuned-accel"
        htp_lib=base.gpu/"linux-arm64-snapdragon/llama-b12973/lib"
        env.update(GGML_BACKEND_PATH=str(plugin_dir/"libggml-hexagon.so"),LLAMA_UNIFIED_CPU_DECODE="1",
                   LD_LIBRARY_PATH=f"{lib}:{base.gpu}/fastrpc-src/src/.libs:{htp_lib}",
                   ADSP_LIBRARY_PATH=f"{htp_lib};{base.gpu}/asus-firmware/QualcommBSP/NPU/qcnspmcdm8480/CDSP")
        names=json.loads((lab/"followup-dec06/grok-trials/iq4-projection-names.json").read_text())
        if len(set(names))!=70 or any("attn_qkv_gate" in n for n in names):
            raise ValueError("unexpected IQ4_XS Hexagon placement")
        args[args.index("--device")+1]="HTP0"
        args+=["-ot","^("+"|".join(map(re.escape,names))+")$=HTP0"]
    launcher=(daily and arm=="sme-bf16" and cold_min==512 and layers==30 and
              ((build=="b13056" and not q8_npu) or (build=="b12973" and q8_npu)))
    if launcher:
        args=[str(here/"run-sme-document")]+(["--hexagon"] if q8_npu else [])
        env.update(AI_ROOT=str(lab),X2_WORK=str(work),PORT=str(base.port),LLAMA_ARG_LOG_VERBOSITY="4")
    bench.chat=coding_chat
    states=[]
    finished=threading.Event()
    def monitor():
        while not finished.is_set():
            states.append(state())
            finished.wait(1)
    log=work/(tag+".log")
    with log.open("w") as f:
        proc=subprocess.Popen(args,env=env,stdout=f,stderr=subprocess.STDOUT)
        thread=threading.Thread(target=monitor)
        thread.start()
        try:
            deadline=time.monotonic()+150
            while time.monotonic()<deadline and proc.poll() is None:
                try:
                    with urlopen(base.measure.url+"/health",timeout=2) as reply:
                        if reply.status==200: break
                except (URLError,TimeoutError):
                    time.sleep(.25)
            else:
                raise RuntimeError(f"server failed to start: {log}")
            # Include first-use weight packing/upload in the cold short-document timing.
            long_first=daily and rep%2==0
            if long_first:
                long=base.document(7000,2)
                short=base.document(214,2)
            else:
                short=base.document(214,2)
                long=base.document(7000,2)
            prose=base.stream(bench.chat_prompt,320)
            edit=bench.coding("parser")
            # The prompt itself must enter the accelerated path for a meaningful ID comparison.
            prompt=("Library staff checked every shelf and recorded the book identifiers. "*20+
                    "Write a practical four-step checklist for handling book returns.")
            fixed=base.request("/completion",dict(prompt=prompt,temperature=0,seed=42,cache_prompt=False,
                                n_predict=64,ignore_eos=True,return_tokens=True))
            if len(fixed["tokens"])!=64 or fixed["timings"]["prompt_n"]<64:
                raise ValueError("fixed completion did not exercise batched prefill")
            decode={}
            if daily:
                small=base.request("/completion",dict(prompt="Write four practical steps for checking returned books at a busy library.",
                                   temperature=0,seed=42,cache_prompt=False,n_predict=64,ignore_eos=True,return_tokens=True))
                if len(small["tokens"])!=64 or small["timings"]["prompt_n"]>=64: raise ValueError("invalid decode control")
                decode=dict(sha=digest(small["tokens"]),timings=small["timings"])
            key=answer_key(log,arm) if daily else []
            text=log.read_text(errors="replace")
            placed=re.search(r"HTP0 model buffer size\s*=\s*([\d.]+) MiB",text)
            if q8_npu and (not placed or abs(float(placed[1])-531.25)>.01):
                raise RuntimeError("unexpected Hexagon weight allocation")
            traces=re.findall(r"x2-prompt ([a-z0-9-]+) weights=(\d+) batch=(\d+)",text)
            if arm!="cpu" and (not traces or max(int(t[1]) for t in traces)!=layers or
                              max(int(t[2]) for t in traces)<214):
                raise RuntimeError(f"missing full dispatch coverage: {traces[-4:]}")
            raw=dict(prose=prose,edit=edit,ids=fixed["tokens"])
            (work/(tag+"-responses.json")).write_text(json.dumps(raw,indent=2)+"\n")
            peak=int(re.search(r"VmHWM:\s+(\d+)",Path(f"/proc/{proc.pid}/status").read_text())[1])
            result=dict(build=build,arm=arm,layers=layers,rep=rep,model=base.model.name,
                        launcher=launcher,daily=daily,htp_weight_mib=float(placed[1]) if placed else 0,cold_min=cold_min,long_first=long_first,answer_key=key,decode_control=decode,short=short,long=long,prose_ttft=prose["ttft_s"],prose_seconds=prose["seconds"],
                        prose_sha=digest(prose["answer"]),edit_pass=edit["passed"],edit_seconds=edit["checked_seconds"],
                        edit_sha=digest(edit["text"]),fixed_sha=digest(fixed["tokens"]),fixed=fixed["timings"],
                        peak_rss_kib=peak,min_available_kib=min(s["available_kib"] for s in states),
                        min_swap_free_kib=min(s["swap_free_kib"] for s in states),ac_all=all(s["ac"] for s in states),
                        profile=subprocess.check_output(["powerprofilesctl","get"],text=True).strip(),
                        max_traced_weights=max((int(t[1]) for t in traces),default=0),
                        max_traced_batch=max((int(t[2]) for t in traces),default=0))
            (work/(tag+".json")).write_text(json.dumps(result,indent=2)+"\n")
            print(tag,round(long["ttft_s"],3),round(fixed["timings"]["predicted_per_second"],2),edit["passed"],flush=True)
        finally:
            finished.set()
            thread.join()
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("build",choices=["b13056","b12973"])
    ap.add_argument("arm",choices=["cpu","sme","vulkan","sme-parpack","sme-bf16"])
    ap.add_argument("rep",type=int)
    ap.add_argument("--layers",type=int,default=30)
    ap.add_argument("--daily",action="store_true",help="use K=8, a 512 MiB prompt cache and twelve batched exact-answer checks")
    ap.add_argument("--cold-min",type=int,default=64,help="minimum batch size to prepare a previously unused weight")
    ap.add_argument("--q8-npu",action="store_true",help="place the 70 IQ4_XS Q8 projection weights on Hexagon")
    opt=ap.parse_args()
    if opt.q8_npu and (opt.build!="b12973" or opt.arm=="vulkan"): ap.error("Hexagon requires the b12973 CPU handoff build")
    if not 64<=opt.cold_min<=512: ap.error("--cold-min must be 64..512")
    if not 1<=opt.layers<=30: ap.error("--layers must be 1..30")
    work=Path(os.environ.get("X2_WORK",lab/"prompt-paths"))
    work.mkdir(parents=True,exist_ok=True)
    trial(work,opt.build,opt.arm,opt.rep,opt.layers,opt.daily,opt.cold_min,opt.q8_npu)
