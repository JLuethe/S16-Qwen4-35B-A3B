"""Time the full Qwen model with CPU, stock Vulkan placement and the custom prompt kernel."""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

lab = Path(os.environ.get("AI_ROOT", Path.home() / "local-ai/qwen4-cpu"))
work = Path(os.environ.get("X2_WORK", lab / "adreno-tiled"))
gpu = lab / "accel-research"
lib = gpu / "unified-build/bin"
plugin = gpu / "tuned-accel/libggml-vulkan.so"
model, = (lab / "models/UD-IQ4_XS").glob("*00001*.gguf")
sys.path.insert(0, str(gpu))
import measure

# Use the existing CEDAR inventory fixture, with a private loopback server.
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
measure.url = f"http://127.0.0.1:{port}"


def request(ep, payload):
    req = Request(measure.url + ep, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def document(target, index):
    key = f"CEDAR-{491+index}"
    intro = f"The reference identifier is {key}. Read this inventory.\n"
    line = "Shelf number 28 holds cables, adapters and two blank paper notebooks.\n"
    q = "\nWhat is the reference identifier? Output only the identifier."
    prompt = intro + line * ((target-measure.nt(intro+q))//measure.nt(line)) + q
    result=stream(prompt,48)
    if result["answer"].strip()!=key:
        raise ValueError((key,result))
    return result


def stream(prompt,limit):
    payload = dict(model="qwen4-cpu", messages=[dict(role="user", content=prompt)],
                   stream=True, cache_prompt=False, temperature=0, seed=42, max_tokens=limit,
                   chat_template_kwargs={"enable_thinking": False})
    start = time.monotonic()
    first = None
    answer = ""
    timings = {}
    with measure.post("/v1/chat/completions", payload) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or b"[DONE]" in raw:
                continue
            event = json.loads(raw[6:])
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content") or ""
                if text and first is None:
                    first = time.monotonic()-start
                answer += text
    if first is None or not timings.get("prompt_n"):
        raise ValueError((answer,timings))
    return dict(ttft_s=first, seconds=time.monotonic()-start, answer=answer, timings=timings)



def test(rep, arm):
    supply=Path("/sys/class/power_supply/qcom-battmgr-bat/status")
    power_start=supply.read_text().strip()
    log = work / f"model-{rep}-{arm}.log"
    env = dict(os.environ, LD_LIBRARY_PATH=str(lib), GGML_BACKEND_PATH=str(plugin))
    args = ["uclampset", "-m", "0", "-M", "560", "taskset", "-c", "6-17", lib/"llama-server",
            "-m", model, "--alias", "qwen4-cpu", "--host", "127.0.0.1", "--port", str(port),
            "-t", "12", "-tb", "12", "--cpu-range", "6-17", "--cpu-range-batch", "6-17",
            "--cpu-strict", "1", "--cpu-strict-batch", "1", "-np", "1", "-c", "8192",
            "--load-mode", "mmap", "--lazy-mode", "off", "--no-repack", "-fa", "on",
            "-ctk", "f16", "-ctv", "f16", "--cache-ram", "0", "--no-op-offload", "-ngl", "0",
            "--device", "Vulkan0" if arm=="vulkan" else "none", "-lv", "4"]
    if arm=="vulkan":
        args += ["-ot", r"^blk\.[0-9]+\.attn_qkv_gate\.weight$=Vulkan0"]
    if arm=="custom":
        # Apply the GGML hook only to this private, one-model server.
        i=args.index(lib/"llama-server")
        args[i:i]=["env", f"LD_PRELOAD={work/'adreno-model-hook.so'}", f"X2_TILE_SHADER={work/'tile32.spv'}"]
    with log.open("w") as f:
        proc = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic()+150
            while time.monotonic()<deadline and proc.poll() is None:
                try:
                    with urlopen(measure.url+"/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.3)
            else:
                raise RuntimeError(f"server did not become ready: {log}")
            log_text=log.read_text(errors="replace")
            placement=re.search(r"Vulkan0 model buffer size\s*=\s*([\d.]+) MiB",log_text)
            if (arm=="vulkan") != bool(placement):
                raise RuntimeError(f"unexpected weight placement: {log}")
            prompt = "Write four practical steps for checking returned books at a busy library."
            fixed = request("/completion", dict(prompt=prompt, seed=42, temperature=0,
                            cache_prompt=False, n_predict=64, ignore_eos=True, return_tokens=True))
            ids = fixed["tokens"]
            if len(ids)!=64:
                raise ValueError("missing fixed output IDs")
            # Repeat the second fixture after the power-source change for a matched comparison.
            fixture_index=min(rep,2)
            docs = [document(target, fixture_index) for target in (214,7000)]
            result = dict(rep=rep, arm=arm, model=model.name, backend_revision=subprocess.check_output(
                ["git","-C",gpu/"unified-src","rev-parse","HEAD"],text=True).strip(),
                vulkan_weight_mib=float(placement[1]) if placement else 0,
                fixed_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                fixed_timings=fixed["timings"], documents=docs)
            result.update(power_start=power_start, power_end=supply.read_text().strip(),
                          server_peak_rss_kib=int(re.search(r"VmHWM:\s+(\d+)",Path(f"/proc/{proc.pid}/status").read_text())[1]))
            if arm=="custom":
                dispatches=re.findall(r"x2-tile32 calls=(\d+) weights=(\d+) batch=(\d+)",log.read_text())
                if not dispatches or max(int(row[2]) for row in dispatches)<214:
                    raise RuntimeError("custom shader did not run on the document")
                result["last_dispatch_report"] = list(map(int,dispatches[-1]))
            return result
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--custom-only", action="store_true", help="run two fresh custom-kernel starts")
    group.add_argument("--power-pair", action="store_true", help="repeat a matched Vulkan and CPU pair after a power-source change")
    options=parser.parse_args()
    if options.custom_only:
        orders=(("custom",),("custom",))
        filename="adreno-model-custom.json"
    elif options.power_pair:
        orders=(("vulkan","cpu"),)
        filename="adreno-model-power-pair.json"
    else:
        orders=(("cpu","vulkan"),("vulkan","cpu"))
        filename="adreno-model.json"
    output=work/filename
    results = []
    for rep, arms in enumerate(orders, start=3 if options.power_pair else 1):
        for arm in arms:
            row = test(rep,arm)
            results.append(row)
            output.write_text(json.dumps(results,indent=2)+"\n")
            print(rep, arm, [d["ttft_s"] for d in row["documents"]], flush=True)
