"""Replay the three inventory chats against an isolated checkpoint backport."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

lab = Path.home() / "local-ai/qwen4-cpu"
work = lab / "cache-i8mm"
previous = lab / "followup-dec06"
sys.path.insert(0, str(previous / "dec07-cache-capacity"))
import capacity

control = lab / "dec07-mtp-update/build/bin"
candidate = work / "checkpoint-bin"


@contextmanager
def server(out, lib, budget, extra):
    args = json.loads((previous / "dec07-document-reuse/default/config.json").read_text())["args"]
    args[next(i for i, arg in enumerate(args) if arg.endswith("/llama-server"))] = str(lib / "llama-server")
    args[args.index("--cache-ram") + 1] = str(budget)
    args.extend(extra)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 18187)) == 0:
            raise RuntimeError("benchmark port 18187 is in use")
    if not capacity.trials.ac() or capacity.trials.power() != "power-saver":
        raise RuntimeError("power conditions differ from the baseline")
    env = dict(os.environ, LD_LIBRARY_PATH=str(lib))
    (out / "launch.json").write_text(json.dumps(args, indent=2))
    with (out / "server.log").open("w") as log:
        p = subprocess.Popen(args, env=env, stdout=log, stderr=log)
        stop = threading.Event()
        def monitor():
            with (out / "memory.jsonl").open("w") as f:
                while not stop.is_set() and p.poll() is None:
                    try:
                        sample = capacity.trials.sample(p.pid)
                        stats = Path(f"/proc/{p.pid}/status").read_text().splitlines()
                        sample["anon_kib"] = next((int(s.split()[1]) for s in stats if s.startswith("RssAnon:")), 0)
                    except (FileNotFoundError, ProcessLookupError):
                        return
                    print(json.dumps(sample), file=f, flush=True)
                    if not sample["ac"] or sample["temp"]["cpu-"] >= 85 or sample["memory_kib"]["MemAvailable"] < 800 * 1024:
                        p.terminate()
                        return
                    stop.wait(1)
        t = threading.Thread(target=monitor, daemon=True)
        t.start()
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError(f"server exited during load {p.returncode}")
                try:
                    with urlopen("http://127.0.0.1:18187/health", timeout=2) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("server load")
            maps = Path(f"/proc/{p.pid}/maps").read_text()
            for name in ("libllama.so", "libggml-cpu.so", "libllama-server-impl.so"):
                assert str(lib / name) in maps
            yield
        finally:
            stop.set()
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            t.join()


def run(rep, label, budget):
    out = work / f"cache-{rep}-{label}-{budget}"
    out.mkdir(exist_ok=True)
    if (out / "done").exists():
        return
    docs = [capacity.document(i) for i in range(3)]
    questions = ["", "What is the outbound shipment code? Return only the code.",
                 "What is the inspection code? Return only the code."]
    with server(out, control if label == "control" else candidate, budget, []):
        with (out / "requests.jsonl").open("w") as f:
            for index, q in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]:
                messages, codes = docs[index]
                if q:
                    messages.append(capacity.user(questions[q]))
                reply = capacity.request(messages, None)
                messages.append({"role": "assistant", "content": reply["answer"]})
                result = dict(rep=rep, arm=label, budget=budget, doc="ABC"[index], turn=q+1,
                              expected=codes[q], **reply)
                print(json.dumps(result), file=f, flush=True)
                if reply["answer"] != codes[q]:
                    raise ValueError(result)
    (out / "done").touch()
    print(out.name, "finished", flush=True)


if __name__ == "__main__":
    order = [("control", 512), ("checkpoint", 512), ("checkpoint", 1536), ("control", 1536)]
    for rep, sequence in [(1, order), (2, reversed(order))]:
        for arm, budget in sequence:
            run(rep, arm, budget)
