"""Isolate prompt reading from draft acceptance after observing a changed fixed reply."""
import json
import os
from pathlib import Path
import subprocess
import sys

lab = Path.home() / "local-ai/qwen4-cpu"
work = lab / "cache-i8mm"
sys.path.insert(0, str(lab / "dflash2-stage/experiment"))
import bench

for rep, arms in [(1, ["control", "i8mm"]), (2, ["i8mm", "control"])]:
    for arm in arms:
        d = work / f"no-draft-{rep}-{arm}"
        d.mkdir(exist_ok=True)
        if (d / "done").exists():
            continue
        bench.lib = lab / "dec07-mtp-update/build/bin" if arm == "control" else work / "cpu-bin"
        with bench.server(d, "iq", "none", 8192) as p:
            assert str(bench.lib / "libggml-cpu.so") in Path(f"/proc/{p.pid}/maps").read_text()
            prompt = bench.benchmark.prompts()["reason"]
            variants = [prompt[:3]+prompt[4:], prompt, prompt[:3]+prompt[2:]]
            assert [len(ids) for ids in variants] == [213, 214, 215]
            rows = []
            for ids in variants:
                row = bench.benchmark.measure(ids, 64)
                assert row["prompt_n"] == len(ids) and row["draft_n"] == 0
                rows.append(row)
            # Vary parity on an ordinary chat with an independently checked answer.
            docs = []
            for extra in range(4):
                question = ("Warehouse A, ticket CEDAR-491. Warehouse B, ticket FIR-382.\n" +
                            "Shelves have paper. " * 35 + " box"*extra +
                            "\nWhat is the ticket for warehouse A? Answer with only the ticket.")
                reply = bench.chat(question, 24)
                docs.append(dict(expected="CEDAR-491", answer=reply["text"].strip(), ttft=reply["ttft"],
                                 prompt_n=reply["timings"]["prompt_n"], pp=reply["timings"]["prompt_per_second"]))
            if rep == 1:
                subprocess.run([sys.executable, lab / "followup-dec06/grok-trials/exact-suite.py", d / "exact.json"],
                               env=dict(os.environ, PYTHONPATH=str(lab/"followup-dec06")), check=True)
            bench.save(d / "fixed.json", rows)
            bench.save(d / "docs.json", docs)
        (d / "done").touch()
        print(d.name, "finished", flush=True)
