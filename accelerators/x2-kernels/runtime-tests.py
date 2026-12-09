"""Paired fresh starts using the A16 experiment's existing streaming and sandbox harness."""
import hashlib
import json
import os
from pathlib import Path
import sys

lab = Path(os.environ.get("AI_ROOT", Path.home() / "local-ai/qwen4-cpu"))
work = Path(os.environ.get("X2_WORK", lab / "x2-kernels"))
sys.path.insert(0, str(lab / "dflash2-stage/experiment"))
import bench

builds = {"b13056": lab / "dec07-mtp-update/build/bin",
          "b13084": work / "build/bin"}
for pair in range(1, 4):
    for version in (list(builds) if pair % 2 else list(reversed(builds))):
        out = work / f"pair-{pair}-{version}"
        out.mkdir(exist_ok=True)
        if (out / "score.json").exists():
            continue
        bench.lib = builds[version]
        with bench.server(out, "iq", "k8", 8192) as server:
            maps = Path(f"/proc/{server.pid}/maps").read_text().splitlines()
            for library in ["libllama.so", "libggml-cpu.so"]:
                loaded = {line.split()[-1] for line in maps if "/"+library in line}
                assert loaded and all(Path(p).parent == bench.lib for p in loaded), loaded
            prose = bench.chat(bench.chat_prompt, 320)
            fixed = bench.benchmark.measure(bench.benchmark.prompts()["reason"], 64)
            edit = bench.coding("parser")
        bench.save(out / "responses.json", {"prose": prose, "fixed": fixed, "edit": edit})
        result = {"version": version, "pair": pair, "fixed_ids": fixed["token_sha256"],
                  "prose_hash": hashlib.sha256(prose["text"].encode()).hexdigest(),
                  "edit_hash": hashlib.sha256(edit["text"].encode()).hexdigest(),
                  "edit_pass": edit["passed"], "edit_seconds": edit["checked_seconds"],
                  "prose_seconds": prose["seconds"], "prose_ttft": prose["ttft"]}
        for key in ["prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second"]:
            result[key] = prose["timings"][key]
        result["fixed_prefill"] = fixed.get("prompt_tps")
        result["fixed_decode"] = fixed["reply_tps"]
        bench.save(out / "score.json", result)
        print(json.dumps(result), flush=True)
