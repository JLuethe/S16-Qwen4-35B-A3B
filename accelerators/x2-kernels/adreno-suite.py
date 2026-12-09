"""Benchmark the Qwen4 block-0 projection and its sigmoid gate on the Zenbook X2."""
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
from pathlib import Path

lab = Path(os.environ.get("AI_ROOT", Path.home() / "local-ai/qwen4-cpu"))
work = Path(os.environ.get("X2_WORK", lab / "adreno-tiled"))
model, = (lab / "models/UD-IQ4_XS").glob("*00001*.gguf")
vendor = lab / "accel-research"
battery = Path("/sys/class/power_supply/qcom-battmgr-bat")
rng = random.Random(42)
report = {
    "model_shard": model.name, "kernel": platform.release(),
    "power_start": (battery / "status").read_text().strip(),
    "battery_start": int((battery / "capacity").read_text()),
    "power_profile": subprocess.check_output(["powerprofilesctl", "get"], text=True).strip(),
    "source_revisions": {path: subprocess.check_output(
        ["git", "-C", lab / path, "rev-parse", "HEAD"], text=True).strip()
        for path in ("dec07-mtp-update/src", "accel-research/unified-src")},
    "spirv_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(work.glob("*.spv"))},
    "samples": [],
}
output = work / "adreno-tiled.json"


def run(phase, rep, batch, arm, tile=4):
    vk = arm.startswith("vk")
    lib = vendor / "unified-build/bin" if vk else lab / "dec07-mtp-update/build/bin"
    env = dict(os.environ, LD_LIBRARY_PATH=str(lib), OMP_NUM_THREADS="12",
               OMP_DYNAMIC="FALSE", OMP_PROC_BIND="true",
               OMP_PLACES=",".join("{%d}" % i for i in range(6, 18)))
    shader = work / ("q5k.spv" if tile == 4 else f"tile{tile}.spv")
    asset = vendor / "tuned-accel/libggml-vulkan.so" if vk else shader
    runner = work / ("projection-vk" if vk else "projection")
    cmd = ["uclampset", "-m", "0", "-M", "560", "taskset", "-c", "6-17",
           runner, model, arm, str(batch), asset, str(tile)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    log = work / f"{phase}-{rep}-{batch}-{arm}-{tile}.log"
    log.write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise RuntimeError(f"{log}: exit {proc.returncode}: {proc.stderr[-800:]}")
    row = dict(phase=phase, start=rep, batch=batch, mode=arm, tile=tile)
    for line in proc.stdout.splitlines():
        key, value = line.split(" ", 1)
        if key in ("sample_ms", "dispatch_ms"):
            row.setdefault(key, []).append(float(value))
        elif key in ("relative_rms", "peak_fraction", "prepare_ms"):
            row[key] = float(value)
    if len(row["sample_ms"]) != 9 or "peak_fraction" not in row:
        raise RuntimeError(f"Incomplete measurements in {log}")
    median = statistics.median(row["sample_ms"])
    row["median_ms"] = median
    report["samples"].append(row)
    output.write_text(json.dumps(report, indent=2)+"\n")
    print(phase, rep, batch, arm, tile, round(median, 3), flush=True)
    return median


# Select a tile on the large prompt independently of the three confirmation rounds.
candidates = [16, 32, 64]
rng.shuffle(candidates)
best = min(candidates, key=lambda tile: run("sweep", 0, 214, "gpu-timed", tile))
report["selected_tile"] = best
for rep in range(1, 4):
    cases = [(batch, mode, tile) for batch in (1, 8, 32, 64, 214) for mode, tile in (
        ("cpu", 4), ("vk", 4), ("gpu-timed", 4), ("gpu-timed", best),
        ("cpu-gate", 4), ("vk-gate", 4), ("gpu-bounce", best), ("gpu-resident", best))]
    rng.shuffle(cases)
    for batch, arm, tile in cases:
        run("confirm", rep, batch, arm, tile)
report["power_end"] = (battery / "status").read_text().strip()
report["battery_end"] = int((battery / "capacity").read_text())
output.write_text(json.dumps(report, indent=2)+"\n")
