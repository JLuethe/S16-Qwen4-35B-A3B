"""Run isolated projection processes and keep samples from validated models only."""
import json
import math
import os
import argparse
import statistics
import subprocess
from pathlib import Path

lab = Path(os.environ.get("AI_ROOT", Path.home() / "local-ai/qwen4-cpu"))
work = Path(os.environ.get("X2_WORK", lab / "x2-kernels"))
model, = (lab / "models/UD-IQ4_XS").glob("*00001*.gguf")
env = dict(os.environ, LD_LIBRARY_PATH=str(lab / "dec07-mtp-update/build/bin"),
           OMP_NUM_THREADS="12", OMP_DYNAMIC="FALSE", OMP_PROC_BIND="true",
           OMP_PLACES=",".join("{%d}" % i for i in range(6, 18)))
parser = argparse.ArgumentParser()
suite = parser.add_mutually_exclusive_group()
suite.add_argument("--extended", action="store_true", help="measure prompt batches 64 and 214")
suite.add_argument("--timestamps", action="store_true",
                  help="compare CPU, ordinary GPU and timestamped GPU on all five batches")
args = parser.parse_args()
output = work / ("extended.json" if args.extended else "projections.json")
batches = (64, 214) if args.extended else (1, 8, 32)
arms = ["cpu", "sme", "gpu"]
phase_keys = ("dispatch_ms", "input_ms", "submit_ms", "wait_ms", "readback_ms")
if args.timestamps:
    output = work / "timestamps.json"
    batches = (1, 8, 32, 64, 214)
    arms = ["cpu", "gpu", "gpu-timed"]
rows = []
for rep in range(3):
    for batch in batches:
        for mode in arms[rep:] + arms[:rep]:
            log = work / f"projection-{rep+1}-{batch}-{mode}.log"
            cmd = ["uclampset", "-m", "0", "-M", "560", "taskset", "-c", "6-17",
                   str(work/"projection"), str(model), mode, str(batch), str(work/"q5k.spv")]
            run = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
            log.write_text(run.stdout + run.stderr)
            if run.returncode:
                raise RuntimeError(f"{log.name}: {run.returncode}: {run.stderr[-800:]}")
            samples = []
            phases = {key: [] for key in phase_keys}
            row = dict(batch=batch, mode=mode, start=rep+1)
            for line in run.stdout.splitlines():
                key, value = line.split(" ", 1)
                if key == "sample_ms":
                    samples.append(float(value))
                elif key in phases:
                    phases[key].append(float(value))
                elif key == "device":
                    row[key] = value
                else:
                    row[key] = float(value)
            assert len(samples)==9 and all(math.isfinite(t) and t>0 for t in samples)
            row.update(samples_ms=samples, median_ms=statistics.median(samples),
                       p95_ms=statistics.quantiles(samples, n=100, method="inclusive")[94])
            if mode == "gpu-timed":
                if any(len(values) != len(samples) for values in phases.values()):
                    raise ValueError(f"{log.name}: incomplete timestamp samples")
                for i, wall_ms in enumerate(samples):
                    dispatch = phases["dispatch_ms"][i]
                    host_total = sum(phases[key][i] for key in phase_keys if key != "dispatch_ms")
                    # The outer host interval includes these phases and can include descheduling.
                    # Allow a few ns for rounding the individual measurements to six decimals.
                    if not (0 < dispatch <= wall_ms and 0 <= host_total <= wall_ms + 0.000005):
                        raise ValueError(f"{log.name}: inconsistent timers at sample {i}")
                row["phase_samples_ms"] = phases
            rows.append(row)
            output.write_text(json.dumps(rows, indent=2)+"\n")
            print(rep+1,batch,mode,row["median_ms"],row["relative_rms"],flush=True)
