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
parser.add_argument("--extended", action="store_true", help="measure prompt batches 64 and 214")
args = parser.parse_args()
output = work / ("extended.json" if args.extended else "projections.json")
rows = []
for rep in range(3):
    for batch in ((64, 214) if args.extended else (1, 8, 32)):
        arms = ["cpu", "sme", "gpu"]
        for mode in arms[rep:] + arms[:rep]:
            log = work / f"projection-{rep+1}-{batch}-{mode}.log"
            cmd = ["uclampset", "-m", "0", "-M", "560", "taskset", "-c", "6-17",
                   str(work/"projection"), str(model), mode, str(batch), str(work/"q5k.spv")]
            run = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
            log.write_text(run.stdout + run.stderr)
            if run.returncode:
                raise RuntimeError(f"{log.name}: {run.returncode}: {run.stderr[-800:]}")
            samples = []
            row = dict(batch=batch, mode=mode, start=rep+1)
            for line in run.stdout.splitlines():
                key, value = line.split(" ", 1)
                if key == "sample_ms":
                    samples.append(float(value))
                elif key == "device":
                    row[key] = value
                else:
                    row[key] = float(value)
            assert len(samples)==9 and all(math.isfinite(t) and t>0 for t in samples)
            row.update(samples_ms=samples, median_ms=statistics.median(samples),
                       p95_ms=statistics.quantiles(samples, n=100, method="inclusive")[94])
            rows.append(row)
            output.write_text(json.dumps(rows, indent=2)+"\n")
            print(rep+1,batch,mode,row["median_ms"],row["relative_rms"],flush=True)
