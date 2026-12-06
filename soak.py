#!/usr/bin/env python3
"""Alternate fixed local requests and monitor CPU temperature and lookup-table residency."""
import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path
from benchmark import measure, prompts
from verify import table_memory, table_stats


def system_memory():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemAvailable", "SwapFree", "SwapTotal"):
            mem[name + "_kib"] = int(value.split()[0])
    events = Path("/sys/fs/cgroup/system.slice/qwen4-cpu.service/memory.events")
    if events.exists():
        mem["cgroup_events"] = dict((key, int(value)) for key, value in
                                    (row.split() for row in events.read_text().splitlines()))
    return mem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=900)
    args = parser.parse_args()
    pid = int(subprocess.check_output(["systemctl", "show", "-p", "MainPID", "--value", "qwen4-cpu"]))
    inputs = prompts()
    start = time.monotonic()
    before = table_memory(pid)
    initial_memory = system_memory()
    starting_mapping = table_stats(pid)
    samples, requests = [], []
    stop = threading.Event()
    sensors = [d / "temp" for d in Path("/sys/class/thermal").glob("thermal_zone*")
               if (d / "type").read_text().strip().startswith("cpu-")]
    if not sensors:
        raise SystemExit("No CPU temperature sensors matched this A16 sensor layout.")

    def monitor():
        while not stop.is_set():
            samples.append(max(int(sensor.read_text()) for sensor in sensors) / 1000)
            stop.wait(1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        while time.monotonic() - start < args.seconds and (not samples or max(samples) < 85):
            name = ("reason", "edit")[len(requests) % 2]
            row = measure(inputs[name], 128)
            row.pop("text")
            row.pop("tokens")
            requests.append(dict(row, workload=name, elapsed_s=time.monotonic() - start))
    finally:
        stop.set()
        thread.join()
    after = table_memory(pid)
    report = {"elapsed_s": time.monotonic() - start, "peak_c": max(samples), "request_count": len(requests),
              "initial_table_gib": before, "final_table_gib": after,
              "initial_mapping": starting_mapping, "final_mapping": table_stats(pid),
              "initial_system_memory": initial_memory, "final_system_memory": system_memory(),
              "requests": requests}
    for name in inputs:
        rates = [r["reply_tps"] for r in requests if r["workload"] == name]
        if rates:
            report[name] = {"first3": statistics.median(rates[:3]), "last3": statistics.median(rates[-3:]),
                            "median": statistics.median(rates)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "requests"}, indent=2))
    if report["elapsed_s"] < args.seconds or after[1] < 10.70:
        raise SystemExit("Stopped early at the temperature limit or table lock check failed.")


if __name__ == "__main__":
    main()
