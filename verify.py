#!/usr/bin/env python3
"""Check chat health and the actual resident and locked lookup-table pages."""
import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

TABLE = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"


def table_stats(pid):
    rss = locked = mapped = lock_flagged = 0
    mapping_size = 0
    table_mapping = False
    with Path(f"/proc/{pid}/smaps").open() as maps:
        for line in maps:
            if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
                table_mapping = line.rstrip().endswith("/" + TABLE)
            elif table_mapping and line.startswith("Size:"):
                mapping_size = int(line.split()[1])
                mapped += mapping_size
            elif table_mapping and line.startswith("VmFlags:") and "lo" in line.split()[1:] and "lf" not in line.split()[1:]:
                lock_flagged += mapping_size
            elif table_mapping and line.startswith("Rss:"):
                rss += int(line.split()[1])
            elif table_mapping and line.startswith("Locked:"):
                locked += int(line.split()[1])
    return {"mapped_kib": mapped, "lock_flagged_kib": lock_flagged, "rss_kib": rss, "locked_kib": locked}


def table_memory(pid):
    info = table_stats(pid)
    return info["rss_kib"] / 1048576, info["locked_kib"] / 1048576


def file_residency(pid):
    with Path(f"/proc/{pid}/maps").open() as maps:
        path = next(line.split(maxsplit=5)[5].rstrip() for line in maps if line.rstrip().endswith("/" + TABLE))
    result = subprocess.check_output(["fincore", "--bytes", "--json", "--output", "PAGES,RES,SIZE", path])
    return json.loads(result)["fincore"][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", default="qwen4-cpu.service")
    args = parser.parse_args()
    pid = int(subprocess.check_output(["systemctl", "show", args.unit, "-p", "MainPID", "--value"]))
    if pid <= 1:
        raise SystemExit("The service has no running main process.")
    stats = table_stats(pid)
    rss, locked = (stats[k] / 1048576 for k in ("rss_kib", "locked_kib"))
    # smaps uses KiB and rounds the pinned file mapping to the host page size.
    residency = file_residency(pid)
    file_size = 11520258240
    page_size = os.sysconf("SC_PAGE_SIZE")
    table_kib = math.ceil(file_size / page_size) * page_size // 1024
    with urlopen("http://127.0.0.1:8080/health", timeout=5) as res:
        health = json.load(res)["status"]
    payload = {"model": "qwen4-cpu", "temperature": 0, "max_tokens": 256,
               "messages": [{"role": "user", "content": "What is 27 times 14? Answer with just the number."}],
               "chat_template_kwargs": {"enable_thinking": False}}
    request = Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as res:
        reply = json.load(res)["choices"][0]["message"]["content"]
    print(json.dumps({"health": health, "reply": reply, "table_resident_GiB": round(rss, 3),
                      "table_locked_GiB": round(locked, 3), "mapping": stats, "file_residency": residency}, indent=2))
    if health != "ok" or not re.search(r"\b378\b", reply) or not (stats["mapped_kib"] == stats["lock_flagged_kib"] == table_kib
            and stats["locked_kib"] > 0 and residency["size"] == file_size
            and residency["pages"] == math.ceil(file_size / page_size)):
        raise SystemExit("Health, arithmetic, or table residency check failed.")


if __name__ == "__main__":
    main()
