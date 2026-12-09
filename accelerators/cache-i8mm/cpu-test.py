"""Paired full-model tests of only the row-alignment backport, with a separate trace."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

lab = Path.home() / "local-ai/qwen4-cpu"
work = lab / "cache-i8mm"
sys.path.insert(0, str(lab / "dflash2-stage/experiment"))
import bench


def text_hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def run(pair, arm):
    out = work / f"cpu-{pair}-{arm}"
    out.mkdir(exist_ok=True)
    if (out / "score.json").exists():
        return
    bench.lib = lab / "dec07-mtp-update/build/bin" if arm == "control" else work / ("trace-bin" if arm == "trace" else "cpu-bin")
    with bench.server(out, "iq", "k8", 8192) as p:
        maps = Path(f"/proc/{p.pid}/maps").read_text()
        for name in ("libllama.so", "libggml-cpu.so"):
            assert str(bench.lib / name) in maps
        prose = bench.chat(bench.chat_prompt, 320)
        fixed = bench.benchmark.measure(bench.benchmark.prompts()["reason"], 64)
        edit = bench.coding("parser")
    bench.save(out / "responses.json", {"prose": prose, "fixed": fixed, "edit": edit})
    score = dict(pair=pair, arm=arm, prose_s=prose["seconds"], prose_ttft=prose["ttft"],
                 prose_tps=prose["timings"]["predicted_per_second"], prose_n=prose["timings"]["predicted_n"],
                 prose_hash=text_hash(prose["text"]), fixed_ids=fixed["token_sha256"], fixed_pp=fixed["prompt_tps"],
                 fixed_tg=fixed["reply_tps"], edit_s=edit["checked_seconds"], edit_n=edit["timings"]["predicted_n"],
                 edit_pass=edit["passed"], edit_hash=text_hash(edit["text"]))
    bench.save(out / "score.json", score)
    print(out.name, round(score["prose_tps"], 2), score["edit_pass"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="store_true")
    if parser.parse_args().trace:
        run(1, "trace")
    else:
        for pair in range(1, 5):
            for arm in (("control", "i8mm") if pair % 2 else ("i8mm", "control")):
                run(pair, arm)
