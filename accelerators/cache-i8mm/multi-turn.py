"""Exercise checkpoint thinning inside the 8K slot with 512-token spacing."""
import importlib.util
import json
from pathlib import Path

path = Path(__file__).with_name("cache-test.py")
spec = importlib.util.spec_from_file_location("cache_test", path)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def run(rep, arm):
    out = cache.work / f"spacing-{rep}-{arm}"
    if (out / "done").exists():
        return
    out.mkdir(exist_ok=True)
    histories = [[], [], []]
    codes = ["BOX-121", "BOX-234", "BOX-347"]
    with cache.server(out, cache.control if arm == "control" else cache.candidate,
                      1536, ["--checkpoint-min-step", "512"]):
        with (out / "requests.jsonl").open("w") as f:
            for doc, turn in [(i, j) for i in range(3) for j in range(7)] + [(i, 7) for i in range(3)]:
                code, messages = codes[doc], histories[doc]
                question = "What is the incoming shipment code? Return only the code."
                if turn < 7:
                    stock = ["cables", "timers", "valves"][doc]
                    text = f"Inventory {'ABC'[doc]}. Incoming shipment code {code}.\n" if turn == 0 else ""
                    text += "".join(f"Shelf {turn*13+i+1} holds {stock} and two spare parts.\n" for i in range(13))
                    question = text + question
                messages.append(cache.capacity.user(question))
                reply = cache.capacity.request(messages, None)
                messages.append({"role": "assistant", "content": reply["answer"]})
                row = dict(rep=rep, arm=arm, doc="ABC"[doc], turn=turn+1, expected=code, **reply)
                print(json.dumps(row), file=f, flush=True)
    (out / "done").touch()
    print(out.name, "finished", flush=True)


for rep, arms in [(1, ["control", "checkpoint"]), (2, ["checkpoint", "control"])]:
    for arm in arms:
        run(rep, arm)
