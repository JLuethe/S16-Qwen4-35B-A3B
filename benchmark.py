#!/usr/bin/env python3
"""Benchmark a running local llama-server with fixed prompts and greedy sampling."""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path


def post(endpoint, payload):
    request = urllib.request.Request(
        f"http://127.0.0.1:8080/{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def prompts():
    prefix = (
        "A 48 GB ARM laptop runs a mixture-of-experts model locally. "
        "It has twelve fast cores and six additional cores. The embedding table is locked in RAM. "
    )
    question = "\nExplain how you would compare prompt processing with token generation."
    prefix_ids = post("tokenize", {"content": prefix * 12, "add_special": True})["tokens"]
    question_ids = post("tokenize", {"content": question, "add_special": False})["tokens"]
    reasoning = prefix_ids[:214 - len(question_ids)] + question_ids
    functions = [f"def scale_{n}(value):\n    return value * {n}\n" for n in range(1, 17)]
    edit = ("Rewrite every Python function below to accept an additional offset=0 argument "
            "and add offset to its return value. Output only the revised functions.\n\n"
            + "\n".join(functions) + "\nRevised Python:\n")
    return {"reason": reasoning, "edit": edit}


def measure(prompt, count):
    begin = time.monotonic()
    answer = post("completion", {"prompt": prompt, "temperature": 0, "seed": 42,
                                 "n_predict": count, "cache_prompt": False, "return_tokens": True})
    elapsed = time.monotonic() - begin
    timings = answer["timings"]
    tokens = answer["tokens"]
    if not (tokens and timings["prompt_n"] > 0 and timings["predicted_n"] > 0):
        raise ValueError("Completion did not yield measurable prompt and reply tokens")
    return {"prompt_n": timings["prompt_n"], "generated_n": timings["predicted_n"],
            "prompt_tps": timings["prompt_per_second"], "reply_tps": timings["predicted_per_second"],
            "seconds": elapsed, "token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            "draft_n": timings.get("draft_n", 0), "draft_n_accepted": timings.get("draft_n_accepted", 0),
            "tokens": tokens, "text": answer["content"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("use at least one measured repeat")
    records = {}
    for name, prompt in prompts().items():
        # First request for this workload is recorded separately; timed repeats re-evaluate the prompt.
        runs = [measure(prompt, 64 if name == "reason" else 128) for _ in range(args.repeats + 1)]
        records[name] = {"first": runs[0], "runs": runs[1:],
                         "median_pp": statistics.median(r["prompt_tps"] for r in runs[1:]),
                         "median_tg": statistics.median(r["reply_tps"] for r in runs[1:])}
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(" ".join(f"{name} pp={v['median_pp']:.2f} tg={v['median_tg']:.2f}"
                   for name, v in records.items()), flush=True)


if __name__ == "__main__":
    main()
