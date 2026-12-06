#!/usr/bin/env python3
"""Time a practical, uncached chat through the OpenAI-compatible endpoint."""
import argparse
import json
import statistics
from pathlib import Path
from benchmark import post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompt = ("I run a small library with two staff members. Give me four practical steps for handling book "
              "returns during a busy Saturday. For each step explain who does it and why. Use a numbered list.")
    records = []
    for _ in range(4):
        response = post("v1/chat/completions", {"model": "qwen4-cpu",
                        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42,
                        "max_tokens": 320, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
        timings = response["timings"]
        records.append({"reply": response["choices"][0]["message"]["content"],
                        "end": response["choices"][0]["finish_reason"], "timings": timings})
    result = {"prompt": prompt, "first": records[0], "measured": records[1:],
              "median_generation_tps": statistics.median(r["timings"]["predicted_per_second"] for r in records[1:])}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["median_generation_tps"], "tokens/s")


if __name__ == "__main__":
    main()
