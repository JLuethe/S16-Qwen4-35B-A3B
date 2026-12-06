#!/usr/bin/env python3
"""Retrieve a marker near the start of a long local chat prompt."""
import argparse
import json
import time
from pathlib import Path
from benchmark import post
from quality import chat


def tokens(text):
    return len(post("tokenize", {"content": text})["tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target_tokens", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    header = "In this inventory the marker for cabinet A is CEDAR-491.\n"
    filler = "Shelf number 28 holds cables, adapters and two blank paper notebooks.\n"
    question = "\nWhat is the exact marker for cabinet A? Answer only with the marker."
    count = max(1, (args.target_tokens - tokens(header + question)) // tokens(filler))
    prompt = header + filler * count + question
    size = tokens(prompt)
    start = time.monotonic()
    reply = chat([{"role": "user", "content": prompt}])
    record = {"actual_input_tokens_before_template": size, "seconds": time.monotonic() - start, "reply": reply}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(record)
    if "CEDAR-491" not in reply:
        raise SystemExit("Recall check failed.")


if __name__ == "__main__":
    main()
