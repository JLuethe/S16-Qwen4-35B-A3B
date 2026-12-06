#!/usr/bin/env python3
"""Time uncached streaming Qwen retrieval requests on the local benchmark server."""
import argparse
import json
import time
from urllib.request import Request, urlopen


def post(path, payload):
    request = Request("http://127.0.0.1:8080" + path, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=200)


def token_count(text):
    with post("/tokenize", {"content": text}) as response:
        return len(json.load(response)["tokens"])


def measure(target, repeat):
    expected = f"CEDAR-{491 + repeat}"
    header = f"The reference identifier is {expected}. Read this inventory.\n"
    line = "Shelf number 28 holds cables, adapters and two blank paper notebooks.\n"
    question = "\nWhat is the reference identifier? Output only the identifier."
    prompt = header + line * max(1, (target - token_count(header + question)) // token_count(line)) + question
    tokens = token_count(prompt)
    payload = {"model": "qwen4-cpu", "messages": [{"role": "user", "content": prompt}], "stream": True,
               "temperature": 0, "cache_prompt": False, "max_tokens": 48,
               "chat_template_kwargs": {"enable_thinking": False}}
    chunks = []
    first = None
    timings = {}
    start = time.monotonic()
    with post("/v1/chat/completions", payload) as response:
        for event in response:
            if not event.startswith(b"data: ") or event[6:].strip() == b"[DONE]":
                continue
            row = json.loads(event[6:])
            timings = row.get("timings") or timings
            for choice in row.get("choices", []):
                content = choice.get("delta", {}).get("content") or ""
                if content:
                    if first is None:
                        first = time.monotonic() - start
                    chunks.append(content)
    reply = "".join(chunks)
    return {"target": target, "tokens": tokens, "ttft": first, "elapsed": time.monotonic() - start,
            "answer": reply, "correct": expected in reply, "timings": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+")
    args = parser.parse_args()
    for size in args.sizes:
        for i in range(3):
            row = measure(size, i)
            print(json.dumps(row), flush=True)
            if not row["correct"]:
                raise SystemExit("Retrieval check failed.")


if __name__ == "__main__":
    main()
