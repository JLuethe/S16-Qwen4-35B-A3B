#!/usr/bin/env python3
"""Run as the first workload after a server restart for a cold code-edit comparison."""
import argparse
import json
from pathlib import Path
from benchmark import measure, prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompt = prompts()["edit"]
    first = measure(prompt, 128)
    repeated = [measure(prompt, 128) for _ in range(3)]
    changed = measure(prompt.replace("scale_", "multiply_").replace("offset", "adjustment"), 128)
    args.output.write_text(json.dumps({"first_after_restart": first, "repeats": repeated,
                                      "changed_edit": changed}, indent=2) + "\n")


if __name__ == "__main__":
    main()
