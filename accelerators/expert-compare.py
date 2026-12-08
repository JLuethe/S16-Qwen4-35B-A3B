"""Compare native IQ4_XS weight decoding and Q8_K dots against separate CPU references."""
import csv
import json
import math
import sys
from pathlib import Path


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def errors(reference, candidate):
    if not all(math.isfinite(x) for x in reference + candidate):
        raise ValueError("non-finite output")
    residual = [actual - expected for actual, expected in zip(candidate, reference, strict=True)]
    return {
        "max_abs": max(map(abs, residual)),
        "relative_rms": math.sqrt(sum(x*x for x in residual) / sum(x*x for x in reference)),
    }


def compare(directory, candidate_dir):
    summaries = []
    for layer in (0, 20, 39):
        for expert in (0, 127):
            reference = rows(directory / f"reference-{layer}-{expert}.tsv")
            emulation = rows(candidate_dir / f"emulation-{layer}-{expert}.tsv")
            for projection in ("gate", "up"):
                name = f"blk.{layer}.ffn_{projection}_exps.weight"
                original = [r for r in reference if r["tensor"] == name]
                actual = [r for r in emulation if r["tensor"] == name]
                expected_keys = [(str(expert), str(i)) for i in range(512)]
                for data in (original, actual):
                    if [(r["expert"], r["row"]) for r in data] != expected_keys:
                        raise ValueError(f"bad rows in {name} for expert {expert}")
                floating = [float(r["dot"]) for r in original]
                production = [float(r["q8_cpu"]) for r in actual]
                raw = errors(floating, [float(r["floating"]) for r in actual])
                q8 = errors(production, [float(r["q8_emulated"]) for r in actual])
                # The reference TSV is rounded to twelve significant digits.
                if raw["relative_rms"] > 1e-11 or raw["max_abs"] > 1e-9:
                    raise ValueError(f"{name}: floating reference mismatch: {raw}")
                if q8["relative_rms"] > 1e-5 or q8["max_abs"] > 1e-5 * max(1, max(map(abs, production))):
                    raise ValueError(f"{name}: CPU quantized dot mismatch: {q8}")
                summaries.append(dict(layer=layer, expert=expert, projection=projection, rows=len(actual),
                                      floating=raw, quantized=q8, cpu_vs_floating=errors(floating, production)))
    return summaries


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
