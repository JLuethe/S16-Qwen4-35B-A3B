"""Accumulate signed stock movements from a one-pass event iterator."""
from names import canonical


def balance(events):
    totals = {}
    for name, delta in events:
        key = canonical(name)
        totals[key] = delta
    return totals
