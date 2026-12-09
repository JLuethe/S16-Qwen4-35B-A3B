"""Format an inventory snapshot for a line-oriented consumer."""
from stock import balance


def render(events):
    counts = balance(events)
    return [f"{name}:{count}" for name, count in counts.items()]
