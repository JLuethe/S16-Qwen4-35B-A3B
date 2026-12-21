# First-edit MTP break-even estimate

Run `python3 accelerators/break_even.py SERVER_LOG` on the archived single-stream MTP-only log. [Results](break-even.csv) use the first 128-token edit and the [daily K8 median](RESEARCH-LEADS.md) of 31.81 tokens/s. This is a historical comparison across runs.

The two-position draft took 12.27 ms per call over 45 calls. Subtracting reported draft time from 4,263.94 ms of evaluation leaves 82.49 ms per call including verification, scheduling and acceptance. With one target token per call, matching K8 requires 2.014 additional accepted tokens per call. Even perfect two-position acceptance falls short at these costs. Summing reported position rates gives a proxy of 1.80. Partial final calls and rounded counters limit this estimate.

The one-position row halves draft cost and holds residual cost fixed as a sensitivity test. Shorter verification could change that cost. Obtain isolated verification timers before selecting a depth or extrapolating to Inkling.
