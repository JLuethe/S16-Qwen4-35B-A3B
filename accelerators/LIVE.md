# Live Qwen4 CPU and Hexagon inference

Four different 16-token arithmetic prompts ran through the complete UD-Q4_K_XL model, generating greedily for up to eight tokens each. All 29 token IDs including an end marker matched the independent CPU runs. This is a small validation sample. It does not measure general accuracy.

A persistent b12973 HTP0 worker receives the last four 2,048-element rows of block zero's mixed activation over a local socket. While the CPU continues evaluating the graph, the worker submits the Q8_0 QKV gate projection asynchronously and returns four 12,288-element rows. A CPU graph callback compares the original input and projection and installs the returned rows before the next operation. All later layers and all decode steps use the CPU. Separate processes isolate the two ggml versions.

The CPU still evaluates the four replaced rows. This validates a live substitution and preserves a numerical reference, so timings include duplicate computation, two CPU threads, IPC and callbacks. They do not represent an optimized scheduler. Intersecting host timestamps for worker submission through synchronization and CPU send completion through projection completion gives a concurrency window, not DSP utilization.

| Prompt | Matched IDs | CPU total ms | Hybrid total ms | Overlap ms | Projection NMSE |
|---|---:|---:|---:|---:|---:|
| 27 times 14 | 5 | 2034 | 2029 | 6.25 | 1.03e-6 |
| 89 plus 45 | 8 | 2455 | 2468 | 3.60 | 1.03e-6 |
| 62 minus 11 | 8 | 2436 | 2438 | 2.87 | 8.86e-7 |
| 36 times 19 | 8 | 2436 | 2440 | 2.87 | 9.12e-7 |

The hybrid was slower in three of four cases. Peak sampled temperature was 49.6 °C for the four cases. The next useful test is a true partition of the projection that avoids duplicate CPU rows. A separate initial smoke run had a cold worker and no overlap. The first multi-input fixture changed only the arithmetic operands, leaving the final four tokens identical. The changing-input assertion stopped that test. Varying the final noun as well exercised distinct activations and outputs.

## Reproduction

Export H for the HexEngine lab with its guard, V1 for the pinned 59b7165 llama.cpp CPU build, LAB_LIB for b12973, RPC for FastRPC and Q4_MODEL for the first Qwen4 shard. Use a fresh local/live directory. Run from the repository root.

```bash
bash accelerators/live-tail.sh build
bash accelerators/live-tail.sh 1
bash accelerators/live-tail.sh 4
python3 accelerators/live-report.py "$H/local/live"
```

[Per-prompt measurements](live-results.json)

See the [12-row CPU and four-row HTP partition](SPLIT.md) for the follow-up that removes duplicate CPU rows.
