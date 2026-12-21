# Qwen4 asynchronous tail transfers

For a four-row tail, initialize all padding to zero once, update only four contiguous input rows and fetch only the four consumed output rows. Keep one graph in flight. During asynchronous execution, run an independent CPU normalization checksum. The serial control does the same CPU work after synchronization and transfers the full width. The buffer and graph stay allocated across calls. The optimization requires immutable padding and no consumers of the discarded rows.

On b12973 HTP0 with the real block-zero Q8_0 QKV gate projection, replaying four fixed captured rows from the UD-Q4_K_XL model gave the following results. Times are microseconds. Each width used 30 alternating pairs after warmup.

| Width | Bytes per call before → after | Serial median | Compact overlap median | Median paired saving | Pairs faster |
|---|---:|---:|---:|---:|---:|
| 4 | 229376 → 229376 | 489.09 | 467.89 | 18.20 | 21/30 |
| 8 | 458752 → 229376 | 505.99 | 491.65 | 14.97 | 26/30 |
| 16 | 917504 → 229376 | 568.21 | 533.13 | 33.52 | 29/30 |

Every valid output matched bit for bit within its own width. CPU and HTP width-four replays also matched their respective earlier captures. HTP padded widths still differ from width four. Keep width four for this input. Its gain comes entirely from scheduling. The wider trials combine transfer and scheduling changes. Peak sampled temperature was 54.0 °C. CPU work is a synthetic proxy and the input stays constant, so this cannot establish end-to-end throughput or correctness with changing inputs.

Set H, RPC, LAB_LIB, Q4_MODEL and Q4_CAPTURE as in the captured tail experiment. Use a fresh lab output folder and retain the earlier width-four controls in local/tail-live.

```bash
bash accelerators/compact.sh build
bash accelerators/compact.sh cpu-1-4 htp-1-4 cpu-1-8 htp-1-8 cpu-1-16 htp-1-16
python3 accelerators/compact-report.py "$H/local/compact"
```

[Measured stage times and CPU controls](compact-results.json)
