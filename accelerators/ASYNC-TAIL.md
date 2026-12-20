# Is there useful CPU work during a Qwen4 HTP projection?

The probe runs a single graph on HTP0. It uses the first four projections below from the local UD-Q4_K_XL first shard, deterministic synthetic activations and four valid positions. The CPU reference runs the same Q8_0 weight matrix with two threads. The output is checked at every valid row. Any nonfinite output, nonzero padding, change across repetitions or normalized squared error of 0.001 or higher stops the queue. This threshold is a laboratory screen. The output vectors are intermediate projections, with no full-model logit check.

| Index | Weight | Input | Output |
|---:|---|---:|---:|
| 0 | blk.0.ssm_out | 4096 | 2048 |
| 1 | blk.0.attn_qkv_gate | 2048 | 12288 |
| 2 | blk.3.attn_q | 2048 | 8192 |
| 3 | blk.3.attn_output | 4096 | 2048 |

## Method

Weights stay on the backend throughout. After one warm-up pair, each process measures 12 pairs and alternates which condition goes first. Both call ggml_backend_graph_compute_async and synchronize exactly once. The serial case synchronizes before computing a checksum over an independent CPU RMS normalization. The overlap case computes the same checksum between submission and synchronization. The CPU work is a stand-in for a separate ready input. This experiment does not establish that equivalent independent work is available in autoregressive decoding.

Input upload, graph submission, CPU work, synchronization and output readback use the same steady clock. Total time covers all five. Logical bytes include the padded input and output, excluding weights. Throughput counters for actual shared-memory traffic are unavailable. The median paired saving differs from the difference between two medians.

[Initial sweep](async-tail.csv) and [repeat](async-tail-repeat.csv) use the Snapdragon b12973 package, CPU cores 0–1, Balanced system power and the backend's reported burst mode. The second sweep reverses matrix order and padded widths. Four valid rows are checked first for each matrix in both sweeps. GGML_HEXAGON_MM_SELECT is set to 2. No per-op kernel identity is inferred from the padded width.

## Reproduction

Set H to the HexEngine lab, LAB_LIB to the package library directory, RPC to the tested FastRPC library directory and Q4_MODEL to the first GGUF shard. From the repository root, run the following stages separately under AC. The script invokes guard.py for every worker. Inspect the first CPU and HTP rows before expanding.

```sh
bash accelerators/async-tail.sh build
bash accelerators/async-tail.sh cpu-0-4
bash accelerators/async-tail.sh htp-0-4
bash accelerators/async-tail.sh htp-0-{8,16,32}
for i in 3 2 1; do
    bash accelerators/async-tail.sh cpu-$i-4 htp-$i-{4,8,16,32} || break
done
python3 accelerators/async-tail.py "$H/local/tail-q4"
python3 accelerators/test_async_tail.py
```

To repeat, set REVERSE=1 and copy the same binary into the fresh tail-q4-reverse directory. Run CPU and HTP width four for indices 1, 2, 3, 0, then the three padded HTP widths 32, 16 and 8 for each index in that order. Logs, output tensors and individual pairs remain in the two local directories.

## Results on synthetic activations

All four unpadded HTP projections had positive median paired savings in both sweeps. Across both sweeps, overlap finished sooner in 89 of 96 unpadded pairs. The worst row NMSE across all widths was 1.26 × 10⁻⁵. All 40 processes passed the output checks. Peak sampled temperature is recorded for each case.

| Matrix | First unpadded saving, µs | Second unpadded saving, µs | Faster unpadded pairs |
|---|---:|---:|---:|
| SSM output | 33.309 | 31.798 | 24/24 |
| Joint QKV and gate | 22.292 | 15.469 | 20/24 |
| Attention query | 19.142 | 30.678 | 21/24 |
| Attention output | 29.714 | 35.339 | 24/24 |

The query projection showed a repeatable benefit from padding four rows to eight. Its overlapped median dropped from 374.6 to 345.9 µs in the initial sweep and from 376.1 to 343.5 µs in the repeat. Padding the joint QKV and gate projection to eight made it slower both times. For the 32-row configuration, three of four shapes had negative paired savings on both sweeps. Keep the four-row baseline unless the particular shape has been measured. These short runs use a synthetic independent task and do not predict full-model speed.

## Real-activation replay

For a 16-token arithmetic prompt we captured the last four normalized input rows and joint QKV and gate outputs at block zero. The standalone CPU product matched the original CPU product with normalized squared error 2.03 × 10⁻¹⁴. A separate CPU process substituted each saved output at the same graph boundary, keeping the model files read-only. The original inputs and pre-substitution outputs matched byte for byte. A control substituting the original outputs preserved every logit. This is an offline numerical experiment. Only one projection came from the device.

| Last four rows | Projection NMSE | Next-logit KL, nats | Largest logit change | Changed expert sets | Replaced selections |
|---|---:|---:|---:|---:|---:|
| HTP width 4 | 1.03 × 10⁻⁶ | 0.004251 | 2.014 | 44/157 | 51 |
| HTP width 8 | 6.25 × 10⁻⁶ | 0.010338 | 1.868 | 48/157 | 59 |

[All 248,320 logits](replay-tail.json) were compared with the CPU reference. The winner remained 271 and the top-ten set was unchanged. [Routing](route-tail.json) first changed at zero-based block 2, position 12 for width four and block 1, position 14 for width eight. No earlier prompt positions changed. The standalone CPU substitution preserved all expert sets. The first instrumented run expected 16 positions in the last block and stopped on the actual single output row. With that shape handled, the probe verified all 625 sets and reproduced the original logits byte for byte with tracing enabled. The affected tail covers 39 blocks with four rows plus one final row.

On the [real input](async-tail-real.csv), unpadded overlap saved 20.3 µs per pair at the median. Its median total was 455.8 µs against 509.6 µs padded. Keep this projection unpadded. Test more prompts before integrating a live scheduler. The maximum sample across the real-input experiment was 49.2°C.

For reproduction, set V1 to the CPU b12973 checkout used by the startup control. Run each command only after the previous one succeeds. The CPU process checks available memory before loading. Use a Python environment with NumPy for replay-tail.py. The activation and output files stay local.

```sh
bash accelerators/replay-tail.sh build
bash accelerators/replay-tail.sh ref
export Q4_CAPTURE="$H/local/tail-live/ref.input"
bash accelerators/async-tail.sh build
bash accelerators/async-tail.sh cpu-1-4 htp-1-4 htp-1-8
bash accelerators/replay-tail.sh identity htp-1-4 htp-1-8
python3 accelerators/replay-tail.py "$H/local/tail-live"
export Q4_TRACE_ROUTES=1
bash accelerators/replay-tail.sh build
bash accelerators/replay-tail.sh ref cpu-1-4 htp-1-4 htp-1-8
python3 accelerators/route-tail.py "$H/local/tail-routed"
```
