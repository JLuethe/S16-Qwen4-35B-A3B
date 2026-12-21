# Qwen4 block-zero CPU/NPU partition

For 16-token prefill, the CPU now computes rows 0–11 of the first Q8_0 QKV gate projection and HTP0 computes rows 12–15. This eliminates 25% of the CPU rows in that operation. The four rows contain 100,663,296 multiply-accumulates. The experiment leaves the normal application, other layers and CPU decode unchanged.

## Measured results

Four paired arithmetic prompts used greedy generation up to eight tokens, alternating CPU and hybrid order. The two CPU threads ran on cores 0 and 1 and the HTP worker ran on core 2. Peak sampled temperature was 54.0 °C. [Per-prompt measurements](split-results.json) include the prior [shadow experiment](LIVE.md) for context.

| Median host interval | Time |
|---|---:|
| Full CPU projection window | 6.106 ms |
| CPU portion of split window | 4.744 ms |
| Split through validation and join | 4.895 ms |
| Prior run with duplicate CPU work | 6.237 ms |

The CPU portion fell by 22.3% in the paired runs. The window begins after staging the activation and ends at the projection callback. It includes intervening graph work and excludes sending the NPU input. It is not a kernel-only timing. The join includes validation, receiving the result and copying it back. The first join took 6.878 ms. End-to-end latency improved on two prompts and regressed on two. Page faults and first-use effects matter at this scale. There is no demonstrated overall throughput gain.

All 29 generated IDs, including one end marker, matched the CPU controls. The 12 CPU rows compared equal on every prompt. The host placed NaNs in all 49,152 reserved output elements and verified every one was untouched before the NPU result was installed. NPU normalized squared error stayed below 1.03e-6. Generated IDs and reported error values matched the previous shadow experiment. Each full CPU reference is a separate pass.

## Implementation and limits

The lab copies one CPU source file, replaces its matrix dispatch in the copy and links a private library using existing build objects. The hook narrows thread-local tensor descriptors for the one selected operation. It preserves the original graph dimensions. The host checks the dispatch count and rejects unexpected layouts or missing data. This is a single-context experiment on b12973 (59b7165). It requires no edits to the llama.cpp checkout.

The initial worker returned correct data but terminated with SIGSEGV during shutdown. The exact fault site is unknown. The revised one-shot worker releases buffers and its backend, then explicitly destroys the registry context while FastRPC is still loaded. This uses a private C++ destructor tied to the exact library hash in split.sh. Both the revised smoke and four-case runs exited normally. The journal confirmed queue-monitor exit and queue closure. A supported lifecycle API is preferable for deployment. Do not reuse this cleanup in a shared registry or long-running server.

## Reproduction

Export H, V1, LAB_LIB, RPC and Q4_MODEL as for the live test. Use the original b12973 Makefile CPU build with compile_commands.json and the pinned Snapdragon HTP libraries. The variant enables lazy loading for eligible tensors. It checks 16 GiB available memory before running and can still incur paging. Use a fresh local/split directory under H. The smoke gate requires correct results and a clean worker exit before the larger test.

```bash
bash accelerators/split.sh build
bash accelerators/split.sh 1
bash accelerators/split.sh 4
python3 accelerators/split-report.py "$H/local/split" "$H/local/live"
```

Omit the last argument to skip comparison with the archived shadow run. Keep the original logs for failed runs. Next, compare more partition widths with a warmed worker and randomized paired repetitions.

See the [multi-layer shared memory experiment](MULTI.md).
