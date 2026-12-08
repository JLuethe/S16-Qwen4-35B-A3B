# Qwen4 expert projection workday results

On December 8, 2026, a scalar implementation of the native IQ4_XS gate and up projections passed 6,144 row comparisons on the Zenbook A16. This verifies the block arithmetic on the ARM host. The separate Q4_K down-projection test below measured DSP execution and host latency. CPU–DSP overlap and full-model generation speed remain unmeasured.

| Comparison across 12 expert/projection combinations | Largest absolute error | Worst relative RMS error |
|---|---:|---:|
| Independent packed-weight dot vs llama.cpp dequantization with double accumulation, original synthetic input | 5.00 × 10⁻¹² | 1.77 × 10⁻¹² |
| Independent integer dot vs llama.cpp ARM IQ4_XS × Q8_K kernel, same quantized input | 2.78 × 10⁻⁷ | 6.14 × 10⁻⁸ |
| Production ARM kernel with Q8_K input vs high-precision reference with original input | 0.01256 | 0.00430 |

The third row measures the effect of using the production quantized activation path on this fixture. The second row isolates arithmetic agreement by giving both implementations the same activation bytes. Relative RMS is the L2 norm of the error divided by the L2 norm of the reference over one 512-row projection. Limits for the first row were 10⁻⁹ absolute and 10⁻¹¹ relative RMS to account for the printed reference precision. Limits for the second row were 10⁻⁵ relative RMS and 10⁻⁵ times the larger of one and the peak absolute CPU result. [Measurements by layer and expert](expert-emulation-results.json)

**Inputs.** Original Qwen4-35B-A3B UD-IQ4_XS shard, layers 0, 20 and 39, expert IDs 0 and 127, one deterministic 2,048-element activation vector. The six fixtures also contain Q4_K down-projection references. The independent emulation covered the gate and up projections. It reads native 136-byte IQ4_XS blocks, reconstructs the signed group scales, maps the nibbles through the non-linear value table and accumulates against float or Q8_K activations. It requires zero additional weight storage or repacking. The ARM reference uses the matched CPU library's Q8_K input quantizer and production vector dot. The checksum of each regenerated fixture matched the previous workday run. [Packed-weight arithmetic](expert-iq4.hpp) · [Runner and resource limits](EXPERT-WORKDAY-PLAN.md)

**Workstation impact.** The emulation unit took 1.57 s including compilation and checks, with 109.7 MiB peak memory and zero swap. It ran with a half-core CPU quota on CPUs 0–3. Those timings describe the validation job only.

**Hexagon path.** In the matched b12973 checkout (base 59b7165), ggml-hexagon/htp-kparams.cpp maps GGML_OP_MUL_MAT_ID to the DSP operation and filters supported routed weight types. Its list includes Q4_K and IQ4_NL; IQ4_XS is absent. On the DSP side, htp/matmul-ops.c dispatches the routed operations and htp/matmul-hvx.c implements the HVX path. Supporting this format would require updating the host and implementing the corresponding DSP weight layout and kernel. A host support-list edit alone would give misleading results. The local SDK inventory found the existing v81 DSP binary but no hexagon-clang executable or Hexagon SDK architecture CMake file in the inspected local development directories. The HTP build requires the Qualcomm toolchain and SDK headers.

**Live capability check, December 8.** A temporary per-user ACL enabled a short query through the installed b12973 plugin. The driver opened a real HTP0 v81 session and reported eight HVX units, one HMX and 8 MB VTCM. The original device ACL was restored and verified after the query. For one-token routed operations with 2, 4 and 8 selected experts, the plugin reported the following capabilities.

| Projection | Native weight type | 2 experts | 4 experts | 8 experts |
|---|---|---|---|---|
| Gate and up | IQ4_XS | No | No | No |
| Down | Q4_K | Yes | Yes | Yes |

The subsequent device execution test is recorded below. The support query itself performed no matrix multiplication. The gate/up path still needs an IQ4_XS implementation for this backend. The original query output is in `~/local-ai/qwen4-cpu/expert-workday/capability.tsv`.

## One real Q4_K down projection on Hexagon v81

The v81 DSP executed the 512-input × 2,048-output down projection and passed all four vector comparisons. The source tensor was `blk.0.ffn_down_exps.weight` in the original UD-IQ4_XS shard. Two real experts (0 and 127) were packed into a compact resident bank. Each call selected one, cycling both IDs and both signs of the deterministic input. Each returned vector had 2,048 floats. The debug trace showed four HTP0 `MUL_MAT_ID` dispatches through the tiled HVX kernel using eight HVX units. The profiled and unprofiled runs returned identical vectors.

| Time in microseconds | CPU, one thread | Hexagon HTP0 |
|---|---:|---:|
| One-time weight upload (1,179,648 bytes) | 31.61 | 131.72 |
| First call, host input through result readback | 54.06 | 1,088.33 |
| Warm host-to-result median | 34.22 | 180.23 |
| Warm host-to-result p95 | 38.18 | 196.09 |

Each uninstrumented executable made 104 calls with resident weights. The table uses the last 96 for warm timings. The host timed writing the input and router ID, synchronous backend graph execution, and copying all results into host memory. Compiling, loading the model slice, allocating buffers and uploading weights were outside the per-call timer. The DSP profiler in a separate execution reported 34, 25, 24 and 24 µs inside the device operation. The difference from wall time includes host and backend work, dispatch, and synchronization. These measurements do not apportion that difference among them.

The preselected per-vector limits against the dequantized-weight, double-accumulation reference were 1% relative RMS and 4% of reference peak for the largest absolute error. The result JSON contains each check, including direct NPU–CPU comparisons. Each backend returned the same values throughout repeated identical requests. Tests used b12973 on external power, with the host limited to CPUs 0–3 and half a core of CPU time. The CPU graph used one thread. This workday measurement covers one warm projection with a small resident expert bank. A full routed layer, the usual 12-core CPU configuration, and autoregressive decoding have different costs.

**Decision.** Keep individual single-token down projections on the CPU for now. The next experiment worth timing is several selected experts in one DSP submission (2, 4 or 8), with a matched CPU comparison and host-ready output as the metric. [Raw summary and DSP trace](expert-down-results.json) · [Benchmark source](expert-down.cpp)
