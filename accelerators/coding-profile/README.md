# CPU generation during checked Qwen4 code edits

The parser fixture asks Qwen to repair escaping of commas and backslashes. The pricing fixture asks it to extract a shared discount function while preserving exceptions and integer rounding. Each request supplies the original source and requests full replacement files as JSON. The checks execute the returned files under Bubblewrap with a read-only project, a separate network namespace, and CPU, memory and time limits.

## Results on the 48 GB Zenbook A16

On December 8, 2026, all eight fresh-server runs passed their executable checks. Each task produced byte-identical visible output across both release and diagnostic runs. The laptop was on USB power with the power-saver profile. The numbers below measure generation after prompt processing. Request time includes both phases and excludes server startup and the Python correctness checks. [Per-run results](results.json)

| Fresh edit | Input / output tokens | Release generation, two runs | Release request time | Diagnostic generation |
|---|---:|---:|---:|---:|
| Repair the escaped-tag parser | 125 / 174 | 34.48–34.76 tok/s | 6.12–6.17 s | 34.01–34.05 tok/s |
| Refactor discount calculation | 182 / 87 | 34.13–34.25 tok/s | 4.50–4.51 s | 33.26–33.45 tok/s |

A sampled single-token graph took **28.37 ms** on average across 64 detailed samples. The three largest ordinary projections together used **9.44 ms (33.3%)**. The separate routed-expert gate, up and down multiplications together used **5.16 ms (18.2%)**. These groups account for just over half the sampled wall time.

| Operation | Mean ms per sampled single-token graph | Share of sampled time |
|---|---:|---:|
| Attention QKV and gate projection, Q5_K | 4.08 | 14.4% |
| Vocabulary output projection, Q6_K | 3.35 | 11.8% |
| State-space output projection, Q8_0 | 2.02 | 7.1% |
| Routed expert up, IQ4_XS | 1.77 | 6.2% |
| Routed expert gate, IQ4_XS | 1.70 | 6.0% |
| Routed expert down, Q4_K | 1.69 | 5.9% |

K=8 produced **173 single-token generation graphs** in each parser trace. In each pricing trace there were **77 single-token graphs and two width-nine verification graphs**. The server reported seven accepted draft tokens out of eight in each pricing run. The two verification graphs together took about 283 ms per request. Neither landed on the one-in-eight detailed sampling interval, so their individual kernel costs are unknown. A speed comparison against speculation off would require a separate matched control. [Trace and server counters](results.json)

For a new CPU kernel, the first experiment I would run is a paired expert gate/up projection using the existing IQ4_XS weights and one shared activation. Those two operations together cost 3.47 ms per single-token graph. First measure a single layer against the existing CPU kernels, check both outputs against the reference, then time the two complete edits again if it wins. The earlier prose measurements already put the three large ordinary projections close to the measured time to stream their weights from RAM. [Earlier memory and packing tests](../MATRIX-DECODE-RESULTS.md)

## Reproduce

1. Follow the CPU document setup through the model check. Keep the same `AI_ROOT`. Stop the foreground server to free its memory. [Build the b13056 CPU runtime](../x2-kernels/PROMPT-PATHS.md#run-the-cpu-document-profile)
2. From the repository root, build a second CPU library with graph timing. The release and diagnostic processes use the same server and model. The diagnostic changes live in a separate source and build directory.

   ```bash
   omarchy pkg add bubblewrap
   ./accelerators/coding-profile/build-profiler
   ```

3. Choose a new output directory and run two rounds. The harness starts a fresh private loopback server for each edit and arm, reverses arm order on round two, verifies the actual CPU library in the process memory map, and stops each server. It saves the response hash, throughput, graph summary and local server log.

   ```bash
   python accelerators/coding-profile/measure.py "$AI_ROOT/checked-coding-01" --rounds 2
   ```

The run uses Qwen4-35B-A3B UD-IQ4_XS, b13056, one 8,192-token slot, 12 Prime cores, scheduler maximum 560, flash attention, FP16 KV, n-gram-mod K=8, greedy sampling, seed 42, thinking disabled, prompt-cache reuse disabled, and a 768-token output limit. Both edit prompts are shorter than the 512-token cold SME threshold.

## Reading the measurements

The graph timer runs on the lead CPU worker. For each graph containing Gated DeltaNet it records the token width and elapsed wall time. On every eighth graph it also records each compute operation through the next worker barrier. A fused operation is charged to the first node. The client removes startup and all initial graphs whose widths sum to the API’s prompt token count, then separates width-one generation from wider draft-verification graphs. Node timings include worker synchronization. They exclude sampling, HTTP work and time between graphs. Trace logging can perturb generation, so use the release runs for throughput. Width-one graph time is per graph. Wider graphs can accept or reject multiple candidate tokens.
