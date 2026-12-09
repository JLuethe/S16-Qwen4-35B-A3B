# CPU generation during checked Qwen4 code edits

The parser fixture asks Qwen to repair escaping of commas and backslashes. The pricing fixture asks it to extract a shared discount function while preserving exceptions and integer rounding. Each request supplies the original source and requests full replacement files as JSON. The checks execute the returned files under Bubblewrap with a read-only project, a separate network namespace, and CPU, memory and time limits.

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
