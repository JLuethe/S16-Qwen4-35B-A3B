# A workday plan for Qwen4 CPU–Hexagon expert decoding

**Today's goal is to determine whether it is worth writing a single-token Hexagon expert kernel for this Zenbook.** Start with the actual UD-IQ4_XS weights. Keep the CPU chat launcher available. The daytime commands run as short, low-priority user services and exit. The scored 12-core experiment belongs in a quiet window.

[Daytime results and the next hardware check](EXPERT-WORKDAY-RESULTS.md)

## Where the experiment stands

- The CPU selects eight of 256 experts per layer. Gate and up projections use IQ4_XS (2,048 inputs × 512 outputs). Down uses Q4_K (512 × 2,048). Across 40 layers the three routed matrix operations cost about 5.04 ms per generated token. A 5% throughput improvement from the 34.36 tok/s baseline needs about 1.39 ms/token, averaging 35 µs saved per layer. This is a target for the **net** saving through the weighted merge. [CPU measurements](CPU-DECODE-RESULTS.md) · [Quantizations and timings](MATRIX-DECODE-RESULTS.md)
- The matched b12973 host source at `accel-research/unified-src/ggml/src/ggml-hexagon/htp-kparams.cpp` has an explicit routed-matmul type switch. It lists Q4_K and IQ4_NL and omits IQ4_XS. IQ4_NL is a different format. The installed v81 DSP library and previous Q4_0 or dense Q8_0 runs establish platform bring-up. The current IQ4_XS execution path still needs a hardware check. [Prior bring-up](BRINGUP.md)
- On December 8 the reference job completed in 1.55 seconds including compilation. Peak service memory was about 108 MiB. It emitted 18,432 finite row dot products across layers 0, 20 and 39, expert IDs 0 and 127. Each fixture uses real quantized weights and a deterministic synthetic input; the IDs are deliberately chosen samples. The reference dequantizes with the matched CPU library and accumulates in double precision. It exercises the projections individually. Capturing real routed inputs, activations and a weighted merge comes later.
- The first live capability attempt reached the vendor backend and aborted during Hexagon session initialization. The process lacked read/write access to `/dev/fastrpc-cdsp`, and an earlier initialization logged an architecture-query failure. A subsequent temporary-access probe succeeded on v81. It reported Q4_K down support and declined IQ4_XS gate/up at all three expert counts. The original ACL was restored. See the linked results. The runner now checks access before loading the library (exit 75 if unavailable), retains the driver log on backend failure, and requires v81 detection before accepting results. It does not alter device permissions.

## Work blocks

| Window | Work | Deliverable and decision |
|---|---|---|
| During ordinary desktop work | Generate separate CPU references for gate, up and down, check shapes and read just the chosen expert slices. Review the routed-matmul dispatch, quant block format and existing v81 toolchain. | The six reference files are ready. Trace the native IQ4_XS route from host dispatch to a DSP kernel. Inventory a usable Hexagon compiler for the build host before committing to DSP development. |
| While working, when CDSP access is available | Run the bounded capability query once. It asks HTP0 about contiguous single-token routed tensors with 2, 4 and 8 selected experts. It creates graph metadata and may initialize a DSP session. | Save the six yes/no rows and driver log. A “yes” qualifies that shape for an execution test. A missing device, denied access or fallback architecture is inconclusive. |
| During the day, independent of device access | If IQ4_XS is absent in the matched backend, sketch one native IQ4_XS gate/up dot product. Start with a host-side emulation of its block decoding, checking several scales, signs, rows and expert offsets against the fixtures. Record any proposed repacking, extra resident bytes and preparation time. | One independently implemented reference comparison, with maximum absolute and normalized RMS error. Keep any alternate quantization as a separately labeled experiment. |
| Short break on external power | Once a supported operation or candidate kernel exists, time a minimal device round trip with the eventual input/output buffers. Execute one real projection, verify actual DSP dispatch, and compare its output with the CPU fixture. Start with Q4_K down if it is the only supported projection. Keep the weights resident and measure upload separately. | Host-submit, DSP compute and result-ready times, plus numerical error. A Q4_K-only result establishes the plumbing; the full split still depends on gate and up. If the device remains inaccessible, finish the CPU work and leave this block pending. |
| Quiet window | Capture routing IDs, weights, inputs and reference outputs from several real one-token graphs using the private build. Benchmark the same inputs with 8 CPU experts, 6 CPU + 2 NPU, and 4 CPU + 4 NPU. Also run each split serially as a control. | Include dispatch, synchronization, cache effects and weighted merge in elapsed time. Trace both devices to demonstrate overlap. Measure warm and rotating routes; publish medians and p95. |
| After a promising layer result | Integrate behind a private opt-in switch. Run six alternating pairs of fresh-chat sessions against the matched CPU build, with the normal 12 pinned workers. Check fixed token IDs, generated answers and throughput. | Advance if representative layers project at least 1.39 ms saved per token and full-model fresh chat measures at least 5% faster with acceptable output and memory. Otherwise record the limiting operation or wait. |

For numerical comparisons, first run the production CPU path on the same inputs and measure its deviation from the high-precision fixture. Set and record tolerances before timing the candidate. Compare the full weighted layer output as well as individual projections. For the end-to-end result, report token differences and coding-check outcomes alongside speed.

## Running the available daytime steps

These commands target the existing A16 workspace. They restrict the **whole job** to half of one CPU's capacity on CPUs 0–3, with low CPU and I/O priority, a 768 MiB memory ceiling, zero swap allowance and a three-minute timeout. They leave the 12 benchmark cores (6–17) available for other work. Use the documented Power Saver and CPU affinity from the original measurements only for later scored runs. A single build job is sufficient for daytime emulation work.

```bash
cd ~/Code/S16-Qwen4-35B-A3B
expert_job() {
    systemd-run --user --collect --unit="qwen-expert-$1" \
        -p AllowedCPUs=0-3 -p CPUQuota=50% -p Nice=15 -p IOWeight=10 \
        -p MemoryHigh=512M -p MemoryMax=768M -p MemorySwapMax=0 \
        -p RuntimeMaxSec=180 "$PWD/accelerators/workday-experts" "$1"
}
expert_job references
# After the reference files have been written:
expert_job emulation
# Once this session can read and write the compute DSP:
expert_job capability
```

Results are written under `~/local-ai/qwen4-cpu/expert-workday/`. A reference is replaced only after all 3,072 rows have been emitted. The support query writes `capability.tsv` only after confirming the detected architecture and all six records. Check the current run's journal before using any earlier result. The runner submits independent one-shot jobs. It installs no recurring timer or boot service.

```bash
journalctl --user -u qwen-expert-references -u qwen-expert-emulation -u qwen-expert-capability --since today --no-pager
# Stop a currently active job immediately:
systemctl --user stop qwen-expert-references.service qwen-expert-emulation.service qwen-expert-capability.service
```

If the machine is busy or goes on battery, leave captures and timing for the next quiet window. Keep test data in the private lab directory. Once the correctness stage is ready, run a single test process at a time and stop at each completed fixture when returning to interactive work. [Daytime runner](workday-experts) · [CPU reference](expert-reference.cpp) · [HTP capability query](expert-support.cpp)
