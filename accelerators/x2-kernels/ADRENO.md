# Qwen4 prompt projections on the Adreno X2-90

We tested the Asus Zenbook A16 in Power Saver on December 8, 2026. The isolated projection tests ran on battery. The model was Qwen4-35B-A3B UD-IQ4_XS. Its block-0 linear attention projection uses Q5_K weights even though the model file is labeled IQ4_XS. Each token supplies 2,048 inputs and receives 12,288 outputs. The original weight occupies 16.50 MiB.

## Projection and sigmoid measurements

We built three Vulkan shader variants that decode a tile of the original weights into workgroup memory, then reuse it across 16, 32 or 64 prompt tokens and 16 output rows. The initial 214-token sweep took 40.67, 27.54 and 52.63 ms respectively. We selected 32 tokens for the separate confirmation runs. [Tiled shader](q5k-tile.comp)

The table gives milliseconds until the complete output is available in a host buffer. Each entry is the median of three independent process medians. The left four columns time the bare projection. The right four time the projection plus a sigmoid on the 4,096 gate channels of each token, preserving the 8,192 QKV channels. This matches the gate branch of the Qwen4 recurrent layer. The recurrent state update and multiplication with its normalized output are outside this benchmark.

| Batch | CPU | Original GPU | Tiled GPU | GGML Vulkan | CPU + gate | Tiled + host round trip + gate | Tiled + resident gate | GGML Vulkan + gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.16 | 1.92 | 3.28 | 0.98 | 0.17 | 3.39 | 3.24 | 0.94 |
| 8 | 0.79 | 3.81 | 3.42 | 1.23 | 0.80 | 3.73 | 3.45 | 1.23 |
| 32 | 2.67 | 15.21 | 4.28 | 1.51 | 2.94 | 4.85 | 4.13 | 1.60 |
| 64 | 4.81 | 29.67 | 7.91 | 2.66 | 5.36 | 9.54 | 7.98 | 2.65 |
| 214 | 14.87 | 97.80 | 27.50 | 9.58 | 15.04 | 33.91 | 27.56 | 9.94 |

At 214 tokens, tiling cut the GPU dispatch itself from 91.70 to 21.94 ms. Keeping the intermediate resident saved another 6.35 ms compared with explicitly copying the whole projection to host memory and back between dispatches. Both versions return the final array to the caller. GGML's existing Vulkan implementation was the fastest isolated kernel at batches 32 through 214. CPU won at batches 1 and 8.

Each process performed two warmups and nine timed calls. The 120 confirmation processes ran in three randomized rounds after the three-process tile sweep. We checked every output against dequantized real weights with double-precision accumulation and verified repeatability. We scored the QKV and sigmoid channels separately for the gate tests. The largest relative RMS error for the tiled paths was below 0.00009%. All backends passed the 1% RMS and 4% peak-relative limits. The CPU control used b13056, the Vulkan control used the b12973 plugin and matching patched runtime, and the custom shader dispatched directly through Vulkan. CPU workers ran on cores 6–17 with utilization clamped to 560/1024. [Raw samples, device configuration and shader hashes](adreno-tiled.json) · [Gate shader](qwen4-gate.comp) · [Benchmark runner](adreno-suite.py)

## Full-model experiment

The server used the same patched b12973 executable and IQ4_XS files for all arms, 12 CPU threads, an 8,192-token context, FP16 key and value caches, flash attention on, mmap loading, one slot and no speculation. We disabled opportunistic operation offload and tensor repacking. Each server first generated 64 greedy tokens from a short fixed prompt. It then answered two inventory questions with the reference identifier near the beginning and the question at the end. The runner checked the complete answer and recorded time to first visible text.

- **CPU** ran the complete graph on the tuned CPU backend.
- **Stock Vulkan** used `-ngl 0 --device Vulkan0 -ot '^blk\.[0-9]+\.attn_qkv_gate\.weight$=Vulkan0'`. The load log confirmed 495 MiB of model weights on Vulkan. The placement also applies during single-token generation.
- **Custom Vulkan** used the 32-token tiled shader for matching contiguous Q5_K projections in prompt batches of 32–512. It cached weights in a shared Vulkan buffer, returned projection results to the CPU graph, and left single-token generation on CPU. The separate resident sigmoid experiment above measures what keeping the next operation on device saves. The full-model hook leaves sigmoid in the original Qwen graph. Only the private test server loads the hook, which targets the b12973 GGML internal ABI. [Custom model hook](adreno-model-hook.cpp) · [Full-model runner](adreno-model.py)

### What changed in actual Qwen requests

The following three starts used charger power, Power Saver and the exact same CEDAR-493 fixture. First-text timings start when the client sends the request. The output-rate column comes from the separate 64-token generation test. Peak RSS is the server process high-water mark and does not separately account for driver allocations.

| Full model | First text, 237 tokens | First text, 7,020 tokens | Long prompt tokens/s | 64-token output rate | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Tuned CPU | 2.25 s | **68.48 s** | **102.52** | **34.91 tok/s** | 30.59 GiB |
| Stock Vulkan weight placement | 2.61 s | 77.68 s | 90.38 | 18.15 tok/s | 30.42 GiB |
| Custom tiled GPU prompt kernel, CPU decode | 3.96 s | 98.88 s | 71.00 | 34.59 tok/s | 30.60 GiB |

The custom path took **30.40 seconds longer** than CPU on the long document. A second custom start took 99.28 seconds. Its dispatch trace confirmed 30 distinct weights and 512-token batches. Stock Vulkan placement also slowed single-token output. CPU is the better choice for these Qwen requests. The isolated kernel gain does not carry over to the complete model. [Matched CPU and stock Vulkan samples](adreno-model-power-pair.json) · [Custom full-model samples](adreno-model-custom.json)

Across eight completed server starts, all 16 inventory answers contained exactly the requested identifier. The fixed 64 output token IDs matched between the CPU and custom arms. That fixed prompt used only 13 input tokens and therefore exercised the CPU fallback in the custom arm. Stock Vulkan produced a different repeatable token sequence. Exact inventory recall covers this workload only.

The initial CPU/Vulkan series crossed a change from battery to charger power. CPU long-document times were 68.89 and 68.39 seconds, while Vulkan took 73.04 and 64.21 seconds. The additional charger-matched pair above avoids pooling those power conditions. Stock Vulkan's long-document timings varied substantially across starts. Two interrupted custom attempts produced no complete long-document measurement and were excluded. [Initial comparison](adreno-model.json)

## Reproduce on the configured Zenbook

From this directory, use the GGUF, b13056 CPU build and the matched b12973 GPU research runtime described in the project. The model test uses the existing inventory fixture in the local research workspace. Each research server uses a private loopback port and exits at the end of its trial.

```bash
export X2_WORK="$HOME/local-ai/qwen4-cpu/adreno-tiled"
./build-projection
python adreno-suite.py
python adreno-model.py
python adreno-model.py --custom-only
python adreno-model.py --power-pair
```
