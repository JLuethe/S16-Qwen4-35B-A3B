# Local Qwen4 on a 48 GB Snapdragon X2 Zenbook

**[Install Qwen4 step by step](START-HERE.md)** · [Compare CPU and NPU profiles](#which-profile-should-i-use) · [Software, settings and custom changes](#software-settings-and-custom-changes)

Qwen4-35B-A3B runs offline after setup on the **48 GB ASUS Zenbook A16 UX3607OA** with Snapdragon X2 Elite Extreme and Omarchy Linux. For everyday chat, our fastest tested configuration uses the tuned CPU build and Unsloth’s `UD-IQ4_XS` quantization. The step-by-step installer uses `UD-Q4_K_XL`, which led on repeated code edits and also supports the experimental Hexagon profile for reading new documents. Both quantizations use the same 10.73 GiB lookup-table contents.

![Qwen4 on the Zenbook writes a four-line boot message spelling Q-W-E-N. The CPU generated the reply at 32.33 tokens/s.](screenshots/qwen4-boot-message.png)

![Local Qwen4 chat showing Python code and its Moon Cheese Heist boarding pass for flight QWEN-4, gate 378, seat 7A.](screenshots/qwen4-moon-boarding-pass.png)

## Which profile should I use?

**For everyday chat and coding, use tuned llama.cpp b13056 on the CPU with Unsloth `UD-IQ4_XS`, K=8 n-gram drafting and prompt caching.** Across four fresh server starts, this configuration generated ordinary chat at **34.57 tokens/s** and completed a first parser edit, including its checks, in **6.16 s**. The table also includes earlier measurements from the quantization and accelerator comparisons. [Matched b13056 results](accelerators/cache-i8mm/RESULTS.md) · [Quantization comparison](accelerators/FOLLOWUP-RESULTS.md)

| Workload | Best measured configuration | Result on this laptop |
|---|---|---|
| Everyday chat | CPU, `UD-IQ4_XS`, n-gram K=8 | 34.86 tokens/s in chat and 34.69 on the first edit. Median minimum available RAM was 6.24 GiB. |
| Repairing code with four related files | CPU, `UD-IQ4_XS`, n-gram K=8 | K=8 and DFlash2 each passed 9/9 sessions within one retry. K=8 used 19.4% less time across paired three-issue rounds. |
| Repeating a similar code edit | CPU, `UD-Q4_K_XL`, n-gram K=8 | 60.42 tokens/s on repeated edits and 31.81 on the first edit. This is the installer's CPU profile. |
| Reading a new long document | `UD-Q4_K_XL`, wide Hexagon NPU placement for the prompt, CPU generation, K=8, `--cache-ram 512` | First visible answer on a 7k-token input in 40.99 s and 41.24 s in two sessions. Ordinary chat was about 28.7 tokens/s. |

The CPU and Hexagon document launchers can both be built from a clean checkout. Each passed a 1,131-token recall check on this A16. For fresh coding, two checked CPU edits ran at **34.13–34.76 output tokens/s**. The attention QKV/gate projection was the largest single operation at **4.08 ms** per sampled single-token graph. [Step-by-step document setup](accelerators/x2-kernels/PROMPT-PATHS.md#run-the-cpu-document-profile) · [Coding profiles and reproducible tests](accelerators/coding-profile/README.md)

The overnight CPU coding results favor the original IQ4_XS weights with K=8. A merged expert layout sped up the isolated calculation by 4.1–4.7% across three layers and saved 0.65% on median across the six full-request categories. During 66.4 minutes on the original layout, median generation was **44.9 tok/s on first presentations** and **52.7 tok/s on exact repeats** of the generated variants. Two fresh-server checks directly afterward generated at 34.9 and 36.9 tok/s. For coding clients that require JSON, output-format enforcement eliminated four initial parsing failures in a 24-request comparison. Both modes ultimately passed 10 of 12 executable checks. [Overnight CPU coding results, correctness and temperatures](accelerators/paired-experts/FINDINGS.md)

## Software, settings and custom changes

### Hardware and software

| Component | What we used |
|---|---|
| Laptop | ASUS Zenbook A16 UX3607OA, Snapdragon X2 Elite Extreme, 18 CPU cores, 48 GB RAM, Adreno X2-90 GPU and Hexagon v81 NPU |
| Operating system | Omarchy `4.6.0-1` on ARM64 Linux, kernel `7.3.6-29-omarchy` |
| Model | Qwen team’s **Qwen4-35B-A3B**, packaged by Unsloth as GGUF at revision `85a51187d937d87d799be9a10fa30732ee31432c`. Keep both `UD-IQ4_XS` shards together and pass `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` to the server. It loads the 10.73 GiB lookup table from shard 2. |
| CPU inference engine | `ggml-org/llama.cpp` tag `b13056`, commit `d7e1e799b8d5c0c510b6656e079df62fe4f889ac`, plus the patches below |
| Build tools and math library | GCC 16.1.1, CMake 4.5.1, Ninja 1.13.2 and Arm KleidiAI 1.32.0 |
| Chat interface | Interactive sessions used llama.cpp’s browser UI at `http://127.0.0.1:8080`. The controlled b13056 benchmark build disabled the web UI and served the local API under the model alias `qwen4-cpu`. |

[Hardware and toolchain record](TESTED-CONFIGURATION.md) · [Pinned IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS) · [Runtime and patch revisions](accelerators/DEC07-MTP-PLAN.md)

### Everyday CPU settings

| Setting | Measured configuration |
|---|---|
| Device and threads | `--device none -ngl 0 -t 12 -tb 12` uses the CPU for prompt processing and generation |
| CPU affinity | `taskset -c 6-17` with `--cpu-range 6-17 --cpu-range-batch 6-17 --cpu-strict 1 --cpu-strict-batch 1` |
| Context and concurrency | `-c 8192 -np 1` for chat. The four-file coding benchmark used `-c 32768`. |
| Batch sizes | 2,048 tokens per batch and 512 per microbatch |
| Drafting | `--spec-type ngram-mod --spec-ngram-mod-n-max 8` proposes continuations from token history without loading additional draft weights |
| Attention and KV cache | `-fa on -ctk f16 -ctv f16` |
| Model loading | `--load-mode mmap --lazy-mode off --no-repack` for the 34.57 tokens/s result. The earlier 34.86 tokens/s run used `mmap+mlock` with a 40 GiB lock allowance. |
| Host prompt cache | `--cache-ram 512` for a single chat, or `--cache-ram 1536` for switching among document chats |
| Power and scheduling | External power, Power Saver profile and `uclampset -m 0 -M 560` on the inference process |
| Measured chat requests | Temperature 0, seed 42, thinking disabled |

[Recorded server arguments](accelerators/x2-kernels/measurements.json) · [Cache and timing results](accelerators/cache-i8mm/RESULTS.md) · [Four-file coding settings](accelerators/REPAIR-FOLLOWUP-PLAN.md)

### What we customized

- **CPU build.** We compiled a Release build with `GGML_NATIVE=OFF`, `GGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod` and `GGML_CPU_KLEIDIAI=ON`. We disabled OpenMP, Vulkan and OpenCL in this build. Three pinned community patches added BF16 dot products, i8mm tiles for mixture-of-experts calculations and a Qwen sparse-attention prefix bypass. In the original matched tuning experiment, prompt processing rose from 63.0 to 108.0 tokens/s and plain generation from 28.5 to 31.1 tokens/s. [Measurements](RESULTS.md) · [BF16 patch #33837](https://github.com/ggml-org/llama.cpp/pull/33837) · [i8mm patch #33872](https://github.com/ggml-org/llama.cpp/pull/33872) · [Prefix patch #33873](https://github.com/ggml-org/llama.cpp/pull/33873)
- **Experimental draft head.** We added local thread-pool initialization so the external multi-token prediction head used the intended CPU settings. Everyday K=8 n-gram drafting uses the main model’s token history. [Local patch](accelerators/research-leads-dec06/mtp-draft-threadpool.patch) · [MTP comparison](accelerators/mtp-dec07/IQ4-RESULTS.md)
- **Hexagon long-document profile.** On a separate b12973 build we applied Abdelkareem Elkhateb’s public CPU handoff patch, adapted Nicola Nicodemo’s FastRPC Queue Monitor patch, built a loader shim and selected which Q8_0 weights to place on `HTP0`. With `UD-Q4_K_XL`, `LLAMA_UNIFIED_CPU_DECODE=1`, K=8 and a 512 MiB prompt cache, Hexagon handles selected prompt calculations. The CPU handles the experts, lookup table and reply generation. [Device setup and loader](accelerators/BRINGUP.md) · [Exact placement and measurements](accelerators/RESEARCH-LEADS.md#hexagon-q8_0-placement)
- **Desktop integration and benchmarking.** We added the on-demand systemd service and **Local Qwen Chat** launcher. We wrote test clients for first-token latency, fresh chat, document switching and code edits. The tests check generated code in a sandbox, compare token IDs, and record memory, temperature and hardware activity. [Service installer](install-service.sh) · [Desktop launcher installer](install-launcher.sh) · [Benchmark methods](#repeat-the-tests)

### Other builds and workload results

The patched b13084 CPU build produced the same answers as b13056 and missed the 5% full-workload upgrade threshold. On one 214-token prompt projection, native CPU took **14.91 ms**, our Arm SME prototype took **9.48 ms**, and our first Adreno Vulkan shader took **98.46 ms** including readback. A follow-up cut the custom shader to **27.50 ms**. The existing llama.cpp Vulkan kernel completed the same projection in **9.58 ms**. [GPU kernel and full-model comparisons](accelerators/x2-kernels/ADRENO.md)

In the full Qwen model on charger power, first text from a 7,020-token document took **68.48 s on CPU**, **77.68 s with stock Vulkan projection placement** and **98.88 s with our tiled GPU prompt kernel**. Keep CPU for daily chat. The integrated BF16 SME path reduced the same IQ4_XS document to **58.2–58.8 s** on tuned b13056 with K=8, versus **67.9–68.1 s** on matched CPU controls. The opt-in launcher adds about **1.41 GiB** of packed CPU weights. On the b12973 CPU-decode handoff build, combining the same SME kernel with **531.25 MiB of selected Q8 weights on Hexagon** reduced IQ4_XS long-document time to **50.3–50.7 s**. [Run the document profiles and reproduce the tests](accelerators/x2-kernels/PROMPT-PATHS.md) · [CPU, SME and Adreno measurements](accelerators/x2-kernels/RESULTS.md)

**When a code repair fails**, include the actual and expected values in the retry. On the catalog whitespace bug, K=8 went from 0/3 with the original assertion to 3/3 when Python’s `repr()` exposed the extra spaces. On a real Mido parser bug, replaying the single JSON edit block from each smaller-context retry recovered two passing patches. Validate edits and run the project checks before requesting more source. [36-session benchmark and replay](accelerators/REPAIR-FOLLOWUP-RESULTS.md)

**Single-token expert decoding.** Keep all eight selected Q4_K down projections on the CPU. The 12 pinned cores computed all eight and combined their outputs in **43.9–44.3 µs** across three layers. On the two layers with a completed two-expert Hexagon comparison, returning just two experts took **202.9–207.4 µs**. The remaining NPU cases are marked pending in the report. The long-document NPU profile above accelerates prompt processing. [Batched expert measurements](accelerators/BATCHED-EXPERT-RESULTS.md) · [Single-expert DSP trace](accelerators/EXPERT-WORKDAY-RESULTS.md)

**DFlash2 for coding.** In a separate IQ4_XS CPU comparison, K=8 delivered 34.36 tokens/s on fresh chat and 57.24 on repeated edits. DFlash2 depth 3 was the only configuration to pass all three coding tasks. It preserved whitespace trimming on a two-file change in all three rounds. K=8 finished the other two tasks faster. The report also covers the 39.47 GiB Q5 target and fresh versus cached answers on a 32,251-token document. [DFlash2 benchmark results](accelerators/DFLASH2-RESULTS.md)

On everyday **IQ4_XS**, matched b13056 CPU tests across three launches per mode measured **34.57 tokens/s** in fresh chat with K=8 and **19.08** with updated MTP. MTP generated a first edit faster (38.51 versus 34.42 tokens/s), but saved only **0.26 s** end to end on the identical 128-token output. K=8 led on repeated edits at **57.29** versus **38.18 tokens/s**. [IQ4_XS measurements and correctness checks](accelerators/mtp-dec07/IQ4-RESULTS.md)

**For a first code edit on Q4_K_XL**, the updated external Q8_0 MTP head on llama.cpp b13056 produced the same 128 tokens in **5.67 s**, versus **6.10 s** with K=8. K=8 led on repeated edits at **59.84 tokens/s** versus **37.08** with MTP. These are medians across three server starts. [Q4_K_XL results](accelerators/mtp-dec07/Q4-RESULTS.md) · [IQ4_XS comparison plan](accelerators/mtp-dec07/IQ4-PLAN.md)

**For follow-up questions, keep the document in the same chat.** In a separate CPU-only IQ4_XS test using ordinary `mmap` and a 512 MiB prompt-cache budget, a new question about a 7k-token document took **0.41 s** to start answering with caching enabled and **68.31 s** with it disabled (one paired trial). At 2k tokens, the three-trial medians were **0.40 s** and **18.49 s**. Editing near the beginning made the CPU reread almost the whole document. [Document reuse and chat-switch measurements](accelerators/RESEARCH-LEADS.md#reusing-a-document-in-chat)

**For switching among document chats on CPU, use `--cache-ram 1536`.** With three roughly 2,300-token documents, this budget reused the document on all six returns. Median time to the first answer token was **0.41 s**, compared with **21.39 s** at 512 MiB. The larger budget used about **784 MiB** more peak anonymous server RAM. A repeat on tuned b13056 measured **0.89 s** with 1,536 MiB and **21.33 s** with 512 MiB. In the same study, b13056 generated fresh chat at **34.57 tokens/s** and completed a checked parser edit in **6.16 s**. The experimental Arm scheduling patch delivered **34.56 tokens/s** on fresh chat and made one fixed-prompt reply repetitive. [Checkpoint and Arm patch results](accelerators/cache-i8mm/RESULTS.md) [Cache sizes, timings, and memory measurements](accelerators/RESEARCH-LEADS.md#switching-among-three-long-chats)

**For sustained NPU use, keep the 512 MiB cache limit.** The wide profile completed 232 requests in 15 minutes, peaked at 69.9 °C and kept the full lookup table locked at every sample. Available system RAM dipped to **1.97 GiB**. Adreno generated about 18 tokens/s on the same boot. The AQE firmware and newer-kernel comparisons remain pending. [Wide NPU flags and placement](accelerators/RESEARCH-LEADS.md#hexagon-q8_0-placement) · [Post-reboot validation](accelerators/RESEARCH-LEADS.md#december-7-repeat-after-reboot) · [CPU quantization and repeated edits](accelerators/FOLLOWUP-RESULTS.md#measurements)

[Exact model files, checksums, runtime settings and benchmark methods](TESTED-CONFIGURATION.md)

## Use the installed model

Open **Local Qwen Chat** from the application launcher, or visit [local chat](http://127.0.0.1:8080/) while the service is running. The launcher starts the service on demand after a reboot. A system authentication prompt can appear when starting it. The first model load takes additional time. Closing the browser leaves the model available to other local apps.

For an OpenAI-compatible client, set its base URL to `http://127.0.0.1:8080/v1` and model to `qwen4-cpu`. Clients that require an API key can use a dummy local value. This request sends a question to the model.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-cpu","messages":[{"role":"user","content":"What is 27 times 14?"}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}' \
  | jq -r '.choices[0].message.content'
```

To release the model's locked RAM, stop the service. Start it again with the launcher or the command below. The service is installed for on-demand use and starts again automatically after a process failure.

```bash
sudo systemctl stop qwen4-cpu
sudo systemctl start qwen4-cpu
systemctl status qwen4-cpu --no-pager
journalctl -u qwen4-cpu -b -n 40 --no-pager
```

## Setup on another 48 GB Zenbook A16

Start with the [numbered installation guide](START-HERE.md). It covers the download, build, first answer, memory check and desktop launcher. The [NPU instructions](accelerators/BRINGUP.md#install-the-long-document-profile-on-a-fresh-a16) use the same model files after the CPU setup succeeds.

The driver's advertised core clock is a ceiling. Profile, temperature and workload affect delivered performance. The following documents contain the actual results, comparison workloads and upstream references.

- [Benchmark results and hardware](RESULTS.md)
- [Hexagon NPU and Adreno GPU measurements](accelerators/RESULTS.md) · [Device setup](accelerators/BRINGUP.md) · [Research plan](ACCELERATOR-PLAN.md)
- [Three-turn coding with K=8](accelerators/MULTITURN-PARSER-RESULTS.md) · [Repair retries and repository context selection](accelerators/REPAIR-CONTEXT-RESULTS.md)
- [CPU matrix and packed-kernel timings](accelerators/MATRIX-DECODE-RESULTS.md) · [Recurrent-state profiling](accelerators/CPU-DECODE-RESULTS.md)
- [Original experimental plan and published Snapdragon comparisons](PLAN.md)
- [Pinned quantized model](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c) and [pinned runtime](https://github.com/ggml-org/llama.cpp/tree/59b716523f1ba73be12a9f0f51eb4c072b7fa523)

## Repeat the tests

```bash
python verify.py
python quality.py
python benchmark.py /tmp/qwen-bench.json --repeats 3
python chat-speed.py /tmp/qwen-chat.json
python recall.py 3600 /tmp/qwen-recall.json  # requires at least 4096 context
python soak.py /tmp/qwen-soak.json --seconds 900
```

`verify.py` checks the service PID, the lookup shard's resident and locked pages in Linux smaps, the HTTP health check and a real chat answer. `quality.py` checks a two-turn conversation and the arithmetic expression in a generated Python function against three inputs. `benchmark.py` records the first request and three measured repeats for both an ordinary completion and a repetitive code edit. Fresh prompt processing and output generation are timed separately. `soak.py` exercises both prompts for 15 minutes, samples the CPU sensors and records beginning and ending table residency.

To compare repeated code edits, restart the service and run `python edit-speed.py /tmp/qwen-edit.json` before sending any chat. It measures the first actual inference, three identical edits and a final edit with new function and parameter names.

For an end-to-end browser check, `browser-test.cjs` starts isolated headless Chromium, submits an actual message and verifies that the reply appears while external page requests are blocked. Run `node browser-test.cjs` with Playwright installed. Set `PLAYWRIGHT_MODULE` and `CHROME_BIN` to use an existing Playwright installation and Chrome executable.

For an unmodified binary run `./prepare.sh stock` and change the `SERVER` setting to `"$root/llama.cpp/build/bin/llama-server"`. To reproduce the measured stock row, also set `MAX_UTIL=`, `EXTRA=()`, and `CONTEXT=2048`, keep 12/12 threads and use the power-saver profile during the benchmark. Intermediate builds are available through `./prepare.sh arm-base`, `./prepare.sh bf16`, and `./prepare.sh bf16-i8mm`. Their executables are under `$root/llama-<mode>/build/bin/`. The fully patched build is `tuned`. To test the model-specific prediction head, run `./prepare.sh mtp`; its experimental launch arguments and results are in the measurement report. Restart between configurations and run the checks again.

## Troubleshooting

If the endpoint is still loading, inspect the service journal and `curl -i http://127.0.0.1:8080/health`. If port 8080 is occupied, `ss -lntp 'sport = :8080'` shows the listener. If the table-lock check fails, stop the service, close memory-heavy applications and inspect `free -h` and `systemctl show qwen4-cpu -p LimitMEMLOCK`. Use the installed unit for the 40 GiB allowance. A shell-launched server inherits the shell's memlock limit.

If a tuned binary reports an illegal instruction on different hardware, build `stock`, choose CPU IDs supported by that host and update `settings` before starting. To uninstall, stop the service, remove `/etc/systemd/system/qwen4-cpu.service`, run `sudo systemctl daemon-reload`, and remove the per-user `qwen4-cpu.desktop` launcher. The model and runtime remain in `AI_ROOT` for reuse or manual removal.

## Credits

- **Abdelkareem Elkhateb (Kobo, @Elkhatebai)** published Snapdragon X2 benchmarks that guided our experiments and wrote the llama.cpp patch we used to process prompts on Hexagon and generate replies on the CPU. [A16 research thread](https://x.com/Elkhatebai/status/2128539409633120451) · [CPU/NPU handoff patch](https://github.com/abdelkareemkobo/llama.cpp/commit/86721d24c32a692dd0d7b4f1edb91f9370604180)
- **Nicola Nicodemo (n1c0la84 on GitHub)** wrote the FastRPC Queue Monitor patch we adapted to get the Zenbook’s compute DSP responding to inference requests. [Queue Monitor patch](https://github.com/n1c0la84/book4-edge-linux/blob/878290d9a17dbae0bc755d48a04c6f8c745f7e92/tools/npu/fastrpc-patches/0003-dspqueue-add-Queue-Monitor-support-for-newer-CDSP-fi.patch)
- **The Qwen team (@Alibaba_Qwen)** released Qwen4-35B-A3B. **Unsloth (@UnslothAI)** published the GGUF files used in these benchmarks. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Exact Unsloth files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL)
- **JR Cook (@jrcookofficial)** shared field notes on Qwen’s tool calling and coding performance in his own laptop setup. His observations were part of our background research. [JR’s first impressions](https://x.com/jrcookofficial/status/2128721380845953316)

## License

The scripts, patches, notes and measurements in this repository are released under the [MIT License](LICENSE). The patches modify llama.cpp, which is also MIT licensed. Patches downloaded by `prepare.sh` and the other upstream changes linked above keep their authors' terms. The Qwen4-35B-A3B weights are not included and are licensed separately by their publishers.
