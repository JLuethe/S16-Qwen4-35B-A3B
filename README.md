# Local Qwen4 on a 48 GB Snapdragon X2 Zenbook

**[Install Qwen4 step by step](START-HERE.md)** · [Compare CPU and NPU profiles](#which-profile-should-i-use)

Qwen4-35B-A3B runs offline after setup on the **48 GB ASUS Zenbook A16 UX3607OA** with Snapdragon X2 Elite Extreme and Omarchy Linux. Start with the tuned CPU profile for chat and coding. For long documents, the experimental Hexagon NPU profile reads fresh prompts faster and hands the reply back to the CPU. Both use the same Unsloth `UD-Q4_K_XL` files, keep the 10.73 GiB lookup table resident in RAM, and serve one 8,192-token chat at a time.

![Qwen4 on the Zenbook writes a four-line boot message spelling Q-W-E-N. The CPU generated the reply at 32.33 tokens/s.](screenshots/qwen4-boot-message.png)

![Local Qwen4 chat showing Python code and its Moon Cheese Heist boarding pass for flight QWEN-4, gate 378, seat 7A.](screenshots/qwen4-moon-boarding-pass.png)

## Which profile should I use?

| Median on this A16, plugged in on Power Saver | Daily CPU | Hexagon NPU + CPU |
|---|---:|---:|
| First visible answer token, fresh 2,033-token document | 17.79 s | **12.40 s** |
| First visible answer token, fresh 6,997-token document | 62.78 s | **46.51 s** |
| Ordinary chat generation | **32.4 tokens/s** | 30.5 tokens/s |

**For chat and coding**, the patched llama.cpp CPU build uses the twelve fastest cores and n-gram speculation. A previously seen code edit reached 60.5 tokens/s when the predictor could reuse text. The ordinary-chat row above is the median of three uncached replies. [CPU setup](START-HERE.md) · [CPU benchmarks](RESULTS.md)

**For long documents**, Hexagon saved about 16 seconds on the longest fresh prompt. The hybrid profile retrieved the correct identifier in all nine document trials and completed 152 requests in 15 minutes. The model shards total 33.75 GiB, and Linux reported only 1.6 GiB available at the end of that run. The tested Adreno GPU placements were slower. [NPU setup](accelerators/BRINGUP.md#install-the-long-document-profile-on-a-fresh-a16) · [Accelerator benchmarks](accelerators/RESULTS.md)

**December 6 follow-up tests** found that CPU-only `UD-IQ4_XS` with n-gram K=8 generated ordinary chat at **34.86 tokens/s**, with 6.24 GiB of RAM available at the measured low point. For long documents, `UD-Q4_K_XL` with wider Hexagon placement, CPU decode, K=8 and `--cache-ram 512` returned the first visible answer in **40.99 seconds** on a 7,000-token document. That configuration retrieved all nine test identifiers. The AQE boot-firmware and newer-kernel comparisons are still pending. [Quantization and drafting results](accelerators/FOLLOWUP-RESULTS.md) · [NPU settings, GPU drivers and CPU patches](accelerators/RESEARCH-LEADS.md)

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
- **The Qwen team (@Alibaba_Qwen)** released Qwen4-35B-A3B. **Unsloth (@UnslothAI)** published the `UD-Q4_K_XL` GGUF files used in every full-model benchmark here. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Exact Unsloth files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL)
- **JR Cook (@jrcookofficial)** shared field notes on Qwen’s tool calling and coding performance in his own laptop setup. His observations were part of our background research. [JR’s first impressions](https://x.com/jrcookofficial/status/2128721380845953316)
