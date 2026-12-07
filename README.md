# Local Qwen4 on a 48 GB Snapdragon X2 Zenbook

**First installation? [Start here for the step-by-step setup](START-HERE.md).**

This guide runs Qwen4-35B-A3B on the CPU of an ASUS Zenbook **A16 UX3607OA**, using the Unsloth UD-Q4_K_XL quantization. The two model shards total 33.75 GiB. The second shard holds the 10.73 GiB lookup table. The service locks the weights in physical memory and serves one 8,192-token chat at a time on loopback. Inference works offline after setup.

![Qwen4 on the Zenbook writes a four-line boot message spelling Q-W-E-N. The CPU generated the reply at 32.33 tokens/s.](screenshots/qwen4-boot-message.png)

![Local Qwen4 chat showing Python code and its Moon Cheese Heist boarding pass for flight QWEN-4, gate 378, seat 7A.](screenshots/qwen4-moon-boarding-pass.png)

On this A16 a fresh natural-language chat generated **31.5 tokens/s**. Repeating a previously seen code edit reached **60.5 tokens/s** with the daily settings. A 15-minute continuous run on Power Saver completed **222 requests** and peaked at **74.1°C**. [Full measurements](RESULTS.md)

On the same laptop, a separate research build uses the Hexagon NPU to read the prompt and the CPU to write the reply. A 6,997-token document reached its first answer token in **46.5 seconds**, compared with **62.8 seconds** on the daily CPU setup. The hybrid build generated ordinary chat at **30.5 tokens/s**. [Accelerator measurements and setup](accelerators/RESULTS.md)

[Shareable configuration with exact model files, hashes, runtime settings and benchmark methods](TESTED-CONFIGURATION.md)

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
