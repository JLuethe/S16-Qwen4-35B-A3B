# Does updated MTP improve the everyday IQ4_XS profile?

Compare the external Q8_0 MTP head at depth 3 against K=8 n-gram drafting on CPU. The Q4_K_XL test found a first-edit win with MTP and a repeated-edit win with K=8. This test asks whether those tradeoffs carry over to the smaller IQ4_XS target on the same Zenbook. [Previous measurements](Q4-RESULTS.md)

The paired test is complete. [Read the IQ4_XS results](IQ4-RESULTS.md).

## Inputs and settings

Use the original `UD-IQ4_XS` shards from Unsloth `85a51187` and the updated standalone `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from `400b9113`. Verify both shards and the head by SHA-256. Use the same b13056 CPU binary and shared libraries as the completed Q4_K_XL study. Keep the original target in both arms to isolate the drafting choice. [Exact runtime, model revisions and draft options](../DEC07-MTP-PLAN.md)

Hold AC power, Power Saver, cores 6–17, strict 12-thread target and batch pools, utilization clamp 560, 8192 context, one slot, flash attention auto, ordinary mmap, lazy mode off, no repack and 512 MiB host prompt cache constant. Use the dedicated strictly pinned 12-thread draft pool for MTP. The 512 MiB cache matches the Q4 screen. The separate 1536 MiB document-revisit setting serves a different workload.

## Run order and measurements

1. Launch IQ4_XS once with speculation off. Save the generated chat text, fixed-prompt token digest, 12 exact answers, multi-turn recall and three Python cases as references.
2. Run three rounds of K=8 and updated MTP. Use a fresh server per mode and workload. In rounds one and three run chat K=8 first, in round two run MTP first. Reverse the order for the edit pair in each round. Start below 55 °C on AC, interrupt at 85 °C or on loss of AC.
3. For chat, run an unrelated arithmetic smoke check, then the first-seen library-staff prompt with greedy sampling, seed 42, thinking disabled and up to 320 tokens. Record output length, tokens/s, wall time and disk reads. Run PP214/TG64 and the checked answers afterward. Compare exact answers and greedy output hashes to the IQ4_XS reference. [Chat prompt](../../chat-speed.py) · [Fixed-prompt client](../../benchmark.py)
4. For edits, start a new server, run the arithmetic check and then the 128-token code-edit workload. Save first-edit elapsed time and token hash, the median of three repeats and the renamed edit separately. Sample temperature, RAM, swap and memory events during each launch. [Edit client](../../edit-speed.py)
5. Report individual rounds and medians. Call a workload-specific win when the improvement is at least 5%, exceeds the spread, and passes the correctness checks. Distinguish matched-output timing from faster generation of a different answer. Keep a general default change pending a sustained check. If first-edit gains replicate, test more held-out edit prompts before generalizing.

## Reproduce a launch

Set `server` to the patched b13056 `build/bin/llama-server`, `target` to the original IQ4_XS first shard and `head` to the updated standalone Q8_0 file. Keep both IQ4_XS shards in the same directory. Use a new process for each measured workload.

```bash
common=(-m "$target" --alias qwen4-cpu --host 127.0.0.1 --port 8080
        --device none -ngl 0 -t 12 -tb 12 --cpu-range 6-17 --cpu-strict 1
        --cpu-range-batch 6-17 --cpu-strict-batch 1 -c 8192 -np 1
        --load-mode mmap --lazy-mode off --no-repack -fa auto --cache-ram 512)
k8=(--spec-type ngram-mod --spec-ngram-mod-n-max 8)
mtp=(--spec-type draft-mtp -md "$head" --spec-draft-n-max 3
     --spec-draft-threads 12 --spec-draft-threads-batch 12
     --spec-draft-cpu-range 6-17 --spec-draft-cpu-mask-batch 0x3ffc0
     --spec-draft-cpu-strict 1 --spec-draft-cpu-strict-batch 1)
draft=("${k8[@]}")  # For MTP use draft=("${mtp[@]}"). For speculation off use draft=().
LD_LIBRARY_PATH="$(dirname "$server")" uclampset -m 0 -M 560 taskset -c 6-17 \
  "$server" "${common[@]}" "${draft[@]}"
```

For the fresh chat, use the first request in the chat client after the arithmetic smoke check. For an edit, run `python3 edit-speed.py edit.json` against a separate fresh server. The public results use the same 320-token chat and 128-token edit caps as those clients.
