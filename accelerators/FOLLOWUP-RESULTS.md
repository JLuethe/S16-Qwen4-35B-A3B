# Qwen4 on the Zenbook A16: NPU drafting and smaller CPU weights

We tested Unsloth Qwen4-35B-A3B on a 48 GB ASUS Zenbook A16 UX3607OA running Omarchy. N-gram drafting nearly doubled repeated edit speed on the hybrid Hexagon/CPU build. On the tuned CPU build, IQ4_XS left more memory available and wrote ordinary chat faster, while Q4_K_XL read long prompts faster.

## Measurements

Each row summarizes two independent server starts. The order was A, B, B, A, then C, D, D, C. We give the median of the two block medians for ordinary chat, repeated edits and time to first answer. Rates are generated tokens per second. Memory is the median of the two minimum system-wide MemAvailable readings during timed inference. The last column is wall time to the first visible answer token on fresh 6,997-token documents.

| Run | Device and quant | Drafting | Ordinary chat | First edit | Repeat edit | Changed edit | Available RAM (GiB) | 7k first answer |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | Hexagon prefill, CPU decode, UD-Q4_K_XL | Off | 30.36 | 29.90 | 29.89 | 29.76 | 1.64 | 46.53 s |
| B | Hexagon prefill, CPU decode, UD-Q4_K_XL | K=8 | 30.57 | 30.03 | 58.65 | 29.88 | 1.32 | 46.31 s |
| C | CPU, UD-Q4_K_XL | K=8 | 32.62 | 31.81 | 60.42 | 31.90 | 3.13 | 61.80 s |
| D | CPU, UD-IQ4_XS | K=8 | 34.86 | 34.69 | 57.60 | 34.37 | 6.24 | 67.91 s |

B reached 60.31 and 56.99 tokens/s on repeated edits in its two blocks. All 104 draft tokens were accepted on each repetition. Fresh and renamed edits had no accepted drafts. All five greedy edit token sequences matched A within each pair. A separate profiled request recorded 960 Hexagon dense projection operations with nine input tokens after the first acceptance marker on the repeated edit. The trace found zero such operations after the first generated token on the fresh edit. These results distinguish single-token CPU generation from batched verification on the NPU. [Dispatch trace](followup-dec06/trace-summary.json)

D delivered 6.8% faster ordinary chat than C and gained 3.10 GiB of minimum available RAM. The corresponding peak server RSS readings were 32.62–32.87 GiB on D and 35.70–36.79 GiB on C. The smaller quant took about six seconds longer to start the 7k answer. Two quants can give different answers. These small checks cover the tested tasks only. [Per-trial measurements](followup-dec06/summary.json)

## Correctness and memory pressure

Across 72 uncached document requests, every answer was exactly the expected identifier. All eight launches passed arithmetic (378), two-turn recall (FIR-482) and the three generated-Python cases. A separate 900-token allowance let us inspect complete answers to the four-step library staffing task. Both CPU quants explained four actions and assigned roles. The Q4 answer used the manager as an additional person in one step. IQ4 referred to a front-counter worker while assigning the two staff to sorting and scanning. The performance chat has a separate fixed 320-token cap.

The 10.73 GiB lookup mapping carried the eager lock flag across its entire range in all eight end checks. Full-file residency passed in six. In the first hybrid control 22,497 of 2,812,564 file pages were absent (87.88 MiB). In the first hybrid K=8 run 2,394 pages were absent (9.35 MiB). The second B and A runs reported every page resident, as did all four CPU runs. The speed comparisons include the first pair and preserve their failed checks. The reverse-order pair alone still gave 56.99 versus 30.09 tokens/s on repeat edits and 46.41 versus 46.14 seconds to the first 7k answer. RAM headroom depends on other desktop activity. [A1 residency](followup-dec06/A1/verify.json) · [B1 residency](followup-dec06/B1/verify.json) · [B2 residency](followup-dec06/B2/verify.json) · [A2 residency](followup-dec06/A2/verify.json)

## Reproduction details

Use the [test plan](../ACCELERATOR-PLAN.md#follow-up-experiments-on-the-zenbook-a16), [tuned CPU build](../TESTED-CONFIGURATION.md) and [Hexagon handoff build](BRINGUP.md). Runs used external USB-C power, Power Saver, cores 6–17, 12 threads for batch and generation, strict affinity, a 560/1024 utilization clamp, an 8,192-token context, one slot, eager mmap + mlock, a 40 GiB memlock allowance, and no repacking. The NPU runs placed dense projections on HTP0 and set LLAMA_UNIFIED_CPU_DECODE=1. For B, C and D use `--spec-type ngram-mod --spec-ngram-mod-n-max 8`. The CPU profiles used `--device none -ngl 0`. The server alias was identical for all clients. The daily service settings stayed in place.

To reproduce the **34.86 tokens/s** CPU chat result, use the tuned server with both IQ4_XS shards in the same directory. Select `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` as the model. The measured run used `--load-mode mmap+mlock --lazy-mode off --no-repack` with a 40 GiB memlock allowance, in addition to the affinity and drafting flags above. The stock installer and launcher select Q4_K_XL. The later chat-cache experiment used ordinary `mmap` and `--cache-ram 512`; that configuration also runs as an ordinary user with the normal 8 MiB lock limit. [Pinned IQ4_XS files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS) · [Exact benchmark command](followup-dec06/D2/launch.json) · [Chat-cache measurements](RESEARCH-LEADS.md#reusing-a-document-in-chat)

Both GGUFs came from revision `85a51187d937d87d799be9a10fa30732ee31432c`. The IQ4_XS first shard was 20,516,282,464 bytes. Its SHA-256 was `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`. Both second shards had the same SHA-256 and shared one verified local inode. The transfer and checksum verification finished before the timed matrix. A GGUF metadata reader briefly overlapped the middle-length document trials in D1. D2 independently reproduced the longer-prompt result. Saved launch arguments, answers and two-second resource samples are in the [trial directories](followup-dec06/). [Model and binary hashes](followup-dec06/runtime-and-base.sha256)

## Sustained operation

Each run alternated a fixed 128-token synthetic writing completion with a 128-token code edit for 15 minutes. Repeating these prompts trains the in-memory n-gram table. Use the ordinary-chat column above for fresh prose.

| Configuration | Completed requests | Wall time | Peak CPU | End-of-run process mapping locked |
|---|---:|---:|---:|---:|
| Hybrid Q4_K_XL + K=8 | 257 | 901.55 s | 73.3 °C | 10.729 GiB |
| CPU IQ4_XS + K=8, first run | 197 | 903.69 s | 73.7 °C | 10.644 GiB |
| CPU IQ4_XS + K=8, repeat | 197 | 902.51 s | 72.6 °C | 10.729 GiB |

The hybrid ended with all 2,812,564 lookup-file pages resident. The first CPU IQ4_XS soak completed the workload and missed the 10.70 GiB process-lock threshold. The retry completed the same request count and met that threshold. The test cgroups recorded zero OOM kills. [Hybrid soak](followup-dec06/B-soak/soak.json) · [First IQ4_XS soak](followup-dec06/D-soak/soak.json) · [Repeat IQ4_XS soak](followup-dec06/D-soak-recheck/soak.json)

## Combining IQ4_XS with the NPU

Using the Q4_K_XL override unchanged placed 1,071.25 MiB on Hexagon with IQ4_XS. It produced repetitive digits for code, chat and document retrieval. On the same unified executable with drafting disabled, CPU-only answered 12/12 short arithmetic and copying tasks exactly. The original NPU placement scored 0/12. Throughput from the broken placement is excluded from recommendations. [Failed crossover](followup-dec06/B-IQ4XS/retrieval.jsonl) · [Control on the same CPU executable](research-leads-dec06/iq4-matched-cpu/exact-suite.json) · [Failed NPU answers](research-leads-dec06/iq4-original-nospec/exact-suite.json)

Reading the IQ4_XS GGUF header gave a working placement. Exclude the 30 fused attention QKV/gate projections, which use Q5_K in this quant, and send only the following 70 Q8_0 projections to HTP0. Our trial enumerated the 70 tensor names from the header. This shorter pattern describes the same names in blocks 0–39 of the pinned model.

```bash
iq4_q8='blk\.([0-9]|[1-3][0-9])\.(ssm_out|attn_q|attn_k|attn_v|attn_output)\.weight'
args=(-ot "$iq4_q8=HTP0")
```

That placed 531.25 MiB on the NPU and restored 12/12 exact short answers with and without drafting. With K=8 it retrieved all nine long-document identifiers, gave a median **61.03 s** to the first 7k answer, generated ordinary chat at **33.8 tokens/s**, and reached **56.8 tokens/s** on repeated edits. For comparison, CPU-only IQ4_XS took 67.91 s on the long document and generated ordinary chat at 34.86 tokens/s. The narrower IQ4_XS hybrid passed the full-file residency check. [Corrected placement](research-leads-dec06/iq4-q8only-nospec/loaded.json) · [Corrected K=8 answers](research-leads-dec06/iq4-q8only-ngram/exact-suite.json) · [Document timings](research-leads-dec06/iq4-q8only-ngram/retrieval.jsonl)

Selecting all **302 actual Q8_0 tensors** in the IQ4_XS header placed 858.23 MiB on Hexagon. With drafting off, this read short prompts at 108.66 tokens/s and generated at 33.04. The 70-tensor override on the same build reached 104.38 and 33.99, and CPU-only on that binary reached 92.90 and 35.07. All three passed 12/12 short exact answers, multi-turn recall, the three Python cases and both file-residency checks. The 302-tensor trial used short prompts only. The earlier 61.03-second long-document measurement applies to the 70-tensor K=8 run. [Exact 302-tensor override](research-leads-dec06/iq4-wide-q8only/launch.json) · [Fixed timings](research-leads-dec06/iq4-wide-q8only/fixed.json) · [Answers](research-leads-dec06/iq4-wide-q8only/exact-suite.json)
