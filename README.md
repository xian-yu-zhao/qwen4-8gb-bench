# Qwen4-35B-A3B on 8 GB RTX 5060 Laptop: llama.cpp vs KVMem 33K-context benchmark

A reproducible, controlled benchmark of **llama.cpp** and **KVMem / PolyStrata** on the same model, same machine, and the same ~33K-token prompt. This repository contains results, exact commands, raw per-trial JSONL, a summary CSV and the benchmark script. It is written as a data/recipe package, not a narrative.

- Upstream issue: https://github.com/kvmem/kvmem/issues/509
- Detailed English report: [REPORT.md](REPORT.md)
- 中文详细报告: [REPORT.zh-CN.md](REPORT.zh-CN.md)
- Budget-recall follow-up (4 scattered code details at KVMem Budget 16384 vs 32768 vs full KV, 32K/96K): [budget-recall/README.md](budget-recall/README.md)
- Post drafts for sharing: [drafts/](drafts/)

## Headline results (steady state)

| Configuration | Context / task | Trials (steady) | Prefill tok/s | Decode tok/s | VRAM peak MiB |
|---|---|---:|---:|---:|---:|
| llama.cpp healthy (`-c 131072`, q8 KV in VRAM, `--n-cpu-moe 40`) | 33K, counting | 3 | **535.9 ± 13.7** | **31.78 ± 0.56** | 5745 |
| llama.cpp healthy, same config | short ~68 tokens | 3 | — | **40.99 ± 0.38** | 5720 |
| KVMem, MTP off (`-MtpDrafts 0`) | 33K, counting | 2 (+1 cold) | 1757.5 | **67.65** (67.60–67.70) | 7455 |
| KVMem, MTP on (`-MtpDrafts 3`) | 33K, counting | 4 (+1 cold) | **1784.2 ± 4.6** | **118.15 ± 2.38** (115.2–121.0) | 7564 |
| KVMem, MTP on | 33K, Python calculator code | 1 (+1 cold) | 1722.8 | **98.1** | 7490 |
| KVMem, MTP on | 229,255 tokens, counting | 1 | 1281.0 (178.97 s) | **87.5** | 7435 |

- **Cold first request after a KVMem server start is slower**: prefill 1080–1110 tok/s (~29.8–30.6 s) vs 1723–1788 tok/s (~18.5–19.2 s) steady; first decode is also lower (58.3 with MTP off, 93.7 with MTP on counting, 73.9 on code). "Steady" above excludes the first large request for KVMem groups; llama.cpp trials are all included because its cold effect was small.
- **VRAM column**: mean over all trials in the group (including the cold trial for KVMem). `summary_steady.csv` has steady-only VRAM means (MTP off 7392.5, MTP on counting 7528.5, code 7429).
- **MTP acceptance is content-dependent**: 92.1–94.4% on counting, 82.8–87.9% on code, 93.5% on the 231K run. 118 tok/s is not a universal decode rate.
- **Same-context 33K ratios (steady)**: KVMem MTP off ÷ llama.cpp = **2.13×**; MTP on code = **3.09×**; MTP on counting = **3.72×**; prefill = **3.33×** (1784.2 ÷ 535.9).
- **Old baselines**: the earlier llama.cpp 41 tok/s was short-context (40.99 here); at 33K the healthy llama.cpp baseline is 31.78. The old 67.5 is reproduced by MTP off (67.65). The old 1.65× mixed KVMem-at-33K with llama.cpp-at-short-context; the old 14.7× divided by the RAM-saturated / mmap-paging-degraded 5.30 tok/s state.
- **231K single turn**: prefill 178.97 s, TTFT 183.8 s, decode 87.5 tok/s, `ram_blobs=0`, `file_blobs=0`; RAM reached 30.9 / 31.7 GiB (97.5%), so this shows single-turn feasibility, not comfortable multi-turn 256K headroom.

## Hardware and software

| Item | Value |
|---|---|
| Laptop | Lecoo Bellator |
| CPU | Core Ultra 7 251HX (18C/18T) |
| GPU | RTX 5060 Laptop 8 GB (sm_120), driver 621.47, `nvidia-smi` reports 8151 MiB |
| RAM | 32 GB DDR5-5600 dual channel (31.7 GiB usable) |
| OS | Windows 11 |
| Model | `Qwen4-35B-A3B-UD-IQ4_XS` (two shards, 19.11 + 10.73 GiB) + `mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.47 GiB) |
| llama.cpp | build 13070, commit `b40e0def7` |
| KVMem | v0.20.poly2, PolyStrata engine 0.1.66 |

## Method

- **Prompt**: fixed instruction + 4,220 deterministic hex blocks (seed=7), ~38 KB text; 33,001 raw tokens on the Qwen4 tokenizer, **33,036–33,047 tokens** after the chat template.
- **Cache control**: each trial starts the user message with a unique run id. llama.cpp `cache_n=13` and KVMem `reused=0/16–19` confirm only the chat-template prefix was reused; the prompt itself was not served from cache.
- **Request**: `max_tokens=256`, `temperature=0`, `stream=false`, `ignore_eos=true`; every measured trial finished with `finish_reason=length` and generated 256 tokens.
- **Metrics**: llama.cpp `timings.prompt_per_second` / `timings.predicted_per_second`; KVMem `/metrics` `requests[].prefill_compute_ms`, `decode_ms`, `decode_tok_s`, `ttft_ms`, `drafts_offered/accepted`; VRAM sampled every 0.5 s with `nvidia-smi --query-gpu=memory.used`.
- **Config**: llama.cpp `-ngl 99 --n-cpu-moe 40 -c 131072 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 --reasoning off`; KVMem `-Backend polystrata -Context 262144 -Budget 16384 -HostMiB 12288 -Prefill 1024 -MtpDrafts 3 -ReasoningEffort high` (text-only; no Vision/mmproj). MTP ablation uses `-MtpDrafts 0`.
- **Trials**: llama.cpp 33K n=3; llama.cpp short n=3; KVMem MTP on counting n=5; KVMem MTP off n=3; KVMem MTP on code n=2; KVMem 231K n=1.

## Reproduce

Requirements: a free 8081/8082/8083/8084/8085 port range (stop other model servers first), the model file, a llama.cpp build with `--n-cpu-moe`, and KVMem/PolyStrata installed. The author's machine used DSH autostart models on 8081/8083; those were stopped for the run and restored afterwards. `run_all.ps1` does **not** stop 8081/8083 for you; it refuses to run if any of those ports is busy (use `-AllowBusyPorts` only if intentional).

```powershell
# 1. Validate paths and port state without starting anything
.\run_all.ps1 -CheckOnly `
  -Model "<model.gguf>" `
  -LlamaServer "<llama-server.exe>" `
  -KvMemStart "<start-backend.ps1>" `
  -Python "<python.exe>"

# 2. Run the main comparison (llama.cpp 33K + short, KVMem MTP=3 + MTP=0)
.\run_all.ps1 -GpuUuid "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" `
  -Model "<model.gguf>" `
  -LlamaServer "<llama-server.exe>" `
  -KvMemStart "<start-backend.ps1>" `
  -Python "<python.exe>"

# Optional extra groups (run during the MTP=3 session)
.\run_all.ps1 ... -IncludeCode -Include231K

# 3. Regenerate CSVs
python summarize.py --data-dir data --out-dir data
```

Or run the benchmark directly against already-running servers:

```powershell
python bench_qwen4_ab.py --engine llamacpp --base-url http://127.0.0.1:8085 --trials 3 --max-tokens 256 --out out\llamacpp-33k.jsonl
python bench_qwen4_ab.py --engine kvmem --base-url http://127.0.0.1:8084 --trials 5 --max-tokens 256 --out out\kvmem-mtp3-33k.jsonl
```

KVMem needs `-Gpu <UUID>` (get it with `nvidia-smi --query-gpu=uuid --format=csv,noheader`). For agent clients, the client-side `contextWindow` must also be 262144 or the client may truncate before the engine sees it.

## Files

| Path | What |
|---|---|
| `bench_qwen4_ab.py` | Benchmark client (Python stdlib only) |
| `summarize.py` | Builds `per_trial.csv`, `summary.csv`, `summary_steady.csv` from JSONL |
| `run_all.ps1` | Orchestrates llama.cpp → KVMem MTP=3 → KVMem MTP=0, optional code/231K |
| `data/qwen4_ab_llamacpp.jsonl` | llama.cpp 33K, n=3 |
| `data/qwen4_ab_llamacpp_short.jsonl` | llama.cpp short context, n=3 |
| `data/qwen4_ab_kvmem.jsonl` | KVMem MTP=3 counting, n=5 |
| `data/qwen4_ab_kvmem_nomtp.jsonl` | KVMem MTP=0 counting, n=3 |
| `data/qwen4_ab_kvmem_code.jsonl` | KVMem MTP=3 code task, n=2 |
| `data/qwen4_ab_kvmem_231k.jsonl` | KVMem MTP=3 231K single turn, n=1 |
| `data/per_trial.csv` | One row per trial |
| `data/summary.csv` | Group summary, all trials |
| `data/summary_steady.csv` | Group summary, KVMem cold first trial excluded |
| `REPORT.md` / `REPORT.zh-CN.md` | Full English / Chinese report |
| `budget-recall/` | Follow-up quality test: 4 code details buried at 10/30/50/70% of a 32K and 96K prompt; scripts, raw JSONL, results |
| `drafts/` | Draft posts for llama.cpp Discussions, r/LocalLLaMA, HF/Unsloth, Chinese technical forums (not published) |
| `PUBLISH_CHECKLIST.md` | Pre-publication checks |
| `LICENSE` | MIT (code) + CC BY 4.0 (data/docs) |

## Limitations

1. Small n: main A/B n=3–5; code and 231K n=1–2. SDs describe only these runs.
2. Synthetic repetitive prompt + counting/code tasks; MTP acceptance depends on content, so 118 tok/s is not a universal decode rate.
3. llama.cpp ran with `--reasoning off`; KVMem ran with `-ReasoningEffort high`. Outputs differ; this compares token throughput, not output quality.
4. 231K is a single turn; 256K multi-turn, KV recall hit rate and long-conversation stability were not tested.
5. The old llama.cpp 231K figure (448 tok/s, 515 s) is from 2026-12-17 and was not re-measured here; the KVMem 229K result is from 2026-12-29. That comparison is cross-day, not a controlled A/B.
6. VRAM peak is sampled at 0.5 s; KVMem `/metrics` reported `gpu_mem_used` around 8.0–8.17 GB during 33K trials against 8.15 GB total.
7. llama.cpp `-c 131072` and KVMem `-Context 262144` have different context capacities, though both prompts were 33K.

## License

Code: MIT. Data and documentation: CC BY 4.0. See [LICENSE](LICENSE).

## Sanitization

No local paths, usernames, GPU UUIDs or credentials are present in `data/*.jsonl`, `data/*.csv` or `bench_qwen4_ab.py`. The runner and reports use placeholders; pass your own paths. The author's hardware model (Lecoo Bellator) is kept because it is part of the result context.
