# [Benchmark / Data point] Qwen4-35B on 8 GB RTX 5060 Laptop: 256K via KVMem — controlled 33K A/B (31.8 tok/s llama.cpp vs 67.6–118 tok/s KVMem) and mmap paging analysis

> This is a **measurement / success report**, not a bug report. Sharing it because the official 8 GB numbers use an RTX 5050 + Q4_K_M, and this is a nearby but distinct data point (5060 Laptop + IQ4_XS) that may help other 8 GB users.

> **Update (2026-12-29) — corrected baselines after a controlled re-test.**
> An earlier version of this report framed llama.cpp 5.3 → KVMem 78 tok/s as a **14.7x** speedup. That framing was wrong: 5.3 tok/s was a RAM-saturated / mmap-paging-degraded llama.cpp state, and the 41 tok/s "healthy" llama.cpp baseline was measured at **short context (~68 tokens)**, not at 33K. In a same-machine, same-model, same-prompt re-test at ~33K tokens:
> - llama.cpp healthy (`-c 131072`, q8 KV in VRAM, `--n-cpu-moe 40`): **31.78 tok/s decode** (n=3; 31.42–32.42), **535.9 tok/s prefill**.
> - KVMem with MTP off (`-MtpDrafts 0`): **67.65 tok/s decode** steady (n=2; 67.60–67.70), 1757 tok/s prefill. This reproduces the old **67.5** number.
> - KVMem with MTP on (`-MtpDrafts 3`): **118.15 tok/s** on a counting task (n=4 steady; 115.2–121.0; MTP acceptance 92–94%) and **98.1 tok/s** on a Python-code task (n=1 steady; acceptance 87.9%). The old **78–80** hands-on numbers fall in this MTP-on, content-dependent range.
> - Same-context 33K decode uplift: **2.13x (MTP off), 3.09–3.72x (MTP on)** — not 14.7x, and not 1.65x.
> - The old prefill comparison also mixed prompt lengths: llama.cpp 448 tok/s was measured on **231K** tokens, KVMem 1777.6 tok/s on **33K**. Same-length 33K prefill ratio is **3.33x** (1784.2 vs 535.9).
> - New 231K single-turn KVMem result: 229,255 tokens, **1281 tok/s prefill (178.97 s)**, **87.5 tok/s decode**, 7435 MiB VRAM peak, `ram_blobs=0`; RAM reached 30.9/31.7 GiB (97.5%), so headroom is tight.

### Hardware / environment

- Laptop: Lecoo Bellator
- CPU: Core Ultra 7 251HX (18C/18T)
- GPU: **RTX 5060 Laptop 8 GB** (sm_120), driver 621.47, `nvidia-smi` reports 8151 MiB
- RAM: **32 GB** DDR5-5600 dual channel (31.7 GiB usable)
- OS: Windows 11
- Model: **Qwen4-35B-A3B-UD-IQ4_XS** (the two Unsloth shards, 19.11 + 10.73 GiB = 29.84 GiB total), plus `mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.47 GiB)
- llama.cpp: build **13070**, commit `b40e0def7`
- KVMem: **v0.20.poly2** (PolyStrata engine 0.1.66), Windows x64 RTX 50 package

This is a different data point from the official benchmark: official 8 GB numbers use an **RTX 5050 Laptop 35 W + UD-Q4_K_M**; this report uses an **RTX 5060 Laptop + the smaller IQ4_XS quant**. IQ4_XS works with PolyStrata without conversion.

### Why I switched engines

I first tried to get 256K context on this machine with llama.cpp:

```
-c 262144 -fa on -ctk q8_0 -ctv q8_0 --no-kv-offload
--load-mode mmap --lazy-mode on --n-cpu-moe 40 -t 8 -np 1
```

It technically worked — the server accepted a 231K-token prompt and reported `n_ctx=262144` — but was unusable in practice:

| metric | llama.cpp, KV in RAM (256K config) |
|---|---:|
| 231K prefill | 448 tok/s (515 s) |
| 33K-context decode | **5.30 tok/s** (stable across 213 tokens) |
| RAM usage | 96.9% (0.99 GB free) |
| paging | `Pages Input` spikes to ~2740/s (~11 MB/s) |

The root cause is not compute: with `--no-kv-offload` the KV goes to RAM, which pushes the mmap-backed model pages out to disk. Every decode step then has to fault model pages back from disk. `pagefile.sys` was essentially untouched (0.18 GB) — this is **mmap file-page re-faulting, not pagefile swapping**. Pure KV bandwidth doesn't explain it either: 33K tokens of q8 KV is ~184 MB, which at DDR5 bandwidth is ~3 ms, not the observed 189 ms/token.

I also tried pulling 10 MoE layers back to VRAM (`--n-cpu-moe 30`): VRAM jumped to 7530 MiB (against the ~7.8 GB cliff) and 231K prefill got **14% slower** (385 vs 448 tok/s). So on 8 GB the experts have to stay on CPU.

A **healthy llama.cpp configuration** on the same machine (`-ngl 99 --n-cpu-moe 40 -c 131072 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 --reasoning off`, KV cache kept in VRAM) decodes at **40.99 tok/s at ~68 tokens context** (n=3; 40.60–41.37), but only **31.78 tok/s at 33K context** (n=3; 31.42–32.42). That difference matters when comparing against 33K KVMem numbers.

### Controlled 33K A/B

Method: same model file, same synthetic prompt (~38 KB of deterministic hex blocks + instruction; 33,036–33,047 tokens after chat template), a unique run id at the start of each user message so the prefix cache cannot serve the prompt, `max_tokens=256`, `temperature=0`, `stream=false`, `ignore_eos=true`. All measured runs finished with `finish_reason=length` and generated 256 tokens. KVMem was run text-only (no Vision/mmproj). VRAM peak was sampled every 0.5 s with `nvidia-smi`. "Steady" excludes the first large request after server start (see cold-start note below).

| configuration | context / task | n | prefill tok/s | decode tok/s | VRAM peak |
|---|---|---:|---:|---:|---:|
| llama.cpp healthy (`-c 131072`, q8 KV in VRAM, `--n-cpu-moe 40`) | 33K, counting | 3 | **535.9 ± 13.7** | **31.78 ± 0.56** | 5745 MiB |
| llama.cpp healthy, same config | short ~68 tokens | 3 | — | **40.99 ± 0.38** | 5720 MiB |
| KVMem, MTP off (`-MtpDrafts 0`) | 33K, counting, steady | 2 | 1757.5 | **67.65** (67.60–67.70) | 7455 MiB (3 trials) |
| KVMem, MTP on (`-MtpDrafts 3`) | 33K, counting, steady | 4 | **1784.2 ± 4.6** | **118.15 ± 2.38** (115.2–121.0) | 7564 MiB (5 trials) |
| KVMem, MTP on | 33K, Python calculator code, steady | 1 | 1722.8 | **98.1** | 7429 MiB |
| KVMem, MTP on | 229,255 tokens, counting | 1 | 1281.0 (178.97 s) | **87.5** | 7435 MiB |

Ratios at the same ~33K context (steady state):

- decode, MTP off: 67.65 / 31.78 = **2.13x**
- decode, MTP on, counting task: 118.15 / 31.78 = **3.72x**
- decode, MTP on, code task: 98.1 / 31.78 = **3.09x**
- prefill, MTP on: 1784.2 / 535.9 = **3.33x**

The old 1.65x came from 67.65 / 40.99, i.e. KVMem at 33K divided by llama.cpp at short context. The old 14.7x came from 78 / 5.30, where 5.30 was the mmap-paging-degraded state.

**Cold start**: the first large request after KVMem starts is noticeably slower — prefill 1080–1110 tok/s (~29.8–30.6 s) vs 1723–1788 tok/s (~18.5–19.2 s) in steady state; first decode is also lower (58.3 with MTP off, 93.7 with MTP on counting, 73.9 on the code task). So the steady-state numbers above should not be confused with first-request latency.

**MTP acceptance** was content-dependent: 92.1–94.4% on the counting task, 82.8–87.9% on the code task, 93.5% on the 231K run. KVMem decode speed with MTP on is therefore not a single universal number.

### 231K single-turn check

- Prompt: **229,255 tokens**; `-Context 262144 -Budget 16384 -HostMiB 12288 -Prefill 1024 -MtpDrafts 3 -ReasoningEffort high`.
- prefill **178.97 s / 1281 tok/s**, TTFT **183.8 s**, decode **87.5 tok/s** (256 tokens, MTP acceptance 93.5%), wall 187.09 s.
- VRAM peak **7435 MiB**; `ram_blobs=0`, `file_blobs=0` (no KV spill to RAM/SSD files).
- However `ram_used` reached **30.9 / 31.7 GiB (97.5%)**, leaving only ~0.8 GB. This is a single-turn result and does not establish comfortable multi-turn 256K headroom.

### Caveats

- Small n: main A/B n=3–5, code task and 231K n=1–2. SDs describe only these few runs.
- Synthetic repetitive prompt + counting/code tasks; MTP acceptance depends heavily on content, so 118 tok/s is not a universal decode rate.
- llama.cpp ran with `--reasoning off`; KVMem ran with `-ReasoningEffort high`. Outputs differ (KVMem's 256 output tokens included 171–259 reasoning characters). This compares token throughput, not output quality.
- 231K is a single turn; 256K multi-turn, KV recall hit rate and long-conversation stability were not tested.
- The old llama.cpp 231K figure (448 tok/s, 515 s) is a 2026-12-17 measurement and was not re-measured in this run; the KVMem 229K figure is from 2026-12-29. That comparison is cross-day, not a controlled A/B.
- VRAM peak is sampled at 0.5 s; KVMem `/metrics` reported `gpu_mem_used` around 8.0–8.17 GB during 33K trials against 8.15 GB total, so it runs close to the VRAM limit.
- `-c 131072` (llama.cpp) and `-Context 262144` (KVMem) have different context capacities, though both prompts were 33K.

### Reproduce

Reproducible package (scripts, raw per-trial JSONL, summary CSV, runner): https://github.com/xian-yu-zhao/qwen4-8gb-bench

llama.cpp healthy baseline:

```bat
llama-server.exe -m "<path>\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ^
  -ngl 99 --n-cpu-moe 40 -c 131072 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 ^
  --reasoning off --alias qwen4 --host 127.0.0.1 --port 8085
```

KVMem / PolyStrata:

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File ^
  "scripts\windows\start-backend.ps1" ^
  -Backend polystrata ^
  -Model "<path>\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ^
  -Gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx ^
  -Port 8084 -ListenHost 127.0.0.1 -ModelAlias qwen4 ^
  -Context 262144 -Budget 16384 -HostMiB 12288 ^
  -Prefill 1024 -MtpDrafts 3 -ReasoningEffort high
```

Notes:

- `-Gpu` is mandatory: get the UUID with `nvidia-smi --query-gpu=uuid`, otherwise startup fails with `PolyStrata requires one GPU UUID`.
- `-Port 8084` kept my existing OpenAI-compatible client unchanged. For agent clients (DeepSeek Harness / OpenCode / Cline etc.), the **client-side `contextWindow` must also be set to 262144**, or the client truncates context before the engine ever sees it.
- `HostMiB 12288` and `Prefill 1024` follow the official 8 GB + 32 GB recommendation, with built-in `MTP=3` (no DMTP on 8 GB). For the MTP-off ablation, use `-MtpDrafts 0`.
- For the 33K test I used a deterministic hex-block prompt (4,220 blocks, 33,001 raw tokens) with a unique run id per trial; `max_tokens=256`, `temperature=0`, `ignore_eos=true`, `stream=false`.

### Bottom line

On 8 GB VRAM + 32 GB RAM, **engine choice and KV placement matter far more than llama.cpp parameter tweaking**. Putting 256K KV in RAM with llama.cpp caused mmap model-page re-faulting and collapsed decode to 5.3 tok/s; keeping KV in VRAM caps practical context around 128K at ~32 tok/s (33K context; ~41 tok/s at short context). With KVMem/PolyStrata, 256K context becomes genuinely usable: at the same 33K context, decode is **2.13x** faster with MTP off and **3.09–3.72x** faster with MTP on (content-dependent), prefill **3.33x** faster, and a single 229K-token turn completed at 1281 tok/s prefill / 87.5 tok/s decode with no KV spill. No model conversion, no re-quantization, and no client-side changes beyond the context-window value.

Happy to provide raw per-trial JSON or run additional controlled tests (multi-turn 256K, recall, more seeds) if useful.
