# Qwen4-35B-A3B 在 8GB RTX 5060 笔记本上的 llama.cpp vs KVMem 33K 上下文实测

同一台机器、同一个模型文件、同一份约 33K tokens 的 prompt，对比 **llama.cpp** 与 **KVMem / PolyStrata** 的 prefill、decode 和显存。这个仓库只放结果、精确命令、逐轮原始 JSONL、汇总 CSV 和 benchmark 脚本，方便别人复现和引用。

- 上游 issue：https://github.com/kvmem/kvmem/issues/509
- 英文详细报告：[REPORT.md](REPORT.md)
- 中文详细报告：[REPORT.zh-CN.md](REPORT.zh-CN.md)
- 追问实验：16K budget 下 4 处中段代码细节的召回测试（32K/96K × llama.cpp / KVMem 16384 / 32768）：[budget-recall/README.md](budget-recall/README.md)
- 发帖草稿：[drafts/](drafts/)

## 主要结果（稳态）

| 配置 | 上下文 / 任务 | 稳态轮数 | prefill tok/s | decode tok/s | 显存峰值 MiB |
|---|---|---:|---:|---:|---:|
| llama.cpp 健康基线（`-c 131072`，q8 KV 在显存，`--n-cpu-moe 40`） | 33K，计数 | 3 | **535.9 ± 13.7** | **31.78 ± 0.56** | 5745 |
| llama.cpp 同上 | 短上下文 ~68 tokens | 3 | — | **40.99 ± 0.38** | 5720 |
| KVMem，MTP 关（`-MtpDrafts 0`） | 33K，计数 | 2（+1 冷） | 1757.5 | **67.65**（67.60–67.70） | 7455 |
| KVMem，MTP 开（`-MtpDrafts 3`） | 33K，计数 | 4（+1 冷） | **1784.2 ± 4.6** | **118.15 ± 2.38**（115.2–121.0） | 7564 |
| KVMem，MTP 开 | 33K，Python 计算器代码 | 1（+1 冷） | 1722.8 | **98.1** | 7490 |
| KVMem，MTP 开 | 229,255 tokens，计数 | 1 | 1281.0（178.97 s） | **87.5** | 7435 |

- **KVMem 冷首轮明显慢**：prefill 1080–1110 tok/s（约 29.8–30.6 s），稳态 1723–1788 tok/s（约 18.5–19.2 s）；首轮 decode 也低（MTP 关 58.3、MTP 开计数 93.7、写代码 73.9）。上表 KVMem 组已排除首轮冷启动；llama.cpp 冷启动影响小，保留全部轮次。
- **显存列**：取该组全部轮次的均值（KVMem 包含冷首轮）；`summary_steady.csv` 里是仅稳态的均值（MTP 关 7392.5、MTP 开计数 7528.5、写代码 7429）。
- **MTP 接受率随内容变化**：计数 92.1–94.4%，写代码 82.8–87.9%，231K 为 93.5%。118 tok/s 不是通用 decode 速度。
- **同 33K 上下文加速比（稳态）**：KVMem MTP 关 ÷ llama.cpp = **2.13×**；MTP 开写代码 **3.09×**；MTP 开计数 **3.72×**；prefill **3.33×**（1784.2 ÷ 535.9）。
- **旧口径**：旧 llama.cpp 41 tok/s 是短上下文（本次 40.99）；33K 健康基线是 31.78。旧 67.5 对应 MTP 关（67.65）。旧 1.65× 混了「KVMem 33K ÷ llama.cpp 短上下文」；旧 14.7× 的分母 5.30 是 RAM 饱和 / mmap 模型页换出的病态状态。
- **231K 单轮**：prefill 178.97 s，TTFT 183.8 s，decode 87.5 tok/s，`ram_blobs=0`、`file_blobs=0`；但 RAM 到 30.9 / 31.7 GiB（97.5%），只证明单轮可用，不代表多轮 256K 余量。

## 硬件与软件

| 项目 | 值 |
|---|---|
| 笔记本 | Lecoo Bellator |
| CPU | Core Ultra 7 251HX（18C/18T） |
| GPU | RTX 5060 Laptop 8 GB（sm_120），驱动 621.47，`nvidia-smi` 报告 8151 MiB |
| 内存 | 32 GB DDR5-5600 双通道（可用 31.7 GiB） |
| 系统 | Windows 11 |
| 模型 | `Qwen4-35B-A3B-UD-IQ4_XS`（两个分片，19.11 + 10.73 GiB）+ `mtp-Qwen4-35B-A3B-Q4_K.gguf`（1.47 GiB） |
| llama.cpp | build 13070，commit `b40e0def7` |
| KVMem | v0.20.poly2，PolyStrata engine 0.1.66 |

## 方法

- **Prompt**：固定指令 + 4,220 个确定性 hex 块（seed=7），约 38 KB 文本；Qwen4 tokenizer 下 33,001 raw tokens，加 chat template 后 **33,036–33,047 tokens**。
- **避免缓存命中**：每轮用户消息开头放唯一 run id；llama.cpp `cache_n=13`、KVMem `reused=0/16–19`，确认只有模板前缀复用。
- **请求**：`max_tokens=256`、`temperature=0`、`stream=false`、`ignore_eos=true`；所有正式轮次 `finish_reason=length`，生成 256 tokens。
- **指标**：llama.cpp `timings.prompt_per_second` / `predicted_per_second`；KVMem `/metrics` 的 `prefill_compute_ms`、`decode_ms`、`decode_tok_s`、`ttft_ms`、`drafts_offered/accepted`；显存每 0.5 s 采一次 `nvidia-smi --query-gpu=memory.used`。
- **配置**：llama.cpp `-ngl 99 --n-cpu-moe 40 -c 131072 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 --reasoning off`；KVMem `-Backend polystrata -Context 262144 -Budget 16384 -HostMiB 12288 -Prefill 1024 -MtpDrafts 3 -ReasoningEffort high`（纯文本，无 Vision/mmproj）。MTP 消融用 `-MtpDrafts 0`。
- **轮次**：llama.cpp 33K n=3；llama.cpp 短上下文 n=3；KVMem MTP 开计数 n=5；KVMem MTP 关 n=3；KVMem MTP 开写代码 n=2；KVMem 231K n=1。

## 复现

前提：端口 8081/8082/8083/8084/8085 空闲（先停掉其他模型服务）、模型文件、支持 `--n-cpu-moe` 的 llama.cpp、已安装的 KVMem/PolyStrata。作者的机器上 8081/8083 是 DSH 自启模型，测试前停掉、测完恢复；`run_all.ps1` 不会替你停 8081/8083，如果这些端口被占用会拒绝运行（除非显式 `-AllowBusyPorts`）。

```powershell
# 1. 只检查路径和端口，不启动任何服务
.\run_all.ps1 -CheckOnly `
  -Model "<model.gguf>" `
  -LlamaServer "<llama-server.exe>" `
  -KvMemStart "<start-backend.ps1>" `
  -Python "<python.exe>"

# 2. 跑主对比（llama.cpp 33K + 短上下文，KVMem MTP=3 + MTP=0）
.\run_all.ps1 -GpuUuid "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" `
  -Model "<model.gguf>" `
  -LlamaServer "<llama-server.exe>" `
  -KvMemStart "<start-backend.ps1>" `
  -Python "<python.exe>"

# 可选：在 MTP=3 会话里追加写代码任务和 231K 单轮
.\run_all.ps1 ... -IncludeCode -Include231K

# 3. 重新生成 CSV
python summarize.py --data-dir data --out-dir data
```

也可以对已启动的服务直接跑：

```powershell
python bench_qwen4_ab.py --engine llamacpp --base-url http://127.0.0.1:8085 --trials 3 --max-tokens 256 --out out\llamacpp-33k.jsonl
python bench_qwen4_ab.py --engine kvmem --base-url http://127.0.0.1:8084 --trials 5 --max-tokens 256 --out out\kvmem-mtp3-33k.jsonl
```

KVMem 必须传 `-Gpu <UUID>`（用 `nvidia-smi --query-gpu=uuid --format=csv,noheader` 获取）。用 agent 客户端时，客户端侧 `contextWindow` 也要设成 262144，否则可能在进引擎前就被截断。

## 文件

| 路径 | 内容 |
|---|---|
| `bench_qwen4_ab.py` | benchmark 客户端（仅 Python 标准库） |
| `summarize.py` | 从 JSONL 生成 `per_trial.csv`、`summary.csv`、`summary_steady.csv` |
| `run_all.ps1` | 依次启动 llama.cpp → KVMem MTP=3 → KVMem MTP=0，可选代码/231K |
| `data/qwen4_ab_llamacpp.jsonl` | llama.cpp 33K，n=3 |
| `data/qwen4_ab_llamacpp_short.jsonl` | llama.cpp 短上下文，n=3 |
| `data/qwen4_ab_kvmem.jsonl` | KVMem MTP=3 计数，n=5 |
| `data/qwen4_ab_kvmem_nomtp.jsonl` | KVMem MTP=0 计数，n=3 |
| `data/qwen4_ab_kvmem_code.jsonl` | KVMem MTP=3 写代码，n=2 |
| `data/qwen4_ab_kvmem_231k.jsonl` | KVMem MTP=3 231K 单轮，n=1 |
| `data/per_trial.csv` | 每轮一行 |
| `data/summary.csv` | 全部轮次汇总 |
| `data/summary_steady.csv` | KVMem 排除冷首轮的汇总 |
| `REPORT.md` / `REPORT.zh-CN.md` | 完整英文 / 中文报告 |
| `budget-recall/` | 后续质量实验：在 32K / 96K prompt 的 10/30/50/70% 四处埋入代码细节，对比 llama.cpp 全量 KV 与 KVMem Budget 16384 / 32768 |
| `drafts/` | llama.cpp Discussions、r/LocalLLaMA、HF/Unsloth、中文技术帖草稿（未发布） |
| `PUBLISH_CHECKLIST.md` | 发布前检查 |
| `LICENSE` | 代码 MIT + 数据/文档 CC BY 4.0 |

## 局限

1. 样本小：主对比 n=3–5，写代码和 231K n=1–2；SD 只描述这几轮。
2. prompt 是重复性高的合成 hex 文本 + 计数/写代码任务，MTP 接受率受内容影响；118 tok/s 不是任何任务都能达到的通用值。
3. llama.cpp 用 `--reasoning off`，KVMem 用 `-ReasoningEffort high`；输出内容不同，本测只比 token 吞吐，不比输出质量。
4. 231K 是单轮单次；未测 256K 多轮、KV recall 命中率、长对话稳定性。
5. 旧 llama.cpp 231K（448 tok/s）是 2026-12-17 的数据，未同日重测；本次 KVMem 229K 是 2026-12-29。跨日参考，不是受控 A/B。
6. 显存峰值为 0.5 s 采样；KVMem `/metrics` 的 `gpu_mem_used` 在 33K 轮次中约 8.0–8.17 GB（总显存 8.15 GB）。
7. llama.cpp `-c 131072` 与 KVMem `-Context 262144` 的上下文容量不同，但两边 prompt 都是 33K。

## 许可证

代码 MIT；数据与文档 CC BY 4.0。见 [LICENSE](LICENSE)。

## 脱敏

`data/*.jsonl`、`data/*.csv`、`bench_qwen4_ab.py` 中没有本机路径、用户名、GPU UUID 或凭据。runner 和报告用占位符，复现时传自己的路径。硬件型号（Lecoo Bellator）保留，因为它是结果上下文的一部分。
