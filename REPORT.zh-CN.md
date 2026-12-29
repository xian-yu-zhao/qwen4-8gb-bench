# Qwen4-35B-A3B 33K 上下文受控复测：llama.cpp vs KVMem（2026-12-29）

## 一句话结论

旧记录里的 **67.5 tok/s 可以精确复现**：KVMem 关闭 MTP 时稳态 decode = **67.65 tok/s**；旧 78–80 tok/s 对应 **MTP 开启、内容相关的中间档**（本次计数任务 118.15、写代码任务 98.1）。旧 llama.cpp 基线 **41 tok/s 是短上下文（~68 tokens）**测的；同机同模型在 **33K 上下文**下 llama.cpp 健康配置只有 **31.78 tok/s**。因此同上下文 33K 的真实引擎增量是 **2.13×（MTP 关）～3.09–3.72×（MTP 开）**，而不是 14.7×；旧 1.65× 是「KVMem 33K ÷ llama.cpp 短上下文」的混口径比值。

## 背景：这次要验证什么

2026-12-18 的 KVMem 报告与 GitHub issue #509 里混着几个口径：

- 5.30 tok/s：llama.cpp 把 256K KV 全放 RAM、RAM 96.9% 时 mmap 模型页被换出的**病态基线**；
- 67.5 / 78 tok/s：KVMem 33K 上下文下的 decode，但 67.5 的原始请求记录没有落盘；
- 41 tok/s：llama.cpp 健康配置的 decode，但没写清楚是**短上下文**；
- 14.7×：78 ÷ 5.30；
- 1.65×：67.5 ÷ 41；
- 1777.6 tok/s：KVMem 33K prefill（旧记录 18.6 s）；
- 448 tok/s：llama.cpp **231K** prefill（515 s），被并排写在 1777.6 旁边。

这次用同一台机器、同一个模型文件、同一份 33K prompt、每轮唯一 run id，重新测 llama.cpp 健康基线、KVMem（MTP 开/关）以及 231K 单轮。

## 环境与清理

| 项目 | 值 |
|---|---|
| 机器 | Lecoo Bellator |
| CPU | Core Ultra 7 251HX（18C/18T） |
| GPU | RTX 5060 Laptop 8 GB（`nvidia-smi` 8151 MiB），驱动 621.47 |
| 内存 | 32 GB DDR5-5600 双通道（系统可见 31.7 GiB） |
| 系统 | Windows 11 |
| 模型 | `Qwen4-35B-A3B-UD-IQ4_XS`（19.11 + 10.73 GiB 两个分片）+ `mtp-Qwen4-35B-A3B-Q4_K.gguf`（1.47 GiB） |
| llama.cpp | build 13070，commit `b40e0def7` |
| KVMem | v0.20.poly2，engine 0.1.66，backend polystrata |

**清理**：测试前停掉开工时在跑的两个模型服务——8081 embedding（`Qwen3-Embedding-0.6B-Q8_0`）和 8083 Ling-3.0-tiny；8082 MiniCPM5 与 8084 KVMem 开工时本来就没运行。保留系统正常任务。停完后 GPU 基础占用约 1.0–1.1 GB，RAM 空闲约 23–24 GB。测试结束后已按原命令行恢复 8081 / 8083，两者 `/health` 均返回 ok。

## 方法

- **统一 prompt**：固定指令 + 4220 个确定性 hex 块（seed=7），约 38 KB 文本；用 Qwen4 tokenizer 实测 **33,001 raw tokens**，加 chat template 后各引擎报告 **33,036–33,047 tokens**。
- **每轮唯一 run id** 放在用户消息最前面，保证前缀缓存失效。实测 llama.cpp `cache_n=13`（仅模板前缀），KVMem `reused=0` 或 16–19（仅模板前缀），`cache_source` 为 `miss` 或 `shared`、`restore_path` 为 `miss` 或 `snapshot`；没有整段 prompt 命中缓存。
- **请求参数**：`max_tokens=256`、`temperature=0`、`stream=false`、`ignore_eos=true`。所有正式轮次 `finish_reason=length`，生成 256 tokens。
- **指标**：
  - llama.cpp：响应里的 `timings.prompt_per_second`（prefill）与 `timings.predicted_per_second`（decode）；
  - KVMem：`GET /metrics` 的 `requests[].prefill_compute_ms`、`decode_ms`、`decode_tok_s`、`ttft_ms`、`drafts_offered/accepted` 等；
  - 显存峰值：请求期间每 0.5 s 采一次 `nvidia-smi --query-gpu=memory.used`。
- **配置**：
  - llama.cpp 健康基线（8085）：`-m <IQ4_XS shard1> -ngl 99 --n-cpu-moe 40 -c 131072 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 --reasoning off --alias qwen4`。KV 留显存，128K 上下文容量。
  - KVMem 主配置（8084）：`-Backend polystrata -Context 262144 -Budget 16384 -HostMiB 12288 -Prefill 1024 -MtpDrafts 3 -ReasoningEffort high`，**不带 Vision / mmproj**（与 12-18 的文本测法一致）。
  - KVMem 消融：同配置仅改 `-MtpDrafts 0`。
- **轮次**：llama.cpp 33K n=3；llama.cpp 短上下文（0 个 hex 块，~68 tokens）n=3；KVMem MTP 开计数任务 n=5；KVMem MTP 关 n=3；KVMem MTP 开写代码任务 n=2；KVMem MTP 开 231K 单轮 n=1。
- **冷/稳态**：每组第一轮是服务启动后的首个大请求，单列为「冷」；后续轮次为「稳态」。KVMem 的冷首轮 prefill 明显慢（见下）。

## 结果总表

| 配置 | 上下文 / 任务 | n | prefill tok/s（均值±SD，范围） | decode tok/s（均值±SD，范围） | 显存峰值 MiB | 备注 |
|---|---|---:|---|---|---:|---|
| llama.cpp 健康基线 | 33K，计数 | 3 | 535.9 ± 13.7（521.3–548.4） | **31.78 ± 0.56（31.42–32.42）** | 5745 | `-c 131072`，KV 在显存，`--n-cpu-moe 40` |
| llama.cpp 健康基线 | 短上下文 ~68 tokens | 3 | —（<1 s 固定开销，不具可比性） | **40.99 ± 0.38（40.60–41.37）** | 5720 | 复现旧「41 tok/s」 |
| KVMem，MTP 关 | 33K，计数，稳态 | 2 | 1757.5 ± 38.6（1730.2–1784.7） | **67.65 ± 0.07（67.60–67.70）** | 7455（3 轮） | 冷首轮 58.3；旧 67.5 精确复现 |
| KVMem，MTP 开 | 33K，计数，稳态 | 4 | 1784.2 ± 4.6（1780.1–1788.2） | **118.15 ± 2.38（115.2–121.0）** | 7564（5 轮） | 冷首轮 93.7；MTP 接受率 92.1–94.4% |
| KVMem，MTP 开 | 33K，写 Python 计算器，稳态 | 1 | 1722.8 | **98.1** | 7429 | 冷首轮 73.9；接受率 87.9% |
| KVMem，MTP 开 | 229,255 tokens，计数 | 1 | 1281.0 | **87.5** | 7435 | prefill 178.97 s，TTFT 183.8 s；`ram_blobs=0`；RAM 30.9/31.7 GiB（97.5%） |

**同上下文 33K 的 decode 比值（稳态）**：

- KVMem MTP 关 ÷ llama.cpp = 67.65 / 31.78 = **2.13×**
- KVMem MTP 开（计数）÷ llama.cpp = 118.15 / 31.78 = **3.72×**
- KVMem MTP 开（写代码）÷ llama.cpp = 98.1 / 31.78 = **3.09×**
- 旧 1.65× 的来历：67.65 / 40.99 = 1.65×，分母是短上下文 llama.cpp。

**同 33K 的 prefill 比值**：1784.2 / 535.9 = **3.33×**（KVMem MTP 开稳态 vs llama.cpp）。

## 逐轮原始结果

| 组 | 轮次 | prompt tokens | prefill tok/s | decode tok/s | MTP 接受率 | 显存峰值 MiB | 墙钟 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp 33K | 1 | 33,039 | 521.3 | 32.42 | — | 5722 | 71.25 |
| llama.cpp 33K | 2 | 33,038 | 537.9 | 31.42 | — | 5708 | 69.67 |
| llama.cpp 33K | 3 | 33,040 | 548.4 | 31.50 | — | 5804 | 68.48 |
| llama.cpp 短 | 1 | 67 | — | 41.37 | — | 5723 | 7.08 |
| llama.cpp 短 | 2 | 68 | — | 40.60 | — | 5709 | 7.20 |
| llama.cpp 短 | 3 | 68 | — | 41.00 | — | 5729 | 7.06 |
| KVMem MTP 开（计数） | 1（冷） | 33,036 | 1080.1 | 93.7 | 94.3% | 7704 | 34.19 |
| KVMem MTP 开（计数） | 2 | 33,039 | 1788.2 | 118.5 | 93.9% | 7540 | 21.58 |
| KVMem MTP 开（计数） | 3 | 33,039 | 1780.1 | 115.2 | 92.1% | 7505 | 21.66 |
| KVMem MTP 开（计数） | 4 | 33,036 | 1780.4 | 121.0 | 94.4% | 7558 | 21.55 |
| KVMem MTP 开（计数） | 5 | 33,035 | 1788.1 | 117.9 | 93.9% | 7511 | 21.55 |
| KVMem MTP 关 | 1（冷） | 33,038 | 1108.7 | 58.3 | — | 7580 | 34.97 |
| KVMem MTP 关 | 2 | 33,036 | 1730.2 | 67.7 | — | 7401 | 23.69 |
| KVMem MTP 关 | 3 | 33,038 | 1784.7 | 67.6 | — | 7384 | 23.06 |
| KVMem MTP 开（代码） | 1（冷） | 33,047 | 1081.8 | 73.9 | 82.8% | 7551 | 34.85 |
| KVMem MTP 开（代码） | 2 | 33,047 | 1722.8 | 98.1 | 87.9% | 7429 | 22.68 |
| KVMem MTP 开（231K） | 1 | 229,255 | 1281.0 | 87.5 | 93.5% | 7435 | 187.09 |

## 冷启动效应

KVMem 启动后的第一个 33K 大请求明显慢于后续：

- 首轮 prefill 1080–1110 tok/s（约 29.8–30.6 s），稳态 1723–1788 tok/s（约 18.5–19.2 s）；
- 首轮 decode 也偏低（MTP 关 58.3 vs 67.6–67.7；MTP 开计数 93.7 vs 115.2–121.0；代码 73.9 vs 98.1）；
- 现象与 12-18 记录的「冷启动首个请求 TTFT 83.5 s（64K）」一致，推测是首次触碰模型页/专家缓存与显存时钟/功率爬升的共同结果。**引用 KVMem 速度时应区分冷启动与稳态。**

llama.cpp 33K 的冷首轮差异小得多（521.3 vs 537.9–548.4）。

## 对旧数字的对照结论

| 旧数字 | 本次实测 / 解释 |
|---|---|
| KVMem 33K decode **67.5** | 精确复现：MTP 关稳态 **67.65**（n=2，67.60–67.70）。原始请求未落盘，但数值完全对上。 |
| 用户手测 **78–80** | 落在 MTP 开的内容相关区间内：写代码任务冷/稳态 **73.9 / 98.1**，计数任务冷/稳态 **93.7 / 118.15**。MTP 接受率随内容变化（本测 82.8–94.4%）。 |
| llama.cpp **41** | 短上下文 ~68 tokens 下 **40.99**；33K 上下文下健康配置 **31.78**。旧 41 不是 33K 基线。 |
| **14.7×** | 78 ÷ 5.30；5.30 是 RAM 96.9%、mmap 模型页被换出的病态状态，不是健康基线。 |
| **1.65×** | 67.65 ÷ 40.99，混了 KVMem 33K 与 llama.cpp 短上下文；同上下文 33K 是 **2.13×**（MTP 关）。 |
| KVMem 33K prefill **1777.6** | 本次稳态 **1784.2 ± 4.6**，基本一致。 |
| llama.cpp 231K prefill **448** | 本次没有重测 llama.cpp 231K；旧数据是 12-17 的 231K 测量，不能与 KVMem 33K 的 1777.6 直接作比。作为量级参考，KVMem 229K 本次是 **1281 tok/s / 178.97 s**（跨日、非同配置）。 |

## 231K 补充验证

- prompt **229,255 tokens**，`Context 262144`、`HostMiB 12288`、`MtpDrafts 3`。
- prefill **178.97 s / 1281 tok/s**，TTFT **183.8 s**，decode **87.5 tok/s**（256 tokens，MTP 接受率 93.5%），墙钟 187.09 s。
- 显存峰值 **7435 MiB**；`ram_blobs=0`、`file_blobs=0`（KV 没有溢出到 RAM/SSD 文件）；但 `ram_used` 达到 **30.9 / 31.7 GiB（97.5%）**，只剩约 0.8 GB，贴边。单轮可用，不代表多轮 256K 日常余量充足。

## 局限

1. 样本小：主对比 n=3–5，写代码与 231K 仅 n=1–2；表中 SD 只反映这几轮。
2. prompt 是重复性高的合成 hex 文本 + 计数/写代码任务，MTP 接受率受内容影响大；**118 tok/s 不是任何任务都能达到的通用值**。
3. llama.cpp 用 `--reasoning off`，KVMem 用 `-ReasoningEffort high`；两者的输出内容不同（KVMem 256 个输出 token 中 171–259 字符是 reasoning），本测只比较 token 吞吐，不比较输出质量。
4. 231K 为单轮单次；未测 256K 多轮、KV recall 命中率、长对话稳定性。
5. 旧 llama.cpp 231K（448 tok/s）是 12-17 的数据，未同日重测。
6. 显存峰值为 0.5 s 采样；KVMem `/metrics` 的 `gpu_mem_used` 在 33K 轮次中约 8.0–8.17 GB（总显存 8.15 GB），说明它确实跑在显存上限附近。
7. llama.cpp `-c 131072` 与 KVMem `-Context 262144` 的上下文容量不同，但两边 prompt 都是 33K。

## 复现

Reproducible package (scripts, raw per-trial JSONL, summary CSV, runner): https://github.com/xian-yu-zhao/qwen4-8gb-bench

脚本：`bench_qwen4_ab.py`（仅标准库，Python 用 `python`）。

```powershell
# llama.cpp 健康基线（8085）
llama-server.exe -m <model-dir>\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -ngl 99 --n-cpu-moe 40 -c 131072 -fa on -ctk q8_0 -ctv q8_0 -t 8 -np 1 `
  --reasoning off --alias qwen4 --host 127.0.0.1 --port 8085

python bench_qwen4_ab.py --engine llamacpp --base-url http://127.0.0.1:8085 `
  --trials 3 --max-tokens 256 --out data\qwen4_ab_llamacpp.jsonl

# KVMem（8084，MTP 开，文本）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start-backend.ps1 `
  -Backend polystrata -Model <model-dir>\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -Gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx -Port 8084 -ListenHost 127.0.0.1 -ModelAlias qwen4 `
  -Context 262144 -Budget 16384 -HostMiB 12288 -Prefill 1024 -MtpDrafts 3 -ReasoningEffort high

python bench_qwen4_ab.py --engine kvmem --base-url http://127.0.0.1:8084 `
  --trials 5 --max-tokens 256 --out data\qwen4_ab_kvmem.jsonl
```

原始逐轮数据在 `data\`：

- `qwen4_ab_llamacpp.jsonl`（33K，n=3）
- `qwen4_ab_llamacpp_short.jsonl`（短上下文，n=3）
- `qwen4_ab_kvmem.jsonl`（MTP 开计数，n=5）
- `qwen4_ab_kvmem_nomtp.jsonl`（MTP 关，n=3）
- `qwen4_ab_kvmem_code.jsonl`（MTP 开写代码，n=2）
- `qwen4_ab_kvmem_231k.jsonl`（231K 单轮）

日志未随包发布。
