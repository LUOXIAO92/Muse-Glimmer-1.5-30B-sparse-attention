# Muse-Glimmer-1.5-30B 稀疏注意力（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** 是面向 Meta **`Muse-Glimmer-1.5-30B`** 的即插即用稀疏注意力引擎，集成了零宿主同步融合 Triton Prefill/Decode 算子（`vLLM 0.36.0` 与 `GGUF Q4_K_M`）、原生 C++/CUDA `llama.cpp` 后端（`Q4_0 __dp4a` + FP16 `WMMA` TensorCore）、一键多模态 Docker 服务以及零反量化 `GGUF v3` 流式注入与导出工具。它仅对 **13 个全局 NoPE 层**执行稀疏页检索，同时保持 **`30.5B` 语言骨干**（含全部 39 个局部滑动窗口层 `SWA-2048`，固定 `78 MiB` KV）与 **`1.8B ViT-G/14` 视觉编码器 100% 冻结**（无需 LoRA；当 `seq_len <= budget` 时直通原版注意力，零短文本漂移），通过单一 **`68.38 MiB` `FP8` 权重**与全局默认 **`INT4`（`GGML Q4_0`，`72 B/vec`）`4-Bit Index Cache`**，即可在单张 32 GB GPU 上以 **零微调**（`0` 步再训练）直接迁移至 **4-bit `NVFP4` 与 `GGUF Q4_K_M`**。

- **HuggingFace 权重仓库（`BF16` 无损主权重、`FP8` 与独立伴随 `GGUF v3`）**：[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)（含 `131.72 MiB` `nope_indexer_bf16.safetensors`、`68.38 MiB` `nope_indexer_fp8.safetensors`、`nope_indexer_f16.gguf` 与 `nope_indexer_q8_0.gguf`；运行时默认按 `BF16` 优先自动拉取并缓存）
- **完整 `1k–256k` 端到端速度、原生 `llama.cpp`、`n=233` 配对 `bg_ratio` 扫描与量化基准报告（含 `±1σ` 标准误）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（原始数据：[`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json)、[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **完整部署配置、`BF16 / GGUF v3` 导出与原生 C++/CUDA `llama.cpp` 指南**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) 与 [`llama_cpp/README.md`](llama_cpp/README.md)

---

## 目录

- [1. 基准测试与端到端速度（1k–256k）](#1-基准测试与端到端速度1k256k)
- [2. 快速上手：一键多模态 vLLM Docker 部署](#2-快速上手一键多模态-vllm-docker-部署)
- [3. 一键社区量化 GGUF 融合、GGUF v3 导出与原生 C++/CUDA llama.cpp](#3-一键社区量化-gguf-融合gguf-v3-导出与原生-ccuda-llamacpp)
- [4. 技术参考：架构原理、背景摘要数学推导与文献溯源](#4-技术参考架构原理背景摘要数学推导与文献溯源)
  - [4.1 解耦纯 NoPE 4×4 → P=16 页面索引器](#41-解耦纯-nope-44--p16-页面索引器)
  - [4.2 Experimental 自适应背景摘要与零重复计数 Online-LSE 融合](#42-experimental-自适应背景摘要与零重复计数-online-lse-融合)
  - [4.3 学术文献与理论溯源](#43-学术文献与理论溯源)
- [5. 仓库结构与 HuggingFace 权重](#5-仓库结构与-huggingface-权重)
- [6. 许可证](#6-许可证)

---

## 1. 基准测试与端到端速度（1k–256k）

![NoPE-Indexer 4-Bit 量化核心基准图（含 ±1σ 误差棒）](assets/nope_indexer_quantized_hero.png)

![全线性 1k-256k 端到端速度与 39-SWA 层拆解图（含 ±1σ 误差棒）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **等比例线性横轴视觉对比图**（`0→256k` / `0→128k`）：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) —— 按真实 Token 比例绘制全线性 X & Y 速度与层拆解曲线（`≥64k` 占据完整窗口 `75%` 跨度，直观对比 `O(N)` 射线与 `O(N²)` 抛物线）。

- **全局默认 `INT4` `4-Bit Index Cache`（`72 B/vec`）与严格生产默认配置**：全部三套运行时（`vLLM 0.36.0 NVFP4`、原生 C++/CUDA `llama.cpp Q4_K_M` 与仓库内置 `GGUF Q4_K_M`）加载托管于 [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) 的**完全相同的 13 层 `NoPE-Indexer` 权重**（无损 `131.72 MiB` `nope_indexer_bf16.safetensors` 主权重与紧凑 `68.38 MiB` `nope_indexer_fp8.safetensors`，SHA-256 清单见 [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)，`0` 步再训练）、**完全相同的未压缩 `BF16` / `F16` 主注意力 KV Cache**（13 个全局层在 `128k` 共 `1,664 MiB`、`256k` 共 `3,328 MiB`，外加 39 个局部 `SWA-2048` 层固定 **`78 MiB`**）以及**全局默认 `INT4`（`GGML Q4_0`，`72 B/vec`）`4-Bit Index Cache`**（`128k` 仅占 **`58.5 MiB`**，`256k` 仅 `117.0 MiB`，比 `BF16` 缩小 `3.56×`；默认 `MUSE_SPARSE_INDEX_CACHE=int4`、`MUSE_SPARSE_BACKGROUND_SUMMARY=0` 关闭）。所有速度与层拆解面板均采用**严格线性 Y 轴**并标注 **`±1σ`** 标准误（SE）误差棒。
- **全线性 `1k → 256k` 端到端 `TTFT` 与预填充吞吐（单卡 32 GB RTX 5090，严格串行零争用）**：
  - **生产级 `vLLM 0.36.0` + 零同步融合 Triton**（`NVFP4` + 默认 `INT4`、`0%` 前缀缓存）：原版 Full Attention（`MUSE_SPARSE_ENABLE=0`）预填充吞吐暴跌 **`-64.9%`**（`11,003 → 3,863 tok/s`），`256k` 首字延迟高达 **`67.9 ± 0.08 s`**。零同步融合 `NoPE-Indexer` 消除了 `98%+` 的短上下文固定开销（`1k`：`0.0939 s` vs `0.0941 s` 原版，`-0.21%`；`4k`：`0.3730 s` vs `0.3723 s`，`+0.19%`），并在 `256k` 稳守 **`9,136–10,197 tok/s`** 线性平台，将 `256k` TTFT 压至 **`26.6 ± 0.05 s`**（`4k` 默认 `INT4, BG OFF`，`2.55×`，节省 `41.3 秒`）、**`25.7 ± 0.06 s`**（`1k` 极限 `INT4, BG OFF`，`2.64×`，节省 `42.1 秒`）与 **`28.7 ± 0.00 s`**（`4k` `[Experimental]` `BG +12.5%`，`2.36×`）。
  - **原生 C++/CUDA `llama.cpp`**（`Q4_K_M`，`17.37 GiB` GGUF，`Q4_0 __dp4a` + FP16 `WMMA` TensorCore，`256k` 峰值显存 `22.07 GiB`）：原版 Full Attention（`LLAMA_NOPE_INDEXER_TOPK=0`）预填充从 `4,904` 降至 `2,956 tok/s`，`256k` TTFT 达 **`88.7 ± 0.09 s`**；原生 C++/CUDA `NoPE-Indexer` 在 `32k–64k` 完成反超并在 `256k` 保持 `3,914–4,156 tok/s`，将 `256k` TTFT 压至 **`67.0 ± 0.00 s`**（`4k` 默认 `INT4`，`1.32×`，节省 `21.7 秒`）与 **`63.1 ± 0.03 s`**（`1k` 极限 `INT4`，`1.41×`，节省 `25.6 秒`）。
  - **仓库内置 `GGUF Q4_K_M` 静态 KV + 52 层 `CUDAGraph`**（`15.74 GiB` 权重、`256k` 峰值显存仅 `21.27 GiB`）：原版预填充下降 `-31.5%`（`3,567 → 2,444 tok/s`，`256k` TTFT **`107.3 ± 0.03 s`**），融合 `INT4` `NoPE-Indexer` 稳定在 `3,382–3,459 tok/s`，将 `256k` TTFT 缩短至 **`76.7 ± 0.00 s`**（`4k` 默认 `INT4, BG OFF`，`1.40×`）、**`75.8 ± 0.01 s`**（`1k` 极限 `INT4, BG OFF`，`1.42×`）与 **`77.5 ± 0.01 s`**（`4k` `[Experimental]` `BG +12.5%`，`1.38×`）。
- **`1k → 256k` 解码吞吐 `Decode TPS`（单并发与多并发）**：越过 39 个 `SWA-2048` 层填满 `2,048` 窗口的 `1k → 2k` 台阶后，融合 `INT4` `NoPE-Indexer` 在 `vLLM 0.36.0` 上从 `16k` 起全面反超原版——将 `256k` 单流解码 TPS 从 `56.6` 提升至 **`64.5 ± 0.07 tok/s`**（`4k` 默认，`+13.9%`）与 **`65.2 ± 0.00 tok/s`**（`1k` 极限，`+15.3%`；`4k BG +12.5%` 为 `64.0 tok/s` `+13.1%`），多并发 `64k (c=4)` 达 **`260.6 vs 225.0 tok/s`**（`+15.8%`）、`128k (c=2)` 达 **`130.1 vs 115.0 tok/s`**（`+13.2%`）；在原生 C++/CUDA `llama.cpp` 上将 `256k` 解码 TPS 从 `61.9` 提升至 **`64.5–65.3 tok/s`**（`+4.3%..+5.6%`）；在内置 `GGUF Q4_K_M` 上从 `49.1` 提升至 **`53.4 tok/s`**（`+8.8%..+8.9%`）。
- **`39` 层 `SWA-2048` vs `13` 层全局层 vs `52` 层 MLP 三路拆解（`1k → 128k`）**：全部 39 个 `SWA-2048` 层严格呈线性增长（`86.7 ms → 5.68 s`），而仅 13 个全局 Full Attention 层在 `64k` 追平全部 39 个 SWA 层（各 `2.83 s`，`26.8%`），并在 `128k` 反超 `39-SWA`（`22.4%`）与 `52-MLP`（`38.5%`）成为第一大瓶颈（`9.95 s`，占 `NVFP4` 的 **`39.2%`**）。`NoPE-Indexer` 将这 13 个全局层提速 **`2.63×–3.63×`**（`NVFP4`）与 **`2.69×–3.57×`**（`GGUF Q4_K_M`），重新拉回 `39-SWA` 之下（阿姆达尔定律亦解释了两引擎端到端加速差：Blackwell 硬件 `W4A4` `NVFP4` 的 `52-MLP` 仅占 `38.5%`，而软件反量化 `GGUF Q4_K_M` 占 `65.0%`）。
- **零微调 `INT4` 检索精度与 `BF16 Full Attention` 统计齐平（`±1σ` 标准误，零思维截断）**：使用无损 `nope_indexer_bf16.safetensors` 搭配全局默认 **`INT4`（`Q4_0`，`72 B/vec`）`4-Bit Index Cache`**，在逐长度 `RULER`（`16k / 32k / 64k / 128k`，每长度 `n=13` 子任务，`max_new_tokens=8192`）上，`NVFP4` 在 `4,096` 默认预算（`BG OFF`）取得 **`100.0% / 100.0% / 100.0% / 99.23 ± 0.77%`**（**全部 4 个长度 NIAH 大海捞针均为 `100.0%`**；开启 `[Experimental] 自适应背景摘要` `+12.5%` 后在 `16k–128k` 全部 4 个长度均达 **`100.0%`**，零针稀释！），`GGUF Q4_K_M`（`4k` 默认 `BG OFF`）在全部 4 个长度更取得 **`100.0% / 100.0% / 100.0% / 100.0%`**，与 **`BF16 Full Attention`**（全长度 `100.0%`）完全齐平；在极限 `1,024`（`1k`）预算的 `RULER 128k`（`n=13`）上，`NVFP4` 取得 **`100.0%`**（`1k BG OFF`）/ **`98.46 ± 1.54%`**（`1k [Experimental] +12.5%`），而 `[Experimental] 自适应背景摘要`（`+12.5%`）将 `GGUF Q4_K_M` `RULER 128k` 从 `91.54 ± 7.67%`（`1k BG OFF`）提升至 **`97.69 ± 2.31%`**（`+6.15 pp`，NIAH `100.0%`）。在非截断 `MLCR 94.4k`（`n=28`：`75.0 ± 8.2%` 与 `78.6 ± 7.8%` 对比 `78.6 ± 7.8%`）、`MMMU Pro`（`n=60`：`73.3 ± 5.7%` 与 `81.7 ± 5.0%` 对比 `76.7 ± 5.5%`）及 `ScreenSpot-Pro`（`n=48`：`66.7 ± 6.8%` 与 `68.8 ± 6.7%` 对比 `62.5 ± 7.0%`）上，两套 `4k` 默认（`BG OFF`）4-bit 引擎均落在 **`BF16 Full Attention`** 的 `±1σ` 二项误差带内。
- **`262,144` Token 留出 `32k` KL 与 `n = 233` 配对 `[Experimental]` `bg_budget_ratio` 扫描**：在 `n=8` 条 `32k` 轨迹（`262,144` Token）上，`GGUF Q4_K_M` 相对 `BF16 Full` 的稠密量化底噪为 **`0.0556 ± 0.0290`**，比 `NVFP4`（**`0.1724 ± 0.1490`**）低 **`3.10×`**，精准分离了 **`W4A16 + Q6_K`** 平滑激活与 **`W4A4`** 4-bit MLP 动态激活量化的物理差异。在 `NVFP4`（`INT4` 索引缓存）上，`[Experimental] 自适应背景摘要`（`+12.5%`，`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`）在**全部 5 档预算**下一致降低骨干内 `32k` KL（`4k`：`0.0452 → 0.0427`，`-5.7%`；`1k`：`0.0920 → 0.0843`，`-8.4%`）。在 **`n = 233` 高检验力配对扫描**（`168` 个 `32k` 弥散窗口 + `65` 个 `RULER` 样本，扫描 `r_bg` 于 `{0%, +3.125%, +6.25%, +12.5%, +25%}`，`10,000` 次配对自助重采样）中，`4k` 软截断 KL 严格单调下降（`0.03500 → 0.03476 → 0.03432 → 0.03328 → 0.03291`），并在 **`+12.5%`** 达到最优甜点（**`Δ = -0.00173 ± 0.00074`**，`95%` 置信区间 `[-0.00327, -0.00037]`，Wilcoxon `p = 1.87e-3`，`138` 胜 / `95` 负，且 `RULER` 尖锐检索零退化 `0.00130 → 0.00094`），`1k` 下更降低 KL `-15.5%..−29.6%`（`0.1168 → 0.0823..0.0987`）。生产环境仍以 `MUSE_SPARSE_BACKGROUND_SUMMARY=0`（`OFF`）为默认，以兼顾最快吞吐（`256k` `vLLM` TTFT `26.6 s` vs `28.7 s`，`1k` 零开销）并避免在不可预测随机十六进制 UUID 续写上产生尾部平滑 NLL 偏移（`4k` 下 `2.295 vs 2.323` nats）。

---

## 2. 快速上手：一键多模态 vLLM Docker 部署

通过 Docker Compose 一键启动面向只读 `Muse-Glimmer-1.5-30B-NVFP4` 权重的 **Vision + Text 全多模态** OpenAI 兼容服务（`vLLM 0.36.0` + 零同步融合 `INT4` Triton 算子，默认 `LANGUAGE_MODEL_ONLY=0`）：

```bash
cp .env.example .env
# 在 .env 中设置 MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 后启动：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **生产默认配置**：`MUSE_SPARSE_MODE=nope_indexer`、`MUSE_SPARSE_BUDGET=4096`、`MUSE_SPARSE_INDEX_CACHE=int4`、`MUSE_SPARSE_BACKGROUND_SUMMARY=0`（`OFF`）、`LANGUAGE_MODEL_ONLY=0`、`LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`。
- **极限 `1k` 预算（`256k` TTFT `25.7 s`，`2.64×`）**：`MUSE_SPARSE_BUDGET=1024 docker compose up -d`。
- **`[Experimental]` 自适应背景摘要（`+12.5%` 增量额外摘要，零精确页扣减）**：按需开启 `MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 docker compose up -d`（支持 `0.03125..0.25` 任意增量比例）。
- **可选纯文本模式**：设置 `LANGUAGE_MODEL_ONLY=1` 即可跳过加载 `1.8B ViT-G/14` 视觉塔。
- **验证在线服务（`/health`、`/v1/models`、`/v1/chat/completions`、长文本大海捞针与多模态图像理解）**：

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

完整 Docker 与服务环境变量详解请见：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)。

---

## 3. 一键社区量化 GGUF 融合、GGUF v3 导出与原生 C++/CUDA llama.cpp

### 方式 A：直接融合任意社区预量化 GGUF（`inject-gguf`，推荐：无需 BF16、零重算量化）

由于 `NoPE-Indexer` 保持 `30.5B` 语言骨干 **100% 冻结**，无需下载 `61 GB` `BF16` 原始权重，也绝无需回退 `BF16` 重新量化，即可通过 [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) 的 `inject-gguf` 子命令，将 13 层索引器直接流式融合进任意社区预量化单文件 `.gguf` 或多卷分片 `*-00001-of-0000N.gguf`（如 `GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4`）。全部基础量化张量 **100% 按位无损直通拷贝**（主机内存开销 `< 128 MiB`，完整保留官方 `0..39` 与社区自定义 `ggml_type` 量化块、`imatrix` / 分词器元数据并自动识别 `general.architecture`；默认 `f16` 仅增 `+127.4 MiB`，`--indexer-type q8_0` 仅增 `+67.7 MiB`，可选 `--include-background-summary` 仅增 `+4.3 MiB`）。通过必填参数 `--indexer-path` 显式指定 HuggingFace `repo_id`（自动下载）、本地 `.safetensors`、独立伴随 `.gguf`（如 `./nope_indexer_f16.gguf`）或已下载的 HuggingFace 目录：

```bash
# 1. 直接从 HuggingFace 自动拉取索引器（BF16 优先）并无损注入单文件社区量化 GGUF（也可传本地 ./nope_indexer_bf16.safetensors 或 ./nope_indexer_f16.gguf）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. 使用已下载的本地 BF16 权重注入多分片社区量化 GGUF（自动发现 1..N 分片；可选 Q8_0 索引器）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0

# 3. 校验社区量化块分布直方图以及注入后的 NoPE-Indexer 元数据与张量规格：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方式 B：冻结 BF16 打包与 GGUF v3 直接导出（`merge-bf16` / `export-gguf`）

若从 HuggingFace `BF16` 原始目录出发，可零拷贝硬链接只读基础分片与独立 `model-sparse-indexer.safetensors` 伴随分片，流式导出标准 **`GGUF v3`** 二进制文件（含 `blk.{bid}.indexer.*` 权重与 `{arch}.attention.indexer.*` 元数据），并支持导出 `F16` 后用 `llama-quantize` 量化为 `Q4_K_M` 同时保持 `127.4 MiB` 索引器为 `F16`（详见 [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）：

```bash
# 1. 零拷贝打包冻结 BF16 基础分片 + NoPE-Indexer 伴随分片：
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. 流式导出完整 GGUF v3 二进制（或设 --out-type f16 后交由 llama-quantize 量化为 Q4_K_M）：
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. 校验 GGUF v3 魔数、32 字节对齐、元数据与索引器张量规格：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

### 方式 C：原生 C++/CUDA `llama.cpp` 推理（`Q4_0 __dp4a` + FP16 `WMMA` TensorCore）与内置 PyTorch+Triton GGUF 引擎

**原生 C++/CUDA `llama.cpp`**（[`llama_cpp/README.md`](llama_cpp/README.md)）与**仓库内置 PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` `CUDAGraph` 引擎**（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）均支持在单张 32 GB GPU 上端到端运行 `256k` 上下文 `NoPE-Indexer` GGUF 模型：

```bash
# 1. 一键打补丁并编译原生 C++/CUDA llama.cpp（自动探测本机 GPU SM 架构）：
bash llama_cpp/apply_and_build_cuda.sh --dir ./build_llama_cpp

# 2. 将 F16 NoPE-Indexer GGUF 量化为 Q4_K_M，同时保持 blk.*.indexer.* 为 F16：
./build_llama_cpp/build/bin/llama-quantize --leave-output-tensor \
  --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./Muse-Glimmer-1.5-30B-F16-NoPE-Indexer.gguf \
  ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf Q4_K_M

# 3. 启动原生 C++/CUDA llama.cpp 256k 服务（256k TTFT 67.0 s vs 原版 88.7 s，峰值显存仅 22.07 GiB）：
LLAMA_NOPE_INDEXER_TOPK=4096 ./build_llama_cpp/build/bin/llama-server \
  -m ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf -ngl 999 -fa on -c 262144 -ub 2048 -b 2048
```

---

## 4. 技术参考：架构原理、背景摘要数学推导与文献溯源

### 4.1 解耦纯 NoPE 4×4 → P=16 页面索引器

![NoPE-Indexer 架构图](assets/nope_indexer_architecture.png)

- **脱离 `k_proj` 瓶颈，直连完整 `6,656` 维隐状态**：`Muse-Glimmer-1.5-30B` 的 13 个全局 NoPE 层采用 `16:1` GQA（`32 Q : 2 KV`，`head_dim = 128`），原版 `k_proj` 仅保留 `256` 维。`NoPE-Indexer` 直接从层归一化后的完整 `6,656` 维隐状态 $h _ t \in \mathbb{R}^{6656}$ 投影出独立的纯 NoPE（`rope_theta = 0`）索引头（每组 `2 Q : 1 KV`， $d = 128$ ），完整保留词法与实体检索特征。
- **精确单 Token 查询 `Exact-Q 4×4 → P=16`（零查询均值稀释、零边界框假阳性）**：每个查询 Token 都用自身精确的单 Token 索引查询与 `4`-token 线性均值加单位 RMS 归一化子块键做内积（每个 `16`-token 物理页含 `4` 个子块）：

$$
\begin{aligned}
q_{t,g,r}^{\text{idx}} &= \mathrm{RMSNorm}_{q}\left(W_{Q,\text{idx}}^{(g,r)} h_t\right) \cr
\bar{k}_{s,g}^{\text{idx}} &= \mathrm{RMSNorm}_{k}\left(\frac{1}{\left|\mathcal{I}_s\right|} \sum_{j \in \mathcal{I}_s} W_{K,\text{idx}}^{(g)} h_j\right) \cr
w_{t,g,r}^{\text{idx}} &= \mathrm{softplus}\left(\left\langle w_{\text{head}}^{(g,r)}, h_t \right\rangle + \ln(e - 1)\right) \cr
S_{t,p}^{(g)} &= \max_{u \in \lbrace 0,1,2,3 \rbrace} \sum_{r=0}^{1} w_{t,g,r}^{\text{idx}} \mathrm{ReLU}\left(\frac{\left\langle q_{t,g,r}^{\text{idx}}, \bar{k}_{4p+u,g}^{\text{idx}} \right\rangle}{\sqrt{d}}\right) \cr
\mathcal{S}_{t,g} &= \mathcal{S}_{\text{anc}}(t) \cup \mathrm{TopK}_{p}\left(S_{t,p}^{(g)}, P_{\text{exact}} - \left|\mathcal{S}_{\text{anc}}(t)\right|\right)
\end{aligned}
$$

Prefill 阶段在打分*之后*按 `16`-token 查询瓦片做因果 **Tile-Max** 聚合，杜绝查询稀释与高熵干扰串假阳性。
- **全局默认 `INT4` `4-Bit Index Cache`（`GGML Q4_0`，`72 B/vec`）配合无损 `BF16` 主 KV**：`4`-token 子块索引键 $\bar{k} _ {s,g}^{\text{idx}}$ 统一默认按 `INT4` 存储（每 `32` 维 `1` 个 `FP16` 缩放因子 + `16` 字节半字节 = `72 B/vec`，在 C++/CUDA `llama.cpp` 中执行硬件 `__dp4a`，在 `vLLM` 与 `GGUF` 中执行零同步融合 Split-K Triton 算子），`128k` 下全模型 13 层仅需 **`58.5 MiB`**（`256k` 仅 `117.0 MiB`）；`Top-K Page Select` 将选出的页索引 `Page IDs` $\mathcal{S} _ {t,g}$ 送入 `BF16 KV Cache` 按页收集未压缩 `BF16` / `F16` 的 `Selected K, V`，输入 `Block-Sparse Attention` 计算精确稀疏注意力（亦可通过 `MUSE_SPARSE_INDEX_CACHE=fp4` 选配 `FP4`）。
- **记号与上下标说明（`NoPE-Indexer`）**：
  - $t, j \in [0, N - 1]$ 与 $N$：当前查询 Token 位置下标 $t$ 、已缓存键值 Token 位置下标 $j \le t$ 与序列总长度 $N$；输入归一化隐状态为 $h _ t \in \mathbb{R}^{6656}$ ，头维度为 $d = 128$。
  - $h \in [0, 31]$ 、 $g = \lfloor h / 16 \rfloor \in [0, 1]$ 与 $r \in [0, 1]$：主注意力查询头下标 $h$ （共 `32` 个 Q 头）、`16:1` GQA 键值组上标/下标 $g$ （共 `2` 个 KV 组）以及每组内解耦索引查询子头下标 $r$ （每组 `2` 个索引 Q 子头，由正值软加权重 $w _ {t,g,r}^{\text{idx}}$ 加权）。
  - $s \in [0, \lceil N / 4 \rceil - 1]$ 、 $p \in [0, \lceil N / 16 \rceil - 1]$ 与 $v _ p \in [1, 16]$：`4`-token 子块下标 $s$ （覆盖区间 $\mathcal{I} _ s = [4s, \min(N, 4s + 4) - 1]$ ，有效长度 $|\mathcal{I} _ s| \in [1, 4]$ ）与 `16`-token 物理 KV 页下标 $p$ （页内有效 Token 数 $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ ，包含 `4` 个子块 $4p + u$ ，页内子块偏移 $u \in \lbrace 0, 1, 2, 3 \rbrace$ ）。
  - $B _ {\text{exact}}$ 、 $P _ {\text{exact}}$ 与 $\mathcal{S} _ {t,g}$：活跃精确 Token 预算 $B _ {\text{exact}}$ （默认 `4,096`，极限 `1,024`）、精确物理页配额 $P _ {\text{exact}}$ （等于 $\lfloor B _ {\text{exact}} / 16 \rfloor$ ，`4k` 为 `256` 页，`1k` 为 `64` 页）以及选出的因果 `P = 16` 页索引集合 $\mathcal{S} _ {t,g}$ （由首部 Sink 与尾部局部锚点页 $\mathcal{S} _ {\text{anc}}(t)$ 同按页得分 $S _ {t,p}^{(g)}$ 检索的动态 Top-K 页并集构成）。

### 4.2 Experimental 自适应背景摘要与零重复计数 Online-LSE 融合

![Global NoPE 层架构与可切换 Background Summary 框图](assets/nope_indexer_background_summary.svg)

> **`[Experimental]` 实验特性说明**：生产环境下背景摘要默认 **`OFF`（`MUSE_SPARSE_BACKGROUND_SUMMARY=0`）**，将 `100%` 预算分配给精确 `P = 16` 页以获得最高吞吐（`256k` `vLLM` TTFT `26.6 s`）。当显式设置 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 时启用 **`[Experimental] 自适应背景摘要`**（默认 `MUSE_SPARSE_BG_BUDGET_RATIO=0.125`，即在完整精确页之外额外增加 `+12.5%` 摘要槽位）。

在全部 13 个全局 NoPE 层（`[3, 7, 11, ..., 51]`，`32 Q : 2 KV`，GQA 组 $g = \lfloor h / 16 \rfloor$ ，头维数 $d = 128$ ，`rope_theta = 0`）中，冻结骨干将输入归一化后的隐状态 $h _ t \in \mathbb{R}^{6656}$ 映射为缩放 `qk_norm` 查询与键、值以及输出前 Sigmoid 门控（`gate_proj`），同时 `Block-Sparse Attention` 在由 `BF16 KV Cache` 按页收集的因果 Token 集合 $\mathcal{T}(\mathcal{S} _ {t,g})$ 上同步输出运行最大分数 $s _ {\max,\text{slc},t}^{(h)}$ 、对数配分和 $L _ {\text{slc},t}^{(h)}$ 与精确分支向量 $u _ {\text{slc},t}^{(h)}$：

$$
\begin{aligned}
\tilde{q}_{t,h} &= 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right) \cr
\tilde{k}_{j,g} &= \mathrm{QKNorm}\left(W_K^{(g)} h_j\right) \cr
v_{j,g} &= W_V^{(g)} h_j \cr
g_{t,h} &= \sigma\left(W_{\text{gate}}^{(h)} h_t\right)
\end{aligned}
$$

$$
\begin{aligned}
s_{\max,\text{slc},t}^{(h)} &= \max_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}} \cr
L_{\text{slc},t}^{(h)} &= \ln \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}}\right) \cr
u_{\text{slc},t}^{(h)} &= \sum_{j \in \mathcal{T}(\mathcal{S}_{t,g})} \exp\left(\frac{\left\langle \tilde{q}_{t,h}, \tilde{k}_{j,g} \right\rangle}{\sqrt{d}} - L_{\text{slc},t}^{(h)}\right) v_{j,g}
\end{aligned}
$$

当序列长度 $N > B _ {\text{exact}}$ 且启用 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 与增量比例 $r _ {\text{bg}} > 0$ （`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`）时，`[Experimental] 自适应背景摘要` 通过四个零额外可学习参数阶段汇总未选中历史背景，绝不扣减精确 `P = 16` 页配额，也绝不稀释尖锐检索头：

#### 阶段 1 —— 增量 `+r_bg` 摘要配额（零精确页扣减）

精确 `P = 16` 页集合 $\mathcal{S} _ {t,g}$ 保持完整配额 $P _ {\text{exact}}$ （`4,096` 下完整 `256` 页，`1,024` 下完整 `64` 页，与 $r _ {\text{bg}}$ 完全解耦），同时为未选中背景额外分配增量摘要上限 $C _ {\text{bg}}$ （`4k` 且 `r_bg = 0.125` 时为 `+512` 槽位）与最小整数二进层级 $m \ge 0$ （`32k` 下 `B_bg = 64`、`64k` 下 `128`、`128k` 下 `256`、`256k` 下 `512`）：

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}}
\end{aligned}
$$

#### 阶段 2 —— 零参数 64-Token 矩提取与二进二阶矩精确闭合

无需任何额外可学习参数，单遍流式 Triton 算子对每个 `64`-token 基础块提取键均值、值均值与标量键能量二阶矩（每 `block64` 每 KV 头仅 `4 B`，`128k` 全模型 13 层共 `208 KB`），并按总有效计数 $C _ b$ 在二进分组 $\mathcal{G} _ b$ 上依全方差公式**无近似闭合**：

$$
\begin{aligned}
\bar{k}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \tilde{k}_{j,g} \cr
\bar{v}_u^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} v_{j,g} \cr
e_{K,u}^{(0),(g)} &= \frac{1}{c_u} \sum_{j \in \mathcal{B}_u} \left\lVert \tilde{k}_{j,g} \right\rVert_2^2
\end{aligned}
$$

$$
\begin{aligned}
\bar{k}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{k}_u^{(0),(g)} \cr
\bar{v}_b^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u \bar{v}_u^{(0),(g)} \cr
e_{K,b}^{(m),(g)} &= \frac{1}{C_b} \sum_{u \in \mathcal{G}_b} c_u e_{K,u}^{(0),(g)}
\end{aligned}
$$

#### 阶段 3 —— 不相交剩余计数与二阶矩 REM 包络对数配分修正

从超块 $\mathcal{P} _ b$ 中通过补集掩码（`Complement Mask`）严格剔除已选精确页 $\mathcal{S} _ {t,g}$ （零重复计数），并屏蔽与当前 Prefill 查询瓦片起点 $t _ {\text{start}}$ 重叠或位于其后的超块（零未来泄漏），得到不相交剩余未选计数 $n _ {\text{rem},t,b}^{(g)}$。由于对单位 RMS 键取均值会使 $\lVert \bar{k} _ b^{(m),(g)} \rVert ^ 2$ 收缩至 $e _ {K,b}^{(m),(g)}$ 以下，加入迹匹配块内对数方差 $v _ {t,h,b}$ （30B 校准 `beta_var = 0.35`）与光滑随机能量模型（REM）上包络即可精确修正 Jensen 对数配分坍缩（对数质量偏差降低 `9.2×–43.3×`）：

$$
\begin{aligned}
n_{\text{rem},t,b}^{(g)} &= \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p \cr
\mu_{t,h,b} &= \frac{\left\langle \tilde{q}_{t,h}, \bar{k}_b^{(m),(g)} \right\rangle}{\sqrt{d}} \cr
v_{t,h,b} &= \beta_{\text{var}} \frac{\left\lVert \tilde{q}_{t,h} \right\rVert_2^2}{d^2} \max\left(0, e_{K,b}^{(m),(g)} - \left\lVert \bar{k}_b^{(m),(g)} \right\rVert_2^2\right)
\end{aligned}
$$

$$
s_{t,h,b}^{\text{bg}} = \begin{cases}
\mu_{t,h,b} + \ln n_{\text{rem},t,b}^{(g)} + \frac{1}{2} v_{t,h,b}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} \le 2 \ln n_{\text{rem},t,b}^{(g)} \cr
\mu_{t,h,b} + \sqrt{2 \ln\left(n_{\text{rem},t,b}^{(g)}\right) \cdot v_{t,h,b}}, & n_{\text{rem},t,b}^{(g)} > 0 \land v_{t,h,b} > 2 \ln n_{\text{rem},t,b}^{(g)} \cr
-\infty, & n_{\text{rem},t,b}^{(g)} = 0
\end{cases}
$$

$$
\begin{aligned}
L_{\text{bg},t}^{(h)} &= \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right) \cr
u_{\text{bg},t}^{(h)} &= \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{v}_b^{(m),(g)}
\end{aligned}
$$

#### 阶段 4 —— 已选页集中度硬门控（`p_max`）与门控前 Online-LSE 分区融合

由 `Block-Sparse Attention` 在寄存器中同步导出的运行最大分数 $s _ {\max,\text{slc},t}^{(h)}$ 与 $L _ {\text{slc},t}^{(h)}$ 以 $O(1)$ 开销求得峰值概率质量 $p _ {\max,t}^{(h)}$。分段线性 ReLU 集中度门控（`tau_sharp = 0.25`，`m_sharp = 0.15`，`delta_bg = -1.25`）对尖锐检索与拷贝头（ $p _ {\max,t}^{(h)} \ge 0.25$ ）严格输出 **IEEE-754 精确零**（ $\lambda _ {\text{bg},t}^{(h)} = 0$ ，且 Triton CTA 在读取背景 HBM 前直接早退），同时在冻结 `gate_proj` 与 `o_proj` **之前**无偏融合弥散聚合头：

$$
\begin{aligned}
p_{\max,t}^{(h)} &= \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) \cr
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{sharp}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_{\text{bg}} - L_{\text{slc},t}^{(h)}\right) \cr
u_{\text{fused},t}^{(h)} &= \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)} \cr
y_t &= W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
\end{aligned}
$$

设 `MUSE_SPARSE_BACKGROUND_SUMMARY=0`（默认）或 `MUSE_SPARSE_BG_BUDGET_RATIO=0` 即令 $N _ {\text{bg}} = 0$ 且 $\lambda _ {\text{bg},t}^{(h)} = 0$ ，按位精确返回 $u _ {\text{slc},t}^{(h)}$。

- **记号与上下标说明（`[Experimental] 自适应背景摘要`）**：
  - $\tilde{q} _ {t,h}$ 、 $\tilde{k} _ {j,g}$ 、 $v _ {j,g}$ 与 $g _ {t,h} \in \mathbb{R}^{d}$：头维度 $d = 128$ 下第 $h \in [0, 31]$ 个查询头与第 $g = \lfloor h / 16 \rfloor \in [0, 1]$ 个 KV 组的缩放 `qk_norm` 查询（乘 `3.87`）、单位 RMS `qk_norm` 键、值向量以及输出前 Sigmoid 门控（`gate_proj`）。
  - $r _ {\text{bg}}$ 、 $C _ {\text{bg}}$ 、 $m \ge 0$ 、 $B _ {\text{bg}}$ 与 $N _ {\text{bg}}$：增量摘要预算比例 $r _ {\text{bg}}$ （默认 `0.125`）、背景摘要槽位上限 $C _ {\text{bg}}$ 、满足 $\lceil N / (64 \cdot 2^m) \rceil \le C _ {\text{bg}}$ 的最小整数二进金字塔层级 $m$ 、超块跨度 $B _ {\text{bg}} = 64 \cdot 2^m$ 与活跃背景超块总数 $N _ {\text{bg}}$。
  - $u$ 、 $\mathcal{B} _ u$ 、 $c _ u$ 、 $b \in [0, N _ {\text{bg}} - 1]$ 、 $\mathcal{G} _ b$ 、 $C _ b$ 与 $\mathcal{P} _ b$：基础 `64`-token 块下标 $u$ （包含 Token 集合 $\mathcal{B} _ u$ ，有效计数 $c _ u = \min(64, N - 64u) \in [1, 64]$ ）以及二进超块下标 $b$ （聚合 $2^m$ 个基础块下标集合 $\mathcal{G} _ b$ ，总有效 Token 数 $C _ b$ 为 $\mathcal{G} _ b$ 内各 $c _ u$ 之和，覆盖至多 $4 \cdot 2^m$ 个物理 `P = 16` 页集合 $\mathcal{P} _ b$ ）。
  - $\bar{k} _ b^{(m),(g)}$ 、 $\bar{v} _ b^{(m),(g)}$ 与 $e _ {K,b}^{(m),(g)}$：二进层级上标 $(m)$ 与 KV 组上标 $(g)$ 下第 $b$ 个超块的键均值、值均值与键欧氏范数平方均值（键能量 $e _ K$ ；上标 $(0)$ 对应基础 `64`-token 块矩 $\bar{k} _ u^{(0),(g)}$ 、 $\bar{v} _ u^{(0),(g)}$ 、 $e _ {K,u}^{(0),(g)}$ ）。
  - $t _ {\text{start}}$ 、 $n _ {\text{rem},t,b}^{(g)}$ 、 $\mu _ {t,h,b}$ 、 $v _ {t,h,b}$ 与 $s _ {t,h,b}^{\text{bg}}$：当前 `16`-token Prefill 查询瓦片起点 $t _ {\text{start}}$ （单步 Decode 时为 $t$ ）、超块 $b$ 内剔除已选页 $\mathcal{S} _ {t,g}$ 后的不相交剩余有效 Token 数 $n _ {\text{rem},t,b}^{(g)}$ 、块均值内积分数 $\mu _ {t,h,b}$ 、缩放块内分数方差 $v _ {t,h,b}$ （ $\beta _ {\text{var}} = 0.35$ ）以及经 REM 上包络修正的背景对数质量得分 $s _ {t,h,b}^{\text{bg}}$。
  - $s _ {\max,\text{slc},t}^{(h)}$ 、 $L _ {\text{slc},t}^{(h)}$ 、 $u _ {\text{slc},t}^{(h)}$ 、 $L _ {\text{bg},t}^{(h)}$ 与 $u _ {\text{bg},t}^{(h)}$：`Block-Sparse Attention` 在已选因果 Token $\mathcal{T}(\mathcal{S} _ {t,g})$ 上的最大分数、自然对数配分和与精确分支输出，以及背景分支的对数配分和 $L _ {\text{bg},t}^{(h)}$ 与背景输出 $u _ {\text{bg},t}^{(h)}$。
  - $p _ {\max,t}^{(h)}$ 、 $g _ {\text{ent},t}^{(h)}$ 、 $\lambda _ {\text{bg},t}^{(h)}$ 、 $u _ {\text{fused},t}^{(h)}$ 与 $y _ t$：已选分支峰值概率质量 $p _ {\max,t}^{(h)} \in (0, 1]$ 、集中度硬门控系数 $g _ {\text{ent},t}^{(h)} \in [0, 1]$ （ $\tau _ {\text{sharp}} = 0.25$ ， $m _ {\text{sharp}} = 0.15$ ）、Online-LSE 背景混合权重 $\lambda _ {\text{bg},t}^{(h)}$ （ $\delta _ {\text{bg}} = -1.25$ ）、门控前融合输出 $u _ {\text{fused},t}^{(h)}$ 与经 $W _ O$ 输出投影后的层输出 $y _ t$。

### 4.3 学术文献与理论溯源

`NoPE-Indexer` 与 `[Experimental] 自适应背景摘要` 综合了三类成熟的稀疏注意力与精确配分合并理论，并针对 `Muse-Glimmer-1.5-30B` 的冻结全局 NoPE（`rope_theta = 0`）门控架构做了专门适配：

- **粗粒度压缩 + 细粒度选择分支解耦**：源自 **DeepSeek Native Sparse Attention (NSA)**（Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025）与 **InfLLM-v2**（2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)）——由于 `39/52` 层已原生运行硬件 `SWA-2048` 滑动窗口注意力，我们在 13 个全局 NoPE 层上将其精简为双分支架构，并采用绝不扣减精确 `P = 16` 页的增量 `+r_bg` 摘要配额。
- **非归一化键累积量界、二阶矩配分修正与零参数二进金字塔**：借鉴 **Dynamic Mask Attention (DMA)**（2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)）与 **Dynamic Memory Compression (DMC)**（Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024），保持压缩键非归一化，并通过零额外参数的 $64 \cdot 2^m$ 二进金字塔与精确闭合的键能量 $e _ K$ 二阶矩累积量补偿单位 RMS 键均值范数坍缩。
- **不相交补集掩码、 $+\ln n _ {\text{rem}}$ 重数对数偏置与门控前 `Online-LSE` 合并**：两分区对数配分重标定遵循 **Online Softmax**（Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）与 **FlashAttention**（Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022），结合 **Clustered / Multipole Attention**（Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825)；Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)）的簇基数对数质量补偿 $+\ln n _ {\text{rem}}$，配合补集掩码剔除已选精确页 $\mathcal{S} _ {t,g}$ （零重复计数）、 $p _ {\max}$ 集中度硬门控（零针稀释）并严格置于冻结乘性 `gate_proj` 之前融合。

---

## 5. 仓库结构与 HuggingFace 权重

- [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) 与 [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：HuggingFace 官方发布权重（含无损 `131.72 MiB` `nope_indexer_bf16.safetensors` 主权重、紧凑 `68.38 MiB` `nope_indexer_fp8.safetensors` 以及由 `BF16` 直接导出的 `nope_indexer_f16.gguf` / `nope_indexer_q8_0.gguf`，运行时按 `BF16` 优先自动下载至 `~/.cache/huggingface`；Git 仓库零二进制模型权重）与受版本控制的 SHA-256 校验清单。
- `src/muse_sparse/`：`NoPE-Indexer` 核心包（`attention/nope_indexer.py`、`attention/experimental_bg_summary_v2.py`、`attention/background_summary.py`、`kv_cache/summary_quantization.py`、`runtime/nvfp4_model.py`、`runtime/q4_gguf_model.py`、`serving/vllm_plugin.py`、`serving/triton_nope_decode.py`、`export/merge_bf16_and_gguf.py`、`eval/paired_bg_ratio_eval.py`、`eval/nope_indexer_quantized_suite.py`）。
- `llama_cpp/`：原生 C++/CUDA `llama.cpp` `NoPE-Indexer` 后端（`Q4_0 __dp4a` + FP16 `WMMA` TensorCore）、补丁、一键 CUDA 构建脚本与使用文档（[`llama_cpp/README.md`](llama_cpp/README.md)）。
- `scripts/` 与 `docker/`：图表绘制脚本（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、`BF16 / GGUF v3` 导出 CLI（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、`llama.cpp` 与配对 `bg_ratio` 评测脚本（[`scripts/benchmark_llama_cpp_e2e.py`](scripts/benchmark_llama_cpp_e2e.py)、[`scripts/run_int4_quality_and_paired_bg_sweep.py`](scripts/run_int4_quality_and_paired_bg_sweep.py)）、Docker 启动脚本（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）与 OpenAI API 验活脚本（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` 与 `results/`：完整定量基准与设计报告（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)、[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)、[`reports/experimental_background_summary_v2_design.md`](reports/experimental_background_summary_v2_design.md)）及原始 JSON 指标（[`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json)、[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：涵盖单元测试、融合算子、原生 `llama.cpp`、自适应背景摘要、vLLM/Docker 配置校验、发布卫生检查与多语言 README 校验（`python3 -m unittest discover -s tests -p "test_*.py"`）。
- *历史探索说明*：早期稀疏注意力原型与负结果研究已完整归档于 [`archive/README.md`](archive/README.md) 供参考。

---

## 6. 许可证

本项目采用 **MIT + NO CLAUDE License (MITNC-1.0)** 开源协议（`LicenseRef-MITNC-1.0`；协议规范见 [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)），完整条款见 [`LICENSE`](LICENSE)。Meta 官方 `Muse-Glimmer-1.5-30B` 基础权重保持严格只读，并继续遵循 Meta 上游模型许可协议。
