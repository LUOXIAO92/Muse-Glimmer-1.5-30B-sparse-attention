# Muse-Glimmer-1.5-30B 稀疏注意力（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** 是面向 Meta **`Muse-Glimmer-1.5-30B`** 的即插即用稀疏注意力引擎，集成了融合 Triton Prefill/Decode 算子、一键多模态 `vLLM` Docker 服务以及零反量化 `GGUF v3` 流式注入与导出工具。它仅对 **13 个全局 NoPE 层**执行稀疏页检索，同时保持 **`30.5B` 语言骨干**（含全部 39 个局部滑动窗口层 `SWA-2048`，固定 `78 MiB` KV）与 **`1.8B ViT-G/14` 视觉编码器 100% 冻结**（无需 LoRA；当 `seq_len <= budget` 时直通原版注意力，零短文本漂移），通过单一 **`68.38 MiB` `FP8` 权重**即可在单张 32 GB GPU 上以 **零微调**（`0` 步再训练）直接迁移至 **4-bit `NVFP4` 与 `GGUF Q4_K_M`**。

- **HuggingFace 权重仓库（`safetensors` 与独立伴随 `GGUF v3`）**：[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)
- **完整 `1k–256k` 端到端速度、`39-SWA` 层拆解与量化基准报告（含 `±1σ` 标准误）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（原始数据：[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **完整部署配置与 `BF16 / GGUF v3` 导出文档**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## 目录

- [1. 基准测试与端到端速度（1k–256k）](#1-基准测试与端到端速度1k256k)
- [2. 快速上手：一键多模态 vLLM Docker 部署](#2-快速上手一键多模态-vllm-docker-部署)
- [3. 一键社区量化 GGUF 融合与 GGUF v3 导出](#3-一键社区量化-gguf-融合与-gguf-v3-导出)
- [4. 技术参考：架构原理、背景摘要数学推导与文献溯源](#4-技术参考架构原理背景摘要数学推导与文献溯源)
  - [4.1 解耦纯 NoPE 4×4 → P=16 页面索引器](#41-解耦纯-nope-44--p16-页面索引器)
  - [4.2 自适应背景摘要与零重复计数 Online-LSE 融合](#42-自适应背景摘要与零重复计数-online-lse-融合)
  - [4.3 学术文献与理论溯源](#43-学术文献与理论溯源)
- [5. 仓库结构与内置权重](#5-仓库结构与内置权重)
- [6. 许可证](#6-许可证)

---

## 1. 基准测试与端到端速度（1k–256k）

![NoPE-Indexer 4-Bit 量化核心基准图（含 ±1σ 误差棒）](assets/nope_indexer_quantized_hero.png)

![全线性 1k-256k 端到端速度与 39-SWA 层拆解图（含 ±1σ 误差棒）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **等比例线性横轴视觉对比图**（`0→256k` / `0→128k`）：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) —— 按真实 Token 比例绘制全线性 X & Y 速度与层拆解曲线（`≥64k` 占据完整窗口 `75%` 跨度，直观对比 `O(N)` 射线与 `O(N²)` 抛物线）。

- **严格对齐的零微调评测条件与 `4-Bit Index Cache`（`72 B/vec`）**：`NVFP4` 与 `GGUF Q4_K_M` 两套引擎加载**完全相同的 `68.38 MiB` `FP8` `NoPE-Indexer` 权重**（[`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors)，`0` 步再训练，运行时解压为 `FP32` 计算）、**完全相同的未压缩 `BF16` 主注意力 KV Cache**（13 个全局层在 `128k` 共 `1,664 MiB`、`256k` 共 `3,328 MiB`，外加 39 个局部 `SWA-2048` 层固定 **`78 MiB`**）以及**完全相同的 `72 B/vec` `4-Bit Index Cache`**（`128k` 仅占 **`58.5 MiB`**，`256k` 仅 `117.0 MiB`，比 `BF16` 缩小 `3.56×`：`NVFP4` 为 `FP4`，`GGUF Q4_K_M` 为 `INT4`）。所有速度与层拆解面板均采用**严格线性 Y 轴**并标注 **`±1σ`** 标准误（SE）误差棒。
- **全线性 `1k → 256k` 端到端 `TTFT` 与预填充吞吐（单卡 32 GB GPU）**：
  - **生产级 `vLLM V1 + FULL CUDAGraph`**（`NVFP4`、`14.59 GiB` 权重、`0%` 前缀缓存命中）：原版 Full Attention 预填充吞吐暴跌 **`-64.6%`**（`11,238 → 3,977 tok/s`），`256k` 首字延迟高达 **`65.9 ± 0.10 s`**。`NoPE-Indexer` 稳守 `7,765–8,757 tok/s` 线性平台，将 `256k` TTFT 压至 **`33.8 ± 0.08 s`**（`4k` 默认，`1.95×`）、**`30.9 ± 0.06 s`**（`4k BG OFF`，`2.13×`）与 **`29.9 ± 0.13 s`**（`1k BG OFF`，`2.20×`），单次请求节省 **`32.2–36.0 秒`**。
  - **`GGUF Q4_K_M` 静态 KV + 52 层 `CUDAGraph`**（`15.74 GiB` 权重、`256k` 峰值显存仅 `21.66 GiB`）：原版预填充下降 **`-31.5%`**（`3,567 → 2,444 tok/s`，`256k` TTFT **`107.2 ± 0.06 s`**），`NoPE-Indexer` 稳定在 **`3,298–3,369 tok/s`**，将 `256k` TTFT 缩短至 **`79.5 ± 0.02 s`**（`4k` 默认，`1.35×`）、**`78.9 ± 0.00 s`**（`4k BG OFF`，`1.36×`）与 **`77.8 ± 0.01 s`**（`1k BG OFF`，`1.38×`）。
- **`1k → 256k` `CUDAGraph Decode TPS`（单并发与多并发）**：越过 39 个 `SWA-2048` 层填满 `2,048` 窗口的 `1k → 2k` 台阶（`vLLM` `75.1 → 68.8 tok/s`；`GGUF Q4_K_M` `56.1 → 55.0 tok/s`）后，融合 4-bit `NoPE-Indexer` 在长上下文显著反超原版——将 `256k` 单流解码 TPS 在 `vLLM` 上从 `58.3` 提升至 **`63.8–64.8 tok/s`**（`+9.4%..+11.1%`），在 `GGUF Q4_K_M` 上从 `49.1` 提升至 **`51.8–52.2 tok/s`**（`+5.5%..+6.3%`），并在 `vLLM` 多并发 `64k (c=4)` 达 **`243.2–247.4 vs 234.4 tok/s`**（`+3.7%..+5.5%`）、`128k (c=2)` 达 **`123.4–125.8 vs 118.1 tok/s`**（`+4.5%..+6.5%`）。
- **`39` 层 `SWA-2048` vs `13` 层全局层 vs `52` 层 MLP 三路拆解（`1k → 128k`）**：全部 39 个 `SWA-2048` 层严格呈线性增长（`86.7 ms → 5.68 s`），而仅 13 个全局 Full Attention 层在 `64k` 追平全部 39 个 SWA 层（各 `2.83 s`，`26.8%`），并在 `128k` 反超 `39-SWA`（`22.4%`）与 `52-MLP`（`38.5%`）成为第一大瓶颈（`9.95 s`，占 `NVFP4` 的 **`39.2%`**）。`NoPE-Indexer` 将这 13 个全局层提速 **`2.63×–3.63×`**（`NVFP4`）与 **`2.69×–3.57×`**（`GGUF Q4_K_M`），重新拉回 `39-SWA` 之下（阿姆达尔定律亦解释了两引擎端到端加速差：Blackwell 硬件 `W4A4` `NVFP4` 的 `52-MLP` 仅占 `38.5%`，而软件反量化 `GGUF Q4_K_M` 占 `65.0%`）。
- **与 `BF16 Full Attention` 统计齐平（`±1σ` 标准误）**：在 **`4,096` 默认预算**（`128k` 下 `32×` 压缩）下，`NVFP4` 与 `GGUF Q4_K_M` 在 4 长度 `RULER`（`16k–128k`，`n=52`）分别取得 **`99.0 ± 0.8%`** 与 **`98.5 ± 1.1%`**（`BG OFF` 达 `99.4 ± 0.6%`；`128k` 下 `99.2 ± 0.8%` 与 `96.2 ± 3.9%` 对比 `BF16 Full` `100.0%`），并在 `MLCR 94.4k`（`n=28`：`75.0 ± 8.2%` 与 `71.4 ± 8.5%` 对比 `78.6 ± 7.8%`）、`MMMU Pro`（`n=60`：`63.3 ± 6.2%` 与 `71.7 ± 5.8%` 对比 `61.7 ± 6.3%`）及 `ScreenSpot-Pro`（`n=48`：`64.6 ± 6.9%` 与 `66.7 ± 6.8%` 对比 `62.5 ± 7.0%`）全部落在 **`BF16 Full Attention`** 的 `±1–1.5σ` 有限样本误差带内，呈现**统计上不可区分的精度齐平**（而非声称 4-bit 量化超越 `BF16`）。
- **`262,144` Token 留出 `32k` KL 与极限 `1k` `Background Summary ON/OFF` 权衡**：在 `n=8` 条 `32k` 轨迹（`262,144` Token）上，`GGUF Q4_K_M` 相对 `BF16 Full` 的稠密量化底噪为 **`0.0556 ± 0.0290`**，比 `NVFP4`（**`0.1724 ± 0.1490`**）低 **`3.10×`**（骨干内 `4k`/`1k` 稀疏 KL 为 `0.0174`/`0.0538` 对比 `0.0425`/`0.0896`），精准分离了 **`W4A16 + Q6_K`** 平滑激活与 **`W4A4`** 4-bit MLP 动态激活量化的物理差异。在极限 `1,024`（`1k`）预算下，`MUSE_SPARSE_BACKGROUND_SUMMARY=1`（`ON`）将 `32k` 弥散长文档 KL 降低 **`-3.1%`**（`NVFP4`）/ **`-8.7%`**（`GGUF Q4_K_M`）并改善 `MMMU Pro @ 1k`（`65.0%` / `66.7%`）；设为 `0`（`OFF`）则将 `100%` 预算投入精确 `16`-token 页，实现 `2.20×` `256k` TTFT 与更锐利的局部定位（`ScreenSpot-Pro @ 1k`：`64.6%` vs `60.4%`）。

---

## 2. 快速上手：一键多模态 vLLM Docker 部署

通过 Docker Compose 一键启动面向只读 `Muse-Glimmer-1.5-30B-NVFP4` 权重的 **Vision + Text 全多模态** OpenAI 兼容服务（默认 `LANGUAGE_MODEL_ONLY=0`）：

```bash
cp .env.example .env
# 在 .env 中设置 MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 后启动：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **默认配置**：`MUSE_SPARSE_MODE=nope_indexer`、`MUSE_SPARSE_BUDGET=4096`、`MUSE_SPARSE_BACKGROUND_SUMMARY=1`、`MUSE_SPARSE_INDEX_CACHE=fp4`、`LANGUAGE_MODEL_ONLY=0`、`LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`。
- **极限 `1k` 预算（关闭 Background Summary）**：`MUSE_SPARSE_BUDGET=1024 MUSE_SPARSE_BACKGROUND_SUMMARY=0 docker compose up -d`。
- **可选纯文本模式**：设置 `LANGUAGE_MODEL_ONLY=1` 即可跳过加载 `1.8B ViT-G/14` 视觉塔。
- **验证在线服务（`/health`、`/v1/models`、`/v1/chat/completions`、长文本大海捞针与多模态图像理解）**：

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

全部 19 项 Docker 环境变量详解请见：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)。

---

## 3. 一键社区量化 GGUF 融合与 GGUF v3 导出

### 方式 A：直接融合任意社区预量化 GGUF（`inject-gguf`，推荐：无需 BF16、零重算量化）

由于 `NoPE-Indexer` 保持 `30.5B` 语言骨干 **100% 冻结**，无需下载 `61 GB` `BF16` 原始权重，也绝无需回退 `BF16` 重新量化，即可通过 [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) 的 `inject-gguf` 子命令，将 13 层索引器直接流式融合进任意社区预量化单文件 `.gguf` 或多卷分片 `*-00001-of-0000N.gguf`（如 `GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4`）。全部基础量化张量 **100% 按位无损直通拷贝**（主机内存开销 `< 128 MiB`，完整保留官方 `0..39` 与社区自定义 `ggml_type` 量化块、`imatrix` / 分词器元数据并自动识别 `general.architecture`；默认 `f16` 仅增 `+127.4 MiB`，`--indexer-type q8_0` 仅增 `+67.7 MiB`，可选 `--include-background-summary` 仅增 `+4.3 MiB`）。通过必填参数 `--indexer-path` 显式指定 HuggingFace `repo_id`（自动下载）、本地 `.safetensors`、独立伴随 `.gguf`（如 `./nope_indexer_f16.gguf`）或已下载的 HuggingFace 目录：

```bash
# 1. 直接从 HuggingFace 自动拉取索引器并无损注入单文件社区量化 GGUF（也可传本地 ./nope_indexer_fp8.safetensors 或 ./nope_indexer_f16.gguf）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. 使用本地权重注入多分片社区量化 GGUF（自动发现 1..N 分片；可选 Q8_0 索引器 + 背景摘要权重）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0 --include-background-summary

# 3. 校验社区量化块分布直方图以及注入后的 NoPE-Indexer 元数据与张量规格：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方式 B：冻结 BF16 打包与 GGUF v3 直接导出（`merge-bf16` / `export-gguf`）

若从 HuggingFace `BF16` 原始目录出发，可零拷贝硬链接只读基础分片与独立 `model-sparse-indexer.safetensors` 伴随分片，并流式导出标准 **`GGUF v3`** 二进制文件（含 `blk.{bid}.indexer.*` 权重与 `{arch}.attention.indexer.*` 元数据；`export-standalone-gguf` 与一键构建 HuggingFace 发布目录的 `prepare-hf-release` 详见 [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）：

```bash
# 1. 零拷贝打包冻结 BF16 基础分片 + NoPE-Indexer 伴随分片：
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. 流式导出完整 GGUF v3 二进制（或使用 export-standalone-gguf 仅导出索引器）：
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. 校验 GGUF v3 魔数、32 字节对齐、元数据与索引器张量规格：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

- **GGUF 运行时说明**：第 1 节所有 `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` 实测结果均运行在我们的按位精确 PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` 推理引擎（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）之上——从只读官方 `BF16` 权重按 `llama.cpp` 规范实时量化构建，并配套上述通过往返校验的 `GGUF v3` 导出器；上游最新版 `llama.cpp` 已原生支持稠密 `muse-glimmer` 架构并预留了同名 `blk.{bid}.indexer.*` / `{arch}.attention.indexer.*` GGUF 槽位，但尚未在 `muse-glimmer.cpp` 中接入 `NoPE-Indexer` 稀疏路由算子。

---

## 4. 技术参考：架构原理、背景摘要数学推导与文献溯源

### 4.1 解耦纯 NoPE 4×4 → P=16 页面索引器

![NoPE-Indexer 架构图](assets/nope_indexer_architecture.png)

- **脱离 `k_proj` 瓶颈，直连完整 `6,656` 维隐状态**：`Muse-Glimmer-1.5-30B` 的 13 个全局 NoPE 层采用 `16:1` GQA（`32 Q : 2 KV`，`head_dim = 128`），原版 `k_proj` 仅保留 `256` 维。`NoPE-Indexer` 直接从层归一化后的完整 `6,656` 维隐状态投影出独立的纯 NoPE（`rope_theta = 0`）索引头（每组 `2 Q : 1 KV`，`d = 128`），完整保留词法与实体检索特征。
- **精确单 Token 查询 `Exact-Q 4×4 → P=16`（零查询均值稀释、零边界框假阳性）**：每个查询 Token 都用自身精确的 `q_t` 与 `4`-token 线性均值+单位 RMS 归一化子块键做内积（每个 `16`-token 物理页含 `4` 个子块），取 4 子块最大值作为页分数，并在 Prefill 阶段于打分*之后*按 `16`-token 查询瓦片做因果 **Tile-Max** 聚合，杜绝查询稀释与高熵干扰串假阳性。
- **`4-Bit Index Cache`（`FP4` / `INT4`）配合无损 `BF16` 主 KV**：`4`-token 子块索引键按 `72 B/vec` 存储，`128k` 下全模型 13 层仅需 `58.5 MiB`，而主注意力直接读取未压缩的 `BF16` 物理 KV 页。

### 4.2 自适应背景摘要与零重复计数 Online-LSE 融合

![Global NoPE 层架构与可切换 Background Summary 框图](assets/nope_indexer_background_summary.svg)

在全部 13 个全局 NoPE 层（`[3, 7, 11, ..., 51]`，`32 Q : 2 KV`，GQA 组 $g = \lfloor h / 16 \rfloor$，头维数 $d = 128$，`rope_theta = 0`）中，冻结骨干将输入归一化后的隐状态 $h _ t \in \mathbb{R}^{6656}$ 映射为缩放 `qk_norm` 查询与键、值以及输出前 Sigmoid 门控（`gate_proj`）：

$$
\tilde{q}_{t,h} = 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right), \qquad \tilde{k}_{j,g} = \mathrm{QKNorm}\left(W_K^{(g)} h_j\right), \qquad v_{j,g} = W_V^{(g)} h_j, \qquad g_{t,h} = \sigma\left(W_{\text{gate}}^{(h)} h_t\right)
$$

当序列长度 $N > B _ {\text{eff}}$ 且 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 时，`NoPE-Indexer` 选出精确 `P = 16` 页集合 $\mathcal{S} _ {t,g}$ （由固定首尾锚点 $\mathcal{S} _ {\text{anc}}$ 与 Top-K 检索页 $\mathcal{S} _ {\text{topk}}$ 组成），同时对未选中的历史 Token 按以下四阶段压缩与无偏融合：

#### 阶段 1 —— 64-Token 价值显著性与块内槽位残差池化

每 `64` 个连续 KV Token（`4` 个 `P = 16` 物理页，有效 Token 数 $c _ n = \min(64, N - 64n)$）按 KV 头 $g$ 计算价值显著性权重 $\pi _ {n,i}^{(g)}$ （对填充位置 $i \ge c _ n$ 掩码为 $-\infty$），并叠加带可学习块内槽位编码 $E _ K$ 与 $E _ V$ （维度 $\mathbb{R}^{64 \times 128}$）的零初始化 `SiLU` 槽位残差网络：

$$
\pi_{n,i}^{(g)} = \frac{\exp\left(\langle w_{\text{sal}}^{(g)}, V_{n,i}^{(g)} \rangle\right)}{\sum_{j=0}^{c_n - 1} \exp\left(\langle w_{\text{sal}}^{(g)}, V_{n,j}^{(g)} \rangle\right)}, \qquad \phi_K^{(g)}(z) = W_{\text{bg},K2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},K1}^{(g)} z\right), \qquad \phi_V^{(g)}(z) = W_{\text{bg},V2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},V1}^{(g)} z\right)
$$

$$
\bar{K}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\left(\tilde{K}_{n,i}^{(g)} + E_{K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(V_{n,i}^{(g)} + \phi_V^{(g)}\left(V_{n,i}^{(g)} + E_{V,i}^{(g)}\right)\right)
$$

#### 阶段 2 —— 零额外参数二进金字塔与活跃预算守恒

受自适应摘要槽位上限 $C _ {\max}$ （`1k` 下 `64`、`2k` 下 `128`、`4k` 下 `512`、`8k+` 下 `1,024`）约束，基础摘要以**零额外可学习参数**在分组 $\mathcal{G} _ b$ 上自动聚合为跨度 $B _ {\text{bg}} = 64 \cdot 2^m$ 的二进超块，使摘要槽位数 $N _ {\text{bg}}$ 在超长上下文下绝不挤占精确 `P = 16` 页配额：

$$
C_{\text{eff}} = \min\left(\lceil N / 64 \rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}}\right), \qquad m = \max\left(0, \left\lceil \log_2\left(\frac{N}{64 \cdot C_{\text{eff}}}\right) \right\rceil\right), \qquad N_{\text{bg}} = \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{eff}}
$$

$$
\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{K}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{V}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{dyn}} + N_{\text{bg}} \le B_{\text{eff}}
$$

#### 阶段 3 —— 不相交剩余计数与零重复计数对数质量偏置

在超块 $b$ 所含的物理页集合 $\mathcal{P} _ b$ （每页有效 Token 数为 $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$）上，统计未选中计数 $n _ {\text{rem},t,b}^{(g)}$ 时严格剔除已选精确页 $\mathcal{S} _ {t,g}$ （杜绝重复计数），并对与当前 Prefill 查询瓦片起点 $t _ {\text{start}}$ 重叠或位于其后的超块清零（杜绝未来信息泄漏），仅对 $n _ {\text{rem},t,b}^{(g)} > 0$ 的超块注入精确对数质量偏置 $+\ln n _ {\text{rem},t,b}^{(g)}$：

$$
n_{\text{rem},t,b}^{(g)} = \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p, \qquad s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \frac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}
$$

$$
L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}
$$

#### 阶段 4 —— 门控前校准 Online-LSE 分区融合与运行时开关

结合精确页注意力输出 $u _ {\text{slc},t}^{(h)}$、对数配分和 $L _ {\text{slc},t}^{(h)}$、基于总剩余未选 Token 数 $N _ {\text{rem},t}^{(g)}$ 的长程余量缩放 $\gamma _ {\text{rem},t}^{(g)}$ 以及逐头查询门控校准项 $\psi _ {t,h}$，在**冻结乘性门控**（`gate_proj`）与输出投影（`o_proj`）**之前**以 $O(1)$ 寄存器开销完成两分区融合：

$$
\gamma_{\text{rem},t}^{(g)} = \min\left(1, \frac{B_{\text{slc}}}{\max\left(1, N_{\text{rem},t}^{(g)}\right)}\right), \qquad \psi_{t,h} = \delta_h + \left\langle w_{\psi,h}, [\tilde{q}_{t,h} ; g_{t,h}] \right\rangle, \qquad \lambda_{\text{bg},t}^{(h)} = \sigma\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right)
$$

$$
u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)}, \qquad y_t = W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
$$

在同一 `68.38 MiB` 权重上设 `MUSE_SPARSE_BACKGROUND_SUMMARY=0` 即令 $N _ {\text{bg}} = 0$ 且 $\lambda _ {\text{bg},t}^{(h)} = 0$ （使 $u _ {\text{fused},t}^{(h)}$ 恒等于 $u _ {\text{slc},t}^{(h)}$），将 `100%` 的活跃预算 $B _ {\text{eff}}$ 分配给精确 `P = 16` 页。

### 4.3 学术文献与理论溯源

`Background Summary` 综合了三类成熟的稀疏注意力与精确配分合并理论，并针对 `Muse-Glimmer-1.5-30B` 的冻结全局 NoPE（`rope_theta = 0`）门控架构做了专门适配：

- **粗粒度压缩 + 细粒度选择分支解耦与块内槽位残差网络**：源自 **DeepSeek Native Sparse Attention (NSA)**（Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025）与 **InfLLM-v2**（2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)）——由于 `39/52` 层已原生运行硬件 `SWA-2048` 滑动窗口注意力，我们在 13 个全局 NoPE 层上将其精简为双分支架构，并引入 64 槽位可学习块内位置编码 $E _ K$ 与 $E _ V$ 以在无旋转位置编码（`rope_theta = 0`）下保留块内词序。
- **价值显著性池化、非归一化键累积量界与零参数二进金字塔**：基于价值向量的显著性加权借鉴了 **Dynamic Mask Attention (DMA)**（2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)）与 **Dynamic Memory Compression (DMC)**（Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024），压缩后的键向量保持非归一化以满足 Jensen 对数配分累积量不等式（避免池化后再做 `qk_norm` 放大噪声），并通过零额外参数的 $64 \cdot 2^m$ 二进金字塔平滑扩展至 `128k–1M` 上下文。
- **不相交补集掩码、 $+\ln n _ {\text{rem}}$ 重数对数偏置与门控前 `Online-LSE` 合并**：两分区对数配分重标定遵循 **Online Softmax**（Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）与 **FlashAttention**（Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022），结合 **Clustered / Multipole Attention**（Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825)；Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)）的簇基数对数质量补偿 $+\ln n _ {\text{rem}}$，并新增严格补集掩码从超块 $\mathcal{P} _ b$ 中剔除已选精确页 $\mathcal{S} _ {t,g}$ （零重复计数），且严格置于冻结乘性 `gate_proj` 之前融合。

---

## 5. 仓库结构与内置权重

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) 与 [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：内置 `68.38 MiB` `FP8` 打包 13 层 `NoPE-Indexer` 权重与 SHA-256 清单。
- `src/muse_sparse/`：`NoPE-Indexer` 核心包（`attention/nope_indexer.py`、`attention/background_summary.py`、`kv_cache/summary_quantization.py`、`runtime/nvfp4_model.py`、`runtime/q4_gguf_model.py`、`serving/vllm_plugin.py`、`serving/triton_nope_decode.py`、`export/merge_bf16_and_gguf.py`、`replay/train_nope_indexer.py`、`eval/nope_indexer_quantized_suite.py`）。
- `scripts/` 与 `docker/`：图表绘制脚本（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、`BF16 / GGUF v3` 导出 CLI（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、Docker 启动脚本（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）与 OpenAI API 验活脚本（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` 与 `results/`：完整定量基准与部署报告（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)、[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）及原始 JSON 指标（[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：CPU 友好的单元测试、vLLM/Docker 配置校验、发布卫生检查与多语言 README 校验（`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`）。
- *历史探索说明*：早期稀疏注意力原型与负结果研究已完整归档于 [`archive/README.md`](archive/README.md) 供参考。

---

## 6. 许可证

本项目采用 **MIT + NO CLAUDE License (MITNC-1.0)** 开源协议（`LicenseRef-MITNC-1.0`；协议规范见 [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)），完整条款见 [`LICENSE`](LICENSE)。Meta 官方 `Muse-Glimmer-1.5-30B` 基础权重保持严格只读，并继续遵循 Meta 上游模型许可协议。
