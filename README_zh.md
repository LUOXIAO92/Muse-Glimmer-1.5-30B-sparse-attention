# Muse-Glimmer-1.5-30B 稀疏注意力（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** 是面向 Meta **`Muse-Glimmer-1.5-30B`** 的即插即用稀疏注意力引擎，集成了融合 Triton Prefill/Decode 算子、一键多模态 `vLLM` Docker 服务以及 `BF16 / GGUF v3` 导出工具。它仅对 **13 个全局 NoPE 层**执行稀疏页检索，同时保持 **`30.5B` 语言骨干与 `1.8B ViT-G/14` 视觉编码器 100% 冻结**（无需 LoRA、零短文本漂移），并可在单张 32 GB GPU 上以**零微调（`0` 步再训练）**直接迁移至 **4-bit `NVFP4` 与 `GGUF Q4_K_M`** 量化骨干。

- **完整量化基准测试与 `1k–128k` Prefill 报告（含 `±1σ` 标准误）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（原始数据：[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **完整部署配置与 `BF16 / GGUF v3` 导出文档**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## 核心亮点

- **100% 冻结骨干与零短文本漂移**：保持全部 **39 个局部滑动窗口层（`SWA-2048`，固定 `78 MiB` KV）**与 **`1.8B ViT-G/14` 视觉编码器**完全不动，仅针对 **13 个全局 NoPE 层（`[3, 7, 11, ..., 51]`）**进行稀疏路由；当 `seq_len <= budget` 时自动直通原版 Full Attention，实现零精度漂移。
- **单一 `68.38 MiB` `FP8` 索引器零微调通吃 `BF16` / `NVFP4` / `GGUF Q4_K_M`**：内置 [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors)（`67.76M` 参数，运行时解压为 `FP32` 计算），无需任何再训练即可直接加载至官方 **`NVFP4`**（`14.59 GiB`，`128k` 峰值 `20.36 GiB`）与 **`GGUF Q4_K_M`**（`15.74 GiB`，`128k` 峰值 `21.46 GiB`），单张 32 GB GPU 轻松运行。
- **超轻 `4-Bit Index Cache`（`72 B/vec`）+ 无损 `BF16` 主 KV Cache**：两套量化引擎均使用完全一致的**未压缩 `BF16` 主注意力 KV Cache**（13 个全局层 `128k` 共 `1,664 MiB`），仅将 4-token 索引键压缩为 **`4.5-bit`（`72 B/vec`：`NVFP4` 用 `FP4`，`GGUF Q4_K_M` 用 `INT4`）**——`128k` 仅占 **`58.5 MiB`**（`1M` 仅占 `468 MiB`，相比 `BF16` 缩小 `3.56×`）。
- **线性 `O(N)` `1k–128k` Prefill 加速（全局 13 层提速 `2.66×–3.71×`）**：融合 Triton `Exact-Q 4×4 → P=16` 块稀疏 Prefill 在长达 `128k` 时仍保持平稳吞吐（`NVFP4` 达 `6,558–6,927 tok/s`，`GGUF Q4_K_M` 达 `3,102–3,161 tok/s`），将 `128k` 端到端首字延迟（TTFT）在 `NVFP4` 上从 `26.5 s` 降至 **`20.0 s`（`4k` 默认）/ `18.9 s`（`1k` 极限）**，在 `GGUF Q4_K_M` 上从 `48.8 s` 降至 **`42.3 s` / `41.5 s`**。
- **与 `BF16 Full Attention` 统计齐平 + 同权重 `Background Summary` 一键开关**：在推荐 **`4,096` 默认预算（`128k` 下 `32×` 压缩）**下，`NVFP4` 与 `GGUF Q4_K_M` 在 4 长度 `RULER`（`16k–128k`，`n=52`）均达 **`98.5%–99.4%`**，并在 `MLCR 94.4k`（`n=28`）、`MMMU Pro`（`n=60`）与 `ScreenSpot-Pro`（`n=48`）全部落在 `BF16 Full Attention` 的 `±1–1.5σ` 区间内。通过 `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` 可在同一权重下灵活权衡全局摘要平滑性（`ON`）与极限 **`1,024`（`1k`）**预算下的极致速度及精准局部定位（`OFF`）。

---

## 1. NoPE-Indexer 工作原理

![NoPE-Indexer 架构图](assets/nope_indexer_architecture.png)

- **彻底脱离 `k_proj` 瓶颈，直连完整 `6,656` 维隐状态**：`Muse-Glimmer-1.5-30B` 的 13 个全局 NoPE 层采用 `16:1` GQA（`32 Q : 2 KV`，`head_dim = 128`），原版 `k_proj` 仅保留 `256` 维。`NoPE-Indexer` 直接从层归一化后的完整 `6,656` 维隐状态投影出独立的纯 NoPE（`rope_theta = 0`）索引头（每组 `2 Q : 1 KV`，`d = 128`），完整保留词法与实体检索特征。
- **精确单 Token 查询 `Exact-Q 4×4 → P=16`（零查询均值稀释、零边界框假阳性）**：每个查询 Token 都用自身精确的 `q_t` 与 `4`-token 线性均值+单位 RMS 归一化子块键做内积（每个 `16`-token 物理页含 `4` 个子块），取 4 子块最大值作为页分数，并在 Prefill 阶段于打分*之后*按 `16`-token 查询瓦片做因果 **Tile-Max** 聚合，杜绝查询稀释与高熵干扰串假阳性。
- **`4-Bit Index Cache`（`FP4` / `INT4`）+ 可选 `Background Summary` Online-LSE 融合**：`4`-token 子块索引键以 `4.5-bit`（`72 B/vec`）存储，`128k` 下全模型 13 层仅需 `58.5 MiB`，而主注意力仍读取未压缩的 `BF16` 物理 KV 页。开启 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 时，未被选中的页面通过二进金字塔 `64 × 2^m` 粗摘要并经零重复计数 `Online-LSE` 融合；设为 `0` 时将 `100%` 预算分配给精确 `16`-token 页。

---

## 2. 4-Bit 量化基准测试与 1k–128k Prefill 速度

![NoPE-Indexer 4-Bit 量化核心基准图（含 ±1σ 误差棒）](assets/nope_indexer_quantized_hero.png)

**公平对比与缓存条件披露**：`NVFP4` 与 `GGUF Q4_K_M` 两套引擎均加载**完全相同的 `68.38 MiB` `FP8` `NoPE-Indexer` 权重**（`0` 步再训练、一致的 `FP32` 运行时计算）、**完全相同的未压缩 `BF16` 主注意力 KV Cache**（`128k` 下 `1,664 MiB`，外加 `78 MiB` 有界 `SWA-2048`）以及**完全相同的 `72 B/vec`（`128k` 下 `58.5 MiB`）`4-Bit Index Cache`**（`FP4` 对比 `INT4`）。上图中所有实测柱状图与曲线均标注 **`±1σ` 标准误（SE）误差棒**与真实样本量（`n=...`）。

- **`1k → 128k` Prefill 端到端耗时（TTFT，图 A）**：原版 Full Attention 的 13 个全局层耗时从 `1k` 的 `30.8 ms` 二次增长至 `128k` 的 `9,925 ms`（占 `NVFP4` 总 TTFT 的 `37.4%`）。`NoPE-Indexer` 在 `1k–4k` 零短文本开销，并在 `128k` 将全局 13 层注意力加速 **`2.66×–3.71×`（`NVFP4`：`26.5 s → 20.0 s` 默认 `4k` / `18.9 s` 极限 `1k`，端到端提速 `1.32×–1.40×`）**及 **`2.72×–3.63×`（`GGUF Q4_K_M`：`48.8 s → 42.3 s` / `41.5 s`，端到端提速 `1.15×–1.18×`）**，单张 32 GB GPU 峰值显存分别控制在 `20.36 GiB` 与 `21.46 GiB` 以内。
- **横向基准测试对比 `BF16 Full Attention` 参考线（图 B，含 `±1σ` SE）**：
  - **`MLCR 94.4k`（`n=28`，二项 `SE ≈ ±7.8%–8.5%`）**：`BF16 Full` `78.6 ± 7.8%`；`NVFP4 4k` **`75.0 ± 8.2%`**（`Full 71.4 ± 8.5%`）；`GGUF Q4_K_M 4k` **`71.4 ± 8.5%`**（`Full 71.4 ± 8.5%`）。
  - **`MMMU Pro`（`n=60`，二项 `SE ≈ ±5.8%–6.3%`）**：`BF16 Full` `61.7 ± 6.3%`；`NVFP4 4k` **`63.3 ± 6.2%`**（`Full 65.0 ± 6.2%`）；`GGUF Q4_K_M 4k` **`71.7 ± 5.8%`**（`Full 71.7 ± 5.8%`）。
  - **`ScreenSpot-Pro`（`n=48`，二项 `SE ≈ ±6.7%–7.0%`）**：`BF16 Full` `62.5 ± 7.0%`；`NVFP4 4k` **`64.6 ± 6.9%`**（`BG OFF 66.7 ± 6.8%`）；`GGUF Q4_K_M 4k` **`66.7 ± 6.8%`**（`BG OFF 68.8 ± 6.7%`）。
  - **`RULER 128k`（`n=13` 子任务，`±1σ` 子任务 SEM）**：`BF16 Full` `100.0%`；`NVFP4 4k` **`99.2 ± 0.8%`**；`GGUF Q4_K_M 4k` **`96.2 ± 3.9%`**（`BG OFF 100.0%`）；4 长度均值（`16k–128k`，`n=52`）分别为 **`99.0 ± 0.8%`**（`NVFP4 4k`）与 **`98.5 ± 1.1%`**（`GGUF Q4_K_M 4k`；`BG OFF 99.4 ± 0.6%`）。
  - **诚实的有限样本方差解读**：在 `MMMU Pro`（`n=60`）、`ScreenSpot-Pro`（`n=48`）和 `MLCR`（`n=28`）上，所有 4-bit 量化与 `NoPE-Indexer 4k` 得分均在 **`±1–1.5σ` 区间内**与 `BF16 Full Attention` 重叠（来源于有限样本二项抽样方差及贪心思维链分叉）。这证明了与 **`BF16 Full Attention` 统计上不可区分的齐平表现**，绝不意味着 4-bit 量化“超越 BF16 智能上限”。
- **`262,144` Token 留出 `32k` KL 精准分离量化物理特性（图 C2）**：在横跨 4 类任务的 `n=8` 条 `32k` 轨迹（`262,144` 个 Token 位置）上，`GGUF Q4_K_M` 相对 `BF16 Full` 的稠密量化底噪为 **`0.0556 ± 0.0290`**，比 `NVFP4`（**`0.1724 ± 0.1490`**）低 **`3.10×`**，且其内部稀疏路由 KL 在 `4k` / `1k` 分别仅为 **`0.0174` / `0.0538`**（比 `NVFP4` 的 `0.0425` / `0.0896` 低 `2.0×–5.2×`）。由于主 KV、索引缓存与索引器权重完全一致，这一差距准确反映了 **`W4A16 + Q6_K`** 平滑激活与 **`W4A4`** 4-bit MLP 动态激活量化之间的本质差异。
- **极限 `1k`（`1,024` 预算）下 `Background Summary ON` 与 `OFF` 权衡（图 D）**：在同一权重下切换 `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0`，**`ON`** 可将 `32k` 弥散长文档聚合 KL 在 `NVFP4` 上降低 **`-3.1%`（`0.1214` vs `0.1253`）**、在 `GGUF Q4_K_M` 上降低 **`-8.7%`（`0.0772` vs `0.0846`）**，并提升综合推理表现（`MMMU Pro @ 1k`：`NVFP4` `65.0%` vs `61.7%`，`GGUF Q4_K_M` `66.7%` vs `65.0%`）；而 **`OFF`** 将 `1,024` 预算 100% 投入精确 `16`-token 页，带来最高 `128k` 全局 13 层提速（**`3.71×`**）与更锐利的精准定位（`ScreenSpot-Pro @ 1k` 在两套骨干上均达 `64.6%` vs `60.4%`；`NVFP4` 4 长度 `RULER` 达 `93.7 ± 3.0%` vs `91.5 ± 3.5%`）。

---

## 3. 快速上手：一键多模态 vLLM Docker 部署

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

## 4. 一键 BF16 打包与 GGUF v3 导出

使用 [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) 即可零拷贝打包冻结 `BF16` 模型目录（附带独立 `model-sparse-indexer.safetensors` 分片，严格不修改原始权重目录），并流式导出标准 **`GGUF v3`** 二进制文件（含 `blk.{bid}.indexer.*` 权重与 `{arch}.attention.indexer.*` 元数据）：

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

- **GGUF 运行时说明**：上文所有 `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` 实测结果均运行在我们的按位精确 PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` 推理引擎（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）之上——由于 Meta 官方仅发布了 `BF16` 与 `NVFP4`，`Q4_K_M` 权重直接从只读官方 `BF16` 权重按 `llama.cpp` 规范实时量化构建，并配套上述通过往返校验的 `GGUF v3` 导出器；上游 `llama.cpp` C++ 尚未内置原生 `Muse-Glimmer-1.5` 架构支持。

---

## 5. 仓库结构与内置权重

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) 与 [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：内置 `68.38 MiB` `FP8` 打包 13 层 `NoPE-Indexer` 权重与 SHA-256 清单。
- `src/muse_sparse/`：`NoPE-Indexer` 核心包（`attention/nope_indexer.py`、`attention/background_summary.py`、`kv_cache/summary_quantization.py`、`runtime/nvfp4_model.py`、`runtime/q4_gguf_model.py`、`serving/vllm_plugin.py`、`serving/triton_nope_decode.py`、`export/merge_bf16_and_gguf.py`、`replay/train_nope_indexer.py`、`eval/nope_indexer_quantized_suite.py`）。
- `scripts/` 与 `docker/`：图表绘制脚本（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、`BF16 / GGUF v3` 导出 CLI（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、Docker 启动脚本（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）与 OpenAI API 验活脚本（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` 与 `results/`：完整定量基准与部署报告（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)、[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）及原始 JSON 指标（[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：CPU 友好的单元测试、vLLM/Docker 配置校验、发布卫生检查与多语言 README 校验（`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`）。
- *历史探索说明*：早期稀疏注意力原型与负结果研究已完整归档于 [`archive/README.md`](archive/README.md) 供参考。

---

## 6. 许可证

本项目采用 **MIT + NO CLAUDE License (MITNC-1.0)** 开源协议（`LicenseRef-MITNC-1.0`；协议规范见 [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)），完整条款见 [`LICENSE`](LICENSE)。Meta 官方 `Muse-Glimmer-1.5-30B` 基础权重保持严格只读，并继续遵循 Meta 上游模型许可协议。
