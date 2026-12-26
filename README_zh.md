# Muse-Glimmer-1.5-30B 稀疏注意力（`H-NSAR` 与 `Quest` 模式 + 一键 `vLLM` Docker 部署）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**

面向 Meta **`Muse-Glimmer-1.5-30B-NVFP4`** 的高效稀疏注意力推理运行时、**100% 自回放对齐流水线（Self-Replay Alignment）**、内置 `12.01 MiB` `BF16` `H-NSAR` 路由器权重（覆盖全部 **13 个全局 NoPE `32Q:2KV` 层**，共 `6,287,840` 参数），以及**默认开启完整视觉 + 文本多模态（`LANGUAGE_MODEL_ONLY=0`）的一键式 OpenAI 兼容 `vLLM` Docker 推理服务**。

- **Phase-3（`H-NSAR v3`）解耦纯 NoPE `4×4 → P=16` 页索引器、`cmp=ON/OFF` 与 `NVFP4` 摘要缓存消融、官方模型卡直测、`BF16 → GGUF v3` 导出与零样本 `NVFP4` / `GGUF Q4` 迁移报告**：[`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md)（[`results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json`](results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json)，[`results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](results/phase3_nvfp4_and_q4_transfer_benchmarks.json)）
- **Phase-2B 超低预算 RULER（`512–32k`）、6 组变体超参矩阵、13 层 SVD 谱分析与官方模型卡直测报告**：[`reports/phase2_ruler_tuning_and_modelcard_report.md`](reports/phase2_ruler_tuning_and_modelcard_report.md)（[`results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json`](results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json)）
- **多模态实测端到端对比与 `2k–256k` `FULL CUDAGraph` 流式速度报告**：[`reports/head_to_head_benchmarks.md`](reports/head_to_head_benchmarks.md)（[`results/head_to_head_benchmarks.json`](results/head_to_head_benchmarks.json)）
- **完整定量数据表与 19 项服务环境变量参考**：[`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md)
- **完整研究调研、消融实验与系统技术报告**：[`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md)
- **原始帕累托与 `1M` 扩展性基准数据**：[`results/t10_final_pareto_metrics.json`](results/t10_final_pareto_metrics.json)

---

## 核心亮点

- **精准混合稀疏（仅压缩 `13` 个全局 NoPE 层）**：完全保留全部 **39 个 `sliding_attention`（`window = 2048`，RoPE）** 局部滑动窗口层原样不变（任意上下文长度下均固定占用 `78.0 MiB` BF16 KV 显存），仅对 **13 个全局 NoPE 层（`rope_theta = 0`、`32Q:2KV` `16:1` GQA、`head_dim = 128`、`qk_norm = 3.87`、`output_gate_proj`）**（层号 `3, 7, 11, ..., 51`）实施稀疏路由与 KV 压缩。
- **一键多模态 `vLLM` OpenAI API 服务 + 零拷贝 Triton 预填充与融合 `FULL CUDAGraph` 稀疏解码（`docker compose up -d`，默认 `LANGUAGE_MODEL_ONLY=0`）**：通过 `vllm.general_plugins` 原生插件机制（`muse_sparse`）将**零拷贝 Triton 分页块稀疏 Flash-Prefill 与 `O(chunk)` 摘要流水线**（**`256k` 冷预填充首字延迟降至 `29.1–30.4 s`，比 `Full Attention NVFP4` 的 `67.7 s` 快 `2.23×–2.33×`**）与**全部 52 层（含全部 13 个全局 NoPE 稀疏层）整体捕获进 `vLLM V1` `FULL` CUDA 图**的 `<= 5` 融合 `Block64` 缓存活跃区间基数 Top-K Triton 算子相结合（`block_size = 16`，支持 `MXFP8` + `W4A16_NVFP4` 视觉编码器流式反量化至 `BF16` 以默认提供完整视觉 + 文本多模态推理，`2k` 短文零损耗达 **`65.2–65.8 tok/s`**，`256k` 单流稳定保持 **`60.7–63.1 tok/s`（比 `Full Attention NVFP4` 快 `+8.0%–12.3%`）**，批处理并发高达 **`434.6 tok/s`（`c=8`）** / **`248.9 tok/s`（`96k c=4`，领先 `+17.0%`）**），即刻提供 `/v1/chat/completions`、`/v1/completions`、`/v1/models` 与 `/health` 接口；如需纯文本模式可设置 `LANGUAGE_MODEL_ONLY=1`。
- **开箱即用的多模式服务架构**：
  1. **`H-NSAR v3`（`MUSE_SPARSE_MODE=hnsar_v3`，Phase-3 全场冠军——`100%` 冻结主干、零 LoRA）**：解耦纯 NoPE `4×4-Token → P=16` 页索引器 + 可选 Stage-2 自适应 `Online-LSE` 粗摘要 `cmp`（共 `67.76M` 参数，以逐行 `FP8_E4M3` 封装至 `68.38 MiB`：[`weights/hnsar_v3_nope_indexer_fp8.safetensors`](weights/hnsar_v3_nope_indexer_fp8.safetensors)），内置单位尺度 `NVFP4` 摘要缓存（`72 B/vec`，显存缩小 `3.56×`）及同权重 `cmp=ON` / `cmp=OFF` 无缝切换。在 `128k` RULER 上于 `4,096–32,768` 全程 **`100.0%`**（`@ 2k` 达 `98.5%`、`@ 1k` 达 `96.9%`、`@ 512` 达 `78.5%`，从 `B=1,024` 起 NIAH `100.0%`），留出集 `32k` Full-KL 较 Landmark-1 降低 **`1.9×–11.7×`**，**`MLCR (AA) @ 2,048`（`46.1×` 压缩，`cmp=OFF`）达 `75.00%`**、**`ScreenSpot-Pro @ 2k` 达 `66.67%`（`+4.17 pp` > Full BF16）**、**`MMMU Pro @ 8k` `61.66%`（`0.00 pp` 零漂移）→ `@ 2k` `65.00%` → `@ 1k` `68.33%`**，并支持一键 **`BF16 → GGUF v3`** 导出。
  2. **`H-NSAR`（`MUSE_SPARSE_MODE=hnsar`，轻量默认模式）**：学习式稀疏路由 + 粗粒度摘要融合模式，包含 `6,287,840` 个经自回放对齐的参数（仅占冻结 `30.5B` 主干参数的 `0.0206%`，以无 pickle 的 `BF16` Safetensors 格式内置于 [`weights/hnsar_stage3_routers_bf16.safetensors`](weights/hnsar_stage3_routers_bf16.safetensors)）。
  3. **`H-NSAR + Pure QK LoRA`（`MUSE_SPARSE_MODE=hnsar_lora`，Phase-2B Landmark-1）**：经 `100%` 自回放对齐的**纯 `QK-Only` LoRA（`r=32`，`v_proj/o_proj` `100%` 冻结）** + `H-NSAR` 路由器（总计 `13,636,064` 参数 / `26.03 MiB`，自动加载 [`weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors`](weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors) 与 [`weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors`](weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors)）。
  4. **`Quest-Calibrated`（`MUSE_SPARSE_MODE=quest_calibrated`）**：免路由网络的逐头校准 NoPE 门控加权 `Quest/LServe P=16` + `XAttention B=64` 模式（仅 `832` 个静态注意力头权重、`0` 层神经路由器；见 [`configs/calibrated_qhead_weights.json`](configs/calibrated_qhead_weights.json)），同时支持零参数免训练基线 **`Quest-Free`**（`MUSE_SPARSE_MODE=quest_free`）。

---

## 1. 架构概览与 `H-NSAR` 设计谱系

![架构概览](assets/architecture_overview.png)

- **39 个原样保留的局部层 + 13 个稀疏全局 NoPE 层**：`Muse-Glimmer-1.5-30B-NVFP4`（`30.5B` 参数，纯文本冻结权重显存占用 `14.59 GiB`）采用 `[Local, Local, Local, Global] × 13` 共 52 层解码器堆叠结构。基于 `262,144` 个自回放 token 的实证分析表明，这 13 个全局 NoPE 层将 `42.94%` 的注意力概率质量投向 `2,048` token 以外的长程上下文，且 `KV0` 与 `KV1` 呈现显著的功能分化（页面 Jaccard 仅 `0.507`），因此我们在每个全局层独立维护 `2 × B`（`16Q:1KV`）页表。
- **零短上下文开销（Zero Short-Context Tax）**：只要满足 `seq_len <= B_eff`，`muse_sparse` 将直接透传至 `vLLM` 原生 FlashAttention 内核执行，不引入任何稀疏路由开销。
- **统一 `P = 16` 分页 KV 与增量摘要**：全局 KV 页同时支持 `BF16`（`1,024 B/tok/layer`）与 QAT Unit-Scale `NVFP4`（`288 B/tok/layer`，物理显存缩小 `3.56×`）两种存储格式，并基于槽位映射（slot-mapped）以 `O(1)` 复杂度增量维护 `(k_min, k_max)`、`AttnGate` 与二进（dyadic）`cmp` 粗粒度摘要。

### 什么是 `H-NSAR`？（设计谱系与文献归属）

**`H-NSAR`（*Hybrid NoPE Sparse Attention Retrofit*，混合 NoPE 稀疏注意力改造框架）** 是本项目面向冻结的混合 `SWA + Global NoPE` 大模型设计的组合式工程架构，无需对主干模型进行全量重训。`H-NSAR` 并非宣称提出全新的独立注意力原语，而是系统性地复用了四项成熟的已发表稀疏注意力机制，并结合冻结 `Muse-Glimmer-1.5-30B` 主干特性引入了两项关键适配：

- **复用的成熟机制基础**：
  - **Quest / LServe**：在分页 KV 缓存上基于 `P = 16` 物理页的逐通道 `(k_min, k_max)` 包围盒上界评分机制。
  - **XAttention**：用于 Prefill 阶段的 `B = 64` 反对角跨步块重要性评分机制。
  - **SeerAttention-R**：后训练自蒸馏的 `AttnGate`（`d_g = 64`）学习式键摘要路由门控。
  - **NSA / InfLLM-v2**：将细粒度 token/页面选择分支（`slc`）与粗粒度块压缩摘要分支（`cmp`）结合的多分支分解结构（由于模型已原生具备 39 层专用 SWA-2048 局部窗口，此处省去了 NSA 的第三条滑动窗口分支）。
- **面向冻结主干的两项项目专属适配**：
  - **凸在线 LSE 互不相交分区合并（Convex Online-LSE Disjoint Partition Merging）**：在冻结主干上，预训练风格的独立 sigmoid 分支加权（`nsa_sigmoid`）会对已选中的 token 重复计数并导致 `o_proj` 前隐状态范数漂移；本项目以精确互不相交的 `Online-LSE` 对数配分合并取而代之（通过余集掩码 `n_rem = 0 -> -inf` 实现 `0` 重复计数，并辅以 `scale_rem` 视界余项长度外推稳定机制），在受控消融实验中将 13 层输出重建误差降低 `-11.1%` 至 `-38.9%`。
  - **基于 `output_gate_proj` 加权的 `16:1` 独立 KV 头 `16-Token` 子页路由（`P = 16`）**：利用冻结主干自带的 `o_proj` 前 sigmoid 门控幅值（与真实检索头相关性均值 `r = +0.672`，在第 51 层高达 `+0.940`）为每组 16 个查询头（Q-head）的 GQA 页面投票赋予权重，并分别为 `KV0` 与 `KV1` 独立选页；相较于 `64-token` 块级路由（`B = 64`），在 `8,192` 预算下将留出集前向 KL 散度降低了 `-62.7%`。

---

## 2. 可视化基准评测结果（多模态端到端对比、`16k → 2k` 帕累托前沿与 `64k → 1M` 扩展性）

### 2.1 多模态 `vLLM` 实测端到端精度与 `2k–256k` `FULL CUDAGraph` 流式吞吐速度

![多模态端到端基准精度与 2k–256k FULL CUDAGraph 流式速度对比](assets/head_to_head_benchmarks.png)

- **完整 `11/11` 端到端推理、指令与多模态对比无损（每配置 `1,699` 题，短上下文零损失）**：在完全相同的多模态 `vLLM` 服务上，**`H-NSAR @ 8,192`** 在 **`AIME 2025`（`93.33%` vs. `93.33%`，`30%` 触发 `>8k` 长思维链稀疏）** 上与 `Full Attention NVFP4` 完全打平，并在 **`GPQA Diamond`（`85.86%` vs. `83.33%`，`+2.53%`，物理 `95.35%`）**、**`IFEval`（`89.46%` vs. `88.35%`，`+1.11%`）**、**`>8k` 多图 VQA（`88.33%` vs. `86.67%`，`+1.66%`，平均 `14.7k` token、`100%` 激活稀疏路由）** 以及 **`OCRBench`（`85.00%` vs. `83.00%`，`+2.00%`）** 上领先，全部 7 个非 RULER 评测集平均高于 `Full Attention NVFP4` **`+0.61%`**（4 个短上下文评测集平均差值仅 `+0.03%`，实证短文零损耗）。
- **长上下文 `RULER 16k → 128k` 与 `16,384` 上限预算扩展（`100%` 激活稀疏路由）**：在 **`RULER 16k`（`97.69%` vs. `97.69%`，`+0.00%`）** 上与稠密基线完全持平。在更长视界（`32k / 64k / 128k`）上，**`H-NSAR @ 8,192`** 即便在 `128k`（`16×` 全局 KV 压缩）下仍在语义检索、多跳问答与变量追踪任务（`qa_1`、`qa_2`、`vt`、`fwe`、`niah_single_1`）保持 **`96%–100%`**（总分 `88.85% / 68.46% / 51.38%`）；而将活跃预算提升至 **`16,384` 上限（`H-NSAR @ 16,384`）** 后，`RULER 64k` 显著跃升 **`+10.58%`（达 `79.04%`，`10/13` 子任务 `>= 90%`）**，`RULER 128k` 跃升 **`+22.08%`（达 `73.46%`，`niah_single_1/2`、`vt`、`fwe`、`qa_1`、`qa_2` 均达 `100%`，`niah_multiquery` `97.5%`，`niah_multikey_1` `90%`）**，对照 `Full Attention NVFP4` 的 `99.23% / 96.15% / 95.23%`，剩余差距主要集中于对抗性高密度随机 UUID 干扰（`niah_multikey_2/3`）与全篇词频统计（`cwe`）。
- **实测 `vLLM` 冷预填充（提速 `2.23×–2.33×`）与 `FULL CUDAGraph` 稀疏解码（提速 `+8.0%–12.3%`）在 `64k → 256k` 全面超越 `Full Attention NVFP4`**：在单张 `32 GB` Blackwell GPU（`LANGUAGE_MODEL_ONLY=0`、`MAX_MODEL_LEN=266240`）上，零拷贝 Triton 分页块稀疏 Flash-Prefill 与 `O(chunk)` 摘要流水线在 `32k → 256k` 保持线性 `O(N)` **`8,580–8,968 tok/s`** 预填充吞吐，将 `256k` 冷首字延迟（TTFT）从 `Full Attention NVFP4` 的 `67.69 s` 大幅压缩至 **`29.06 s`（`H-NSAR @ 4,096`，快 `2.33×`）**、**`29.98 s`（`H-NSAR @ 8,192`，快 `2.26×`）** 与 **`30.37 s`（`Quest-Calibrated @ 2,048`，快 `2.23×`）**，从 `64k` 起所有档位均领先稠密基线。同时，`<= 5` 融合 `Block64` 缓存活跃区间基数 Top-K `FULL CUDAGraph` 解码彻底消除短文损耗（`2k` 达 **`65.2–65.8 tok/s`** vs. 稠密 `66.3 tok/s`），在 `256k c=1` 全部超越 `Full Attention NVFP4`（**`63.1` / `60.8` / `60.7` vs. `56.2 tok/s`，领先 `+8.0%–12.3%`**，较早期 eager 稀疏快 `3.3×`），并在批处理 `96k c=4` 达到 **`248.9` / `242.2` / `240.6` vs. `212.6 tok/s`（最高领先 `+17.0%`**，从 `32k` 起全部三种配置全面胜出）。
- **`SM120` `NVFP4` 后端审计与官方模型卡核查**：容器级内核基准证实全部 156 个 `W4A4` MLP 层已直接运行原生 `SM120` `FP4` TensorCore（`FlashInferCutlass`），而 `Marlin`（`W4A16` 注意力与 `lm_head`）在 `M=1` 解码上比 `FlashInferCuteDslW4A16` 快 `1.89×`（`5.26 ms` vs. `9.51 ms`，`cos = 1.000000`）。Meta 官方 `NVFP4` 模型卡直接照抄了 `BF16` 基准表（包含 `MMMU-Pro = 80.0%`）并披露约 `-1.3%` 的平均量化折损；完整 12 点 `2k → 256k` 速度表与后端审计见 [`reports/head_to_head_benchmarks.md`](reports/head_to_head_benchmarks.md)。

### 2.2 质量-稀疏度帕累托前沿（`16,384 → 8,192 → 4,096 → 2,048`）

![质量与稀疏度帕累托前沿](assets/pareto_quality_vs_budget.png)

- **近无损默认配置 `8,192`（`128k` 下 `16×` BF16 / `56.9×` NVFP4 KV 压缩）**：`H-NSAR` 实现了 **`0.0233`**（`BF16`）/ **`0.0281`**（`NVFP4`）的前向软截断（Softcapped）KL 散度——相比 `Quest-Free`（`0.0520`）**降低 `-55.2%`**——同时保持 **`96.81%`（`BF16`）/ `96.75%`（`NVFP4`）** 的下一 token Top-1 一致率（稠密参考基线为 `97.01%`）。
- **激进预算 `4,096`（`128k` 下 `32×` BF16 / `113.8×` NVFP4 KV 压缩）**：`H-NSAR` 仍保持 **`96.09%`（`BF16`）/ `96.03%`（`NVFP4`）** 的 Top-1 一致率、**`0.0487`** 的 `NVFP4` KL 散度，以及 **`100%` `8-needle` + `100%` `3-hop`** 精确检索准确率（`BF16`；`NVFP4` 为 `87.5%` / `100%`），而 `128k` 长度下每步仅读取 `14.6 MiB` 全局 KV（稠密 BF16 为 `1,664 MiB`）。
- **极限 `2,048` / `top 1%–2%` 拐点（`128k` 下 `64×` BF16 / `227.6×` NVFP4 KV 压缩）**：采用 `Quest-Calibrated`（`832` 个静态头权重 + `NVFP4` KV）在每步仅读取 `7.31 MiB` 全局 KV 的极端带宽约束下，达到 **`0.0788` KL**、**`94.86%` Top-1 一致率**，并取得 **`100%` `8-needle` 与 `100%` `3-hop`** 召回率。
- **完整定量帕累托数据表**：请参阅 [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) 第 1 节与 [`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md)。

### 2.3 长上下文 Prefill 加速与单张 32 GB GPU 的 `1M` Token 显存扩展

![长上下文加速与 1M 显存扩展](assets/scaling_speed_and_vram.png)

- **52 层 `256k` Prefill 首字延迟（TTFT）提速 `1.52×`（BF16 下 `1.53×`）**：`H-NSAR @ 4,096` 将端到端 52 层 `256k` TTFT 从 **`70.1 s` 降至 `46.0 s`**（`NVFP4` KV；`BF16` KV 为 `45.7 s`），`128k` TTFT 从 **`26.1 s` 降至 `22.6 s`（`1.15×`）**。
- **恒定 `O(1)` 尾部 `4k` 分块延迟（`256k` 下提速 `2.13×`）**：稠密 FlashAttention-2 在 `64k → 128k → 256k` 区间呈二次攀升（每 `4k` 分块 `784 ms → 1,086 ms → 1,659 ms`），而 `H-NSAR @ 4,096` 将 52 层尾部分块延迟稳定控制在 **`733 ms → 763 ms → 778 ms`**。
- **单张 32 GB GPU 仅用 `19.97 GiB` 显存实测承载 `1,048,576`（`1M`）Token**：在完整加载 52 层 `30.5B` 主干权重的同时，为全部 13 个全局 `NVFP4` 分页 KV 会话分配 `1,048,576` token 上下文，常驻显存仅 **`19.97 GiB`（解码峰值 `20.53 GiB`）**——距离 `32.0 GiB` 单卡上限仍有 **`12.0 GiB` 充裕余量**，并将全局 KV 访存流量压缩 **`910×`（`4,096`）至 `1,820×`（`2,048`）**（`Quest-Calibrated @ 2,048` 的 13 层 `CUDAGraph` 解码耗时仅 `2.43 ms`，比稠密 `NVFP4` 快 `1.32×`！）。
- **完整扩展性与延迟数据表（`32k → 1M`）**：请参阅 [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) 第 2 节。

### 2.4 Phase-2B 超低预算 RULER（`512 → 32k`）、13 层 SVD 奇异值谱与官方模型卡直测

![Phase-2B 超低预算 RULER、13 层 LoRA SVD 谱与官方模型卡直测对比](assets/phase2_ruler_2k_32k_and_modelcard.png)

- **`Pure QK-Only LoRA (r=32)` 全面领跑 `128k` 外推与超低预算（`512 → 32,768`）**：基于 `157 万` token `100%` 原生 `BF16` 自回放轨迹（`16k–64k`，零外部训练语料）与超低预算课程（`8k → 1k`）联合微调，冠军模型 **`phase2b_pure_qk_r32_ultralow`** 取得全变体最高 4 视界 `@ 8,192` 均值（**`89.91%`：`100% / 100% / 81.5% / 78.1%`**）及极限 `@ 1,024` 均值（**`42.89%`** vs. 基线 `H-NSAR` `30.48%`，且 `32k @ 1k` KL 最低达 `0.0755`），并在 `128k` RULER `2k → 32k` 全档位严格领先（**`55.4% / 61.9% / 78.1% / 88.9% / 100.0%`**，领先基线 `+6.5` 至 `+16.9 pp`）。
- **冻结 `v_proj / o_proj` 胜过非对称 `QK32+VO4` 及 `r=32` 谱能量饱和规律**：同随机种子对照消融表明，彻底冻结 `v_proj/o_proj` 将全部梯度聚焦于纯 `Q/K` 寻址锐化，在 `128k @ 8k` 上领先 `Asym QK32+VO4` 达 `+10.4 pp`。13 层 SVD 谱分析证实稳定秩在 `r=24–32` 趋于饱和（`k_proj: 2.94 → 3.25 → 3.27`，`q_proj: 2.16 → 2.08 → 2.10`），幂律衰减（`p ≈ 0.69–0.74`）下 `r=32` 已捕获全秩 `k_proj` 约 `87.2%` 的谱能量。
- **官方 `Muse Glimmer 1.5` 模型卡长上下文与完整多模态直测（完整保留 `1.8B ViT-G/14` 视觉塔）**：
  - **`MLCR (AA)`（平均 `94.4k` 输入 token，官方卡 `23.3%`）**：`Full Attention BF16` `78.57%`，冠军模型在 **`@ 8,192`（`11.5×` 压缩）** 达 **`67.86%`（`86.4%` 保留率）**，进一步压缩至 **`@ 4,096`（`23.0×`）仍保持 `67.86%` 零额外下跌**。
  - **`ScreenSpot-Pro (Original)`（`4.3k` 视觉+文本 token，官方卡 `72.6%`）**：**`@ 8,192`（`62.50%` vs. `Full 62.50%`）** 完全无损；在 **`100%` 激活视觉剪枝的 `@ 2,048` 达 `64.58%`（反超 Full Attention `+2.08 pp`）**。
  - **`MMMU Pro`（全部 `30/30` 学科 `standard_10` + `vision`，官方卡 `80.0%`）**：`Full Attention BF16` `61.66%`，冠军模型 `@ 8,192` 为 `58.34%`（`vision` `60.0%` 完全持平），在 **`@ 2,048` 达 `63.34%`（反超 Full Attention `+1.68 pp`，`vision` 跃升至 `66.67%`）**。
  - **`Chartography (Original)`（公开集，无 Python 工具，官方卡 `29.8%`）**：`Full`、`@ 8,192`、`@ 2,048` 均完全持平（`0/2`）。
- **完整 6 变体超参矩阵、SVD 谱数据与模型卡分项表**：详见 [`reports/phase2_ruler_tuning_and_modelcard_report.md`](reports/phase2_ruler_tuning_and_modelcard_report.md) 与 [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) 第 5 节。

### 2.5 Phase-3（`H-NSAR v3`）解耦纯 NoPE `4×4 → P=16` 页索引器、`cmp=ON/OFF` 与 `NVFP4` 消融、官方模型卡直测及 `BF16 → GGUF v3` 导出

![Phase-3 解耦纯 NoPE 索引器、cmp/NVFP4 消融与官方模型卡直测对比](assets/phase3_indexer_cmp_ablation_and_modelcard.png)

- **`100%` 冻结主干实现 `16k–128k` RULER 近无损（从 `B=1,024` 起 NIAH 全程 `100.0%`）**：仅用 `197 万` token 原生 `BF16` 自回放轨迹（`16k–128k`，零外部数据、零 LoRA）并行训练 13 层解耦纯 NoPE `4×4 → P=16` 页索引器（`Exact-Q Tile-Max` 单 token 精确查询瓦片极大值 + `4`-token 子块均值键），彻底消除 Phase-2B 四大检索盲区，将 **`128k` RULER** 较 Landmark-1 大幅拉升 **`+69.2 pp`（`@ 512`：`78.5%` vs. `9.2%`）**、**`+61.1 pp`（`@ 1,024`：`96.9%` `cmp=OFF` / `94.6%` `cmp=ON` vs. `35.8%`）**、**`+43.1 pp`（`@ 2,048`：`98.5%` `NVFP4` / `96.9%` `BF16` vs. `55.4%`）**，并在 **`4,096–32,768` 全程 `100.0%`**（4 视界均值：**`87.3% @ 512`、`98.1% @ 1k`、`98.3% @ 2k`、`99.5% @ 4k`、`99.9% @ 8k`、`100.0% @ 16k–32k`**），同时在严格留出集 `32k` 5 档 Full-KL 上较 Landmark-1 降低 **`1.9×–11.7×`**（`0.0019–0.0435` vs. `0.0220–0.0816`）。
- **同权重 `cmp=ON` vs. `cmp=OFF` 消融与单位尺度 `NVFP4` 摘要缓存（显存缩小 `3.56×`）**：
  - **`cmp=OFF`（纯 GGUF 就绪索引器，非锚点预算 `100%` 分配给精确 `P=16` 页）**：领跑极低 `B=1,024` 4 视界 RULER（`98.1%` vs. `97.5%`），取得最佳稀疏 **`MLCR (AA)` 成绩（`@ 2,048` `46.1×` 压缩达 `75.00%`，领先 Landmark-1 `+7.14 pp`，距 Full BF16 仅差 1 题）**，在 `ScreenSpot-Pro` 与 `cmp=ON` 完全打平（`66.67% @ 2k`、`62.50% @ 1k`），推理快 `~7–8%` 且原生适配 GGUF v3。
  - **`cmp=ON`（Stage-2 自适应 `Online-LSE` 粗摘要）**：在留出集 `32k` 上将弥散长文档聚合 KL 降低 **`-5.6%` 至 `-27.5%`**，稳定 `128k` `cwe`（`4k–8k` 达 `100.0%`），并在 **`MMMU Pro @ 1,024`（`95%` 激活稀疏）** 上较 `cmp=OFF` 额外提升 **`+4.99 pp`**（**`68.33%`** vs. `63.34%`，`vision` 高达 `73.33%`）。
  - **单位尺度 `NVFP4` 摘要缓存（`72 B/vec`）与 `68.38 MiB` 内置 FP8 权重包**：将 13 层索引器缓存缩小 **`3.56×`**（`128k` 下 `208.0 MiB → 58.5 MiB`、`1M` 下 `1.625 GiB → 0.457 GiB`），`32k` Full-KL 差值 `< 0.0006`，在 RULER `2,048`（`98.3%`）、`MLCR @ 4k`（`71.43%`）与 `ScreenSpot-Pro @ 2k`（`66.67%`）均 `0.00 pp` 持平；内置 `68.38 MiB` FP8 权重 + `NVFP4` 缓存在 `128k` 取得 **`98.46% @ 2,048`** 与 **`99.23% @ 8,192`**。
- **官方 `Muse Glimmer 1.5` 模型卡直测（`1.8B ViT-G/14` 完整保留）与 30B `BF16 → GGUF v3` 实测验证**：`100%` 冻结主干与视觉塔保证 **`MMMU Pro @ 8,192` 精确 `0.00 pp` 零漂移（`61.66%` vs. `Full BF16 61.66%`）**，并在激活稀疏时攀升至 **`65.00% @ 2,048`（`+3.34 pp`）** 与 **`68.33% @ 1,024`（`+6.67 pp`，`vision 73.33%`）**；**`ScreenSpot-Pro`** 在 `@ 2,048` 全三模式均达 **`66.67%`（`+4.17 pp` > Full BF16）**、在 `@ 1,024` 达 **`62.50%`**（完全持平 Full BF16）。30B `BF16` 融合前向实测验证 **`0.0` `max_abs_logit_diff`（`100.0%` Top-1 一致）**，并实测产出 `127.4 MiB` 独立 `F16` GGUF v3（`65/65` 张量）与 `27.69 GiB` 完整 30B `Q8_0` + `F16` 索引器 GGUF v3（`692` 张量）。完整数据表见 [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) 与 [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) 第 6 节。

### 2.6 跨量化零样本迁移实测（`BF16 → 原生 NVFP4` 与 `GGUF Q4_K_M + Q4_0` 摘要缓存）

![Phase-3 解耦纯 NoPE 索引器在原生 NVFP4 与 GGUF Q4 主干上的零样本跨量化迁移实测](assets/phase3_nvfp4_and_q4_transfer.png)

- **单卡 `32.6 GiB` RTX 5090 同权重零微调（`0` 步再训练）直接挂载双 4-bit 主干**：双 4-bit 主干均加载 **100% 相同的 `68.38 MiB` FP8 打包 Phase-3 索引器文件**（`weights/hnsar_v3_nope_indexer_fp8.safetensors`，解包后 `FP32` 计算精度完全一致），零样本挂载至 **官方 Meta 原生 `Muse-Glimmer-1.5-30B-NVFP4`**（`14.59 GiB`，`W4A4` MLP + `W4A16` 注意力与输出头，`72 B/vec` `nvfp4` 摘要缓存）以及 **我们基于官方 Meta `BF16` 权重内存按 `llama.cpp` 规范自建的 `GGUF Q4_K_M`**（因 Meta 仅官方发布 `BF16` 与 `NVFP4`，`15.74 GiB`，`340 Q4_K + 78 Q6_K`，FP32 归一化，真 **`72 B/vec` `GGML Q4_0`** 摘要缓存），配合 39 层有界 `SWA-2048` KV 淘汰（`2,047` token，`128k` 下总 SWA KV 仅 `77.96 MiB`），全程峰值显存严格 **`<= 20.66 GiB`**（`NVFP4` `19.57 GiB`、`GGUF Q4` `20.66 GiB`）。
- **双 4-bit 生态 `16k–128k` RULER 近无损迁移（两款 Full Attention 稠密基线均为 `100.00%`）**：
  - **原生 `NVFP4 + Phase-3`**：**`cmp=ON`** 在 `B=8,192` 取得 **`100.00%`** 4 视界均值（`16k/32k/64k/128k` 全满分），`B=2,048` 达 **`96.92%`（`128k @ 2k` 高达 `99.23%`，NIAH `100.0%`）**，`B=1,024` 达 **`91.54%`**；**`cmp=OFF`** 在 `B=1,024` 取得 **`93.65%`** 4 视界均值（精确持平 `BF16 NVFP4` 基线，`64k @ 1k` `96.15%`），`B=8,192` 达 **`99.81%`**。
  - **`GGUF Q4_K_M + Phase-3`（`GGML Q4_0` `72 B/vec` 摘要）**：纯 GGUF 模式 **`cmp=OFF`** 在 `B=8,192` 达 **`99.62%`** 4 视界均值，`B=2,048` 达 **`95.58%`（`128k` `96.15%`，NIAH `100.0%`）**，`B=1,024` 达 **`92.69%`**；**`cmp=ON`** 将 4 视界 `@ 2,048` 拉升至 **`98.08%`**，并在 **`128k @ 2,048`（`98.46%`，NIAH `100.0%`）** 与 `BF16` 精确打平。
- **量化基底误差 vs. 稀疏路由 KL（`32k` 留出集，`n=8`，4 类任务）**：平滑 `BF16` 激活的 `W4A16` **`GGUF Q4_K_M`** 稠密量化基底 KL 较 `W4A4` `NVFP4` 低 **`3.10×`**（`0.0556` vs. `0.1725`），主干内稀疏路由 KL 紧贴 `BF16`（**`16k: 0.0056`、`8k: 0.0088`、`1k: 0.0538`**，较 `W4A4` `NVFP4` 激活阶跃扰动下界 `0.0291–0.0896` 低 **`2.0×–5.2×`**）；即便在 **`32×` 极致压缩（`B=1,024`）** 下，`GGUF Q4 + Phase-3` 端到端 KL（`0.1019`）仍比 **稠密 `Full Attention NVFP4`（`0.1725`）低 `1.69×`**。完整数据表见 [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) 第 6 节与 [`results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](results/phase3_nvfp4_and_q4_transfer_benchmarks.json)。

---

## 3. 快速开始：一键 `vLLM` Docker 推理部署

### 环境要求

- Linux 主机，已安装 Docker（`>= 24.0`）、Docker Compose v2 以及 NVIDIA Container Toolkit（支持 `--gpus all`）。
- 单张 **32 GB+ NVIDIA GPU**（推荐使用 Blackwell `sm_120` 架构以启用原生 `W4A4` / `W4A16` `NVFP4` TensorCore 加速）。
- 本地只读 **`Muse-Glimmer-1.5-30B-NVFP4`** 权重目录（5 个 safetensors 分片，约 17.4 GB；容器内以严格只读 `:ro` 模式挂载至 `/models/Muse-Glimmer-1.5-30B-NVFP4`）。

### 一键启动

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

也可使用便捷 CLI 封装脚本：

```bash
# 按需构建镜像并在后台启动 OpenAI 兼容服务（默认监听 8000 端口）：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 ./scripts/run_vllm_docker.sh up

# 实时查看启动日志与全局 NoPE 层稀疏遥测信息：
./scripts/run_vllm_docker.sh logs

# 自动执行 /health、/v1/models、/v1/chat/completions、>2.5k-token 大海捞针及视觉+文本多模态校验：
./scripts/run_vllm_docker.sh verify

# 停止并清理容器：
./scripts/run_vllm_docker.sh down
```

此外，也可以将 [`.env.example`](.env.example) 复制为 `.env`，填入 `MODEL_PATH` 后直接运行 `docker compose up -d`。

---

## 4. 服务预设与配置参数

可通过命令行环境变量或 `.env` 文件切换任意预设（全部 19 个环境变量的完整说明见 [`reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference`](reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference)）：

- **预设 A — Phase-3（`H-NSAR v3`）解耦纯 NoPE 索引器 + `NVFP4` 摘要缓存（推荐最强 `16k–128k` 精度与零漂移多模态）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar_v3 \
  MUSE_SPARSE_BUDGET=4096 \
  MUSE_SPARSE_ENABLE_CMP=1 \
  MUSE_SPARSE_SUMMARY_KV_MODE=nvfp4 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
  *（将 `MUSE_SPARSE_ENABLE_CMP=0` 即可切换为纯 GGUF 就绪 `100%`-`slc` 索引器模式——`MLCR @ 2,048` 达 `75.0%`、4 视界 RULER `@ 1,024` 达 `98.1%`。）*
- **预设 B — 轻量近无损通用对话与多文件推理（默认 `8,192`）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar \
  MUSE_SPARSE_BUDGET=8192 \
  MAX_MODEL_LEN=65536 \
  docker compose up -d
  ```
- **预设 C — Phase-2B Landmark-1 纯 `QK-Only` LoRA（`r=32`）+ `H-NSAR` 一键部署（共 `26.03 MiB`）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar_lora \
  MUSE_SPARSE_BUDGET=8192 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
- **预设 D — 极限带宽拐点模式（`2,048` 或 `top_1pct`，免路由网络 `Quest-Calibrated`）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=quest_calibrated \
  MUSE_SPARSE_BUDGET=2048 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
- **预设 E — 未修改原生稠密 `vLLM` 基线（A/B 对比开关）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_ENABLE=0 \
  docker compose up -d
  ```

核心控制项：`MUSE_SPARSE_MODE`（`hnsar`、`hnsar_v3`、`hnsar_lora`、`quest_calibrated`、`quest_free`）、`MUSE_SPARSE_BUDGET`（`16384`、`8192`、`4096`、`2048`、`1024`、`512`、`top_2pct`、`top_1pct`）、`MUSE_SPARSE_ENABLE_CMP`（`hnsar_v3` 的 `1`/`0` 粗摘要开关）、`MUSE_SPARSE_SUMMARY_KV_MODE`（`nvfp4`、`fp8_e4m3`、`bfloat16`）、`MUSE_SPARSE_ENABLE`（`1` 或 `0`）、`MUSE_SPARSE_LORA_PATH`（`hnsar_lora` 模式自动加载内置权重）、`LANGUAGE_MODEL_ONLY`（默认 `0` 开启完整视觉 + 文本多模态服务；设为 `1` 可切换纯文本模式）、`LIMIT_MM_PER_PROMPT`（默认 `{"image":8,"video":0}`）、`MAX_MODEL_LEN`（默认 `65536`）、`GPU_MEMORY_UTILIZATION`（默认 `0.88`）及 `PORT`（默认 `8000`）。完整环境变量规范请参阅 [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md)。

---

## 5. 调用 OpenAI 兼容 API

### `curl`

```bash
curl -fsS http://localhost:8000/health
curl -s http://localhost:8000/v1/models | python3 -m json.tool

curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b-sparse",
    "messages": [
      {"role": "user", "content": "请解释为什么混合 SWA + NoPE 架构能显著受益于逐 KV 头独立稀疏页面路由。"}
    ],
    "temperature": 0.2,
    "max_tokens": 256
  }' | python3 -m json.tool
```

### Python（`openai` SDK）

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="muse-glimmer-1.5-30b-sparse",
    messages=[
        {"role": "system", "content": "你是一位精炼严谨的系统工程助手。"},
        {"role": "user", "content": "请总结 Online-LSE 互不相交分区合并是如何避免已选 token 被重复计数的。"},
    ],
    temperature=0.0,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### 自动化 API、长上下文大海捞针与多模态视觉校验

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

---

## 6. 独立 Python 调用与研究复现

### 在 PyTorch 中加载内置 `H-NSAR` 路由器

```python
from muse_sparse.attention import DEFAULT_BUNDLED_HNSAR_SAFETENSORS
from muse_sparse.replay import load_hnsar_router_checkpoint

cores, metadata = load_hnsar_router_checkpoint(
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    config_overrides={"budget_cap": 8192},
    device="cuda",
)
print(metadata["num_parameters"], metadata["fusion_mode"])  # 6287840 online_lse
```

### 一键完整 `BF16` 融合与 `GGUF v3` / `llama-quantize` 导出

```bash
# 1. 生成干净的 BF16 HF 目录及伴随文件 `model-sparse-indexer.safetensors`（基础权重 100% 只读）：
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/hnsar_v3_nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16

# 2. 导出独立 F16 GGUF v3 索引器（127.4 MiB）或完整 30B 融合 GGUF v3（27.69 GiB Q8_0 + F16 索引器）：
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16 \
  --out-type q8_0 --indexer-type f16 --top-k 4096 \
  --output-gguf ./exports/muse_glimmer_1_5_30b_hnsar_v3_q8_0.gguf

# 3. 使用 llama.cpp 量化并锁定全部 65 个索引器张量为 F16：
llama-quantize --leave-output-tensor --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_bf16.gguf \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_Q4_K_M.gguf Q4_K_M
```

### 运行单元测试、Docker 资产与公开发布合规检查（`< 30 s`，`<= 2.0 GiB` 显存，严格只读）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```

### 重新生成 README 可视化图表与复现完整自回放基准

```bash
# 直接基于 results/t10_final_pareto_metrics.json 重新生成 assets/*.png 图表：
python3 scripts/generate_readme_charts.py

# 完整自回放对齐（轨迹生成、路由预热、粗粒度摘要融合与端到端 Logit 蒸馏）及帕累托评测套件：
export MUSE_NVFP4_MODEL_PATH="/models/Muse-Glimmer-1.5-30B-NVFP4"
export MUSE_BF16_MODEL_PATH="/models/Muse-Glimmer-1.5-30B"
export MUSE_SPARSE_CACHE_DIR="./shared_cache"

PYTHONPATH=src python3 -m muse_sparse.eval.benchmark_pareto_suite --verify-readonly-only
PYTHONPATH=src python3 -m muse_sparse.replay.generate_trajectories
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage12_hnsar
PYTHONPATH=src python3 -m muse_sparse.replay.train_stage3_e2e_gkd
PYTHONPATH=src python3 -m muse_sparse.eval.benchmark_pareto_suite
```

---

## 7. 仓库目录结构

```text
├── Dockerfile                             # 基于 vllm/vllm-openai:nightly 构建，集成 muse_sparse 插件
├── docker-compose.yml                     # 一键 GPU OpenAI API 部署配置（严格 :ro 只读模型挂载）
├── .env.example                           # Docker Compose 环境变量配置模板
├── assets/                                # 高分辨率架构图、端到端对比与流式速度图、帕累托图与 1M 扩展性图表
├── scripts/
│   ├── export_merged_bf16_and_gguf.py     # 一键 BF16 融合与 llama.cpp GGUF v3 导出及校验工具
│   ├── generate_readme_charts.py          # 基于 results/*.json 的可复现图表生成脚本
│   ├── plot_phase3_indexer_and_cmp_ablation.py # Phase-3 RULER/cmp/NVFP4/模型卡 4 联图生成脚本
│   ├── run_head_to_head_benchmarks.py     # 可断点续跑的 11 项端到端精度（含 RULER 16k–128k）与 2k–256k 流式速度评测脚本
│   ├── run_vllm_docker.sh                 # 便捷管理脚本（up / build / down / logs / status / verify）
│   └── verify_openai_api.py               # 零外部依赖的 /health、/v1/models、对话、大海捞针与多模态校验脚本
├── weights/
│   ├── hnsar_v3_nope_indexer_fp8.safetensors                # Phase-3 冠军 68.38 MiB FP8 封装纯 NoPE 索引器 + cmp（67.76M 参数）
│   ├── phase3_nope_indexer_manifest.json                    # Phase-3 SHA-256 校验和与自回放课程清单
│   ├── hnsar_stage3_routers_bf16.safetensors                # 内置 12.01 MiB BF16 H-NSAR 路由器权重（6.29M 参数）
│   ├── hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors   # Phase-2B Landmark-1 BF16 H-NSAR 路由器（6.29M 参数）
│   ├── global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors # Phase-2B 纯 QK-Only LoRA r=32（7.35M 参数）
│   ├── phase2b_joint_manifest.json                          # Phase-2B SHA-256 校验和与超参数清单
│   └── router_manifest.json                                 # Phase-1 路由器校验和与超参数清单
├── configs/
│   ├── calibrated_qhead_weights.json      # 832 个自回放校准的 Quest-Calibrated Q 头权重与偏置
│   └── selected_architecture_spec.json    # 完整 H-NSAR 与 Quest-Calibrated 架构规格定义
├── src/muse_sparse/                       # vLLM V1 分页插件、多模态视觉反量化、H-NSAR v3/v1 与 Quest 算子
├── results/                               # Phase-3、Phase-2B、端到端基准、帕累托与扩展性 JSON 产物
├── reports/
│   ├── phase3_decoupled_nope_indexer_and_cmp_ablation_report.md # Phase-3 纯 NoPE 索引器、cmp/NVFP4 消融、模型卡与 GGUF 报告
│   ├── phase2_ruler_tuning_and_modelcard_report.md # Phase-2B 512-32k RULER、6 变体矩阵、SVD 与模型卡直测报告
│   ├── head_to_head_benchmarks.md         # 多模态 11 项端到端精度与 2k–256k FULL CUDAGraph 流式速度实测报告
│   ├── benchmarks_and_configuration.md    # 完整数值帕累托/扩展性/Phase-2B/Phase-3 数据表与环境变量规范
│   └── final_sparse_attention_report.md   # 完整文献调研、消融实验与系统研究报告
└── tests/                                 # 只读单元测试、数值一致性、Docker 资产与零泄露发布检查
```

---

## 许可证

本项目基于 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) 发布（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`；详见 [`https://github.com/LUOXIAO92/mitnc`](https://github.com/LUOXIAO92/mitnc)）。底层 `Muse-Glimmer-1.5-30B` 基础模型权重仍受其上游原始模型许可证约束。
