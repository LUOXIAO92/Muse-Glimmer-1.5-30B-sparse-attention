# Muse-Glimmer-1.5-30B 稀疏注意力（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** 是面向 Meta **`Muse-Glimmer-1.5-30B`** 的即插即用稀疏注意力引擎，集成了融合 Triton Prefill/Decode 算子、一键多模态 `vLLM` Docker 服务以及 `BF16 / GGUF v3` 导出工具。它仅对 **13 个全局 NoPE 层**执行稀疏页检索，同时保持 **`30.5B` 语言骨干与 `1.8B ViT-G/14` 视觉编码器 100% 冻结**（无需 LoRA、零短文本漂移），并可在单张 32 GB GPU 上以 **零微调**（`0` 步再训练）直接迁移至 **4-bit `NVFP4` 与 `GGUF Q4_K_M`** 量化骨干。

- **完整 `1k–256k` 端到端速度、`39-SWA` 层拆解与量化基准报告（含 `±1σ` 标准误）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（原始数据：[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **完整部署配置与 `BF16 / GGUF v3` 导出文档**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## 核心亮点

- **100% 冻结骨干与零短文本漂移**：保持全部 **39 个局部滑动窗口层**（`SWA-2048`，固定 `78 MiB` KV）与 **`1.8B ViT-G/14` 视觉编码器**完全不动，仅针对 **13 个全局 NoPE 层**（`[3, 7, 11, ..., 51]`）进行稀疏路由；当 `seq_len <= budget` 时自动直通原版 Full Attention，实现零精度漂移。
- **单一 `68.38 MiB` `FP8` 索引器零微调通吃 `BF16` / `NVFP4` / `GGUF Q4_K_M`**：内置 [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors)（`67.76M` 参数，运行时解压为 `FP32` 计算），无需任何再训练即可直接加载至官方 **`NVFP4`**（`14.59 GiB`，`128k` 峰值 `20.36 GiB`；单卡 32 GB 支撑 `256k` 生产 `vLLM` 服务）与 **`GGUF Q4_K_M`**（`15.74 GiB`，静态零拷贝 KV + 52 层 `CUDAGraph` 在 **`256k` 峰值仅 `21.66 GiB`**）。
- **超轻 `4-Bit Index Cache`（`72 B/vec`）+ 无损 `BF16` 主 KV Cache**：两套量化引擎均使用完全一致的**未压缩 `BF16` 主注意力 KV Cache**（13 个全局层 `128k` 共 `1,664 MiB`、`256k` 共 `3,328 MiB`），仅将 4-token 索引键压缩为 **`4.5-bit`（`72 B/vec`：`NVFP4` 用 `FP4`，`GGUF Q4_K_M` 用 `INT4`）**——`128k` 仅占 **`58.5 MiB`**（`256k` 仅 `117.0 MiB`，`1M` 仅 `468 MiB`，相比 `BF16` 缩小 `3.56×`）。
- **全线性 `1k–256k` 端到端 `TTFT`、`Prefilling` 与 `CUDAGraph Decode TPS` 全面提速**：
  - **生产级 `vLLM V1 + FULL CUDAGraph`（`NVFP4`，`1k–256k`）**：将 `256k` 端到端 TTFT 从 `65.9 s` 降至 **`33.8 s`（`4k` 默认，`1.95×`）/ `30.9 s`（`4k BG OFF`，`2.13×`）/ `29.9 s`（`1k BG OFF`，`2.20×`）**，彻底消除 Full Attention 预填充吞吐 `-64.6%` 的塌陷（`11.2k → 3.98k tok/s`），稳守 **`7.77k–8.76k tok/s`** 平稳平台，并将 `256k` 解码 TPS 从 `58.3` 提升至 **`63.8–64.8 tok/s`（`+9.4%..+11.1%`）**（并发 `64k c=4` 达 `247.4 vs 234.4 tok/s`，`+5.5%`；`128k c=2` 达 `125.8 vs 118.1 tok/s`，`+6.5%`）。
  - **`GGUF Q4_K_M` 静态 KV + 52 层 `CUDAGraph`（`1k–256k`，峰值 `21.66 GiB`）**：将 `256k` 端到端 TTFT 从 `107.2 s` 降至 **`79.5 s`（`4k` 默认，`1.35×`）/ `78.9 s`（`4k BG OFF`，`1.36×`）/ `77.8 s`（`1k BG OFF`，`1.38×`）**，预填充保持 **`3.30k–3.37k tok/s`** 线性平台（对比 Full 下降 `-31.5%` 至 `2.44k tok/s`），并将 `256k` CUDAGraph 解码 TPS 从 `49.1` 提升至 **`51.8–52.2 tok/s`（`+5.5%..+6.3%`）**。
- **`39` 层 `SWA-2048` vs `13` 层全局注意力 vs `52` 层稠密 MLP 三路拆解实证**：全部 **39 个局部 `SWA-2048` 层**严格按线性 `O(N)` 增长（`86.7 ms → 5.68 s`），而仅 **13 个全局 Full Attention 层**就在 `64k` 追平全部 39 个 SWA 层（各 `2.83 s`，占比 `26.8%`），并在 `128k` 反超为全模型第一大瓶颈（`9.95 s`，占 `NVFP4` 总 TTFT 的 **`39.2%`**）。`NoPE-Indexer` 将这 13 个全局层压缩 **`2.63×–3.63×`（`NVFP4`）/ `2.69×–3.57×`（`GGUF Q4_K_M`）**，重新拉回 `39-SWA` 之下（`2.74–3.79 s`）。
- **一键零反量化融合任意社区预量化 GGUF**（`inject-gguf`，无需 `61 GB` `BF16`）：由于 `NoPE-Indexer` 保持 `30.5B` 骨干 100% 冻结，`inject-gguf` 可将 13 层索引器直接按字节流式注入任意社区量化单文件或分片 `*-00001-of-0000N.gguf` 模型（如 `GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`）——**100% 按位无损保留原始量化块**（零反量化、零重算量化，默认 `f16` 仅增 `+127.4 MiB`，`--indexer-type q8_0` 仅增 `+67.7 MiB`）。
- **与 `BF16 Full Attention` 统计齐平 + 同权重 `Background Summary` 一键开关**：在推荐 **`4,096` 默认预算**（`128k` 下 `32×` 压缩）下，`NVFP4` 与 `GGUF Q4_K_M` 在 4 长度 `RULER`（`16k–128k`，`n=52`）均达 **`98.5%–99.4%`**，并在 `MLCR 94.4k`（`n=28`）、`MMMU Pro`（`n=60`）与 `ScreenSpot-Pro`（`n=48`）全部落在 `BF16 Full Attention` 的 `±1–1.5σ` 区间内。通过 `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` 可在同一权重下灵活权衡全局摘要平滑性（`ON`）与极限 **`1,024`（`1k`）** 预算下的极致速度及精准局部定位（`OFF`）。

---

## 1. NoPE-Indexer 工作原理

![NoPE-Indexer 架构图](assets/nope_indexer_architecture.png)

- **彻底脱离 `k_proj` 瓶颈，直连完整 `6,656` 维隐状态**：`Muse-Glimmer-1.5-30B` 的 13 个全局 NoPE 层采用 `16:1` GQA（`32 Q : 2 KV`，`head_dim = 128`），原版 `k_proj` 仅保留 `256` 维。`NoPE-Indexer` 直接从层归一化后的完整 `6,656` 维隐状态投影出独立的纯 NoPE（`rope_theta = 0`）索引头（每组 `2 Q : 1 KV`，`d = 128`），完整保留词法与实体检索特征。
- **精确单 Token 查询 `Exact-Q 4×4 → P=16`（零查询均值稀释、零边界框假阳性）**：每个查询 Token 都用自身精确的 `q_t` 与 `4`-token 线性均值+单位 RMS 归一化子块键做内积（每个 `16`-token 物理页含 `4` 个子块），取 4 子块最大值作为页分数，并在 Prefill 阶段于打分*之后*按 `16`-token 查询瓦片做因果 **Tile-Max** 聚合，杜绝查询稀释与高熵干扰串假阳性。
- **`4-Bit Index Cache`（`FP4` / `INT4`）+ 可选 `Background Summary` Online-LSE 融合**：`4`-token 子块索引键以 `4.5-bit`（`72 B/vec`）存储，`128k` 下全模型 13 层仅需 `58.5 MiB`，而主注意力仍读取未压缩的 `BF16` 物理 KV 页。开启 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 时，未被选中的页面通过二进金字塔 `64 × 2^m` 粗摘要并经零重复计数 `Online-LSE` 融合；设为 `0` 时将 `100%` 预算分配给精确 `16`-token 页。

### 自适应背景摘要与零重复计数 Online-LSE 融合

![Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge](assets/nope_indexer_background_summary.svg)

在全部 13 个全局 NoPE 层 $\ell \in \{3, 7, 11, \dots, 51\}$（$32\text{ Q} : 2\text{ KV}$，GQA 组 $g = \lfloor h/16 \rfloor \in \{0, 1\}$，$d = 128$，$\text{rope\_theta} = 0$）中，冻结骨干将层归一化后的隐状态 $h_t \in \mathbb{R}^{6656}$ 映射为缩放 `qk_norm` 查询/键、值以及输出前 Sigmoid 门控 $\tilde{q}_{t,h} = 3.87\,\text{qk\_norm}(W_Q^{(h)} h_t)$、$\tilde{k}_{j,g} = \text{qk\_norm}(W_K^{(g)} h_j)$、$v_{j,g} = W_V^{(g)} h_j$ 与 $g_{t,h} = \sigma(W_{\text{gate}}^{(h)} h_t)$。当 $N > B_{\text{eff}}$ 且开启 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 时，未被选入精确 `P = 16` 页集合 $\mathcal{S}_{t,g} = \mathcal{S}_{\text{anc}} \cup \mathcal{S}_{\text{topk},t,g}$ 的历史 Token 通过以下四阶段完成压缩与无偏融合：

1. **阶段 1 —— 64-Token 价值显著性与块内槽位残差池化**：每 $B_0 = 64$ 个连续 KV Token（即 $4 \times (P{=}16)$ 个物理页，有效长度 $c_n = \min(64, N - 64n) \in [1, 64]$）按 KV 头 $g$ 计算价值显著性权重 $\pi_{n,i}^{(g)} = \text{softmax}_{0 \le i < c_n}(\langle w_{\text{dma}}^{(g)}, V_{n,i}^{(g)} \rangle)$（对 $i \ge c_n$ 掩码为 $-\infty$），并叠加零初始化 `SiLU` 槽位残差网络 $\phi_{\{K,V\}}^{(g)}(z) = W_{\text{cmp},\{K,V\}2}^{(g)}\,\text{SiLU}(W_{\text{cmp},\{K,V\}1}^{(g)} z)$（含块内槽位编码 $E_{\text{intra},\{K,V\}}^{(g)} \in \mathbb{R}^{64 \times 128}$）：

$$\bar{K}_n^{(0),(g)} = \sum_{i=0}^{63} \pi_{n,i}^{(g)} \!\left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\!\left(\tilde{K}_{n,i}^{(g)} + E_{\text{intra},K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{63} \pi_{n,i}^{(g)} \!\left(V_{n,i}^{(g)} + \phi_V^{(g)}\!\left(V_{n,i}^{(g)} + E_{\text{intra},V,i}^{(g)}\right)\right)$$

2. **阶段 2 —— 零额外参数二进金字塔与活跃预算守恒**：受自适应摘要槽位上限 $C_{\max}(B_{\text{eff}}) \in \{64, 128, 512, 1024\}$ 与 $C_{\text{eff}} = \min(\lceil N/64 \rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}})$ 约束，基础摘要以**零额外可学习参数**按 $m = \max(0, \lceil \log_2(N / (64 \cdot C_{\text{eff}})) \rceil)$ 自动聚合为跨度 $B_{\text{bg}} = 64 \cdot 2^m$ 的二进超块（总数 $N_{\text{bg}} = \lceil N / B_{\text{bg}} \rceil \le C_{\text{eff}}$），确保超长上下文下绝不挤占精确 `P = 16` 页配额：

$$\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u\,\bar{K}_u^{(0),(g)}}{\max\!\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u\,\bar{V}_u^{(0),(g)}}{\max\!\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{slc,dyn}} + N_{\text{bg}} \le B_{\text{eff}}$$

3. **阶段 3 —— 不相交剩余计数与零重复计数对数质量偏置**：记超块 $b$ 内的物理页集合为 $\mathcal{P}_b$，统计未选中 Token 数 $n_{\text{rem},t,b}^{(g)}$ 时严格剔除已选精确页 $\mathcal{S}_{t,g}$（杜绝重复计数），并对与当前 Prefill 查询瓦片起点 $t_{\text{start}}$ 重叠或位于其后的超块清零（杜绝未来信息泄漏），仅对 $n_{\text{rem},t,b}^{(g)} > 0$ 的超块注入精确基数对数质量偏置 $+\ln(n_{\text{rem},t,b}^{(g)})$：

$$n_{\text{rem},t,b}^{(g)} = \mathbb{I}\!\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} \text{valid\_tok}(p), \qquad s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \dfrac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\!\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}$$

$$L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}}-1} \exp\!\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\!\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}$$

4. **阶段 4 —— 门控前校准 Online-LSE 分区融合与运行时 `1|0` 开关**：结合精确页注意力分支 $(u_{\text{slc},t}^{(h)}, L_{\text{slc},t}^{(h)})$、长程余量缩放 $\gamma_{\text{rem},t}^{(g)} = \min(1, B_{\text{slc}} / \max(1, N_{\text{rem},t}^{(g)}))$ 与逐头查询-门控校准项 $\psi_{t,h} = \delta_h + \langle w_{\psi,h}, [\tilde{q}_{t,h}; g_{t,h}] \rangle$，在**冻结乘性门控** $g_{t,h} = \sigma(\text{gate\_proj}(h_t))$ 与 $o_{\text{proj}}$ **之前**以 $O(1)$ 寄存器开销完成两分区融合：

$$\lambda_{\text{bg},t}^{(h)} = \sigma\!\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right), \qquad u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)}\, u_{\text{bg},t}^{(h)}, \qquad y_t = W_O\,\text{concat}_{h=0}^{31}\!\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)$$

在同一 `68.38 MiB` 权重上设 `MUSE_SPARSE_BACKGROUND_SUMMARY=0` 即令 $N_{\text{bg}} = 0$ 且 $\lambda_{\text{bg},t}^{(h)} \equiv 0$（$u_{\text{fused},t}^{(h)} \equiv u_{\text{slc},t}^{(h)}$），将 `100%` 的活跃预算 $B_{\text{eff}}$ 分配给精确 `P = 16` 页。

---

## 2. 端到端速度（`1k–256k`）、`39-SWA` 层拆解与 4-Bit 量化基准

![全线性 1k-256k 端到端速度与 39-SWA 层拆解图（含 ±1σ 误差棒）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **等比例线性横轴视觉对比图**（`0→256k` / `0→128k`）：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) —— 按真实 Token 线性比例绘制全线性 X & Y 速度与层拆解曲线（直观呈现 `≥64k` 占据完整窗口 `75%` 跨度及 `O(N)` 射线对比 `O(N²)` 抛物线）。

![NoPE-Indexer 4-Bit 量化核心基准图（含 ±1σ 误差棒）](assets/nope_indexer_quantized_hero.png)

**公平对比与缓存条件披露**：`NVFP4` 与 `GGUF Q4_K_M` 两套引擎均加载**完全相同的 `68.38 MiB` `FP8` `NoPE-Indexer` 权重**（`0` 步再训练、一致的 `FP32` 运行时计算）、**完全相同的未压缩 `BF16` 主注意力 KV Cache**（`128k` 下 `1,664 MiB`、`256k` 下 `3,328 MiB`，外加 `78 MiB` 有界 `SWA-2048`）以及**完全相同的 `72 B/vec`（`128k` 下 `58.5 MiB`）`4-Bit Index Cache`**（`FP4` 对比 `INT4`）。上图中所有速度、吞吐、解码 TPS 与层拆解面板全部采用**严格线性 Y 轴**（拒绝 `log10` 视觉压缩），并标注 **`±1σ` 标准误（SE）误差棒**与真实样本量（`n=...`）。

- **`1k → 256k` 端到端 `TTFT` 与 `Prefilling` 吞吐（线性 Y 轴，上图面板 A & B）**：
  - **生产级 `vLLM V1 + FULL CUDAGraph`（`NVFP4`，`0%` 前缀缓存命中）**：原版 Full Attention 的预填充吞吐从 `4k` 的 `11,238 tok/s` 暴跌 **`-64.6%`** 至 `256k` 的 `3,977 tok/s`，`256k` 首字延迟高达 **`65.9 ± 0.10 s`**。`NoPE-Indexer` 牢牢锁定平坦的 `O(N)` 线性平台（`256k` 仍保持 `7,765–8,757 tok/s`），将 `256k` TTFT 压低至 **`33.8 ± 0.08 s`（`4k` 默认，`1.95×`）**、**`30.9 ± 0.06 s`（`4k BG OFF`，`2.13×`）** 与 **`29.9 ± 0.13 s`（`1k BG OFF`，`2.20×`）**——单次请求立省 **`32.2–36.0 秒`**。
  - **`GGUF Q4_K_M` 静态 KV + 52 层 `CUDAGraph`（`1k → 256k`，峰值 `21.66 GiB`）**：原版 Full Attention 预填充吞吐下降 **`-31.5%`**（`3,567 → 2,444 tok/s`，`256k` TTFT **`107.2 ± 0.06 s`**）。`NoPE-Indexer` 保持 **`3,298–3,369 tok/s`** 平稳吞吐，将 `256k` TTFT 缩短至 **`79.5 ± 0.02 s`（`4k` 默认，`1.35×`）**、**`78.9 ± 0.00 s`（`4k BG OFF`，`1.36×`）** 与 **`77.8 ± 0.01 s`（`1k BG OFF`，`1.38×`）**——单次节省 **`27.7–29.4 秒`**，且全 `256k` 显存峰值仅 **`21.27–21.66 GiB`**。
- **`1k → 256k` 端到端 `CUDAGraph Decode TPS`（线性 Y 轴，面板 C1 & C2）**：
  - **单并发 `c=1`（`vLLM NVFP4` 与 `GGUF Q4_K_M`）**：两套引擎都在 `1k → 2k` 处呈现出一致的台阶（`vLLM` `75.1 → 68.8 tok/s`；`GGUF Q4_K_M` `56.1 → 55.0 tok/s`），精准对应 **39 个局部 `SWA-2048` 层**填满 `2,048` 滑动窗口（固定 `78 MiB` KV）。超过 `2k` 后，`Full Attention` 因持续搬运 13 个全局层的 `BF16` KV 而不断掉速（`vLLM` `68.8 → 58.3 tok/s`；`GGUF` `55.0 → 49.1 tok/s`），而进入 `CUDAGraph` 的融合 4-bit `NoPE-Indexer` 分别在 `64k`（`vLLM`）与 `128k`（`GGUF`）反超原版，并在 `256k` 达到 **`63.8–64.8 tok/s`（`+9.4%..+11.1%`、`vLLM`）** 与 **`51.8–52.2 tok/s`（`+5.5%..+6.3%`、`GGUF Q4_K_M`）**。
  - **多并发聚合吞吐（`vLLM` `c=4` & `c=2`）**：在 `256k` 总活跃 KV 下，`NoPE-Indexer` 在 `64k (c=4)` 取得 **`243.2–247.4 vs 234.4 tok/s`（`+3.7%..+5.5%`）**，在 `128k (c=2)` 取得 **`123.4–125.8 vs 118.1 tok/s`（`+4.5%..+6.5%`）**，同时将并发 TTFT 从 `34.0 s` 降至 `22.3–25.9 s`。
- **`39` 层 `SWA-2048` vs `13` 层全局注意力 vs `52` 层稠密 MLP 三路拆解（`1k → 128k`，面板 D1 & D2）**：
  - 从 `1k` 到 `128k`，全部 **39 个 `SWA-2048` 层**严格呈线性增长（`NVFP4` `86.7 ms → 5.68 s`；`GGUF Q4_K_M` `85.0 ms → 5.97 s`）。而仅 **13 个全局 Full Attention 层**虽在 `1k` 仅不到 39 个 SWA 层的 `1/3`（`24.1 ms`、`11.7%` vs `41.8%`），却在 **`64k` 精准追平全部 39 个 SWA 层（各 `2.83 s`、`26.8%`）**，并在 `128k` 反超 **`39-SWA`（`22.4%`）与 `52-MLP`（`38.5%`）** 跃居第一大耗时项（`9.95 s`，**`39.2%`**）。
  - `NoPE-Indexer` 将这 13 个全局层在 `NVFP4` 上提速 **`2.63×–3.63×`（`9.95 s → 3.79 s / 3.27 s / 2.74 s`）**、在 `GGUF Q4_K_M` 上提速 **`2.69×–3.57×`（`10.04 s → 3.74 s / 3.33 s / 2.81 s`）**，将其重新压回 `39-SWA` 之下。面板 D2 亦通过阿姆达尔定律清晰解释两套引擎的端到端加速差：Blackwell 硬件 `W4A4` `NVFP4` 将 `52-MLP` 控制在 **`38.5%`**（`128k` Full；稀疏后 `51.0%–53.9%`），而软件反量化的 `GGUF Q4_K_M` 有 **`65.0%`**（稀疏后 `75.5%–77.3%`）耗时落在 `52-MLP` 上（而在未编译 Python Eager 解码下 `SWA-39` 占 `32–38%`、`MLP-52` 占 `46–55%`、`Global-13` 占 `11–18%`，启用 `CUDAGraph` 消除调度开销后即可释放全部带宽加速）。
- **横向基准测试对比 `BF16 Full Attention` 参考线（图 B，含 `±1σ` SE）**：
  - **`MLCR 94.4k`（`n=28`，二项 `SE ≈ ±7.8%–8.5%`）**：`BF16 Full` `78.6 ± 7.8%`；`NVFP4 4k` **`75.0 ± 8.2%`**（`Full 71.4 ± 8.5%`）；`GGUF Q4_K_M 4k` **`71.4 ± 8.5%`**（`Full 71.4 ± 8.5%`）。
  - **`MMMU Pro`（`n=60`，二项 `SE ≈ ±5.8%–6.3%`）**：`BF16 Full` `61.7 ± 6.3%`；`NVFP4 4k` **`63.3 ± 6.2%`**（`Full 65.0 ± 6.2%`）；`GGUF Q4_K_M 4k` **`71.7 ± 5.8%`**（`Full 71.7 ± 5.8%`）。
  - **`ScreenSpot-Pro`（`n=48`，二项 `SE ≈ ±6.7%–7.0%`）**：`BF16 Full` `62.5 ± 7.0%`；`NVFP4 4k` **`64.6 ± 6.9%`**（`BG OFF 66.7 ± 6.8%`）；`GGUF Q4_K_M 4k` **`66.7 ± 6.8%`**（`BG OFF 68.8 ± 6.7%`）。
  - **`RULER 128k`（`n=13` 子任务，`±1σ` 子任务 SEM）**：`BF16 Full` `100.0%`；`NVFP4 4k` **`99.2 ± 0.8%`**；`GGUF Q4_K_M 4k` **`96.2 ± 3.9%`**（`BG OFF 100.0%`）；4 长度均值（`16k–128k`，`n=52`）分别为 **`99.0 ± 0.8%`**（`NVFP4 4k`）与 **`98.5 ± 1.1%`**（`GGUF Q4_K_M 4k`；`BG OFF 99.4 ± 0.6%`）。
  - **诚实的有限样本方差解读**：在 `MMMU Pro`（`n=60`）、`ScreenSpot-Pro`（`n=48`）和 `MLCR`（`n=28`）上，所有 4-bit 量化与 `NoPE-Indexer 4k` 得分均在 **`±1–1.5σ` 区间内**与 `BF16 Full Attention` 重叠（来源于有限样本二项抽样方差及贪心思维链分叉）。这证明了与 **`BF16 Full Attention` 统计上不可区分的齐平表现**，绝不意味着 4-bit 量化“超越 BF16 智能上限”。
- **`262,144` Token 留出 `32k` KL 精准分离量化物理特性（图 C2）**：在横跨 4 类任务的 `n=8` 条 `32k` 轨迹（`262,144` 个 Token 位置）上，`GGUF Q4_K_M` 相对 `BF16 Full` 的稠密量化底噪为 **`0.0556 ± 0.0290`**，比 `NVFP4`（**`0.1724 ± 0.1490`**）低 **`3.10×`**，且其内部稀疏路由 KL 在 `4k` / `1k` 分别仅为 **`0.0174` / `0.0538`**（比 `NVFP4` 的 `0.0425` / `0.0896` 低 `2.0×–5.2×`）。由于主 KV、索引缓存与索引器权重完全一致，这一差距准确反映了 **`W4A16 + Q6_K`** 平滑激活与 **`W4A4`** 4-bit MLP 动态激活量化之间的本质差异。
- **极限 `1k`（`1,024` 预算）下 `Background Summary ON` 与 `OFF` 权衡（图 D）**：在同一权重下切换 `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0`，**`ON`** 可将 `32k` 弥散长文档聚合 KL 在 `NVFP4` 上降低 **`-3.1%`（`0.1214` vs `0.1253`）**、在 `GGUF Q4_K_M` 上降低 **`-8.7%`（`0.0772` vs `0.0846`）**，并提升综合推理表现（`MMMU Pro @ 1k`：`NVFP4` `65.0%` vs `61.7%`，`GGUF Q4_K_M` `66.7%` vs `65.0%`）；而 **`OFF`** 将 `1,024` 预算 100% 投入精确 `16`-token 页，带来最高 `256k` `vLLM` 端到端提速（**`2.20×`**，`128k` 全局 13 层 **`3.63×`**）与更锐利的精准定位（`ScreenSpot-Pro @ 1k` 在两套骨干上均达 `64.6%` vs `60.4%`；`NVFP4` 4 长度 `RULER` 达 `93.7 ± 3.0%` vs `91.5 ± 3.5%`）。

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

## 4. 一键社区量化 GGUF 融合、BF16 打包与 GGUF v3 导出

### 方式 A：直接融合任意社区预量化 GGUF（`inject-gguf`，推荐：无需 BF16、零重算量化）

由于 `NoPE-Indexer` 保持 `30.5B` 语言骨干 **100% 冻结**，无需下载 `61 GB` `BF16` 原始权重，也绝无需回退 `BF16` 重新量化，即可通过 [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) 的 `inject-gguf` 子命令，将 13 层索引器直接流式融合进任意社区预量化单文件 `.gguf` 或多卷分片 `*-00001-of-0000N.gguf`（如 `GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4`）。全部基础量化张量 **100% 按位无损直通拷贝**（主机内存开销 `< 128 MiB`，完整保留官方 `0..39` 与社区自定义 `ggml_type` 量化块、`imatrix` / 分词器元数据并自动识别 `general.architecture`；默认 `f16` 仅增 `+127.4 MiB`，`--indexer-type q8_0` 仅增 `+67.7 MiB`，可选 `--include-background-summary` 仅增 `+4.3 MiB`）：

```bash
# 1. 一键将 NoPE-Indexer 无损注入任意单文件社区量化 GGUF（无需 BF16、零反量化/重算量化）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. 一键注入多分片社区量化 GGUF（自动发现 1..N 分片；可选 Q8_0 索引器 + 背景摘要权重）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0 --include-background-summary

# 3. 校验社区量化块分布直方图以及注入后的 NoPE-Indexer 元数据与张量规格：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方式 B：冻结 BF16 打包与 GGUF v3 直接导出（`merge-bf16` / `export-gguf`）

若从 HuggingFace `BF16` 原始目录出发，可零拷贝硬链接只读基础分片与独立 `model-sparse-indexer.safetensors` 伴随分片，并流式导出标准 **`GGUF v3`** 二进制文件（含 `blk.{bid}.indexer.*` 权重与 `{arch}.attention.indexer.*` 元数据）：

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
- `reports/` 与 `results/`：完整定量基准与部署报告（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)、[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）及原始 JSON 指标（[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：CPU 友好的单元测试、vLLM/Docker 配置校验、发布卫生检查与多语言 README 校验（`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`）。
- *历史探索说明*：早期稀疏注意力原型与负结果研究已完整归档于 [`archive/README.md`](archive/README.md) 供参考。

---

## 6. 许可证

本项目采用 **MIT + NO CLAUDE License (MITNC-1.0)** 开源协议（`LicenseRef-MITNC-1.0`；协议规范见 [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)），完整条款见 [`LICENSE`](LICENSE)。Meta 官方 `Muse-Glimmer-1.5-30B` 基础权重保持严格只读，并继续遵循 Meta 上游模型许可协议。
