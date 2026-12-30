# Muse-Glimmer-1.5-30B 稀疏注意力（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Hugging Face: NoPE-Indexer](https://img.shields.io/badge/Hugging%20Face-NoPE--Indexer-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)

**[English](README.md)** | **简体中文** | **[日本語](README_ja.md)**

**`NoPE-Indexer`** 是专为 Meta **`Muse-Glimmer-1.5-30B`** 打造的即插即用稀疏注意力插件，让单张 32 GB 显卡也能在 `vLLM` 与 `llama.cpp` 上流畅跑满 **256k 超长上下文**。只需加入一个轻量级索引权重即可实现稀疏注意力，无需对原模型微调或加载 LoRA——既可通过 Docker 一键部署官方 `NVFP4` 模型，也可一条命令融合进任意社区量化 `.gguf`。

- **额外资源开销**：默认 INT4 键值索引缓存仅相当于主 BF16 KV 的约 **3.4%**（128k 仅 **58.5 MiB**、256k 仅 **117.0 MiB**，对比 1.70 / 3.33 GiB 主 BF16 KV；若主 KV 用 FP8/Q8_0 则约 6.8%），索引器权重仅占 4-bit 主模型的 **0.4%–0.7%**（FP8 68.38 MiB / BF16 131.72 MiB）
- **HuggingFace 权重**：[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)（含 `nope_indexer_bf16.safetensors` 131.72 MiB 无损主权重、`nope_indexer_fp8.safetensors` 68.38 MiB 及独立伴随 GGUF；首次运行自动下载）
- **完整评测与消融报告**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（原始数据：[`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json)、[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **部署配置与 `llama.cpp` 指南**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) 与 [`llama_cpp/README.md`](llama_cpp/README.md)

---

## 目录

- [1. 基准测试与端到端速度（1k–256k）](#1-基准测试与端到端速度1k256k)
- [2. 快速上手：一键多模态 vLLM Docker 部署](#2-快速上手一键多模态-vllm-docker-部署)
- [3. 一键社区量化 GGUF 融合、GGUF 导出与原生 C++/CUDA llama.cpp](#3-一键社区量化-gguf-融合gguf-导出与原生-ccuda-llamacpp)
- [4. 技术参考：架构原理、背景摘要数学推导与文献溯源](#4-技术参考架构原理背景摘要数学推导与文献溯源)
  - [4.1 解耦纯 NoPE 4×4 → P=16 页面索引器](#41-解耦纯-nope-44--p16-页面索引器)
  - [4.2 Experimental 自适应背景摘要与零重复计数 Online-LSE 融合](#42-experimental-自适应背景摘要与零重复计数-online-lse-融合)
  - [4.3 学术文献与理论溯源](#43-学术文献与理论溯源)
- [5. 仓库结构与 HuggingFace 权重](#5-仓库结构与-huggingface-权重)
- [6. 合作者](#6-合作者)
- [7. 许可证](#7-许可证)

---

## 1. 基准测试与端到端速度（1k–256k）

![NoPE-Indexer 4-Bit 量化核心基准图（含 ±1σ 误差棒）](assets/nope_indexer_quantized_hero.png)

![全线性 1k-256k 端到端速度与 39-SWA 层拆解图（含 ±1σ 误差棒）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **线性横轴视觉对比图（0→256k / 0→128k）**：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) 按真实 Token 比例展示同一组速度曲线，直观对比稀疏 `O(N)` 直线与全注意力 `O(N²)` 抛物线。

- **256k 预填充大幅提速（单张 32 GB RTX 5090，±1σ）**：在 `vLLM`（`NVFP4`）上将 256k 首字延迟（TTFT）从 **67.9 s 降至 26.6 s（提速 2.55×**，1k 极限预算下 **25.7 s / 2.64×**）；在原生 C++/CUDA `llama.cpp`（`GGUF Q4_K_M`）上从 **88.7 s 降至 67.0 s（提速 1.32×**，1k 极限下 **63.1 s / 1.41×**，峰值显存仅 22.07 GiB），短上下文零额外开销。
- **长文本解码吞吐提升**：在 `vLLM` 上将 256k 单流解码提升 **+13.9%**（**56.6 → 64.5 tok/s**，1k 下 **65.2 tok/s / +15.3%**），64k 四并发总吞吐提升 **+15.8%**（**225.0 → 260.6 tok/s**）；原生 `llama.cpp` 256k 解码亦提升 **+4.3% 至 +5.6%**（**61.9 → 64.5–65.3 tok/s**）。
- **无截断精度追平 `BF16 Full Attention`**：在默认 4,096（`4k`）预算下（采用 INT4 `4-Bit Index Cache`，128k 仅占 **58.5 MiB**，主注意力 KV 保持无损 BF16），`NVFP4` 与 `GGUF Q4_K_M` 在 `RULER` 16k / 32k / 64k / 128k（`NVFP4` 达 **100% / 100% / 100% / 99.2%**，`GGUF Q4_K_M` **四个长度全部 100%**，大海捞针 NIAH 全满）、`MLCR` 94.4k（**75.0%** 与 **78.6%** 对比 **78.6%**）、`MMMU Pro`（**73.3%** 与 **81.7%** 对比 **76.7%**）及 `ScreenSpot-Pro`（**66.7%** 与 **68.8%** 对比 **62.5%**）上均落在 **BF16 Full Attention** 的 ±1σ 统计误差带内。
- **为何只需稀疏化 13 层**：全模型 52 层中有 39 层原生采用滑动窗口注意力（`SWA-2048`，固定仅占 **78 MiB** KV）；超过 64k 后，其余 **13 个全局层**反超 SWA 与 MLP 成为第一大预填充瓶颈（128k 下占比 **39.2%**），`NoPE-Indexer` 将这 13 层耗时压缩 **2.6×–3.6×**。逐长度明细、32k KL 消融与 `n = 233` 配对 `[Experimental]` 背景摘要实验（`+12.5%` 增量预算，可将 `GGUF Q4_K_M` 1k 极限 `RULER 128k` 从 91.5% 拉升至 **97.7%**）详见 [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)。

---

## 2. 快速上手：一键多模态 vLLM Docker 部署

使用 Docker Compose 一键启动兼容 OpenAI 接口的 **图文全多模态** `vLLM` 服务（默认 `LANGUAGE_MODEL_ONLY=0`，直接挂载只读 `Muse-Glimmer-1.5-30B-NVFP4` 权重）：

```bash
cp .env.example .env
# 将 MODEL_PATH 指向本地 Muse-Glimmer-1.5-30B-NVFP4 目录并启动：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **默认生产参数**：`MUSE_SPARSE_MODE=nope_indexer`、`MUSE_SPARSE_BUDGET=4096`、`MUSE_SPARSE_INDEX_CACHE=int4`、`MUSE_SPARSE_BACKGROUND_SUMMARY=0`（默认关闭）、`LANGUAGE_MODEL_ONLY=0`。
- **1k 极限预算（256k TTFT 25.7 s）**：`MUSE_SPARSE_BUDGET=1024 docker compose up -d`。
- **`[Experimental]` 背景摘要（额外 +12.5% 摘要槽位）**：`MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 docker compose up -d`。
- **纯文本模式**：设置 `LANGUAGE_MODEL_ONLY=1` 可跳过加载 1.8B 视觉塔。
- **在线连通性、大海捞针与多模态自检**：

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

完整环境变量说明见 [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)。

---

## 3. 一键社区量化 GGUF 融合、GGUF 导出与原生 C++/CUDA llama.cpp

### 方式 A：一条命令融合任意社区预量化 GGUF（`inject-gguf`，推荐）

因为 30.5B 主干权重完全不变，无需下载 61 GB 的 BF16 原版模型，也无需重新量化，就能通过 [`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) 的 `inject-gguf` 将索引器直接融合进任意社区量化 `.gguf`（单文件或多卷分片 `*-00001-of-0000N.gguf`，如 `GSQ-RCO-IQ3_S`、Unsloth `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4`）。原模型量化块按位原样流式复制（内存占用 `< 128 MiB`），仅追加 13 层索引器权重（默认 `f16` 增 `+127.4 MiB`，`q8_0` 增 `+67.7 MiB`）：

```bash
# 1. 自动从 HuggingFace 拉取无损 BF16 索引器并融合进任意社区 GGUF：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. 或指定本地 .safetensors / 独立伴随 .gguf（多卷分片 1..N 自动识别）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0

# 3. 校验量化分布与注入后的 NoPE-Indexer 张量元数据：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方式 B：冻结 BF16 打包与 GGUF 直接导出（`merge-bf16` / `export-gguf`）

若本地已有 HuggingFace BF16 原版目录，可零拷贝关联原分片与 `NoPE-Indexer` 伴随分片并直接流式导出 GGUF（详见 [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）：

```bash
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096
```

### 方式 C：原生 C++/CUDA `llama.cpp` 部署与内置 PyTorch+Triton 引擎

可通过打好补丁的**原生 C++/CUDA `llama.cpp`**（[`llama_cpp/README.md`](llama_cpp/README.md)）或**仓库内置 PyTorch+Triton GGUF 引擎**（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）在单张 32 GB 显卡上运行 256k 上下文：

```bash
# 1. 一条命令打补丁并编译 CUDA 版 llama.cpp（自动探测本机显卡 SM 架构）：
bash llama_cpp/apply_and_build_cuda.sh --dir ./build_llama_cpp

# 2. （可选）将 F16 GGUF 量化为 Q4_K_M，同时保持 blk.*.indexer.* 为 F16：
./build_llama_cpp/build/bin/llama-quantize --leave-output-tensor \
  --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./Muse-Glimmer-1.5-30B-F16-NoPE-Indexer.gguf \
  ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf Q4_K_M

# 3. 启动原生 C++/CUDA llama.cpp 256k 服务（256k TTFT 67.0 s 对比全注意力 88.7 s，峰值显存 22.07 GiB）：
LLAMA_NOPE_INDEXER_TOPK=4096 ./build_llama_cpp/build/bin/llama-server \
  -m ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf -ngl 999 -fa on -c 262144 -ub 2048 -b 2048
```

---

## 4. 技术参考：架构原理、背景摘要数学推导与文献溯源

### 4.1 解耦纯 NoPE 4×4 → P=16 页面索引器

![NoPE-Indexer 架构图](assets/nope_indexer_architecture.png)

- **绕开 `k_proj` 瓶颈，直连 6,656 维隐状态**：13 个全局 NoPE 层采用 16:1 GQA（`32 Q : 2 KV`，`head_dim = 128`），原版键投影仅 256 维。`NoPE-Indexer` 直接从层归一化后的隐状态 $h _ t \in \mathbb{R}^{6656}$ 投影出独立的纯 NoPE（`rope_theta = 0`）索引头（每组 `2 Q : 1 KV`， $d = 128$ ）。
- **精确单 Token 查询 `Exact-Q 4×4 → P=16` 打分**：每个查询 Token 与 4-token 线性均值加 RMS 归一化的子块键计算内积（每 16-token 物理页含 4 个子块），Prefill 在打分*之后*按 16-token 查询瓦片做因果 Tile-Max 聚合：

$$
\begin{aligned}
q_{t,g,r}^{\text{idx}} &= \mathrm{RMSNorm}_{q}\left(W_{Q,\text{idx}}^{(g,r)} h_t\right) \cr
\bar{k}_{s,g}^{\text{idx}} &= \mathrm{RMSNorm}_{k}\left(\frac{1}{\left|\mathcal{I}_s\right|} \sum_{j \in \mathcal{I}_s} W_{K,\text{idx}}^{(g)} h_j\right) \cr
w_{t,g,r}^{\text{idx}} &= \mathrm{softplus}\left(\left\langle w_{\text{head}}^{(g,r)}, h_t \right\rangle + \ln(e - 1)\right) \cr
S_{t,p}^{(g)} &= \max_{u \in \lbrace 0,1,2,3 \rbrace} \sum_{r=0}^{1} w_{t,g,r}^{\text{idx}} \mathrm{ReLU}\left(\frac{\left\langle q_{t,g,r}^{\text{idx}}, \bar{k}_{4p+u,g}^{\text{idx}} \right\rangle}{\sqrt{d}}\right) \cr
\mathcal{S}_{t,g} &= \mathcal{S}_{\text{anc}}(t) \cup \mathrm{TopK}_{p}\left(S_{t,p}^{(g)}, P_{\text{exact}} - \left|\mathcal{S}_{\text{anc}}(t)\right|\right)
\end{aligned}
$$

- **INT4 `4-Bit Index Cache` 配合无损 BF16 主 KV**：4-token 子块索引键 $\bar{k} _ {s,g}^{\text{idx}}$ 默认以 INT4（`GGML Q4_0`）缓存，128k 下全模型 13 层共占 **58.5 MiB**（256k 占 117.0 MiB）。`Top-K Page Select` 将选出的页索引 `Page IDs` $\mathcal{S} _ {t,g}$ 送入未压缩的 `BF16 KV Cache` 按页提取 `Selected K, V`，交由 `Block-Sparse Attention` 完成精确注意力计算。
- **记号与上下标说明（`NoPE-Indexer`）**：
  - $t, j \in [0, N - 1]$ 与 $N$：当前查询位置 $t$ 、已缓存键值位置 $j \le t$ 与序列长度 $N$ ；输入隐状态 $h _ t \in \mathbb{R}^{6656}$ ，头维度 $d = 128$ 。
  - $h \in [0, 31]$ 、 $g = \lfloor h / 16 \rfloor \in [0, 1]$ 与 $r \in [0, 1]$：主注意力查询头 $h$ （32 个）、GQA 键值组 $g$ （2 组）以及每组内的索引查询子头 $r$ （2 个，由正值权重 $w _ {t,g,r}^{\text{idx}}$ 加权）。
  - $s \in [0, \lceil N / 4 \rceil - 1]$ 、 $p \in [0, \lceil N / 16 \rceil - 1]$ 与 $v _ p \in [1, 16]$：4-token 子块下标 $s$ （覆盖区间 $\mathcal{I} _ s = [4s, \min(N, 4s + 4) - 1]$ ）与 16-token 物理 KV 页下标 $p$ （有效 Token 数 $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ ，含子块 $4p + u$ ， $u \in \lbrace 0, 1, 2, 3 \rbrace$ ）。
  - $B _ {\text{exact}}$ 、 $P _ {\text{exact}}$ 与 $\mathcal{S} _ {t,g}$：精确 Token 预算 $B _ {\text{exact}}$ （默认 `4,096`，极限 `1,024`）、物理页配额 $P _ {\text{exact}}$ （等于 $\lfloor B _ {\text{exact}} / 16 \rfloor$ ，`256` 或 `64` 页）以及选出的页集合 $\mathcal{S} _ {t,g}$ （首尾固定锚点页 $\mathcal{S} _ {\text{anc}}(t)$ 与动态 Top-K 页并集）。

### 4.2 Experimental 自适应背景摘要与零重复计数 Online-LSE 融合

![Global NoPE 层架构与可切换 Background Summary 框图](assets/nope_indexer_background_summary.svg)

> **`[Experimental]` 状态说明**：生产环境默认关闭背景摘要（`MUSE_SPARSE_BACKGROUND_SUMMARY=0`）以获得最快速度（256k TTFT 26.6 s）。显式开启 `MUSE_SPARSE_BACKGROUND_SUMMARY=1` 时，会在完整精确页配额之外额外增加 `+12.5%` 摘要槽位（`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`）。

在每个全局 NoPE 层（`[3, 7, 11, ..., 51]`，`rope_theta = 0`）中，冻结主干将 $h _ t$ 映射为缩放 `qk_norm` 查询/键、值与输出前 Sigmoid 门控，`Block-Sparse Attention` 在已选因果 Token $\mathcal{T}(\mathcal{S} _ {t,g})$ 上同步输出最大分数 $s _ {\max,\text{slc},t}^{(h)}$ 、对数配分和 $L _ {\text{slc},t}^{(h)}$ 与精确分支输出 $u _ {\text{slc},t}^{(h)}$ ：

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

当 $N > B _ {\text{exact}}$ 且开启 `MUSE_SPARSE_BACKGROUND_SUMMARY=1`（ $r _ {\text{bg}} > 0$ ）时，通过四个零额外参数阶段汇总未选中背景：

#### 阶段 1 —— 增量 `+r_bg` 摘要配额（不扣减精确页）

精确页配额 $P _ {\text{exact}}$ 完整保留，未选中背景额外获得摘要上限 $C _ {\text{bg}}$ （4k 且 $r _ {\text{bg}} = 0.125$ 时为 `+512` 槽位）与最小整数二进层级 $m \ge 0$ ：

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}}
\end{aligned}
$$

#### 阶段 2 —— 零参数 64-Token 矩提取与二进精确闭合

单遍 Triton 算子提取每个 `64`-token 块的键均值、值均值与键能量二阶矩（128k 下全模型共 208 KB），并在总有效计数 $C _ b$ 加权的二进分组 $\mathcal{G} _ b$ 上无近似闭合：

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

#### 阶段 3 —— 补集掩码与二阶矩对数配分修正

通过补集掩码（`Complement Mask`）从超块 $\mathcal{P} _ b$ 中剔除已选页 $\mathcal{S} _ {t,g}$ （零重复计数）并屏蔽 $t _ {\text{start}}$ 及之后的块，得到剩余未选计数 $n _ {\text{rem},t,b}^{(g)}$ ，再结合块内方差 $v _ {t,h,b}$ （ $\beta _ {\text{var}} = 0.35$ ）与随机能量模型（REM）上包络修正均值范数收缩：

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

#### 阶段 4 —— 集中度硬门控（`p_max`）与门控前 Online-LSE 融合

尖锐检索/拷贝头（ $p _ {\max,t}^{(h)} \ge 0.25$ ）被硬门控置为 IEEE-754 精确零（ $\lambda _ {\text{bg},t}^{(h)} = 0$ ，读取背景显存前直接早退），弥散聚合头则在 `gate_proj` 与 `o_proj` 之前按 Online-LSE 融合（ $\tau _ {\text{sharp}} = 0.25$ ， $m _ {\text{sharp}} = 0.15$ ， $\delta _ {\text{bg}} = -1.25$ ）：

$$
\begin{aligned}
p_{\max,t}^{(h)} &= \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) \cr
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{sharp}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_{\text{bg}} - L_{\text{slc},t}^{(h)}\right) \cr
u_{\text{fused},t}^{(h)} &= \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)} \cr
y_t &= W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
\end{aligned}
$$

- **记号与上下标说明（`[Experimental] 自适应背景摘要`）**：
  - $\tilde{q} _ {t,h}$ 、 $\tilde{k} _ {j,g}$ 、 $v _ {j,g}$ 、 $g _ {t,h} \in \mathbb{R}^{d}$：缩放 `qk_norm` 查询（系数 `3.87`）、单位 RMS 键、值向量与输出前 Sigmoid 门控（ $d = 128$ ，头 $h \in [0, 31]$ ，组 $g = \lfloor h / 16 \rfloor$ ）。
  - $r _ {\text{bg}}$ 、 $C _ {\text{bg}}$ 、 $m \ge 0$ 、 $B _ {\text{bg}}$ 、 $N _ {\text{bg}}$：增量摘要比例 $r _ {\text{bg}}$ （默认 `0.125`）、槽位上限 $C _ {\text{bg}}$ 、满足 $\lceil N / (64 \cdot 2^m) \rceil \le C _ {\text{bg}}$ 的最小二进层级 $m$ 、超块跨度 $B _ {\text{bg}} = 64 \cdot 2^m$ 与活跃超块数 $N _ {\text{bg}}$ 。
  - $u$ 、 $\mathcal{B} _ u$ 、 $c _ u$ 、 $b \in [0, N _ {\text{bg}} - 1]$ 、 $\mathcal{G} _ b$ 、 $C _ b$ 、 $\mathcal{P} _ b$：基础 64-token 块 $u$ （Token 集 $\mathcal{B} _ u$ ，有效计数 $c _ u \in [1, 64]$ ）与聚合 $2^m$ 个基础块 $\mathcal{G} _ b$ 的二进超块 $b$ （总有效数 $C _ b$ ，覆盖物理页集 $\mathcal{P} _ b$ ）。
  - $\bar{k} _ b^{(m),(g)}$ 、 $\bar{v} _ b^{(m),(g)}$ 、 $e _ {K,b}^{(m),(g)}$：层级 $(m)$ 下超块 $b$ 的键均值、值均值与键范数平方均值（ $(0)$ 对应基础 64-token 矩）。
  - $t _ {\text{start}}$ 、 $n _ {\text{rem},t,b}^{(g)}$ 、 $\mu _ {t,h,b}$ 、 $v _ {t,h,b}$ 、 $s _ {t,h,b}^{\text{bg}}$：当前 16-token Prefill 瓦片起点 $t _ {\text{start}}$ （Decode 时为 $t$ ）、未选中剩余有效 Token 数 $n _ {\text{rem},t,b}^{(g)}$ 、均值内积 $\mu _ {t,h,b}$ 、块内方差 $v _ {t,h,b}$ 与 REM 修正背景得分 $s _ {t,h,b}^{\text{bg}}$ 。
  - $s _ {\max,\text{slc},t}^{(h)}$ 、 $L _ {\text{slc},t}^{(h)}$ 、 $u _ {\text{slc},t}^{(h)}$ 、 $L _ {\text{bg},t}^{(h)}$ 、 $u _ {\text{bg},t}^{(h)}$：精确分支最大分数、对数配分和与输出，以及背景分支对数配分和与输出。
  - $p _ {\max,t}^{(h)}$ 、 $g _ {\text{ent},t}^{(h)}$ 、 $\lambda _ {\text{bg},t}^{(h)}$ 、 $u _ {\text{fused},t}^{(h)}$ 、 $y _ t$：精确分支峰值概率质量、集中度门控、Online-LSE 背景混合权重、门控前融合向量与最终层输出 $y _ t$ 。

### 4.3 学术文献与理论溯源

- **粗粒度压缩 + 细粒度选择分支解耦**：源自 **DeepSeek Native Sparse Attention (NSA)**（Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)）与 **InfLLM-v2**（2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)），因 39/52 层已原生运行 `SWA-2048` 而在全局层精简为双分支，并采用不扣减精确页的增量 `+r_bg` 摘要预算。
- **非归一化键累积量与零参数二进金字塔**：借鉴 **Dynamic Mask Attention (DMA)**（2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)）与 **Dynamic Memory Compression (DMC)**（Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636)），利用精确闭合的键能量 $e _ K$ 二阶矩补偿单位 RMS 键均值收缩。
- **补集掩码、 $+\ln n _ {\text{rem}}$ 重数补偿与门控前 Online-LSE 合并**：结合 **Online Softmax**（Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）、**FlashAttention**（Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）与 **Clustered / Multipole Attention**（Vyas et al., 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825)；Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)），引入补集掩码（零重复计数）与 $p _ {\max}$ 大海捞针硬门控保护。

---

## 5. 仓库结构与 HuggingFace 权重

- [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) 与 [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：官方发布权重（`nope_indexer_bf16.safetensors` 131.72 MiB 无损主权重、`nope_indexer_fp8.safetensors` 68.38 MiB、`nope_indexer_f16.gguf`、`nope_indexer_q8_0.gguf`；Git 仓库不含任何二进制权重）与 SHA-256 清单。
- `src/muse_sparse/`：`NoPE-Indexer` 核心模块、`vLLM` 插件、融合 Triton 算子、GGUF 注入/导出工具及评测套件。
- `llama_cpp/`：原生 C++/CUDA `llama.cpp` 补丁、一键编译脚本与使用说明（[`llama_cpp/README.md`](llama_cpp/README.md)）。
- `scripts/` 与 `docker/`：GGUF 导出脚本（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、图表生成脚本（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、Docker 启动脚本（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）与 OpenAI 接口自检工具（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` 与 `results/`：完整评测与设计报告（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)、[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）及原始 JSON 数据。
- `tests/`：单元、算子、`llama.cpp`、GGUF 注入、Docker 与文档回归测试（`python3 -m unittest discover -s tests -p "test_*.py"`）。
- *历史归档*：早期稀疏注意力探索与负结果记录保存在 [`archive/README.md`](archive/README.md)。

---

## 6. 合作者

<p>
  <a href="https://x.com/798145343h/status/2117498752202133939">
    <img src="assets/gemini_collaborator.jpg" alt="Gemini 合作者形象" width="108" align="left" />
  </a>
  <strong>Gemini</strong> —— 本项目核心 AI 研究与工程合作者，共同完成了稀疏注意力架构设计、融合 Triton 与 CUDA 算子优化、社区 GGUF 融合工具链及全量长上下文评测。<br/>
  <sub>形象创作者：<a href="https://space.bilibili.com/4168597">ZipZipPipe</a> · <a href="https://x.com/798145343h/status/2117498752202133939">图片出处</a> · 形象立绘采用 <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> 协议授权（非商业使用，二创同协议授权）。</sub>
</p>
<br clear="left"/>

---

## 7. 许可证

本项目采用 **MIT + NO CLAUDE License (MITNC-1.0)** 许可协议（`LicenseRef-MITNC-1.0`；协议规范见 [LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)），完整条款见 [`LICENSE`](LICENSE)。Meta 官方 `Muse-Glimmer-1.5-30B` 基础权重保持只读并遵循 Meta 上游模型许可证；Gemini 角色形象立绘（`assets/gemini_collaborator.jpg`，创作者 [ZipZipPipe](https://space.bilibili.com/4168597)）单独遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 协议。
