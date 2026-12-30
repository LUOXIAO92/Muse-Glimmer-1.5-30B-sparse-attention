# Muse-Glimmer-1.5-30B スパースアテンション（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE) [![Hugging Face: NoPE-Indexer](https://img.shields.io/badge/Hugging%20Face-NoPE--Indexer-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)

**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**

**`NoPE-Indexer`** は、Meta の **`Muse-Glimmer-1.5-30B`** を単一 32 GB GPU 上で **256k 超長文脈**まで高速推論できるようにするプラグアンドプレイ型スパースアテンションプラグイン（`vLLM` および `llama.cpp` 対応）です。軽量なインデクサー重みを追加するだけでスパースアテンションを実現でき、モデルのファインチューニングや LoRA の読み込みは不要です——公式 `NVFP4` モデルを Docker で即起動することも、任意のコミュニティ量子化 `.gguf` にワンコマンドで融合することもできます。

- **追加リソース消費**：デフォルト INT4 インデックスキャッシュの追加消費はメイン BF16 KV 比でわずか約 **3.4%**（128k で **58.5 MiB**・256k で **117.0 MiB**、1.70 / 3.33 GiB メイン BF16 KV 比；FP8/Q8_0 KV 比では約 6.8%）、インデクサー重みも 4-bit モデルの **0.4%–0.7%**（FP8 68.38 MiB / BF16 131.72 MiB）
- **HuggingFace 公開ウェイト**：[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)（無損失マスター `nope_indexer_bf16.safetensors` 131.72 MiB、`nope_indexer_fp8.safetensors` 68.38 MiB、およびコンパニオン GGUF；初回実行時に自動取得）
- **詳細ベンチマーク＆アブレーションレポート**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（生データ：[`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json)、[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **設定・エクスポート＆ `llama.cpp` ガイド**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) および [`llama_cpp/README.md`](llama_cpp/README.md)

---

## 目次

- [1. ベンチマークとエンドツーエンド速度（1k–256k）](#1-ベンチマークとエンドツーエンド速度1k256k)
- [2. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング](#2-クイックスタートワンクリックマルチモーダル-vllm-docker-サービング)
- [3. コミュニティ量子化 GGUF 融合・GGUF エクスポート・ネイティブ C++/CUDA llama.cpp](#3-コミュニティ量子化-gguf-融合gguf-エクスポートネイティブ-ccuda-llamacpp)
- [4. 技術リファレンス：アーキテクチャ・適応型背景要約の数理と文献系譜](#4-技術リファレンスアーキテクチャ適応型背景要約の数理と文献系譜)
  - [4.1 分離型純粋 NoPE 4×4 → P=16 ページインデクサー](#41-分離型純粋-nope-44--p16-ページインデクサー)
  - [4.2 Experimental 適応型背景要約と二重計上ゼロ Online-LSE 統合](#42-experimental-適応型背景要約と二重計上ゼロ-online-lse-統合)
  - [4.3 学術文献と理論的系譜](#43-学術文献と理論的系譜)
- [5. リポジトリ構成と HuggingFace ウェイト](#5-リポジトリ構成と-huggingface-ウェイト)
- [6. コラボレーター](#6-コラボレーター)
- [7. ライセンス](#7-ライセンス)

---

## 1. ベンチマークとエンドツーエンド速度（1k–256k）

![NoPE-Indexer 4-Bit 量子化ヒーローベンチマーク（±1σ 誤差棒付き）](assets/nope_indexer_quantized_hero.png)

![全線形 1k-256k エンドツーエンド速度と 39-SWA 層内訳チャート（±1σ 誤差棒付き）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **線形 X 軸の視覚比較チャート（0→256k / 0→128k）**：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) は同じ速度曲線を実トークン比例軸で描画し、スパース `O(N)` 直線と Full Attention `O(N²)` 放物線の差を示します。

- **256k プリフィル高速化（単一 32 GB RTX 5090、±1σ）**：256k 初回トークン遅延（TTFT）を `vLLM`（`NVFP4`）で **67.9 s → 26.6 s（2.55× 高速化**、1k 極限予算では **25.7 s / 2.64×**）、ネイティブ C++/CUDA `llama.cpp`（`GGUF Q4_K_M`）で **88.7 s → 67.0 s（1.32× 高速化**、1k 極限では **63.1 s / 1.41×**、ピーク VRAM 22.07 GiB）へ短縮し、短文での速度低下もゼロです。
- **長文デコードスループット向上**：`vLLM` で 256k 単一ストリーム生成を **+13.9%**（**56.6 → 64.5 tok/s**、1k で **65.2 tok/s / +15.3%**）、64k 4 並列スループットを **+15.8%**（**225.0 → 260.6 tok/s**）引き上げ、ネイティブ `llama.cpp` でも 256k 生成速度を **+4.3%〜+5.6%**（**61.9 → 64.5–65.3 tok/s**）向上させます。
- **途中打ち切りゼロの評価で `BF16 Full Attention` と同等精度**：デフォルト 4,096（`4k`）予算（128k でわずか **58.5 MiB** の INT4 `4-Bit Index Cache` を使用、メイン KV は非圧縮 BF16）において、`NVFP4` と `GGUF Q4_K_M` は `RULER` 16k / 32k / 64k / 128k（`NVFP4` で **100% / 100% / 100% / 99.2%**、`GGUF Q4_K_M` で **全 4 文脈長すべて 100%**、ニードル検索 NIAH 全満点）、`MLCR` 94.4k（**75.0%**・**78.6%** 対 **78.6%**）、`MMMU Pro`（**73.3%**・**81.7%** 対 **76.7%**）、`ScreenSpot-Pro`（**66.7%**・**68.8%** 対 **62.5%**）のすべてで **BF16 Full Attention** の ±1σ 統計誤差内に一致します。
- **13 層のみをスパース化する理由**：全 52 層のうち 39 層は元々スライディングウィンドウ（`SWA-2048`、固定 **78 MiB** KV）であり、64k 以降は残り **13 のグローバル層**が SWA と MLP を抜いて最大のプリフィルボトルネック（128k 実行時間の **39.2%**）になります。`NoPE-Indexer` はこの 13 層を **2.6×–3.6×** 高速化します。文脈長別の詳細表、32k KL 分析、`n = 233` `[Experimental]` 背景要約スイープ（`+12.5%` 追加枠、`GGUF Q4_K_M` 1k `RULER 128k` を 91.5% → **97.7%** へ改善）は [`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md) を参照してください。

---

## 2. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング

読み取り専用の `Muse-Glimmer-1.5-30B-NVFP4` チェックポイントを指定するだけで、画像＋テキスト対応の OpenAI 互換 `vLLM` サーバー（`LANGUAGE_MODEL_ONLY=0`）を Docker Compose で起動できます：

```bash
cp .env.example .env
# MODEL_PATH に Muse-Glimmer-1.5-30B-NVFP4 のパスを指定して起動：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **デフォルト設定**：`MUSE_SPARSE_MODE=nope_indexer`、`MUSE_SPARSE_BUDGET=4096`、`MUSE_SPARSE_INDEX_CACHE=int4`、`MUSE_SPARSE_BACKGROUND_SUMMARY=0`（OFF）、`LANGUAGE_MODEL_ONLY=0`。
- **極限 1k 予算（256k TTFT 25.7 s）**：`MUSE_SPARSE_BUDGET=1024 docker compose up -d`。
- **`[Experimental]` 背景要約（+12.5% 追加要約スロット）**：`MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 docker compose up -d`。
- **テキスト専用モード**：`LANGUAGE_MODEL_ONLY=1` で 1.8B ビジョンエンコーダの読み込みを省略できます。
- **稼働・ニードル検索・マルチモーダル動作確認**：

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

環境変数の詳細リファレンス：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)。

---

## 3. コミュニティ量子化 GGUF 融合・GGUF エクスポート・ネイティブ C++/CUDA llama.cpp

### 方法 A：任意のコミュニティ量子化 GGUF へのワンコマンド融合（`inject-gguf`、推奨）

30.5B ベース重みは一切変更されないため、61 GB の BF16 モデルや再量子化なしで、[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) の `inject-gguf` により任意のコミュニティ量子化 `.gguf`（単一ファイルまたは分割 `*-00001-of-0000N.gguf`、`GSQ-RCO-IQ3_S`、Unsloth `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4` など）へ直接インデクサーを融合できます。ベース量子化テンソルはビット完全一致でコピーされ（メモリ使用量 `< 128 MiB`）、13 層インデクサーのみが追加されます（標準 `f16` で `+127.4 MiB`、`q8_0` で `+67.7 MiB`）：

```bash
# 1. HuggingFace から無損失 BF16 インデクサーを自動取得し、コミュニティ GGUF へ融合：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. ローカルの .safetensors や単独 .gguf も指定可能（分割シャード 1..N は自動検出）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0

# 3. 量子化ヒストグラムと注入された NoPE-Indexer テンソルの検証：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方法 B：凍結 BF16 パッケージ化と GGUF 直接エクスポート（`merge-bf16` / `export-gguf`）

HuggingFace BF16 ディレクトリが手元にある場合は、ベースシャードをゼロコピーでリンクして GGUF を直接ストリーミング出力できます（詳細は [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）：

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

### 方法 C：ネイティブ C++/CUDA `llama.cpp` サービング＆内蔵 PyTorch+Triton エンジン

パッチ適用済みの**ネイティブ C++/CUDA `llama.cpp`**（[`llama_cpp/README.md`](llama_cpp/README.md)）または**内蔵 PyTorch+Triton GGUF ランナー**（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）で、単一 32 GB GPU 上で 256k 文脈を実行できます：

```bash
# 1. パッチ適用済み CUDA llama.cpp をワンコマンドでビルド（GPU SM アーキテクチャ自動検出）：
bash llama_cpp/apply_and_build_cuda.sh --dir ./build_llama_cpp

# 2. （任意）blk.*.indexer.* を F16 に保ったまま F16 GGUF を Q4_K_M へ量子化：
./build_llama_cpp/build/bin/llama-quantize --leave-output-tensor \
  --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./Muse-Glimmer-1.5-30B-F16-NoPE-Indexer.gguf \
  ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf Q4_K_M

# 3. ネイティブ C++/CUDA llama.cpp で 256k サービングを起動（256k TTFT 67.0 s vs Full 88.7 s、ピーク VRAM 22.07 GiB）：
LLAMA_NOPE_INDEXER_TOPK=4096 ./build_llama_cpp/build/bin/llama-server \
  -m ./Muse-Glimmer-1.5-30B-Q4_K_M-NoPE-Indexer.gguf -ngl 999 -fa on -c 262144 -ub 2048 -b 2048
```

---

## 4. 技術リファレンス：アーキテクチャ・適応型背景要約の数理と文献系譜

### 4.1 分離型純粋 NoPE 4×4 → P=16 ページインデクサー

![NoPE-Indexer アーキテクチャ図](assets/nope_indexer_architecture.png)

- **`k_proj` を経由せず 6,656 次元隠れ状態から直接射影**：13 のグローバル NoPE 層は 16:1 GQA（`32 Q : 2 KV`、`head_dim = 128`）のため通常のキーは 256 次元に圧縮されます。`NoPE-Indexer` は正規化後の隠れ状態 $h _ t \in \mathbb{R}^{6656}$ から直接、純粋 NoPE（`rope_theta = 0`）インデクサーヘッド（グループあたり `2 Q : 1 KV`、 $d = 128$ ）へ射影します。
- **単一トークン照合 `Exact-Q 4×4 → P=16` スコアリング**：各クエリトークンが 4 トークン平均＋RMS 正規化サブブロックキー（16 トークン物理ページあたり 4 個）と内積を取り、Prefill 時はスコア計算の*後*に 16 トークンのクエリタイルで因果 Tile-Max 集約を行います：

$$
\begin{aligned}
q_{t,g,r}^{\text{idx}} &= \mathrm{RMSNorm}_{q}\left(W_{Q,\text{idx}}^{(g,r)} h_t\right) \cr
\bar{k}_{s,g}^{\text{idx}} &= \mathrm{RMSNorm}_{k}\left(\frac{1}{\left|\mathcal{I}_s\right|} \sum_{j \in \mathcal{I}_s} W_{K,\text{idx}}^{(g)} h_j\right) \cr
w_{t,g,r}^{\text{idx}} &= \mathrm{softplus}\left(\left\langle w_{\text{head}}^{(g,r)}, h_t \right\rangle + \ln(e - 1)\right) \cr
S_{t,p}^{(g)} &= \max_{u \in \lbrace 0,1,2,3 \rbrace} \sum_{r=0}^{1} w_{t,g,r}^{\text{idx}} \mathrm{ReLU}\left(\frac{\left\langle q_{t,g,r}^{\text{idx}}, \bar{k}_{4p+u,g}^{\text{idx}} \right\rangle}{\sqrt{d}}\right) \cr
\mathcal{S}_{t,g} &= \mathcal{S}_{\text{anc}}(t) \cup \mathrm{TopK}_{p}\left(S_{t,p}^{(g)}, P_{\text{exact}} - \left|\mathcal{S}_{\text{anc}}(t)\right|\right)
\end{aligned}
$$

- **INT4 `4-Bit Index Cache` と非圧縮 BF16 メイン KV**：4 トークンインデックスキー $\bar{k} _ {s,g}^{\text{idx}}$ は INT4（`GGML Q4_0`）で保持され、128k 全 13 層でわずか **58.5 MiB**（256k で 117.0 MiB）です。`Top-K Page Select` は選択した `Page IDs` $\mathcal{S} _ {t,g}$ を非圧縮 `BF16 KV Cache` に渡して `Selected K, V` ページを抽出し、`Block-Sparse Attention` を実行します。
- **記号・添字の定義（`NoPE-Indexer`）**：
  - $t, j \in [0, N - 1]$ および $N$：クエリ位置 $t$ 、キャッシュ位置 $j \le t$ 、系列長 $N$ 。隠れ状態 $h _ t \in \mathbb{R}^{6656}$ 、ヘッド次元 $d = 128$ 。
  - $h \in [0, 31]$ 、 $g = \lfloor h / 16 \rfloor \in [0, 1]$ 、 $r \in [0, 1]$：メインクエリヘッド $h$ （32 個）、GQA KV グループ $g$ （2 グループ）、インデクサー用サブヘッド $r$ （2 個、重み $w _ {t,g,r}^{\text{idx}}$ ）。
  - $s \in [0, \lceil N / 4 \rceil - 1]$ 、 $p \in [0, \lceil N / 16 \rceil - 1]$ 、 $v _ p \in [1, 16]$：4 トークンサブブロック $s$ （区間 $\mathcal{I} _ s = [4s, \min(N, 4s + 4) - 1]$ ）と 16 トークン KV ページ $p$ （有効トークン数 $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ 、サブブロック $4p + u$ 、 $u \in \lbrace 0, 1, 2, 3 \rbrace$ ）。
  - $B _ {\text{exact}}$ 、 $P _ {\text{exact}}$ 、 $\mathcal{S} _ {t,g}$：厳密トークン予算 $B _ {\text{exact}}$ （デフォルト `4,096`、極限 `1,024`）、ページ枠 $P _ {\text{exact}}$ （ $\lfloor B _ {\text{exact}} / 16 \rfloor$ に等しく、`256` または `64` ページ）、選択ページ集合 $\mathcal{S} _ {t,g}$ （先頭・末尾アンカー $\mathcal{S} _ {\text{anc}}(t)$ と Top-K の和集合）。

### 4.2 Experimental 適応型背景要約と二重計上ゼロ Online-LSE 統合

![Global NoPE 層アーキテクチャと切替式 Background Summary ブロック図](assets/nope_indexer_background_summary.svg)

> **`[Experimental]` ステータス**：本番デフォルトでは背景要約は **OFF**（`MUSE_SPARSE_BACKGROUND_SUMMARY=0`、256k TTFT 26.6 s）です。`MUSE_SPARSE_BACKGROUND_SUMMARY=1` を指定すると、厳密ページ選択を一切削らずに `+12.5%` の追加要約枠（`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`）が有効になります。

各グローバル NoPE 層（`[3, 7, 11, ..., 51]`、`rope_theta = 0`）では、凍結バックボーンが $h _ t$ をスケール付き `qk_norm` クエリ／キー、バリュー、シグモイド出力ゲートへ写像し、選択トークン $\mathcal{T}(\mathcal{S} _ {t,g})$ 上の `Block-Sparse Attention` が最大ロジット $s _ {\max,\text{slc},t}^{(h)}$ 、対数分配和 $L _ {\text{slc},t}^{(h)}$ 、厳密分岐出力 $u _ {\text{slc},t}^{(h)}$ を出力します：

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

$N > B _ {\text{exact}}$ かつ `MUSE_SPARSE_BACKGROUND_SUMMARY=1`（ $r _ {\text{bg}} > 0$ ）のとき、学習パラメータ不要の 4 ステージで未選択トークンを要約します：

#### ステージ 1 —— 追加比率 `+r_bg` 要約バジェット（厳密ページ削減ゼロ）

厳密ページ枠 $P _ {\text{exact}}$ をそのまま維持し、未選択背景に追加スロット上限 $C _ {\text{bg}}$ （4k・ $r _ {\text{bg}} = 0.125$ で `+512` スロット）と最小二進レベル $m \ge 0$ を割り当てます：

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}}
\end{aligned}
$$

#### ステージ 2 —— パラメータ不要の 64 トークンモーメントと二進閉包

ストリーミング Triton カーネルが `block64` ごとの平均キー・平均バリュー・二乗キーエネルギー（128k 全層で合計 208 KB）を記録し、有効トークン数 $C _ b$ 重みの二進集約 $\mathcal{G} _ b$ 下で厳密に閉包します：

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

#### ステージ 3 —— 補集合マスクと 2 次モーメント対数分配補正

補集合マスク（`Complement Mask`）で超ブロック $\mathcal{P} _ b$ から選択済みページ $\mathcal{S} _ {t,g}$ を除外し（二重計上ゼロ）、 $t _ {\text{start}}$ 以降のブロックをマスクして残余トークン数 $n _ {\text{rem},t,b}^{(g)}$ を求め、ブロック内分散 $v _ {t,h,b}$ （ $\beta _ {\text{var}} = 0.35$ ）と REM 上包絡でノルム縮小を補正します：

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

#### ステージ 4 —— 集中度ハードゲート（`p_max`）とゲート前 Online-LSE 統合

鋭い検索・コピーヘッド（ $p _ {\max,t}^{(h)} \ge 0.25$ ）では背景重みを IEEE-754 厳密ゼロ（ $\lambda _ {\text{bg},t}^{(h)} = 0$ 、HBM 読込前に早期終了）とし、分散集約ヘッドのみ `gate_proj` と `o_proj` の直前で Online-LSE 統合します（ $\tau _ {\text{sharp}} = 0.25$ 、 $m _ {\text{sharp}} = 0.15$ 、 $\delta _ {\text{bg}} = -1.25$ ）：

$$
\begin{aligned}
p_{\max,t}^{(h)} &= \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) \cr
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{sharp}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_{\text{bg}} - L_{\text{slc},t}^{(h)}\right) \cr
u_{\text{fused},t}^{(h)} &= \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)} \cr
y_t &= W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
\end{aligned}
$$

- **記号・添字の定義（`[Experimental] 適応型背景要約`）**：
  - $\tilde{q} _ {t,h}$ 、 $\tilde{k} _ {j,g}$ 、 $v _ {j,g}$ 、 $g _ {t,h} \in \mathbb{R}^{d}$：スケール付き `qk_norm` クエリ（係数 `3.87`）、単位 RMS キー、バリュー、出力前シグモイドゲート（ $d = 128$ 、ヘッド $h \in [0, 31]$ 、グループ $g = \lfloor h / 16 \rfloor$ ）。
  - $r _ {\text{bg}}$ 、 $C _ {\text{bg}}$ 、 $m \ge 0$ 、 $B _ {\text{bg}}$ 、 $N _ {\text{bg}}$：追加要約比率 $r _ {\text{bg}}$ （デフォルト `0.125`）、スロット上限 $C _ {\text{bg}}$ 、 $\lceil N / (64 \cdot 2^m) \rceil \le C _ {\text{bg}}$ を満たす最小二進レベル $m$ 、超ブロック幅 $B _ {\text{bg}} = 64 \cdot 2^m$ 、有効超ブロック数 $N _ {\text{bg}}$ 。
  - $u$ 、 $\mathcal{B} _ u$ 、 $c _ u$ 、 $b \in [0, N _ {\text{bg}} - 1]$ 、 $\mathcal{G} _ b$ 、 $C _ b$ 、 $\mathcal{P} _ b$：基底 64 トークンブロック $u$ （集合 $\mathcal{B} _ u$ 、有効数 $c _ u \in [1, 64]$ ）と $2^m$ ブロック集合 $\mathcal{G} _ b$ を束ねる超ブロック $b$ （総有効数 $C _ b$ 、物理ページ集合 $\mathcal{P} _ b$ ）。
  - $\bar{k} _ b^{(m),(g)}$ 、 $\bar{v} _ b^{(m),(g)}$ 、 $e _ {K,b}^{(m),(g)}$：レベル $(m)$ における超ブロック $b$ の平均キー、平均バリュー、二乗キーエネルギー平均（ $(0)$ は基底 64 トークンモーメント）。
  - $t _ {\text{start}}$ 、 $n _ {\text{rem},t,b}^{(g)}$ 、 $\mu _ {t,h,b}$ 、 $v _ {t,h,b}$ 、 $s _ {t,h,b}^{\text{bg}}$：現在の 16 トークン Prefill タイル開始位置 $t _ {\text{start}}$ （Decode 時は $t$ ）、未選択残余トークン数 $n _ {\text{rem},t,b}^{(g)}$ 、平均ロジット $\mu _ {t,h,b}$ 、ブロック内分散 $v _ {t,h,b}$ 、REM 補正背景スコア $s _ {t,h,b}^{\text{bg}}$ 。
  - $s _ {\max,\text{slc},t}^{(h)}$ 、 $L _ {\text{slc},t}^{(h)}$ 、 $u _ {\text{slc},t}^{(h)}$ 、 $L _ {\text{bg},t}^{(h)}$ 、 $u _ {\text{bg},t}^{(h)}$：選択分岐の最大ロジット・対数分配和・出力と、背景分岐の対数分配和・出力。
  - $p _ {\max,t}^{(h)}$ 、 $g _ {\text{ent},t}^{(h)}$ 、 $\lambda _ {\text{bg},t}^{(h)}$ 、 $u _ {\text{fused},t}^{(h)}$ 、 $y _ t$：選択分岐ピーク確率質量、集中度ゲート、Online-LSE 背景重み、ゲート前統合ベクトル、最終層出力 $y _ t$ 。

### 4.3 学術文献と理論的系譜

- **粗圧縮＋細選択の分岐分解**：**DeepSeek Native Sparse Attention (NSA)**（Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)）および **InfLLM-v2**（2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)）に基づき、39/52 層が `SWA-2048` を備えるためグローバル層では 2 分岐へ簡素化し、厳密ページを削らない追加 `+r_bg` バジェットを採用しています。
- **非正規化キー累積量とパラメータ不要の二進ピラミッド**：**Dynamic Mask Attention (DMA)**（2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)）および **Dynamic Memory Compression (DMC)**（Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636)）を発展させ、厳密閉包するキーエネルギー $e _ K$ の 2 次モーメントで単位 RMS キー平均の縮小を補正します。
- **補集合マスク・ $+\ln n _ {\text{rem}}$ 多重度補正・ゲート前 Online-LSE 統合**：**Online Softmax**（Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）および **FlashAttention**（Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）に **Clustered / Multipole Attention**（Vyas et al., 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825)；Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)）の対数質量補正を組み合わせ、補集合マスクと $p _ {\max}$ ニードル保護を導入しています。

---

## 5. リポジトリ構成と HuggingFace ウェイト

- [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) および [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：公式公開ウェイト（無損失マスター `nope_indexer_bf16.safetensors` 131.72 MiB、`nope_indexer_fp8.safetensors` 68.38 MiB、`nope_indexer_f16.gguf`、`nope_indexer_q8_0.gguf`；Git リポジトリ内バイナリ重みゼロ）と SHA-256 マニフェスト。
- `src/muse_sparse/`：コア `NoPE-Indexer` モジュール、`vLLM` プラグイン、Triton カーネル、GGUF 融合・出力ツール、評価スイート。
- `llama_cpp/`：ネイティブ C++/CUDA `llama.cpp` パッチ、ワンコマンドビルドスクリプト、ガイド（[`llama_cpp/README.md`](llama_cpp/README.md)）。
- `scripts/` および `docker/`：GGUF エクスポーター（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、チャート生成（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、Docker 起動（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）、OpenAI API 検証（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` および `results/`：詳細ベンチマーク・設計レポート（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）と生 JSON データ。
- `tests/`：単体・カーネル・`llama.cpp`・GGUF 融合・Docker・ドキュメント自動テスト（`python3 -m unittest discover -s tests -p "test_*.py"`）。
- *アーカイブ*：初期プロトタイプとネガティブ結果の記録は [`archive/README.md`](archive/README.md) に保存されています。

---

## 6. コラボレーター

<p>
  <a href="https://x.com/798145343h/status/2117498752202133939">
    <img src="assets/gemini_collaborator.jpg" alt="Gemini コラボレーターアバター" width="108" align="left" />
  </a>
  <strong>Gemini</strong> —— 本プロジェクトの AI 研究・エンジニアリング共同制作者。スパースアテンション設計、融合 Triton／CUDA カーネル最適化、GGUF 融合ツール、および長文脈ベンチマーク評価を共同担当。<br/>
  <sub>キャラクターデザイン：<a href="https://space.bilibili.com/4168597">ZipZipPipe</a> · <a href="https://x.com/798145343h/status/2117498752202133939">イラスト出典</a> · イラストは <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> ライセンス（非営利・継承）のもとで許諾されています。</sub>
</p>
<br clear="left"/>

---

## 7. ライセンス

本プロジェクトは **MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`、仕様：[LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)）のもとで公開されています。詳細は [`LICENSE`](LICENSE) をご覧ください。Meta のベース `Muse-Glimmer-1.5-30B` チェックポイントは読み取り専用であり Meta の上流モデルライセンスに従います。Gemini キャラクターイラスト（`assets/gemini_collaborator.jpg`、作者 [ZipZipPipe](https://space.bilibili.com/4168597)）は別途 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ライセンスに従います。
