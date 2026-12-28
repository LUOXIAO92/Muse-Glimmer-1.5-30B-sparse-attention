# Muse-Glimmer-1.5-30B スパースアテンション（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**

**`NoPE-Indexer`** は、Meta の **`Muse-Glimmer-1.5-30B`** 向けに設計されたドロップイン・スパースアテンション機構、融合 Triton Prefill/Decode ランタイム、ワンクリック・マルチモーダル `vLLM` Docker サーバー、および逆量子化ゼロの `GGUF v3` インジェクター／エクスポーターです。**13 のグローバル NoPE 層**のみをルーティングし、**`30.5B` 言語バックボーン**（39 のローカル `SWA-2048` 層・固定 `78 MiB` KV を含む）と **`1.8B ViT-G/14` ビジョンエンコーダを 100% 凍結**したまま（LoRA 不要、`seq_len <= budget` では元のアテンションをそのまま実行し短文ドリフトゼロ）、単一の **`68.38 MiB` `FP8` チェックポイント**から単一 32 GB GPU 上の **4-bit `NVFP4` および `GGUF Q4_K_M`** へゼロショット（再学習 `0` ステップ）転移します。

- **HuggingFace 公開ウェイト（`safetensors` および単独コンパニオン `GGUF v3`）**：[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)
- **エンドツーエンド速度（`1k–256k`）・`39-SWA` 層内訳・4-Bit 量子化ベンチマーク詳細レポート（`±1σ` SE 付き）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（生データ：[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **サービング設定および `BF16 / GGUF v3` エクスポート完全ガイド**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## 目次

- [1. ベンチマークとエンドツーエンド速度（1k–256k）](#1-ベンチマークとエンドツーエンド速度1k256k)
- [2. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング](#2-クイックスタートワンクリックマルチモーダル-vllm-docker-サービング)
- [3. ワンクリック・コミュニティ量子化 GGUF 融合と GGUF v3 エクスポート](#3-ワンクリックコミュニティ量子化-gguf-融合と-gguf-v3-エクスポート)
- [4. 技術リファレンス：アーキテクチャ・Background Summary 数理と文献系譜](#4-技術リファレンスアーキテクチャbackground-summary-数理と文献系譜)
  - [4.1 分離型純粋 NoPE 4×4 → P=16 ページインデクサー](#41-分離型純粋-nope-44--p16-ページインデクサー)
  - [4.2 適応型 Background Summary と二重計上ゼロ Online-LSE 統合](#42-適応型-background-summary-と二重計上ゼロ-online-lse-統合)
  - [4.3 学術文献と理論的系譜](#43-学術文献と理論的系譜)
- [5. リポジトリ構成と同梱ウェイト](#5-リポジトリ構成と同梱ウェイト)
- [6. ライセンス](#6-ライセンス)

---

## 1. ベンチマークとエンドツーエンド速度（1k–256k）

![NoPE-Indexer 4-Bit 量子化ヒーローベンチマーク（±1σ 誤差棒付き）](assets/nope_indexer_quantized_hero.png)

![全線形 1k-256k エンドツーエンド速度と 39-SWA 層内訳チャート（±1σ 誤差棒付き）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **等比例線形 X 軸の視覚比較チャート**（`0→256k` / `0→128k`）：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) —— 真のトークン比例 X 軸および線形 Y 軸（`≥64k` が `0–256k` 全体の `75%` を占め、`O(N)` 直線と `O(N²)` 放物線の差を可視化）による比較図。

- **厳密に統制されたゼロショット条件と `4-Bit Index Cache`（`72 B/vec`）**：`NVFP4` と `GGUF Q4_K_M` の両エンジンは、**完全に同一の `68.38 MiB` `FP8` `NoPE-Indexer` 重み**（[`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors)、再学習 `0` ステップ・実行時 `FP32` 展開）、**完全に同一の非圧縮 `BF16` メイン KV キャッシュ**（13 グローバル層で `128k` 時 `1,664 MiB`・`256k` 時 `3,328 MiB`、および 39 ローカル `SWA-2048` 層の固定 **`78 MiB`**）、さらに **完全に同一の `72 B/vec` `4-Bit Index Cache`**（`128k` でわずか **`58.5 MiB`**、`256k` で `117.0 MiB`、`BF16` 比 `3.56×` 削減：`NVFP4` は `FP4`、`GGUF Q4_K_M` は `INT4`）を共有しています。すべての速度・層内訳パネルは**厳密な線形 Y 軸**と **`±1σ`** 標準誤差（SE）バーを採用しています。
- **全線形 `1k → 256k` エンドツーエンド `TTFT` とプリフィル速度（単一 32 GB GPU）**：
  - **本番 `vLLM V1 + FULL CUDAGraph`**（`NVFP4`、`14.59 GiB` 重み、プレフィックスキャッシュ `0%`）：Full Attention のプリフィル速度は **`-64.6%`** 急落し（`11,238 → 3,977 tok/s`）、`256k` TTFT は **`65.9 ± 0.10 s`** に達します。`NoPE-Indexer` は `256k` でも `7,765–8,757 tok/s` の水平プラトーを維持し、`256k` TTFT を **`33.8 ± 0.08 s`**（`4k` 標準、`1.95×`）・**`30.9 ± 0.06 s`**（`4k BG OFF`、`2.13×`）・**`29.9 ± 0.13 s`**（`1k BG OFF`、`2.20×`）へ短縮（1 リクエストあたり **`32.2–36.0 秒`** 削減）。
  - **`GGUF Q4_K_M` 静的 KV＋52 層 `CUDAGraph`**（`15.74 GiB` 重み、`256k` ピーク VRAM `21.66 GiB`）：Full Attention は **`-31.5%`** 低下（`3,567 → 2,444 tok/s`、`256k` TTFT **`107.2 ± 0.06 s`**）する一方、`NoPE-Indexer` は **`3,298–3,369 tok/s`** を維持し、`256k` TTFT を **`79.5 ± 0.02 s`**（`4k` 標準、`1.35×`）・**`78.9 ± 0.00 s`**（`4k BG OFF`、`1.36×`）・**`77.8 ± 0.01 s`**（`1k BG OFF`、`1.38×`）へ短縮します。
- **`1k → 256k` `CUDAGraph Decode TPS`（単一ストリーム＆並列）**：39 の `SWA-2048` 層が `2,048` 窓を飽和させる `1k → 2k` の段差（`vLLM` `75.1 → 68.8 tok/s`、`GGUF Q4_K_M` `56.1 → 55.0 tok/s`）以降、融合 4-bit `NoPE-Indexer` が長文脈で逆転し、`256k` 単一ストリーム TPS を `vLLM` で `58.3` から **`63.8–64.8 tok/s`**（`+9.4%..+11.1%`）、`GGUF Q4_K_M` で `49.1` から **`51.8–52.2 tok/s`**（`+5.5%..+6.3%`）へ引き上げます（並列 `vLLM` でも `64k (c=4)` で **`243.2–247.4 vs 234.4 tok/s`** `+3.7%..+5.5%`、`128k (c=2)` で **`123.4–125.8 vs 118.1 tok/s`** `+4.5%..+6.5%`）。
- **`39` 層 `SWA-2048` 対 `13` 層グローバル対 `52` 層 MLP の 3 分割内訳（`1k → 128k`）**：39 の `SWA-2048` 層は厳密な線形（`86.7 ms → 5.68 s`）を保つ一方、わずか 13 のグローバル Full Attention 層が `64k` で全 39 層の SWA に並び（各 `2.83 s`、`26.8%`）、`128k` では `39-SWA`（`22.4%`）と `52-MLP`（`38.5%`）を抜いて最大コスト（`9.95 s`、`NVFP4` の **`39.2%`**）となります。`NoPE-Indexer` はこれら 13 層を **`2.63×–3.63×`**（`NVFP4`）および **`2.69×–3.57×`**（`GGUF Q4_K_M`）高速化して再び `39-SWA` 未満へ収めます（両エンジンの全体速度比はアムダールの法則に従い、ハードウェア `W4A4` `NVFP4` の `52-MLP` 比率 `38.5%` に対しソフトウェア逆量子化 `GGUF Q4_K_M` は `65.0%` を占めます）。
- **`BF16 Full Attention` との統計的パリティ（`±1σ` SE）**：**`4,096` デフォルト予算**（`128k` 時 `32×` 圧縮）において、`NVFP4` と `GGUF Q4_K_M` は 4 段階長 `RULER`（`16k–128k`, `n=52`）で **`99.0 ± 0.8%`** および **`98.5 ± 1.1%`**（`BG OFF` `99.4 ± 0.6%`；`128k` は `99.2 ± 0.8%`・`96.2 ± 3.9%` 対 `BF16 Full` `100.0%`）を達成し、`MLCR 94.4k`（`n=28`：`75.0 ± 8.2%`・`71.4 ± 8.5%` 対 `78.6 ± 7.8%`）、`MMMU Pro`（`n=60`：`63.3 ± 6.2%`・`71.7 ± 5.8%` 対 `61.7 ± 6.3%`）、`ScreenSpot-Pro`（`n=48`：`64.6 ± 6.9%`・`66.7 ± 6.8%` 対 `62.5 ± 7.0%`）すべてで **`BF16 Full Attention`** の `±1–1.5σ` 内に重なります（4-bit 量子化が `BF16` を超えると主張するのではなく、有限サンプル二項分散内の**統計的パリティ**を示します）。
- **`262,144` トークン `32k` KL と極限 `1k` `Background Summary ON/OFF`**：`n=8` 本のホールドアウト `32k` 軌道（`262,144` トークン）で、`GGUF Q4_K_M` の対 `BF16 Full` 稠密量子化フロアは **`0.0556 ± 0.0290`** となり、`NVFP4`（**`0.1724 ± 0.1490`**）より **`3.10×`** 低く（バックボーン内 `4k`/`1k` スパース KL も `0.0174`/`0.0538` 対 `0.0425`/`0.0896`）、**`W4A16 + Q6_K`** の滑らかな活性化と **`W4A4`** 動的 4-bit MLP 量子化の物理差を純粋に分離します。極限 `1,024`（`1k`）予算では、`MUSE_SPARSE_BACKGROUND_SUMMARY=1`（`ON`）が `32k` 分散長文書 KL を **`-3.1%`**（`NVFP4`）／**`-8.7%`**（`GGUF Q4_K_M`）削減し `MMMU Pro @ 1k`（`65.0%` / `66.7%`）を支える一方、`=0`（`OFF`）は予算の `100%` を厳密 `16` トークンページへ配分し `2.20×` の `256k` TTFT と鋭い局所検索（`ScreenSpot-Pro @ 1k`：`64.6%` vs `60.4%`）を実現します。

---

## 2. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング

読み取り専用の `Muse-Glimmer-1.5-30B-NVFP4` チェックポイントを、**Vision + Text フルマルチモーダル対応**（デフォルト `LANGUAGE_MODEL_ONLY=0`）の OpenAI 互換 `vLLM` サーバーとして Docker Compose で即座に起動できます：

```bash
cp .env.example .env
# .env 内の MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 を設定して起動：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **デフォルト設定**：`MUSE_SPARSE_MODE=nope_indexer`、`MUSE_SPARSE_BUDGET=4096`、`MUSE_SPARSE_BACKGROUND_SUMMARY=1`、`MUSE_SPARSE_INDEX_CACHE=fp4`、`LANGUAGE_MODEL_ONLY=0`、`LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`。
- **極限 `1k` 予算（Background Summary OFF）**：`MUSE_SPARSE_BUDGET=1024 MUSE_SPARSE_BACKGROUND_SUMMARY=0 docker compose up -d`。
- **テキスト専用モード（任意）**：`LANGUAGE_MODEL_ONLY=1` を指定すると `1.8B ViT-G/14` ビジョンエンコーダの読み込みを省略できます。
- **エンドポイント検証（`/health`、`/v1/models`、`/v1/chat/completions`、長文ニードル検索、画像理解）**：

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

全 19 項目の Docker 環境変数リファレンス：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)。

---

## 3. ワンクリック・コミュニティ量子化 GGUF 融合と GGUF v3 エクスポート

### 方法 A：事前量子化済みコミュニティ GGUF へのワンクリック融合（`inject-gguf`、推奨：BF16 不要・再量子化ゼロ）

`NoPE-Indexer` は `30.5B` 言語バックボーンを **100% 凍結**するため、`61 GB` の `BF16` チェックポイントを用意したり `BF16` に戻して再量子化したりすることなく、[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) の `inject-gguf` サブコマンドで任意のコミュニティ量子化済み単一 `.gguf` または分割 `*-00001-of-0000N.gguf`（`GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4` など）へ 13 層インデクサーを直接融合できます。すべてのベース量子化テンソルは **100% ビット完全一致でストリーミング転写**され（ホスト RAM `< 128 MiB`、公式 `0..39` およびカスタム `ggml_type` ブロック・`imatrix`／トークナイザメタデータを完全保持し `general.architecture` を自動検出；標準 `f16` で `+127.4 MiB`、`--indexer-type q8_0` で `+67.7 MiB`、任意の `--include-background-summary` で `+4.3 MiB`）、必須引数 `--indexer-path` には HuggingFace `repo_id`（自動取得）、ローカル `.safetensors`、単独コンパニオン `.gguf`（`./nope_indexer_f16.gguf`）、またはダウンロード済み HuggingFace フォルダを明示指定します：

```bash
# 1. HuggingFace Hub から自動取得して単一コミュニティ量子化 GGUF へ直接融合（ローカル ./nope_indexer_fp8.safetensors や ./nope_indexer_f16.gguf も指定可能）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. ローカル重みを用いてマルチシャード分割コミュニティ GGUF へ融合（1..N シャード自動検出、任意の Q8_0 + Background Summary）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0 --include-background-summary

# 3. ベース量子化ヒストグラムおよび注入された NoPE-Indexer メタデータ・テンソルの検証：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方法 B：凍結 BF16 パッケージ化と GGUF v3 直接エクスポート（`merge-bf16` / `export-gguf`）

HuggingFace `BF16` ディレクトリから構築する場合は、読み取り専用の凍結ベースシャードを変更せずゼロコピーで `NoPE-Indexer` コンパニオンシャード（`model-sparse-indexer.safetensors`）とパッケージ化し、標準準拠の **`GGUF v3`** バイナリ（`blk.{bid}.indexer.*` テンソルおよび `{arch}.attention.indexer.*` メタデータ付き；`export-standalone-gguf` や HuggingFace 公開用バンドル生成 `prepare-hf-release` は [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) を参照）をストリーミング出力できます：

```bash
# 1. 凍結 BF16 ベースシャード + NoPE-Indexer コンパニオンシャードのゼロコピー構築：
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. 完全 GGUF v3 バイナリのストリーミング出力（単独出力は export-standalone-gguf）：
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. GGUF v3 ヘッダー・32 バイト整列・メタデータ・インデクサーテンソル仕様の検証：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

- **GGUF ランタイムに関する注記**：第 1 節の `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` ベンチマークは、読み取り専用の公式 Meta `BF16` チェックポイントからオンメモリ量子化した当社のビット厳密 PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` エンジン（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）上で計測し、あわせて上記の検証済み `GGUF v3` バイナリエクスポーターを提供しています（最新版の上流 `llama.cpp` は稠密 `muse-glimmer` アーキテクチャをネイティブサポートし同名の `blk.{bid}.indexer.*` / `{arch}.attention.indexer.*` GGUF スロットを定義済みですが、`muse-glimmer.cpp` への `NoPE-Indexer` スパースルーティング演算子の接続は未実装です）。

---

## 4. 技術リファレンス：アーキテクチャ・Background Summary 数理と文献系譜

### 4.1 分離型純粋 NoPE 4×4 → P=16 ページインデクサー

![NoPE-Indexer アーキテクチャ図](assets/nope_indexer_architecture.png)

- **`k_proj` ボトルネックを回避し、`6,656` 次元の隠れ状態から直接射影**：`Muse-Glimmer-1.5-30B` の 13 グローバル NoPE 層は `16:1` GQA（`32 Q : 2 KV`、`head_dim = 128`）を採用しており、通常の `k_proj` は `256` 次元まで圧縮されます。`NoPE-Indexer` は正規化後の `6,656` 次元隠れ状態から直接、独立した純粋 NoPE（`rope_theta = 0`）インデクサーヘッド（KV グループあたり `2 Q : 1 KV`、`d = 128`）へ射影し、語彙・エンティティ特徴を損なわずに保持します。
- **厳密単一トークン照合 `Exact-Q 4×4 → P=16`（クエリ平均希釈・偽陽性バウンディングボックスを排除）**：すべてのクエリトークンが厳密な自身の `q_t` で `4` トークン線形平均＋単位 RMS 正規化サブブロックキーをスコアリングし（`16` トークン物理ページあたり `4` サブブロック）、4 サブブロックの最大値をページスコアとします。Prefill 時はドット積計算の*後*に `16` トークンのクエリタイルで因果 **Tile-Max** 集約を行うため、クエリ希釈や高エントロピー干渉による偽陽性を根本から解消します。
- **`4-Bit Index Cache`（`FP4` / `INT4`）と非圧縮 `BF16` メイン KV**：`4` トークンサブブロックキーを `72 B/vec` で保持するため `128k` 全 13 層でも `58.5 MiB` に収まり、メインアテンションは非圧縮 `BF16` 物理 KV ページを直接参照します。

### 4.2 適応型 Background Summary と二重計上ゼロ Online-LSE 統合

![Global NoPE 層アーキテクチャと切替式 Background Summary ブロック図](assets/nope_indexer_background_summary.svg)

全 13 個のグローバル NoPE 層（`[3, 7, 11, ..., 51]`、`32 Q : 2 KV`、GQA グループ $g = \lfloor h / 16 \rfloor$、ヘッド次元 $d = 128$、`rope_theta = 0`）において、凍結バックボーンは入力正規化後の隠れ状態 $h _ t \in \mathbb{R}^{6656}$ をスケール付き `qk_norm` クエリ・キー、バリュー、および出力前シグモイドゲート（`gate_proj`）へ写像します：

$$
\tilde{q}_{t,h} = 3.87 \mathrm{QKNorm}\left(W_Q^{(h)} h_t\right), \qquad \tilde{k}_{j,g} = \mathrm{QKNorm}\left(W_K^{(g)} h_j\right), \qquad v_{j,g} = W_V^{(g)} h_j, \qquad g_{t,h} = \sigma\left(W_{\text{gate}}^{(h)} h_t\right)
$$

系列長 $N > B _ {\text{eff}}$ かつ `MUSE_SPARSE_BACKGROUND_SUMMARY=1` のとき、`NoPE-Indexer` は厳密 `P = 16` ページ集合 $\mathcal{S} _ {t,g}$ （固定アンカー $\mathcal{S} _ {\text{anc}}$ と Top-K 検索ページ $\mathcal{S} _ {\text{topk}}$ の和集合）を選択し、未選択の過去トークンを以下の 4 ステージで圧縮・統合します：

#### ステージ 1 —— 64 トークン価値顕著性・ブロック内スロット残差プーリング

連続する `64` 個の KV トークン（`4` 個の `P = 16` 物理ページ、有効トークン数 $c _ n = \min(64, N - 64n)$）ごとに、KV ヘッド $g$ 別の価値顕著性重み $\pi _ {n,i}^{(g)}$ （パディング領域 $i \ge c _ n$ は $-\infty$ マスク）と学習可能なブロック内スロット埋め込み $E _ K$ および $E _ V$ （次元 $\mathbb{R}^{64 \times 128}$）を持つゼロ初期化 `SiLU` スロット残差 MLP により基底要約を生成します：

$$
\pi_{n,i}^{(g)} = \frac{\exp\left(\langle w_{\text{sal}}^{(g)}, V_{n,i}^{(g)} \rangle\right)}{\sum_{j=0}^{c_n - 1} \exp\left(\langle w_{\text{sal}}^{(g)}, V_{n,j}^{(g)} \rangle\right)}, \qquad \phi_K^{(g)}(z) = W_{\text{bg},K2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},K1}^{(g)} z\right), \qquad \phi_V^{(g)}(z) = W_{\text{bg},V2}^{(g)} \mathrm{SiLU}\left(W_{\text{bg},V1}^{(g)} z\right)
$$

$$
\bar{K}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\left(\tilde{K}_{n,i}^{(g)} + E_{K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{c_n - 1} \pi_{n,i}^{(g)} \left(V_{n,i}^{(g)} + \phi_V^{(g)}\left(V_{n,i}^{(g)} + E_{V,i}^{(g)}\right)\right)
$$

#### ステージ 2 —— 追加パラメータ不要の二進ピラミッドとアクティブ予算保存

適応型スロット上限 $C _ {\max}$ （`1k` 時 `64`、`2k` 時 `128`、`4k` 時 `512`、`8k+` 時 `1,024`）のもと、**追加学習パラメータゼロ**でグループ $\mathcal{G} _ b$ をスパン $B _ {\text{bg}} = 64 \cdot 2^m$ の二進超ブロックへ集約し、要約スロット数 $N _ {\text{bg}}$ が超長文脈でも厳密 `P = 16` ページ枠を圧迫しないよう保証します：

$$
C_{\text{eff}} = \min\left(\lceil N / 64 \rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}}\right), \qquad m = \max\left(0, \left\lceil \log_2\left(\frac{N}{64 \cdot C_{\text{eff}}}\right) \right\rceil\right), \qquad N_{\text{bg}} = \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{eff}}
$$

$$
\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{K}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u \bar{V}_u^{(0),(g)}}{\max\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{dyn}} + N_{\text{bg}} \le B_{\text{eff}}
$$

#### ステージ 3 —— 非重複残余カウントと二重計上ゼロの対数質量バイアス

超ブロック $b$ 内の物理ページ集合 $\mathcal{P} _ b$ （各ページの有効トークン数 $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$）から選択済みページ $\mathcal{S} _ {t,g}$ を除外して残余トークン数 $n _ {\text{rem},t,b}^{(g)}$ を算出し（二重計上ゼロ）、現在の Prefill クエリタイル開始位置 $t _ {\text{start}}$ 以降と重なるブロックをゼロマスク（未来トークン漏洩ゼロ）したうえで、 $n _ {\text{rem},t,b}^{(g)} > 0$ の超ブロックにのみ対数質量バイアス $+\ln n _ {\text{rem},t,b}^{(g)}$ を加算します：

$$
n_{\text{rem},t,b}^{(g)} = \mathbb{I}\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} v_p, \qquad s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \frac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}
$$

$$
L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}} - 1} \exp\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}
$$

#### ステージ 4 —— ゲート前較正付き Online-LSE 分割統合とランタイム切替

厳密選択ページ出力 $u _ {\text{slc},t}^{(h)}$ および対数分配和 $L _ {\text{slc},t}^{(h)}$ に、未選択総トークン数 $N _ {\text{rem},t}^{(g)}$ に基づく長文脈残余スケール $\gamma _ {\text{rem},t}^{(g)}$ とヘッド別クエリ・ゲート較正項 $\psi _ {t,h}$ を組み合わせ、**凍結乗算ゲート**（`gate_proj`）および出力射影（`o_proj`）の**直前**で $O(1)$ レジスタ演算により 2 分割凸結合します：

$$
\gamma_{\text{rem},t}^{(g)} = \min\left(1, \frac{B_{\text{slc}}}{\max\left(1, N_{\text{rem},t}^{(g)}\right)}\right), \qquad \psi_{t,h} = \delta_h + \left\langle w_{\psi,h}, [\tilde{q}_{t,h} ; g_{t,h}] \right\rangle, \qquad \lambda_{\text{bg},t}^{(h)} = \sigma\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right)
$$

$$
u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)}, \qquad y_t = W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
$$

同一の `68.38 MiB` チェックポイント上で `MUSE_SPARSE_BACKGROUND_SUMMARY=0` を指定すると $N _ {\text{bg}} = 0$ かつ $\lambda _ {\text{bg},t}^{(h)} = 0$ （すなわち $u _ {\text{fused},t}^{(h)}$ が $u _ {\text{slc},t}^{(h)}$ と一致）となり、アクティブ予算 $B _ {\text{eff}}$ の `100%` が厳密 `P = 16` ページへ割り当てられます。

### 4.3 学術文献と理論的系譜

`Background Summary` は、確立された 3 つのスパースアテンションおよび厳密ソフトマックス分割統合理論を統合し、`Muse-Glimmer-1.5-30B` の凍結グローバル NoPE（`rope_theta = 0`）ゲート付きアーキテクチャへ適応させた設計です：

- **粗圧縮＋細選択の分岐分解とブロック内スロット残差 MLP**：**DeepSeek Native Sparse Attention (NSA)**（Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025）および **InfLLM-v2**（2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)）に基づき、`39/52` 層が既にハードウェア `SWA-2048` 局所アテンションを実行しているためグローバル NoPE 層では 2 分岐へ簡素化し、回転位置埋め込みなし（`rope_theta = 0`）でもブロック内語順を保持できるよう学習可能な 64 スロット位置埋め込み $E _ K$ と $E _ V$ を導入しています。
- **価値駆動型顕著性プーリング・非正規化キー累積量上限・パラメータ不要の二進ピラミッド**：バリュー顕著性重み付けは **Dynamic Mask Attention (DMA)**（2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)）および **Dynamic Memory Compression (DMC)**（Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024）に着想を得ており、圧縮キーを非正規化のまま保持することで Jensen の対数分配キュムラント不等式を満たし（プーリング後の `qk_norm` 歪みを回避）、追加パラメータゼロの $64 \cdot 2^m$ 二進ピラミッドにより `128k–1M` 文脈へ拡張しています。
- **非重複補集合マスキング・ $+\ln n _ {\text{rem}}$ 多重度バイアス・ゲート前 `Online-LSE` 分割統合**：2 分割の厳密な対数分配リスケーリングは **Online Softmax**（Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）および **FlashAttention**（Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022）に従い、これに **Clustered / Multipole Attention**（Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825)；Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)）のクラスタ濃度対数質量補正 $+\ln n _ {\text{rem}}$ を組み合わせ、さらに超ブロック $\mathcal{P} _ b$ から選択済みページ $\mathcal{S} _ {t,g}$ を除外する厳密な補集合マスキング（二重計上ゼロ）を加えて凍結乗算ゲート `gate_proj` の直前で統合しています。

---

## 5. リポジトリ構成と同梱ウェイト

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) および [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：同梱の `68.38 MiB` `FP8` パック済み 13 層 `NoPE-Indexer` ウェイトと SHA-256 マニフェスト。
- `src/muse_sparse/`：アクティブな `NoPE-Indexer` パッケージ（`attention/nope_indexer.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `replay/train_nope_indexer.py`, `eval/nope_indexer_quantized_suite.py`）。
- `scripts/` および `docker/`：チャート生成（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、`BF16 / GGUF v3` エクスポート（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、Docker ランチャー（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）、OpenAI API 検証（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` および `results/`：定量レポート（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）と生ベンチマーク JSON（[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：CPU 実行可能な単体・サービング/Docker・公開衛生・多言語 README 自動テスト（`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`）。
- *開発履歴の補足*：初期の探索的スパース手法およびネガティブ結果の分析は、参考資料として [`archive/README.md`](archive/README.md) にアーカイブされています。

---

## 6. ライセンス

本プロジェクトは **MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`、仕様：[LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)）のもとで公開されています。詳細は [`LICENSE`](LICENSE) をご覧ください。Meta のベース `Muse-Glimmer-1.5-30B` チェックポイントは厳格に読み取り専用として扱われ、Meta の上流モデルライセンスに従います。
