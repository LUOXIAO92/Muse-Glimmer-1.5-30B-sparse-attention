# Muse-Glimmer-1.5-30B スパースアテンション（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**

**`NoPE-Indexer`** は、Meta の **`Muse-Glimmer-1.5-30B`** 向けに設計されたドロップイン・スパースアテンション機構、ホスト同期ゼロの融合 Triton Prefill/Decode ランタイム（`vLLM 0.36.0` および `GGUF Q4_K_M`）、ネイティブ C++/CUDA `llama.cpp` バックエンド（`Q4_0 __dp4a` + FP16 `WMMA` TensorCore）、ワンクリック・マルチモーダル Docker サーバー、および逆量子化ゼロの `GGUF v3` インジェクター／エクスポーターです。**13 のグローバル NoPE 層**のみをルーティングし、**`30.5B` 言語バックボーン**（39 のローカル `SWA-2048` 層・固定 `78 MiB` KV を含む）と **`1.8B ViT-G/14` ビジョンエンコーダを 100% 凍結**したまま（LoRA 不要、`seq_len <= budget` では元のアテンションをそのまま実行し短文ドリフトゼロ）、単一の **`68.38 MiB` `FP8` チェックポイント**と共通デフォルト **`INT4`（`GGML Q4_0`、`72 B/vec`）`4-Bit Index Cache`** により、単一 32 GB GPU 上の **4-bit `NVFP4` および `GGUF Q4_K_M`** へゼロショット（再学習 `0` ステップ）転移します。

- **HuggingFace 公開ウェイト（`BF16` 無損失マスター・`FP8`・単独コンパニオン `GGUF v3`）**：[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer)（`131.72 MiB` `nope_indexer_bf16.safetensors`、`68.38 MiB` `nope_indexer_fp8.safetensors`、`nope_indexer_f16.gguf`、`nope_indexer_q8_0.gguf`；初回実行時に `BF16` 優先で自動解決・キャッシュ）
- **エンドツーエンド速度（`1k–256k`）・ネイティブ `llama.cpp`・`n=233` 対比較 `bg_ratio` スイープ・4-Bit 量子化ベンチマーク詳細レポート（`±1σ` SE 付き）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（生データ：[`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json)、[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **サービング設定・`BF16 / GGUF v3` エクスポート・ネイティブ C++/CUDA `llama.cpp` 完全ガイド**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) および [`llama_cpp/README.md`](llama_cpp/README.md)

---

## 目次

- [1. ベンチマークとエンドツーエンド速度（1k–256k）](#1-ベンチマークとエンドツーエンド速度1k256k)
- [2. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング](#2-クイックスタートワンクリックマルチモーダル-vllm-docker-サービング)
- [3. コミュニティ量子化 GGUF 融合・GGUF v3 エクスポート・ネイティブ C++/CUDA llama.cpp](#3-コミュニティ量子化-gguf-融合gguf-v3-エクスポートネイティブ-ccuda-llamacpp)
- [4. 技術リファレンス：アーキテクチャ・適応型背景要約の数理と文献系譜](#4-技術リファレンスアーキテクチャ適応型背景要約の数理と文献系譜)
  - [4.1 分離型純粋 NoPE 4×4 → P=16 ページインデクサー](#41-分離型純粋-nope-44--p16-ページインデクサー)
  - [4.2 Experimental 適応型背景要約と二重計上ゼロ Online-LSE 統合](#42-experimental-適応型背景要約と二重計上ゼロ-online-lse-統合)
  - [4.3 学術文献と理論的系譜](#43-学術文献と理論的系譜)
- [5. リポジトリ構成と HuggingFace ウェイト](#5-リポジトリ構成と-huggingface-ウェイト)
- [6. ライセンス](#6-ライセンス)

---

## 1. ベンチマークとエンドツーエンド速度（1k–256k）

![NoPE-Indexer 4-Bit 量子化ヒーローベンチマーク（±1σ 誤差棒付き）](assets/nope_indexer_quantized_hero.png)

![全線形 1k-256k エンドツーエンド速度と 39-SWA 層内訳チャート（±1σ 誤差棒付き）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **等比例線形 X 軸の視覚比較チャート**（`0→256k` / `0→128k`）：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) —— 真のトークン比例 X 軸および線形 Y 軸（`≥64k` が `0–256k` 全体の `75%` を占め、`O(N)` 直線と `O(N²)` 放物線の差を可視化）による比較図。

- **共通デフォルト `INT4` `4-Bit Index Cache`（`72 B/vec`）と本番デフォルト設定**：3 つのランタイムすべて（`vLLM 0.36.0 NVFP4`、ネイティブ C++/CUDA `llama.cpp Q4_K_M`、リポジトリ内蔵 `GGUF Q4_K_M`）が、[`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) で公開されている**完全に同一の 13 層 `NoPE-Indexer` 重み**（無損失 `131.72 MiB` `nope_indexer_bf16.safetensors` マスターおよび軽量 `68.38 MiB` `nope_indexer_fp8.safetensors`、SHA-256 マニフェストは [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)、再学習 `0` ステップ）、**完全に同一の非圧縮 `BF16` / `F16` メイン KV キャッシュ**（13 グローバル層で `128k` 時 `1,664 MiB`・`256k` 時 `3,328 MiB`、および 39 ローカル `SWA-2048` 層の固定 **`78 MiB`**）、さらに **共通デフォルト `INT4`（`GGML Q4_0`、`72 B/vec`）`4-Bit Index Cache`**（`128k` でわずか **`58.5 MiB`**、`256k` で `117.0 MiB`、`BF16` 比 `3.56×` 削減；デフォルト `MUSE_SPARSE_INDEX_CACHE=int4`、`MUSE_SPARSE_BACKGROUND_SUMMARY=0` `OFF`）を共有しています。すべての速度・層内訳パネルは**厳密な線形 Y 軸**と **`±1σ`** 標準誤差（SE）バーを採用しています。
- **全線形 `1k → 256k` エンドツーエンド `TTFT` とプリフィル速度（単一 32 GB RTX 5090、逐次ゼロ競合計測）**：
  - **本番 `vLLM 0.36.0` + ゼロ同期融合 Triton**（`NVFP4` + 標準 `INT4`、プレフィックスキャッシュ `0%`）：Full Attention（`MUSE_SPARSE_ENABLE=0`）のプリフィル速度は **`-64.9%`** 急落し（`11,003 → 3,863 tok/s`）、`256k` TTFT は **`67.9 ± 0.08 s`** に達します。ゼロ同期融合 `NoPE-Indexer` は短文プリフィル固定税の `98%+` を解消し（`1k`：`0.0939 s` vs `0.0941 s` Full、`-0.21%`；`4k`：`0.3730 s` vs `0.3723 s`、`+0.19%`）、`256k` でも **`9,136–10,197 tok/s`** の水平プラトーを維持して `256k` TTFT を **`26.6 ± 0.05 s`**（`4k` 標準 `INT4, BG OFF`、`2.55×`、`41.3 秒` 削減）・**`25.7 ± 0.06 s`**（`1k` 極限 `INT4, BG OFF`、`2.64×`、`42.1 秒` 削減）・**`28.7 ± 0.00 s`**（`4k` `[Experimental]` `BG +12.5%`、`2.36×`）へ短縮します。
  - **ネイティブ C++/CUDA `llama.cpp`**（`Q4_K_M`、`17.37 GiB` GGUF、`Q4_0 __dp4a` + FP16 `WMMA` TensorCore、`256k` ピーク VRAM `22.07 GiB`）：Full Attention（`LLAMA_NOPE_INDEXER_TOPK=0`）は `4,904` から `2,956 tok/s` へ低下し、`256k` TTFT は **`88.7 ± 0.09 s`** となります。ネイティブ C++/CUDA `NoPE-Indexer` は `32k–64k` で逆転して `256k` でも `3,914–4,156 tok/s` を維持し、`256k` TTFT を **`67.0 ± 0.00 s`**（`4k` 標準 `INT4`、`1.32×`、`21.7 秒` 削減）および **`63.1 ± 0.03 s`**（`1k` 極限 `INT4`、`1.41×`、`25.6 秒` 削減）へ短縮します。
  - **リポジトリ内蔵 `GGUF Q4_K_M` 静的 KV＋52 層 `CUDAGraph`**（`15.74 GiB` 重み、`256k` ピーク VRAM `21.27 GiB`）：Full Attention が `-31.5%` 低下（`3,567 → 2,444 tok/s`、`256k` TTFT **`107.3 ± 0.03 s`**）する一方、融合 `INT4` `NoPE-Indexer` は `3,382–3,459 tok/s` を維持し、`256k` TTFT を **`76.7 ± 0.00 s`**（`4k` 標準 `INT4, BG OFF`、`1.40×`）・**`75.8 ± 0.01 s`**（`1k` 極限 `INT4, BG OFF`、`1.42×`）・**`77.5 ± 0.01 s`**（`4k` `[Experimental]` `BG +12.5%`、`1.38×`）へ短縮します。
- **`1k → 256k` `Decode TPS`（単一ストリーム＆並列）**：39 の `SWA-2048` 層が `2,048` 窓を飽和させる `1k → 2k` の段差以降、融合 `INT4` `NoPE-Indexer` は `vLLM 0.36.0` 上で `16k` から Full Attention を上回り、`256k` 単一ストリーム TPS を `56.6` から **`64.5 ± 0.07 tok/s`**（`4k` 標準、`+13.9%`）および **`65.2 ± 0.00 tok/s`**（`1k` 極限、`+15.3%`；`4k BG +12.5%` は `64.0 tok/s` `+13.1%`）へ、並列 `vLLM` でも `64k (c=4)` で **`260.6 vs 225.0 tok/s`**（`+15.8%`）、`128k (c=2)` で **`130.1 vs 115.0 tok/s`**（`+13.2%`）へ引き上げます。さらにネイティブ C++/CUDA `llama.cpp` でも `256k` Decode TPS を `61.9` から **`64.5–65.3 tok/s`**（`+4.3%..+5.6%`）へ、内蔵 `GGUF Q4_K_M` でも `49.1` から **`53.4 tok/s`**（`+8.8%..+8.9%`）へ向上させます。
- **`39` 層 `SWA-2048` 対 `13` 層グローバル対 `52` 層 MLP の 3 分割内訳（`1k → 128k`）**：39 の `SWA-2048` 層は厳密な線形（`86.7 ms → 5.68 s`）を保つ一方、わずか 13 のグローバル Full Attention 層が `64k` で全 39 層の SWA に並び（各 `2.83 s`、`26.8%`）、`128k` では `39-SWA`（`22.4%`）と `52-MLP`（`38.5%`）を抜いて最大コスト（`9.95 s`、`NVFP4` の **`39.2%`**）となります。`NoPE-Indexer` はこれら 13 層を **`2.63×–3.63×`**（`NVFP4`）および **`2.69×–3.57×`**（`GGUF Q4_K_M`）高速化して再び `39-SWA` 未満へ収めます（両エンジンの全体速度比はアムダールの法則に従い、ハードウェア `W4A4` `NVFP4` の `52-MLP` 比率 `38.5%` に対しソフトウェア逆量子化 `GGUF Q4_K_M` は `65.0%` を占めます）。
- **ゼロショット `INT4` 精度と `BF16 Full Attention` に対する統計的パリティ（`±1σ` SE、思考途中打ち切りゼロ）**：無損失 `nope_indexer_bf16.safetensors` と共通デフォルト **`INT4`（`Q4_0`、`72 B/vec`）`4-Bit Index Cache`** を組み合わせた各文脈長ごとの `RULER`（`16k / 32k / 64k / 128k`、各長 `n=13` サブタスク、`max_new_tokens=8192`）では、`NVFP4` の `4,096` 標準予算（`BG OFF`）が **`100.0% / 100.0% / 100.0% / 99.23 ± 0.77%`**（**全 4 文脈長で NIAH `100.0%`**；`4k` `[Experimental] 適応型背景要約` `+12.5%` では全 4 文脈長すべて **`100.0%`**、ニードル希釈ゼロ！）、`GGUF Q4_K_M` の `4,096` 標準予算（`BG OFF`）は **`100.0% / 100.0% / 100.0% / 100.0%`** を達成し、**`BF16 Full Attention`**（全文脈長 `100.0%`）と完全に一致します。さらに極限 `1,024`（`1k`）予算の `RULER 128k`（`n=13`）では、`NVFP4` が **`100.0%`**（`1k BG OFF`）／**`98.46 ± 1.54%`**（`1k [Experimental] +12.5%`）を達成し、`GGUF Q4_K_M` では `[Experimental] 適応型背景要約`（`+12.5%`）が `RULER 128k` を `91.54 ± 7.67%`（`1k BG OFF`）から **`97.69 ± 2.31%`** へ引き上げます（`+6.15 pp`、NIAH `100.0%`）。非打ち切りの `MLCR 94.4k`（`n=28`：`75.0 ± 8.2%`・`78.6 ± 7.8%` 対 `78.6 ± 7.8%`）、`MMMU Pro`（`n=60`：`73.3 ± 5.7%`・`81.7 ± 5.0%` 対 `76.7 ± 5.5%`）、`ScreenSpot-Pro`（`n=48`：`66.7 ± 6.8%`・`68.8 ± 6.7%` 対 `62.5 ± 7.0%`）でも、両 `4k` 標準（`BG OFF`）4-bit エンジンはすべて **`BF16 Full Attention`** の `±1σ` 二項分散内に重なります。
- **`262,144` トークン `32k` KL と `n = 233` 対比較 `[Experimental]` `bg_budget_ratio` スイープ**：`n=8` 本のホールドアウト `32k` 軌道（`262,144` トークン）で、`GGUF Q4_K_M` の対 `BF16 Full` 稠密量子化フロアは **`0.0556 ± 0.0290`** となり、`NVFP4`（**`0.1724 ± 0.1490`**）より **`3.10×`** 低く、**`W4A16 + Q6_K`** の滑らかな活性化と **`W4A4`** 動的 4-bit MLP 量子化の物理差を分離します。`NVFP4`（`INT4` キャッシュ）上で `[Experimental] 適応型背景要約`（`+12.5%`、`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`）は**全 5 予算**でバックボーン内 `32k` KL を改善し（`4k`：`0.0452 → 0.0427` `-5.7%`；`1k`：`0.0920 → 0.0843` `-8.4%`）、高検出力 **`n = 233` 対比較スイープ**（`168` 個の `32k` 分散窓＋`65` 個の `RULER` 項目、`r_bg` を `{0%, +3.125%, +6.25%, +12.5%, +25%}` で走査、`10,000` ブートストラップ再標本化）では `4k` ソフトキャップ KL が厳密に単調減少し（`0.03500 → 0.03476 → 0.03432 → 0.03328 → 0.03291`）、**`+12.5%`** で最適スイートスポット（**`Δ = -0.00173 ± 0.00074`**、`95%` 信頼区間 `[-0.00327, -0.00037]`、Wilcoxon `p = 1.87e-3`、`138` 勝 / `95` 敗、`RULER` ニードル劣化ゼロ `0.00130 → 0.00094`）に達します（`1k` でも KL を `-15.5%..−29.6%` 削減：`0.1168 → 0.0823..0.0987`）。本番デフォルトは最高速度（`256k` `vLLM` TTFT `26.6 s` vs `28.7 s`、`1k` 税 `0%`）と予測不能なランダム 16 進 UUID 継続での裾平滑化 NLL シフト回避（`4k` で `2.295 vs 2.323` nats）のため `MUSE_SPARSE_BACKGROUND_SUMMARY=0`（`OFF`）としています。

---

## 2. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング

読み取り専用の `Muse-Glimmer-1.5-30B-NVFP4` チェックポイントを、**Vision + Text フルマルチモーダル対応**（`vLLM 0.36.0` + ゼロ同期融合 `INT4` Triton カーネル、デフォルト `LANGUAGE_MODEL_ONLY=0`）の OpenAI 互換 `vLLM` サーバーとして Docker Compose で即座に起動できます：

```bash
cp .env.example .env
# .env 内の MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 を設定して起動：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

- **本番デフォルト設定**：`MUSE_SPARSE_MODE=nope_indexer`、`MUSE_SPARSE_BUDGET=4096`、`MUSE_SPARSE_INDEX_CACHE=int4`、`MUSE_SPARSE_BACKGROUND_SUMMARY=0`（`OFF`）、`LANGUAGE_MODEL_ONLY=0`、`LIMIT_MM_PER_PROMPT='{"image":8,"video":0}'`。
- **極限 `1k` 予算（`256k` TTFT `25.7 s`、`2.64×`）**：`MUSE_SPARSE_BUDGET=1024 docker compose up -d`。
- **`[Experimental]` 適応型背景要約（`+12.5%` 追加要約枠、厳密ページ削減ゼロ）**：`MUSE_SPARSE_BACKGROUND_SUMMARY=1 MUSE_SPARSE_BG_BUDGET_RATIO=0.125 docker compose up -d` で有効化（`0.03125..0.25` の任意の追加比率に対応）。
- **テキスト専用モード（任意）**：`LANGUAGE_MODEL_ONLY=1` を指定すると `1.8B ViT-G/14` ビジョンエンコーダの読み込みを省略できます。
- **エンドポイント検証（`/health`、`/v1/models`、`/v1/chat/completions`、長文ニードル検索、画像理解）**：

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

Docker 環境変数の完全リファレンス：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)。

---

## 3. コミュニティ量子化 GGUF 融合・GGUF v3 エクスポート・ネイティブ C++/CUDA llama.cpp

### 方法 A：事前量子化済みコミュニティ GGUF へのワンクリック融合（`inject-gguf`、推奨：BF16 不要・再量子化ゼロ）

`NoPE-Indexer` は `30.5B` 言語バックボーンを **100% 凍結**するため、`61 GB` の `BF16` チェックポイントを用意したり `BF16` に戻して再量子化したりすることなく、[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) の `inject-gguf` サブコマンドで任意のコミュニティ量子化済み単一 `.gguf` または分割 `*-00001-of-0000N.gguf`（`GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4` など）へ 13 層インデクサーを直接融合できます。すべてのベース量子化テンソルは **100% ビット完全一致でストリーミング転写**され（ホスト RAM `< 128 MiB`、公式 `0..39` およびカスタム `ggml_type` ブロック・`imatrix`／トークナイザメタデータを完全保持し `general.architecture` を自動検出；標準 `f16` で `+127.4 MiB`、`--indexer-type q8_0` で `+67.7 MiB`、任意の `--include-background-summary` で `+4.3 MiB`）、必須引数 `--indexer-path` には HuggingFace `repo_id`（自動取得）、ローカル `.safetensors`、単独コンパニオン `.gguf`（`./nope_indexer_f16.gguf`）、またはダウンロード済み HuggingFace フォルダを明示指定します：

```bash
# 1. HuggingFace Hub から自動取得（BF16 優先）して単一コミュニティ量子化 GGUF へ直接融合（ローカル ./nope_indexer_bf16.safetensors や ./nope_indexer_f16.gguf も指定可能）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. ローカルにダウンロード済みの BF16 重みを用いてマルチシャード分割コミュニティ GGUF へ融合（1..N シャード自動検出、任意の Q8_0）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --indexer-path ./nope_indexer_bf16.safetensors \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0

# 3. ベース量子化ヒストグラムおよび注入された NoPE-Indexer メタデータ・テンソルの検証：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方法 B：凍結 BF16 パッケージ化と GGUF v3 直接エクスポート（`merge-bf16` / `export-gguf`）

HuggingFace `BF16` ディレクトリから構築する場合は、読み取り専用の凍結ベースシャードを変更せずゼロコピーで `NoPE-Indexer` コンパニオンシャード（`model-sparse-indexer.safetensors`）とパッケージ化し、標準準拠の **`GGUF v3`** バイナリ（`blk.{bid}.indexer.*` テンソルおよび `{arch}.attention.indexer.*` メタデータ付き）をストリーミング出力したうえで、`127.4 MiB` のインデクサー重みを `F16` に保ったまま `Q4_K_M` へ量子化できます（詳細は [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md) を参照）：

```bash
# 1. 凍結 BF16 ベースシャード + NoPE-Indexer コンパニオンシャードのゼロコピー構築：
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer \
  --output-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16

# 2. 完全 GGUF v3 バイナリのストリーミング出力（または --out-type f16 出力後に llama-quantize で Q4_K_M 化）：
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-nope-indexer-bf16 \
  --output-gguf ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf \
  --out-type q8_0 --indexer-type f16 --top-k 4096

# 3. GGUF v3 ヘッダー・32 バイト整列・メタデータ・インデクサーテンソル仕様の検証：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./exports/muse-glimmer-1.5-30b-nope-indexer-q8_0.gguf
```

### 方法 C：ネイティブ C++/CUDA `llama.cpp` 実行（`Q4_0 __dp4a` + FP16 `WMMA` TensorCore）と内蔵 PyTorch+Triton GGUF エンジン

**ネイティブ C++/CUDA `llama.cpp`**（[`llama_cpp/README.md`](llama_cpp/README.md)）および**リポジトリ内蔵 PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` `CUDAGraph` エンジン**（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）の双方が、単一 32 GB GPU 上で `256k` 文脈の `NoPE-Indexer` GGUF モデルをエンドツーエンド実行します：

```bash
# 1. パッチ適用済みネイティブ C++/CUDA llama.cpp をワンコマンドでビルド（GPU SM アーキテクチャ自動検出）：
bash llama_cpp/apply_and_build_cuda.sh --dir ./build_llama_cpp

# 2. blk.*.indexer.* を F16 に保持したまま F16 NoPE-Indexer GGUF を Q4_K_M へ量子化：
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

- **`k_proj` ボトルネックを回避し、`6,656` 次元の隠れ状態から直接射影**：`Muse-Glimmer-1.5-30B` の 13 グローバル NoPE 層は `16:1` GQA（`32 Q : 2 KV`、`head_dim = 128`）を採用しており、通常の `k_proj` は `256` 次元まで圧縮されます。`NoPE-Indexer` は正規化後の `6,656` 次元隠れ状態 $h _ t \in \mathbb{R}^{6656}$ から直接、独立した純粋 NoPE（`rope_theta = 0`）インデクサーヘッド（KV グループあたり `2 Q : 1 KV`、 $d = 128$ ）へ射影し、語彙・エンティティ特徴を損なわずに保持します。
- **厳密単一トークン照合 `Exact-Q 4×4 → P=16`（クエリ平均希釈・偽陽性バウンディングボックスを排除）**：すべてのクエリトークンが厳密な自身の単一トークンクエリで `4` トークン線形平均＋単位 RMS 正規化サブブロックキーをスコアリングします（`16` トークン物理ページあたり `4` サブブロック）：

$$
\begin{aligned}
q_{t,g,r}^{\text{idx}} &= \mathrm{RMSNorm}_{q}\left(W_{Q,\text{idx}}^{(g,r)} h_t\right) \cr
\bar{k}_{s,g}^{\text{idx}} &= \mathrm{RMSNorm}_{k}\left(\frac{1}{\left|\mathcal{I}_s\right|} \sum_{j \in \mathcal{I}_s} W_{K,\text{idx}}^{(g)} h_j\right) \cr
w_{t,g,r}^{\text{idx}} &= \mathrm{softplus}\left(\left\langle w_{\text{head}}^{(g,r)}, h_t \right\rangle + \ln(e - 1)\right) \cr
S_{t,p}^{(g)} &= \max_{u \in \lbrace 0,1,2,3 \rbrace} \sum_{r=0}^{1} w_{t,g,r}^{\text{idx}} \mathrm{ReLU}\left(\frac{\left\langle q_{t,g,r}^{\text{idx}}, \bar{k}_{4p+u,g}^{\text{idx}} \right\rangle}{\sqrt{d}}\right) \cr
\mathcal{S}_{t,g} &= \mathcal{S}_{\text{anc}}(t) \cup \mathrm{TopK}_{p}\left(S_{t,p}^{(g)}, P_{\text{exact}} - \left|\mathcal{S}_{\text{anc}}(t)\right|\right)
\end{aligned}
$$

Prefill 時はドット積計算の*後*に `16` トークンのクエリタイルで因果 **Tile-Max** 集約を行うため、クエリ希釈や高エントロピー干渉による偽陽性を根本から解消します。
- **共通デフォルト `INT4` `4-Bit Index Cache`（`GGML Q4_0`、`72 B/vec`）と非圧縮 `BF16` メイン KV**：`4` トークンサブブロックキー $\bar{k} _ {s,g}^{\text{idx}}$ は共通デフォルトの `INT4`（`32` 次元あたり `FP16` スケール `1` 個＋ニブル `16` バイト＝`72 B/vec`；C++/CUDA `llama.cpp` ではハードウェア `__dp4a`、`vLLM`／`GGUF` ではゼロ同期融合 Split-K Triton カーネルで処理）として格納され、`128k` 全 13 層でも **`58.5 MiB`**（`256k` で `117.0 MiB`）に収まります。`Top-K Page Select` は選択ページ ID `Page IDs` $\mathcal{S} _ {t,g}$ を `BF16 KV Cache` へ送り、抽出された非圧縮 `BF16` / `F16` の `Selected K, V` のみを `Block-Sparse Attention` へ供給します（`MUSE_SPARSE_INDEX_CACHE=fp4` で `FP4` も選択可能）。
- **記号・添字の定義（`NoPE-Indexer`）**：
  - $t, j \in [0, N - 1]$ および $N$：現在のクエリトークン位置添字 $t$ 、キャッシュ済みキー／バリュー位置添字 $j \le t$ 、系列長 $N$ 。正規化後隠れ状態は $h _ t \in \mathbb{R}^{6656}$ 、ヘッド次元は $d = 128$ です。
  - $h \in [0, 31]$ 、 $g = \lfloor h / 16 \rfloor \in [0, 1]$ 、および $r \in [0, 1]$：メインアテンションのクエリヘッド添字 $h$ （全 `32` ヘッド）、`16:1` GQA の KV グループ添字 $g$ （全 `2` グループ）、および各グループ内のインデクサー用クエリサブヘッド添字 $r$ （グループあたり `2` サブヘッド、正値 softplus 重み $w _ {t,g,r}^{\text{idx}}$ で加重）。
  - $s \in [0, \lceil N / 4 \rceil - 1]$ 、 $p \in [0, \lceil N / 16 \rceil - 1]$ 、および $v _ p \in [1, 16]$：`4` トークン・サブブロック添字 $s$ （区間 $\mathcal{I} _ s = [4s, \min(N, 4s + 4) - 1]$ 、有効トークン数 $|\mathcal{I} _ s| \in [1, 4]$ ）と `16` トークン物理 KV ページ添字 $p$ （有効トークン数 $v _ p = \mathrm{clamp}(N - 16p, 0, 16)$ 、ページ内サブブロック $4p + u$ 、オフセット $u \in \lbrace 0, 1, 2, 3 \rbrace$ ）。
  - $B _ {\text{exact}}$ 、 $P _ {\text{exact}}$ 、および $\mathcal{S} _ {t,g}$：厳密トークン予算 $B _ {\text{exact}}$ （デフォルト `4,096`、極限 `1,024`）、厳密ページ予算 $P _ {\text{exact}}$ （ $\lfloor B _ {\text{exact}} / 16 \rfloor$ に等しく、`4k` で `256` ページ、`1k` で `64` ページ）、および選択された因果 `P = 16` ページ集合 $\mathcal{S} _ {t,g}$ （先頭 Sink＋末尾ローカルアンカー $\mathcal{S} _ {\text{anc}}(t)$ とスコア $S _ {t,p}^{(g)}$ 上位 Top-K ページの和集合）。

### 4.2 Experimental 適応型背景要約と二重計上ゼロ Online-LSE 統合

![Global NoPE 層アーキテクチャと切替式 Background Summary ブロック図](assets/nope_indexer_background_summary.svg)

> **`[Experimental]` 実験的機能のステータス**：本番環境では背景要約はデフォルト **`OFF`（`MUSE_SPARSE_BACKGROUND_SUMMARY=0`）** となっており、アクティブ予算の `100%` を厳密 `P = 16` ページへ配分して最高スループット（`256k` `vLLM` TTFT `26.6 s`）を実現します。`MUSE_SPARSE_BACKGROUND_SUMMARY=1` を指定すると **`[Experimental] 適応型背景要約`**（デフォルト `MUSE_SPARSE_BG_BUDGET_RATIO=0.125`＝完全な厳密ページ選択に加えて `+12.5%` の追加要約枠を付与）が有効になります。

全 13 個のグローバル NoPE 層（`[3, 7, 11, ..., 51]`、`32 Q : 2 KV`、GQA グループ $g = \lfloor h / 16 \rfloor$ 、ヘッド次元 $d = 128$ 、`rope_theta = 0`）において、凍結バックボーンは入力正規化後の隠れ状態 $h _ t \in \mathbb{R}^{6656}$ をスケール付き `qk_norm` クエリ・キー、バリュー、および出力前シグモイドゲート（`gate_proj`）へ写像し、`BF16 KV Cache` から抽出された因果トークン集合 $\mathcal{T}(\mathcal{S} _ {t,g})$ 上の `Block-Sparse Attention` が最大ロジット $s _ {\max,\text{slc},t}^{(h)}$ 、対数分配和 $L _ {\text{slc},t}^{(h)}$ 、および厳密分岐出力 $u _ {\text{slc},t}^{(h)}$ を算出します：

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

系列長 $N > B _ {\text{exact}}$ かつ `MUSE_SPARSE_BACKGROUND_SUMMARY=1` および追加比率 $r _ {\text{bg}} > 0$ （`MUSE_SPARSE_BG_BUDGET_RATIO=0.125`）のとき、`[Experimental] 適応型背景要約` は追加学習パラメータゼロの 4 ステージにより、厳密 `P = 16` ページ枠を一切削らず鋭い検索ヘッドも希釈することなく未選択の過去文脈を要約します：

#### ステージ 1 —— 追加比率 `+r_bg` 要約バジェット（厳密ページの削減ゼロ）

厳密 `P = 16` ページ集合 $\mathcal{S} _ {t,g}$ は $r _ {\text{bg}}$ に依存せず完全な予算 $P _ {\text{exact}}$ （`4,096` で `256` ページ、`1,024` で `64` ページ）を保持し、未選択背景には**追加枠** $C _ {\text{bg}}$ （`4k`・`r_bg = 0.125` で `+512` スロット）と最小整数二進レベル $m \ge 0$ （`32k` で `B_bg = 64`、`64k` で `128`、`128k` で `256`、`256k` で `512`）を割り当てます：

$$
\begin{aligned}
P_{\text{exact}} &= \left\lfloor \frac{B_{\text{exact}}}{16} \right\rfloor \cr
C_{\text{bg}} &= \max\left(16, \mathrm{round}\left(B_{\text{exact}} \cdot r_{\text{bg}}\right)\right) \cr
B_{\text{bg}} &= 64 \cdot 2^m \cr
N_{\text{bg}} &= \left\lceil \frac{N}{B_{\text{bg}}} \right\rceil \le C_{\text{bg}}
\end{aligned}
$$

#### ステージ 2 —— パラメータ不要の 64 トークンモーメント抽出と二進 2 次モーメント厳密閉包

追加学習パラメータゼロの 1 パス・ストリーミング Triton カーネルが各 `block64` の平均キー・平均バリュー・スカラー二乗キーエネルギー（`block64`・KV ヘッドあたり `4 B`、`128k` 全 13 層で合計 `208 KB`）を抽出し、全分散の法則により総有効トークン数重み $C _ b$ の二進グループ $\mathcal{G} _ b$ 集約下で**近似誤差ゼロで閉包**します：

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

#### ステージ 3 —— 非重複残余カウントと 2 次モーメント REM 上包絡による対数分配補正

超ブロック $\mathcal{P} _ b$ から補集合マスク（`Complement Mask`）により選択済みページ $\mathcal{S} _ {t,g}$ を除外し（二重計上ゼロ）、現在の Prefill クエリタイル開始位置 $t _ {\text{start}}$ 以降と重なるブロックをマスク（未来漏洩ゼロ）して非重複残余トークン数 $n _ {\text{rem},t,b}^{(g)}$ を求めます。単位 RMS キーの平均により $\lVert \bar{k} _ b^{(m),(g)} \rVert ^ 2$ が $e _ {K,b}^{(m),(g)}$ より縮小するため、トレース整合ブロック内ロジット分散 $v _ {t,h,b}$ （30B 較正値 `beta_var = 0.35`）と滑らかなランダムエネルギーモデル（REM）上包絡を加えることで Jensen 対数分配崩壊を補正します（バイアスを `9.2×–43.3×` 低減）：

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

#### ステージ 4 —— 選択ページ集中度ハードゲート（`p_max`）とゲート前 Online-LSE 統合

`Block-Sparse Attention` のレジスタから最大ロジット $s _ {\max,\text{slc},t}^{(h)}$ と $L _ {\text{slc},t}^{(h)}$ を同時出力することで、選択分岐のピーク確率質量 $p _ {\max,t}^{(h)}$ を $O(1)$ で算出します。区分線形 ReLU 集中度ゲート（`tau_sharp = 0.25`, `m_sharp = 0.15`, `delta_bg = -1.25`）により、鋭いニードル検索・コピーヘッド（ $p _ {\max,t}^{(h)} \ge 0.25$ ）では **IEEE-754 厳密ゼロ**（ $\lambda _ {\text{bg},t}^{(h)} = 0$ 、かつ HBM 読み込み前に Triton CTA が早期終了）を保証しつつ、分散集約ヘッドを `gate_proj` および `o_proj` の**直前**で統合します：

$$
\begin{aligned}
p_{\max,t}^{(h)} &= \exp\left(\min\left(0, s_{\max,\text{slc},t}^{(h)} - L_{\text{slc},t}^{(h)}\right)\right) \cr
g_{\text{ent},t}^{(h)} &= \mathrm{clamp}\left(\frac{\tau_{\text{sharp}} - p_{\max,t}^{(h)}}{m_{\text{sharp}}}, 0, 1\right) \cr
\lambda_{\text{bg},t}^{(h)} &= g_{\text{ent},t}^{(h)} \cdot \sigma\left(L_{\text{bg},t}^{(h)} + \delta_{\text{bg}} - L_{\text{slc},t}^{(h)}\right) \cr
u_{\text{fused},t}^{(h)} &= \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)} u_{\text{bg},t}^{(h)} \cr
y_t &= W_O \mathrm{concat}_{h=0}^{31}\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)
\end{aligned}
$$

`MUSE_SPARSE_BACKGROUND_SUMMARY=0`（デフォルト）または `MUSE_SPARSE_BG_BUDGET_RATIO=0` では $N _ {\text{bg}} = 0$ かつ $\lambda _ {\text{bg},t}^{(h)} = 0$ となり、ビット完全一致の $u _ {\text{slc},t}^{(h)}$ を返します。

- **記号・添字の定義（`[Experimental] 適応型背景要約`）**：
  - $\tilde{q} _ {t,h}$ 、 $\tilde{k} _ {j,g}$ 、 $v _ {j,g}$ 、および $g _ {t,h} \in \mathbb{R}^{d}$：ヘッド次元 $d = 128$ におけるクエリヘッド $h \in [0, 31]$ ・KV グループ $g = \lfloor h / 16 \rfloor \in [0, 1]$ のスケール付き `qk_norm` クエリ（係数 `3.87`）、単位 RMS `qk_norm` キー、バリュー、および出力前シグモイドゲート（`gate_proj`）。
  - $r _ {\text{bg}}$ 、 $C _ {\text{bg}}$ 、 $m \ge 0$ 、 $B _ {\text{bg}}$ 、および $N _ {\text{bg}}$：追加要約バジェット比率 $r _ {\text{bg}}$ （デフォルト `0.125`）、要約スロット上限 $C _ {\text{bg}}$ 、 $\lceil N / (64 \cdot 2^m) \rceil \le C _ {\text{bg}}$ を満たす最小整数二進ピラミッドレベル $m$ 、超ブロック幅 $B _ {\text{bg}} = 64 \cdot 2^m$ 、および有効背景超ブロック数 $N _ {\text{bg}}$。
  - $u$ 、 $\mathcal{B} _ u$ 、 $c _ u$ 、 $b \in [0, N _ {\text{bg}} - 1]$ 、 $\mathcal{G} _ b$ 、 $C _ b$ 、および $\mathcal{P} _ b$：基底 `64` トークンブロック添字 $u$ （トークン集合 $\mathcal{B} _ u$ 、有効トークン数 $c _ u = \min(64, N - 64u) \in [1, 64]$ ）と、 $2^m$ 個の基底ブロック集合 $\mathcal{G} _ b$ を束ねる二進超ブロック添字 $b$ （総有効トークン数 $C _ b$ は $\mathcal{G} _ b$ 内の $c _ u$ の総和、最大 $4 \cdot 2^m$ 個の物理 `P = 16` ページ集合 $\mathcal{P} _ b$ を被覆）。
  - $\bar{k} _ b^{(m),(g)}$ 、 $\bar{v} _ b^{(m),(g)}$ 、および $e _ {K,b}^{(m),(g)}$：二進レベル上付き添字 $(m)$ ・KV グループ $(g)$ における超ブロック $b$ の平均キー、平均バリュー、および二乗ユークリッド・キーエネルギー平均 $e _ K$ （上付き $(0)$ は基底 `64` トークンモーメント $\bar{k} _ u^{(0),(g)}$ 、 $\bar{v} _ u^{(0),(g)}$ 、 $e _ {K,u}^{(0),(g)}$ ）。
  - $t _ {\text{start}}$ 、 $n _ {\text{rem},t,b}^{(g)}$ 、 $\mu _ {t,h,b}$ 、 $v _ {t,h,b}$ 、および $s _ {t,h,b}^{\text{bg}}$：現在の `16` トークン Prefill クエリタイル開始位置 $t _ {\text{start}}$ （1 トークン Decode 時は $t$ ）、選択ページ $\mathcal{S} _ {t,g}$ を除いた非重複残余トークン数 $n _ {\text{rem},t,b}^{(g)}$ 、平均内積ロジット $\mu _ {t,h,b}$ 、スケール付きブロック内ロジット分散 $v _ {t,h,b}$ （ $\beta _ {\text{var}} = 0.35$ ）、および REM 上包絡付きの背景対数質量スコア $s _ {t,h,b}^{\text{bg}}$。
  - $s _ {\max,\text{slc},t}^{(h)}$ 、 $L _ {\text{slc},t}^{(h)}$ 、 $u _ {\text{slc},t}^{(h)}$ 、 $L _ {\text{bg},t}^{(h)}$ 、および $u _ {\text{bg},t}^{(h)}$：選択因果トークン $\mathcal{T}(\mathcal{S} _ {t,g})$ 上の `Block-Sparse Attention` 最大ロジット・対数分配和・出力ベクトルと、背景分岐の対数分配和 $L _ {\text{bg},t}^{(h)}$ ・背景出力 $u _ {\text{bg},t}^{(h)}$。
  - $p _ {\max,t}^{(h)}$ 、 $g _ {\text{ent},t}^{(h)}$ 、 $\lambda _ {\text{bg},t}^{(h)}$ 、 $u _ {\text{fused},t}^{(h)}$ 、および $y _ t$：選択分岐のピーク確率質量 $p _ {\max,t}^{(h)} \in (0, 1]$ 、集中度ハードゲート $g _ {\text{ent},t}^{(h)} \in [0, 1]$ （ $\tau _ {\text{sharp}} = 0.25$ 、 $m _ {\text{sharp}} = 0.15$ ）、Online-LSE 背景混合重み $\lambda _ {\text{bg},t}^{(h)}$ （ $\delta _ {\text{bg}} = -1.25$ ）、ゲート前統合出力 $u _ {\text{fused},t}^{(h)}$ 、および出力射影 $W _ O$ 後の層出力 $y _ t$。

### 4.3 学術文献と理論的系譜

`NoPE-Indexer` および `[Experimental] 適応型背景要約` は、確立された 3 つのスパースアテンションおよび厳密ソフトマックス分割統合理論を統合し、`Muse-Glimmer-1.5-30B` の凍結グローバル NoPE（`rope_theta = 0`）ゲート付きアーキテクチャへ適応させた設計です：

- **粗圧縮＋細選択の分岐分解**：**DeepSeek Native Sparse Attention (NSA)**（Yuan et al., 2025, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025）および **InfLLM-v2**（2025, [arXiv:2509.24663](https://arxiv.org/abs/2509.24663)）に基づき、`39/52` 層が既にハードウェア `SWA-2048` 局所アテンションを実行しているためグローバル NoPE 層では 2 分岐へ簡素化し、厳密 `P = 16` ページ枠を一切削らない追加比率 `+r_bg` 要約バジェットを組み合わせています。
- **非正規化キー累積量上限・2 次モーメント分配補正・パラメータ不要の二進ピラミッド**：**Dynamic Mask Attention (DMA)**（2025, [arXiv:2508.02124](https://arxiv.org/abs/2508.02124)）および **Dynamic Memory Compression (DMC)**（Nawrot et al., 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636), ICML 2024）を発展させ、圧縮キーを非正規化のまま保持しつつ、追加パラメータゼロの $64 \cdot 2^m$ 二進ピラミッド上で厳密閉包するキーエネルギー $e _ K$ の 2 次モーメント累積量により単位 RMS キー平均のノルム崩壊を補正しています。
- **非重複補集合マスキング・ $+\ln n _ {\text{rem}}$ 多重度バイアス・ゲート前 `Online-LSE` 分割統合**：2 分割の厳密な対数分配リスケーリングは **Online Softmax**（Milakov & Gimelshein, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）および **FlashAttention**（Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135), NeurIPS 2022）に従い、これに **Clustered / Multipole Attention**（Vyas et al., NeurIPS 2020, [arXiv:2007.04825](https://arxiv.org/abs/2007.04825)；Kang et al., [arXiv:2310.11960](https://arxiv.org/abs/2310.11960)）のクラスタ濃度対数質量補正 $+\ln n _ {\text{rem}}$ を組み合わせ、超ブロック $\mathcal{P} _ b$ から選択済みページ $\mathcal{S} _ {t,g}$ を除外する補集合マスキング（二重計上ゼロ）、 $p _ {\max}$ 集中度ハードゲート（ニードル希釈ゼロ）、および凍結乗算ゲート `gate_proj` 直前での統合を実装しています。

---

## 5. リポジトリ構成と HuggingFace ウェイト

- [`LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer`](https://huggingface.co/LUOXIAO92/Muse-Glimmer-1.5-30B-NoPE-Indexer) および [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：HuggingFace 公式公開ウェイト（無損失 `131.72 MiB` `nope_indexer_bf16.safetensors` マスター、軽量 `68.38 MiB` `nope_indexer_fp8.safetensors`、および `BF16` から直接生成された `nope_indexer_f16.gguf` / `nope_indexer_q8_0.gguf`；実行時に `BF16` 優先で `~/.cache/huggingface` へ自動取得・Git リポジトリ内バイナリ重みゼロ）と SHA-256 マニフェスト。
- `src/muse_sparse/`：コア `NoPE-Indexer` パッケージ（`attention/nope_indexer.py`, `attention/experimental_bg_summary_v2.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `eval/paired_bg_ratio_eval.py`, `eval/nope_indexer_quantized_suite.py`）。
- `llama_cpp/`：ネイティブ C++/CUDA `llama.cpp` `NoPE-Indexer` バックエンド（`Q4_0 __dp4a` + FP16 `WMMA` TensorCore）、パッチ、ワンコマンド CUDA ビルドスクリプト、利用ガイド（[`llama_cpp/README.md`](llama_cpp/README.md)）。
- `scripts/` および `docker/`：チャート生成（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、`BF16 / GGUF v3` エクスポート（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、`llama.cpp` および対比較 `bg_ratio` 評価スクリプト（[`scripts/benchmark_llama_cpp_e2e.py`](scripts/benchmark_llama_cpp_e2e.py), [`scripts/run_int4_quality_and_paired_bg_sweep.py`](scripts/run_int4_quality_and_paired_bg_sweep.py)）、Docker ランチャー（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）、OpenAI API 検証（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` および `results/`：定量・設計レポート（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md), [`reports/experimental_background_summary_v2_design.md`](reports/experimental_background_summary_v2_design.md)）と生ベンチマーク JSON（[`results/int4_operator_fusion_and_bg_ratio_benchmarks.json`](results/int4_operator_fusion_and_bg_ratio_benchmarks.json), [`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：単体・融合カーネル・ネイティブ `llama.cpp`・適応型背景要約・サービング/Docker・公開衛生・多言語 README 自動テスト（`python3 -m unittest discover -s tests -p "test_*.py"`）。
- *開発履歴の補足*：初期の探索的スパース手法およびネガティブ結果の分析は、参考資料として [`archive/README.md`](archive/README.md) にアーカイブされています。

---

## 6. ライセンス

本プロジェクトは **MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`、仕様：[LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)）のもとで公開されています。詳細は [`LICENSE`](LICENSE) をご覧ください。Meta のベース `Muse-Glimmer-1.5-30B` チェックポイントは厳格に読み取り専用として扱われ、Meta の上流モデルライセンスに従います。
