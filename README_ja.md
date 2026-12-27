# Muse-Glimmer-1.5-30B スパースアテンション（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**

**`NoPE-Indexer`** は、Meta の **`Muse-Glimmer-1.5-30B`** 向けに設計されたドロップイン・スパースアテンション機構、融合 Triton Prefill/Decode ランタイム、ワンクリック・マルチモーダル `vLLM` Docker サーバー、および `BF16 / GGUF v3` エクスポーターです。**13 のグローバル NoPE 層**のみにスパースページ選択を適用し、**`30.5B` 言語バックボーンと `1.8B ViT-G/14` ビジョンエンコーダを 100% 凍結**したまま（LoRA 不要・短文ドリフトゼロ）、単一 32 GB GPU 上で **4-bit `NVFP4` および `GGUF Q4_K_M`** へゼロショット（再学習 `0` ステップ）転移します。

- **4-Bit 量子化ベンチマークおよび `1k–128k` Prefill 詳細レポート（`±1σ` SE 付き）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（生データ：[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **サービング設定および `BF16 / GGUF v3` エクスポート完全ガイド**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## 主な特長

- **100% 凍結バックボーンと短文ドリフトゼロ**：**39 のローカル・スライディングウィンドウ層（`SWA-2048`、固定 `78 MiB` KV）**および **`1.8B ViT-G/14` ビジョンエンコーダ**を一切変更せず、**13 のグローバル NoPE 層（`[3, 7, 11, ..., 51]`）**のみをルーティングします。`seq_len <= budget` の短い入力では元の Full Attention をそのまま実行するため精度ドリフトは完全にゼロです。
- **単一の `68.38 MiB` `FP8` インデクサーで `BF16` / `NVFP4` / `GGUF Q4_K_M` にゼロショット対応**：同梱の [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors)（`67.76M` パラメータ、実行時は `FP32` 展開）は再学習 `0` ステップのまま公式 **`NVFP4`**（`14.59 GiB`、`128k` ピーク `20.36 GiB`）および **`GGUF Q4_K_M`**（`15.74 GiB`、`128k` ピーク `21.46 GiB`）の双方で単一 32 GB GPU 上に収まります。
- **超軽量 `4-Bit Index Cache`（`72 B/vec`）と非圧縮 `BF16` メイン KV キャッシュ**：両量子化エンジンともメインのアテンション KV キャッシュは非圧縮の **`BF16`**（13 グローバル層・`128k` で `1,664 MiB`）で統一し、4 トークン単位のインデクサーキーのみを **`4.5-bit`（`72 B/vec`：`NVFP4` は `FP4`、`GGUF Q4_K_M` は `INT4`）** に圧縮——`128k` でもわずか **`58.5 MiB`**（`1M` でも `468 MiB`、`BF16` 比 `3.56×` 削減）です。
- **線形 `O(N)` の `1k–128k` Prefill 高速化（グローバル 13 層で `2.66×–3.71×`）**：融合 Triton `Exact-Q 4×4 → P=16` ブロックスパース Prefill により `128k` まで平坦なスループット（`NVFP4` で `6,558–6,927 tok/s`、`GGUF Q4_K_M` で `3,102–3,161 tok/s`）を維持し、`128k` エンドツーエンド TTFT を `NVFP4` では `26.5 s` から **`20.0 s`（`4k` 標準）/ `18.9 s`（`1k` 極限）**へ、`GGUF Q4_K_M` では `48.8 s` から **`42.3 s` / `41.5 s`** へ短縮します。
- **`BF16 Full Attention` との統計的パリティ＆同一チェックポイントでの `Background Summary` 切替**：推奨 **`4,096` デフォルト予算（`128k` 時 `32×` 圧縮）**で、`NVFP4`・`GGUF Q4_K_M` ともに 4 段階長 `RULER`（`16k–128k`, `n=52`）で **`98.5%–99.4%`** を達成し、`MLCR 94.4k`（`n=28`）、`MMMU Pro`（`n=60`）、`ScreenSpot-Pro`（`n=48`）すべてで `BF16 Full Attention` の `±1–1.5σ` 内に収まります。`MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` により、極限 **`1,024`（`1k`）** 予算時の分散長文書安定性（`ON`）と最速 Prefill・鋭い局所グラウンディング（`OFF`）を同一重みで切り替え可能です。

---

## 1. NoPE-Indexer の仕組み

![NoPE-Indexer アーキテクチャ図](assets/nope_indexer_architecture.png)

- **`k_proj` ボトルネックを回避し、`6,656` 次元の隠れ状態から直接射影**：`Muse-Glimmer-1.5-30B` の 13 グローバル NoPE 層は `16:1` GQA（`32 Q : 2 KV`、`head_dim = 128`）を採用しており、通常の `k_proj` は `256` 次元まで圧縮されます。`NoPE-Indexer` は正規化後の `6,656` 次元隠れ状態から直接、独立した純粋 NoPE（`rope_theta = 0`）インデクサーヘッド（KV グループあたり `2 Q : 1 KV`、`d = 128`）へ射影し、語彙・エンティティ特徴を損なわずに保持します。
- **厳密単一トークン照合 `Exact-Q 4×4 → P=16`（クエリ平均希釈・偽陽性バウンディングボックスを排除）**：すべてのクエリトークンが厳密な自身の `q_t` で `4` トークン線形平均＋単位 RMS 正規化サブブロックキーをスコアリングし（`16` トークン物理ページあたり `4` サブブロック）、4 サブブロックの最大値をページスコアとします。Prefill 時はドット積計算の*後*に `16` トークンのクエリタイルで因果 **Tile-Max** 集約を行うため、クエリ希釈や高エントロピー干渉による偽陽性を根本から解消します。
- **`4-Bit Index Cache`（`FP4` / `INT4`）＋任意の `Background Summary` Online-LSE 統合**：`4` トークンサブブロックキーを `4.5-bit`（`72 B/vec`）で保持するため `128k` 全 13 層でも `58.5 MiB` に収まり、メインアテンションは非圧縮 `BF16` KV ページを直接参照します。`MUSE_SPARSE_BACKGROUND_SUMMARY=1` では未選択ページを二進ピラミッド `64 × 2^m` の粗要約へ集約し、二重計上ゼロの `Online-LSE` で統合します（`0` 指定時は予算の `100%` を厳密 `16` トークンページへ配分）。

---

## 2. 4-Bit 量子化ベンチマークと 1k–128k Prefill 速度

![NoPE-Indexer 4-Bit 量子化ヒーローベンチマーク（±1σ 誤差棒付き）](assets/nope_indexer_quantized_hero.png)

**公平な比較条件とキャッシュ構成の開示**：`NVFP4` と `GGUF Q4_K_M` の両エンジンは、**完全に同一の `68.38 MiB` `FP8` `NoPE-Indexer` 重み**（再学習 `0` ステップ・同一 `FP32` 展開計算）、**完全に同一の非圧縮 `BF16` メイン KV キャッシュ**（`128k` で `1,664 MiB`＋有界 `SWA-2048` 固定 `78 MiB`）、および **完全に同一の `72 B/vec`（`128k` で `58.5 MiB`）`4-Bit Index Cache`**（`FP4` 対 `INT4`）を使用しています。上図の全実測パネルには **`±1σ` 標準誤差（SE）バー**と正確なサンプル数（`n=...`）を明記しています。

- **`1k → 128k` Prefill 実行時間（TTFT、パネル A）**：Full Attention の 13 グローバル層は `1k` の `30.8 ms` から `128k` の `9,925 ms`（`NVFP4` 全体 TTFT の `37.4%`）へ二乗増加します。`NoPE-Indexer` は `1k–4k` で短文オーバーヘッドゼロを保ちつつ、`128k` のグローバル 13 層アテンションを **`NVFP4` で `2.66×–3.71×` 高速化**（`26.5 s → 20.0 s` 標準 `4k` / `18.9 s` 極限 `1k`、全体 `1.32×–1.40×`）、**`GGUF Q4_K_M` で `2.72×–3.63×` 高速化**（`48.8 s → 42.3 s` / `41.5 s`、全体 `1.15×–1.18×`）し、単一 32 GB GPU 上でピーク VRAM `<= 20.36 GiB`（`NVFP4`）／`<= 21.46 GiB`（`GGUF Q4_K_M`）に収めます。
- **`BF16 Full Attention` 参照値との水平ベンチマーク比較（パネル B、`±1σ` SE）**：
  - **`MLCR 94.4k`（`n=28`、二項 `SE ≈ ±7.8%–8.5%`）**：`BF16 Full` `78.6 ± 7.8%` に対し、`NVFP4 4k` **`75.0 ± 8.2%`**（`Full 71.4 ± 8.5%`）、`GGUF Q4_K_M 4k` **`71.4 ± 8.5%`**（`Full 71.4 ± 8.5%`）。
  - **`MMMU Pro`（`n=60`、二項 `SE ≈ ±5.8%–6.3%`）**：`BF16 Full` `61.7 ± 6.3%` に対し、`NVFP4 4k` **`63.3 ± 6.2%`**（`Full 65.0 ± 6.2%`）、`GGUF Q4_K_M 4k` **`71.7 ± 5.8%`**（`Full 71.7 ± 5.8%`）。
  - **`ScreenSpot-Pro`（`n=48`、二項 `SE ≈ ±6.7%–7.0%`）**：`BF16 Full` `62.5 ± 7.0%` に対し、`NVFP4 4k` **`64.6 ± 6.9%`**（`BG OFF 66.7 ± 6.8%`）、`GGUF Q4_K_M 4k` **`66.7 ± 6.8%`**（`BG OFF 68.8 ± 6.7%`）。
  - **`RULER 128k`（`n=13` サブタスク、`±1σ` サブタスク SEM）**：`BF16 Full` `100.0%` に対し、`NVFP4 4k` **`99.2 ± 0.8%`**、`GGUF Q4_K_M 4k` **`96.2 ± 3.9%`**（`BG OFF 100.0%`）；4 段階長平均（`16k–128k`, `n=52`）は **`99.0 ± 0.8%`**（`NVFP4 4k`）および **`98.5 ± 1.1%`**（`GGUF Q4_K_M 4k`、`BG OFF 99.4 ± 0.6%`）。
  - **有限サンプル分散の誠実な解釈**：`MMMU Pro`（`n=60`）、`ScreenSpot-Pro`（`n=48`）、`MLCR`（`n=28`）では、すべての 4-bit 量子化および `NoPE-Indexer 4k` スコアが `BF16 Full Attention` の **`±1–1.5σ` 誤差範囲**内で重なっています（有限サンプルの二項分散および貪欲 CoT 軌道の分岐による変動）。したがって、4-bit 量子化が `BF16` の知能を上回ると主張するのではなく、**`BF16 Full Attention` と統計的に区別できないパリティを達成**していると解釈するのが正確です。
- **`262,144` トークンのホールドアウト `32k` KL による量子化物理の切り分け（パネル C2）**：4 系統タスクにわたる `n=8` 本の `32k` 軌道（`262,144` トークン位置）では、`GGUF Q4_K_M` の対 `BF16 Full` 稠密量子化フロアは **`0.0556 ± 0.0290`** となり、`NVFP4`（**`0.1724 ± 0.1490`**）より **`3.10×` 低く**、バックボーン内スパース KL も `4k` で **`0.0174`**、`1k` で **`0.0538`**（`NVFP4` の `0.0425` / `0.0896` より `2.0×–5.2×` 低い）を維持します。メイン KV・4-bit インデックスキャッシュ・インデクサー重みが完全に同一であるため、この差は **`W4A16 + Q6_K`** の滑らかな活性化と **`W4A4`** 動的 4-bit MLP 活性化量子化の物理差を純粋に反映しています。
- **極限 `1k`（`1,024` 予算）における `Background Summary ON` 対 `OFF`（パネル D）**：同一チェックポイントで `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` を切り替えると、**`ON`** は `32k` 分散長文書集約 KL を `NVFP4` で **`-3.1%`（`0.1214` vs `0.1253`）**、`GGUF Q4_K_M` で **`-8.7%`（`0.0772` vs `0.0846`）** 削減し総合推論（`MMMU Pro @ 1k`：`NVFP4` `65.0%` vs `61.7%`、`GGUF Q4_K_M` `66.7%` vs `65.0%`）を支える一方、**`OFF`** は `1,024` トークンの `100%` を厳密 `16` トークンページに割り当て、最速の `128k` グローバル 13 層高速化（**`3.71×`**）と鋭い UI・局所検索（両バックボーンで `ScreenSpot-Pro @ 1k` `64.6%` vs `60.4%`、`NVFP4` 4 段階長 `RULER` `93.7 ± 3.0%` vs `91.5 ± 3.5%`）を発揮します。

---

## 3. クイックスタート：ワンクリック・マルチモーダル vLLM Docker サービング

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

## 4. ワンクリック BF16 パッケージ化と GGUF v3 エクスポート

[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) により、凍結 `BF16` ベースシャードを変更せずゼロコピーで `NoPE-Indexer` コンパニオンシャード（`model-sparse-indexer.safetensors`）とパッケージ化し、標準準拠の **`GGUF v3`** バイナリ（`blk.{bid}.indexer.*` テンソルおよび `{arch}.attention.indexer.*` メタデータ付き）をストリーミング出力できます：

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

- **GGUF ランタイムに関する注記**：上記の `GGUF Q4_K_M` + `INT4 (Q4_0) Index Cache` ベンチマークは、読み取り専用の公式 Meta `BF16` チェックポイントからオンメモリ量子化した当社のビット厳密 PyTorch+Triton `GGML` `Q4_K`/`Q6_K`/`Q4_0` エンジン（[`src/muse_sparse/runtime/q4_gguf_model.py`](src/muse_sparse/runtime/q4_gguf_model.py)）上で計測し、あわせて上記の検証済み `GGUF v3` バイナリエクスポーターを提供しています（Meta 公式配布は `BF16` と `NVFP4` のみであり、上流 `llama.cpp` C++ にはまだネイティブの `Muse-Glimmer-1.5` 実装は含まれていません）。

---

## 5. リポジトリ構成と同梱ウェイト

- [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors) および [`weights/nope_indexer_manifest.json`](weights/nope_indexer_manifest.json)：同梱の `68.38 MiB` `FP8` パック済み 13 層 `NoPE-Indexer` ウェイトと SHA-256 マニフェスト。
- `src/muse_sparse/`：アクティブな `NoPE-Indexer` パッケージ（`attention/nope_indexer.py`, `attention/background_summary.py`, `kv_cache/summary_quantization.py`, `runtime/nvfp4_model.py`, `runtime/q4_gguf_model.py`, `serving/vllm_plugin.py`, `serving/triton_nope_decode.py`, `export/merge_bf16_and_gguf.py`, `replay/train_nope_indexer.py`, `eval/nope_indexer_quantized_suite.py`）。
- `scripts/` および `docker/`：チャート生成（[`scripts/generate_nope_indexer_charts.py`](scripts/generate_nope_indexer_charts.py)）、`BF16 / GGUF v3` エクスポート（[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py)）、Docker ランチャー（[`scripts/run_vllm_docker.sh`](scripts/run_vllm_docker.sh)）、OpenAI API 検証（[`scripts/verify_openai_api.py`](scripts/verify_openai_api.py)）。
- `reports/` および `results/`：定量レポート（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）と生ベンチマーク JSON（[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：CPU 実行可能な単体・サービング/Docker・公開衛生・多言語 README 自動テスト（`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`）。
- *開発履歴の補足*：初期の探索的スパース手法およびネガティブ結果の分析は、参考資料として [`archive/README.md`](archive/README.md) にアーカイブされています。

---

## 6. ライセンス

本プロジェクトは **MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`、仕様：[LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)）のもとで公開されています。詳細は [`LICENSE`](LICENSE) をご覧ください。Meta のベース `Muse-Glimmer-1.5-30B` チェックポイントは厳格に読み取り専用として扱われ、Meta の上流モデルライセンスに従います。
