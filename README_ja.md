# Muse-Glimmer-1.5-30B スパースアテンション（`H-NSAR`・`Quest` モード＋ワンクリック `vLLM` Docker）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**

Meta の **`Muse-Glimmer-1.5-30B-NVFP4`** 向けに設計された高効率スパースアテンション推論ランタイム、**100% セルフリプレイ・アライメントパイプライン**、同梱済みの `12.01 MiB` `BF16` `H-NSAR` ルーター（**全 13 層の Global NoPE `32Q:2KV` 層**にわたり計 `6,287,840` パラメータ）、および **デフォルトで完全な画像＋テキスト・マルチモーダル対応（`LANGUAGE_MODEL_ONLY=0`）のワンクリック OpenAI 互換 `vLLM` Docker サービング環境** を提供します。

- **Phase-3（`H-NSAR v3`）分離型ピュア NoPE `4×4 → P=16` ページインデクサ、`cmp=ON/OFF`・`NVFP4` 要約キャッシュ比較、公式モデルカード実測、`BF16 → GGUF v3` エクスポート＆ゼロショット `NVFP4` / `GGUF Q4` 転移レポート**：[`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md)（[`results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json`](results/phase3_nope_indexer_and_cmp_ablation_benchmarks.json)、[`results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](results/phase3_nvfp4_and_q4_transfer_benchmarks.json)）
- **Phase-2B 超低バジェット RULER（`512–32k`）・6 バリアント超パラメータ行列・13 層 SVD スペクトル・公式モデルカード実測レポート**：[`reports/phase2_ruler_tuning_and_modelcard_report.md`](reports/phase2_ruler_tuning_and_modelcard_report.md)（[`results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json`](results/phase2_ruler_2k_32k_and_modelcard_benchmarks.json)）
- **マルチモーダル実測ヘッドツーヘッド精度＆ `2k–256k` `FULL CUDAGraph` ストリーミング速度レポート**：[`reports/head_to_head_benchmarks.md`](reports/head_to_head_benchmarks.md)（[`results/head_to_head_benchmarks.json`](results/head_to_head_benchmarks.json)）
- **詳細な定量データ表＆ 19 種類のサービング環境変数リファレンス**：[`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md)
- **研究調査・アブレーション実験・システム技術レポート全文**：[`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md)
- **パレートおよび `1M` スケーリング生データ**：[`results/t10_final_pareto_metrics.json`](results/t10_final_pareto_metrics.json)

---

## 主な特長

- **狙い撃ちのハイブリッド・スパース化（`13` 層の Global NoPE 層のみ圧縮）**：全 **39 層の `sliding_attention`（`window = 2048`、RoPE）** 層は一切手を加えず 100% そのまま維持し（任意のコンテキスト長で BF16 KV フットプリントを `78.0 MiB` に固定）、**13 層の Global NoPE 層（`rope_theta = 0`、`32Q:2KV` `16:1` GQA、`head_dim = 128`、`qk_norm = 3.87`、`output_gate_proj`）**（層番号 `3, 7, 11, ..., 51`）のみにスパースルーティングと KV 圧縮を適用します。
- **ワンクリック・マルチモーダル `vLLM` OpenAI サーバー＋ゼロコピー Triton プリフィル＆融合 `FULL CUDAGraph` スパースデコード（`docker compose up -d`、デフォルト `LANGUAGE_MODEL_ONLY=0`）**：`vllm.general_plugins` によるネイティブ統合（`muse_sparse`）で **ゼロコピー Triton ページド・ブロックスパース Flash-Prefill＋`O(chunk)` 要約パイプライン**（**`256k` コールド TTFT `29.1–30.4 s`、`Full Attention NVFP4` の `67.7 s` 比 `2.23×–2.33×` 高速**）と **全 52 層（13 層の Global NoPE スパース層を含む）を `vLLM V1` の `FULL` CUDA グラフへ完全キャプチャ** する `<= 5` 融合 `Block64` キャッシュ・アクティブ範囲基数 Top-K Triton カーネルを統合（`block_size = 16`、`MXFP8` + `W4A16_NVFP4` ビジョンエンコーダの `BF16` ストリーミング逆量子化による画像＋テキスト標準対応、`2k` 短文オーバーヘッドゼロの **`65.2–65.8 tok/s`**、`256k` 時 **`60.7–63.1 tok/s`（`Full Attention NVFP4` 比 `+8.0%–12.3%` 高速）**、並列バッチ最大 **`434.6 tok/s`（`c=8`）**／**`96k c=4` で `248.9 tok/s`（`+17.0%`）**）。`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health` を即座に公開します。テキスト専用にする場合は `LANGUAGE_MODEL_ONLY=1` を指定してください。
- **すぐ使えるマルチモード・サービング構成（重み同梱）**：
  1. **`H-NSAR v3`（`MUSE_SPARSE_MODE=hnsar_v3`、Phase-3 総合チャンピオン——`100%` バックボーン凍結・LoRA 不要）**：分離型ピュア NoPE `4×4-Token → P=16` ページインデクサ＋オプションの Stage-2 適応型 `Online-LSE` 粗要約 `cmp`（計 `67.76M` パラメータを `FP8_E4M3` 行量子化で `68.38 MiB` に同梱：[`weights/hnsar_v3_nope_indexer_fp8.safetensors`](weights/hnsar_v3_nope_indexer_fp8.safetensors)）。単位スケール `NVFP4` 要約キャッシュ（`72 B/vec`、HBM `3.56×` 削減）および同一チェックポイントでの `cmp=ON` / `cmp=OFF` 切替に対応し、`128k` RULER で **`4,096–32,768` 全域 `100.0%`**（`@ 2k` `98.5%`、`@ 1k` `96.9%`、`@ 512` `78.5%`、`B=1,024` 以上で NIAH `100.0%`）、ホールドアウト `32k` Full-KL を Landmark-1 比 **`1.9×–11.7×`** 低減、**`MLCR (AA) @ 2,048`（`46.1×` 圧縮・`cmp=OFF`）`75.00%`**、**`ScreenSpot-Pro @ 2k` `66.67%`（`+4.17 pp` > Full BF16）**、**`MMMU Pro @ 8k` `61.66%`（`0.00 pp` ゼロドリフト）→ `@ 2k` `65.00%` → `@ 1k` `68.33%`**、さらにワンクリック **`BF16 → GGUF v3`** エクスポートに対応します。
  2. **`H-NSAR`（`MUSE_SPARSE_MODE=hnsar`、軽量デフォルト）**：学習型スパースルーター＋粗粒度要約マージ方式。セルフリプレイでアライメントされた `6,287,840` パラメータ（凍結された `30.5B` バックボーン全体のわずか `0.0206%`）をゼロ・pickle の `BF16` Safetensors 形式で同梱しています（[`weights/hnsar_stage3_routers_bf16.safetensors`](weights/hnsar_stage3_routers_bf16.safetensors)）。
  3. **`H-NSAR + Pure QK LoRA`（`MUSE_SPARSE_MODE=hnsar_lora`、Phase-2B Landmark-1）**：`100%` セルフリプレイで学習した **Pure `QK-Only` LoRA（`r=32`、`v_proj/o_proj` `100%` 凍結）** ＋ `H-NSAR` ルーター（計 `13,636,064` パラメータ／`26.03 MiB`、[`weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors`](weights/hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors) および [`weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors`](weights/global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors) を自動読込）。
  4. **`Quest-Calibrated`（`MUSE_SPARSE_MODE=quest_calibrated`）**：ニューラルルーター不要のヘッド較正済み NoPE ゲート重み付き `Quest/LServe P=16` + `XAttention B=64` モード（静的ヘッド重み `832` 個のみ、ルーター層 `0`；[`configs/calibrated_qhead_weights.json`](configs/calibrated_qhead_weights.json)）。加えてゼロパラメータの学習不要ベースライン **`Quest-Free`**（`MUSE_SPARSE_MODE=quest_free`）も利用可能です。

---

## 1. アーキテクチャと `H-NSAR` の設計系譜

![アーキテクチャ概要](assets/architecture_overview.png)

- **無改変のローカル 39 層＋スパース化された Global NoPE 13 層**：`Muse-Glimmer-1.5-30B-NVFP4`（`30.5B` パラメータ、テキスト専用凍結バックボーンの GPU メモリ占有 `14.59 GiB`）は 52 層のデコーダを `[Local, Local, Local, Global] × 13` の繰り返しで積層しています。`262,144` 個のセルフリプレイ・トークンを用いた実証プロファイリングでは、13 層の Global NoPE 層においてアテンション確率質量の `42.94%` が `2,048` トークンを超える長距離領域に集中し、かつ `KV0` と `KV1` で強い役割分化（ページ Jaccard 係数 `0.507`）が見られたため、各 Global 層で独立した `2 × B`（`16Q:1KV`）ページテーブルを採用しています。
- **短コンテキスト時のオーバーヘッドゼロ**：`seq_len <= B_eff` を満たす場合、`muse_sparse` はルーティング処理を完全にスキップし、`vLLM` ネイティブの FlashAttention カーネルへ直接委譲します。
- **統一 `P = 16` ページド KV とインクリメンタル要約**：Global KV ページは `BF16`（`1,024 B/tok/layer`）と QAT Unit-Scale `NVFP4`（`288 B/tok/layer`、物理 HBM 容量 `3.56×` 削減）の双方に対応し、スロットマップ（slot-mapped）に基づき `(k_min, k_max)`、`AttnGate`、およびダイアド（dyadic）`cmp` 粗粒度要約を `O(1)` で逐次更新します。

### `H-NSAR` とは？（設計系譜と先行研究への帰属）

**`H-NSAR`（*Hybrid NoPE Sparse Attention Retrofit*）** は、バックボーン全体の再学習を行うことなく凍結済みのハイブリッド `SWA + Global NoPE` モデルをスパース化するための複合エンジニアリング・アーキテクチャです。単独の新規アテンション・プリミティブを主張するものではなく、実績ある 4 つの既存スパースアテンション手法を体系的に統合し、凍結された `Muse-Glimmer-1.5-30B` バックボーンに特化した 2 つの独自適応を組み合わせています。

- **再利用した成熟手法の基盤**：
  - **Quest / LServe**：ページド KV キャッシュ上の `P = 16` 物理ページに対するチャネル別 `(k_min, k_max)` バウンディングボックス上界スコアリング。
  - **XAttention**：プリフィル段階における `B = 64` 反対角ストライド・ブロック重要度スコアリング。
  - **SeerAttention-R**：ポストトレーニング自己蒸留によって学習された `AttnGate`（`d_g = 64`）キー要約ルーティングゲート。
  - **NSA / InfLLM-v2**：細粒度トークン／ページ選択ブランチ（`slc`）と粗粒度ブロック圧縮要約ブランチ（`cmp`）を組み合わせたマルチブランチ分解（専用の SWA-2048 層が既に 39 層存在するため、NSA の第 3 ブランチであるスライディングウィンドウ分岐は省略）。
- **凍結バックボーン向けのプロジェクト固有適応**：
  - **凸オンライン LSE 互いに素パーティション統合（Convex Online-LSE Disjoint Partition Merging）**：事前学習向けの独立シグモイド・ブランチゲート（`nsa_sigmoid`）は凍結バックボーン上で選択済みトークンの二重計上と `o_proj` 直前ノルムのズレを引き起こします。これを余集合マスク（`n_rem = 0 -> -inf`）で二重計上を厳密に `0` に抑える互いに素な `Online-LSE` 対数分配関数（log-partition）統合へ置き換え、さらに長文外挿安定化項 `scale_rem` を導入することで、統制アブレーションにおいて 13 層の出力再構成誤差を `-11.1%`〜`-38.9%` 低減しました。
  - **`output_gate_proj` 重み付き `16:1` KV ヘッド独立 `16-Token` サブページルーティング（`P = 16`）**：凍結バックボーン自身が持つ `o_proj` 直前のシグモイドゲート強度（真の検索ヘッドとの相関平均 `r = +0.672`、第 51 層では `+0.940`）を重みとして 16 個の Q ヘッドによる GQA ページ投票を集約し、`KV0` と `KV1` で独立にページ選択を行います。これにより `8,192` バジェットにおけるホールドアウト Forward KL を `64-token` ブロックルーティング（`B = 64`）比で `-62.7%` 削減しました。

---

## 2. ビジュアル・ベンチマーク結果（マルチモーダル実測比較、`16k → 2k` パレート＆ `64k → 1M` スケーリング）

### 2.1 マルチモーダル `vLLM` 実測ヘッドツーヘッド精度＆ `2k–256k` `FULL CUDAGraph` ストリーミング速度

![ヘッドツーヘッド精度および 2k–256k FULL CUDAGraph 長文ストリーミング速度比較](assets/head_to_head_benchmarks.png)

- **全 `11/11` スイート完全ヘッドツーヘッド比較（各 `1,699` 問・短文劣化ゼロ）**：同一のマルチモーダル `vLLM` サーバー上で、**`H-NSAR @ 8,192`** は **`AIME 2025`（`93.33%` vs. `93.33%`、`>8k` 長文 CoT の `30%` でスパース稼働）** で `Full Attention NVFP4` と完全同率を達成し、**`GPQA Diamond`（`85.86%` vs. `83.33%`、`+2.53%`、物理 `95.35%`）**、**`IFEval`（`89.46%` vs. `88.35%`、`+1.11%`）**、**`>8k` マルチ画像 VQA（`88.33%` vs. `86.67%`、`+1.66%`、平均 `14.7k` トークン・`100%` スパース稼働）**、**`OCRBench`（`85.00%` vs. `83.00%`、`+2.00%`）** で密ベースラインを上回り、非 RULER 7 スイート平均で **`+0.61%`** リードしています（短文 4 スイート平均差 `+0.03%` で短文劣化ゼロを実証）。
- **長文 `RULER 16k → 128k` および `16,384` 上限バジェットのスケーリング（`100%` スパースルーティング稼働）**：**`RULER 16k`（`97.69%` vs. `97.69%`、`+0.00%`）** で完全同率を維持。超長文（`32k / 64k / 128k`）では、**`H-NSAR @ 8,192`** が `128k`（`16×` Global KV 圧縮）でも意味検索・マルチホップ QA・変数追跡（`qa_1`、`qa_2`、`vt`、`fwe`、`niah_single_1`）で **`96%–100%`** を維持（全体 `88.85% / 68.46% / 51.38%`）する一方、バジェットを **`16,384` 上限（`H-NSAR @ 16,384`）** へ引き上げると `RULER 64k` が **`+10.58%` 向上（`79.04%`、`10/13` タスク `>= 90%`）**、`RULER 128k` が **`+22.08%` 向上（`73.46%`、`niah_single_1/2`・`vt`・`fwe`・`qa_1`・`qa_2` が `100%`、`niah_multiquery` `97.5%`、`niah_multikey_1` `90%`）** へと大きく回復します（`Full Attention NVFP4` は `99.23% / 96.15% / 95.23%`、残差は高密度ランダム UUID 妨害 `niah_multikey_2/3` と全文語頻度 `cwe` に集中）。
- **実稼働 `vLLM` コールドプリフィル（`2.23×–2.33×` 高速）＆ `FULL CUDAGraph` スパースデコード（`+8.0%–12.3%` 高速）の双方で `64k → 256k` 全域にわたり `Full Attention NVFP4` を凌駕**：単一 `32 GB` Blackwell GPU（`LANGUAGE_MODEL_ONLY=0`、`MAX_MODEL_LEN=266240`）上で、ゼロコピー Triton ページド・ブロックスパース Flash-Prefill＋`O(chunk)` 要約パイプラインは `32k → 256k` まで線形 `O(N)` の **`8,580–8,968 tok/s`** を維持し、`256k` コールド TTFT を `Full Attention NVFP4` の `67.69 s` から **`29.06 s`（`H-NSAR @ 4,096`、`2.33×` 高速）**、**`29.98 s`（`H-NSAR @ 8,192`、`2.26×` 高速）**、**`30.37 s`（`Quest-Calibrated @ 2,048`、`2.23×` 高速）** へと大幅短縮（`64k` 以上の全ホライズンで密ベースラインに勝利）。同時に `<= 5` 融合 `Block64` キャッシュ・アクティブ範囲基数 Top-K `FULL CUDAGraph` デコードにより短文ペナルティを解消（`2k` で **`65.2–65.8 tok/s`** vs. 密 `66.3 tok/s`）し、`256k c=1` で全 3 スパース構成が `Full Attention NVFP4` を上回り（**`63.1` / `60.8` / `60.7` vs. `56.2 tok/s`、`+8.0%–12.3%`**、従来の eager スパース比 `3.3×` 高速）、並列バッチ `96k c=4` では **`248.9` / `242.2` / `240.6` vs. `212.6 tok/s`（最大 `+17.0%`**、`32k` 以上の全並列構成で全 3 構成が勝利）を達成しています。
- **`SM120` `NVFP4` バックエンド監査と公式モデルカード監査**：コンテナ実測により、全 156 層の `W4A4` MLP は既にネイティブ `SM120` `FP4` TensorCore（`FlashInferCutlass`）で動作し、`W4A16` アテンション＋`lm_head` 向けの `Marlin` は `M=1` デコードで `FlashInferCuteDslW4A16` 比 `1.89×` 高速（`5.26 ms` vs. `9.51 ms`、`cos = 1.000000`）であることを確認しました。Meta 公式 `NVFP4` モデルカードは `BF16` スコア表（`MMMU-Pro = 80.0%` 等）を転記しつつ平均 `-1.3%` の量子化差を明記しています。12 点 `2k → 256k` の全計測表とバックエンド比較は [`reports/head_to_head_benchmarks.md`](reports/head_to_head_benchmarks.md) をご覧ください。

### 2.2 品質対スパース性のパレートフロンティア（`16,384 → 8,192 → 4,096 → 2,048`）

![品質対スパース性のパレートフロンティア](assets/pareto_quality_vs_budget.png)

- **ほぼ無劣化のデフォルト設定 `8,192`（`128k` で `16×` BF16 / `56.9×` NVFP4 KV 圧縮）**：`H-NSAR` の Forward Softcapped KL は **`0.0233`**（`BF16`）／**`0.0281`**（`NVFP4`）を達成し、`Quest-Free`（`0.0520`）比で **KL を `-55.2%` 削減**しつつ、密モデルとの次トークン Top-1 一致率 **`96.81%`（`BF16`）／`96.75%`（`NVFP4`）** を維持します（密リファレンス `97.01%`）。
- **高圧縮バジェット `4,096`（`128k` で `32×` BF16 / `113.8×` NVFP4 KV 圧縮）**：`H-NSAR` は Top-1 一致率 **`96.09%`（`BF16`）／`96.03%`（`NVFP4`）**、`NVFP4` KL **`0.0487`**、さらに **`100%` `8-needle`＋`100%` `3-hop`** の完全検索精度（`BF16`；`NVFP4` は `87.5%` / `100%`）を保ちながら、`128k` 時の 1 ステップあたり Global KV 読込量をわずか `14.6 MiB` に抑制します（密 BF16 では `1,664 MiB`）。
- **極限帯域の `2,048` / `top 1%–2%` ニーポイント（`128k` で `64×` BF16 / `227.6×` NVFP4 KV 圧縮）**：`Quest-Calibrated`（静的ヘッド重み `832` 個、`NVFP4` KV）は 1 ステップあたり Global KV 読込量わずか `7.31 MiB` で **`0.0788` KL**、**`94.86%` Top-1 一致率**、および **`100%` `8-needle`・`100%` `3-hop`** リコールを達成します。
- **数値パレート表の全データ**：[`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) セクション 1 および [`reports/final_sparse_attention_report.md`](reports/final_sparse_attention_report.md) をご参照ください。

### 2.3 長文プリフィル高速化と単一 32 GB GPU での `1M` トークン VRAM スケーリング

![長文プリフィル速度と 1M トークン VRAM スケーリング](assets/scaling_speed_and_vram.png)

- **52 層 `256k` プリフィル TTFT を `1.52×` 高速化（BF16 で `1.53×`）**：`H-NSAR @ 4,096` により、エンドツーエンド 52 層の `256k` Time-To-First-Token は **`70.1 s` から `46.0 s`**（`NVFP4` KV；`BF16` KV では `45.7 s`）へ短縮され、`128k` TTFT も **`26.1 s` から `22.6 s`（`1.15×`）** へと高速化されます。
- **フラットな `O(1)` 末尾 `4k` チャンク遅延（`256k` で `2.13×` 高速）**：密 FlashAttention-2 の `4k` チャンク遅延が `64k → 128k → 256k` に伴い二乗オーダーで増加する（`784 ms → 1,086 ms → 1,659 ms`）のに対し、`H-NSAR @ 4,096` は 52 層の末尾チャンク遅延を **`733 ms → 763 ms → 778 ms`** にほぼフラットに保ちます。
- **単一 32 GB GPU 上で `1,048,576`（`1M`）トークンを `19.97 GiB` で実動作実証**：52 層 `30.5B` バックボーンをロードした状態で、全 13 層の Global `NVFP4` ページド KV セッションに `1,048,576` トークンを実確保しても常駐 VRAM は **`19.97 GiB`（デコード時ピーク `20.53 GiB`）** に収まり、`32.0 GiB` 単一 GPU 上限に対して **`12.0 GiB` の余裕**を残します。Global KV 転送量は **`910×`（`4,096`）〜`1,820×`（`2,048`）** 圧縮され、`Quest-Calibrated @ 2,048` の 13 層 `CUDAGraph` デコードは `2.43 ms`（密 `NVFP4` 比 `1.32×` 高速）で完了します。
- **詳細なスケーリング・レイテンシ表（`32k → 1M`）**：[`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) セクション 2 をご参照ください。

### 2.4 Phase-2B 超低バジェット RULER（`512 → 32k`）・13 層 SVD スペクトル・公式モデルカード実測比較

![Phase-2B 超低バジェット RULER、13 層 LoRA SVD スペクトル、および公式モデルカード実測比較](assets/phase2_ruler_2k_32k_and_modelcard.png)

- **`Pure QK-Only LoRA (r=32)` が `128k` 外挿と超低バジェット（`512 → 32,768`）で全バリアント首位**：外部データゼロの `157 万` トークンネイティブ `BF16` セルフリプレイ（`16k–64k`）と超低バジェット・カリキュラム（`8k → 1k`）により、チャンピオンモデル **`phase2b_pure_qk_r32_ultralow`** は 4 コンテキスト長 `@ 8,192` 平均首位（**`89.91%`：`100% / 100% / 81.5% / 78.1%`**）、極限 `@ 1,024` 平均首位（**`42.89%`** vs. ベースライン `H-NSAR` `30.48%`、`32k @ 1k` KL 最小 `0.0755`）、さらに `128k` RULER の `2k → 32k` 全帯域で単独首位（**`55.4% / 61.9% / 78.1% / 88.9% / 100.0%`**、ベースライン比 `+6.5〜+16.9 pp`）を達成しました。
- **`v_proj / o_proj` 完全凍結が非対称 `QK32+VO4` を上回る理由と `r=32` でのスペクトル飽和**：同一シード比較において `v_proj/o_proj` を完全凍結することで全勾配を純粋な `Q/K` アドレッシング先鋭化へ集中でき、`128k @ 8k` で `Asym QK32+VO4` を `+10.4 pp` 上回りました。13 層 SVD 解析でも安定ランクが `r=24–32` で飽和（`k_proj: 2.94 → 3.25 → 3.27`、`q_proj: 2.16 → 2.08 → 2.10`）し、べき乗減衰（`p ≈ 0.69–0.74`）のもと `r=32` でフルランク `k_proj` スペクトルエネルギーの約 `87.2%` を捕捉することを確認しました。
- **公式 `Muse Glimmer 1.5` モデルカード長文・マルチモーダル直接比較（`1.8B ViT-G/14` ビジョン塔完全搭載）**：
  - **`MLCR (AA)`（平均 `94.4k` プロンプト長、公式カード `23.3%`）**：`Full Attention BF16` `78.57%` に対し、チャンピオンは **`@ 8,192`（`11.5×` 圧縮）で `67.86%`（`86.4%` 維持）**、さらに **`@ 4,096`（`23.0×` 圧縮）でも `67.86%`（追加低下ゼロ）** を保持。
  - **`ScreenSpot-Pro (Original)`（`4.3k` 視覚＋テキスト長、公式カード `72.6%`）**：**`@ 8,192`（`62.50%` vs. `Full 62.50%`）** で完全一致し、**`100%` スパース視覚プルーニング稼働の `@ 2,048` では `64.58%`（Full Attention 比 `+2.08 pp` 向上）**。
  - **`MMMU Pro`（全 `30/30` 科目 `standard_10`＋`vision`、公式カード `80.0%`）**：`Full Attention BF16` `61.66%` に対し `@ 8,192` は `58.34%`（`vision` `60.0%` 完全一致）、**`@ 2,048` では `63.34%`（Full Attention 比 `+1.68 pp` 向上、`vision 66.67%`）**。
  - **`Chartography (Original)`（公開スプリット・Python ツールなし、公式カード `29.8%`）**：`Full`・`@ 8,192`・`@ 2,048` いずれも完全同率（`0/2`）。
- **全 6 バリアント超パラメータ行列・SVD 数値表・モデルカード詳細内訳**：[`reports/phase2_ruler_tuning_and_modelcard_report.md`](reports/phase2_ruler_tuning_and_modelcard_report.md) および [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) セクション 5 をご参照ください。

### 2.5 Phase-3（`H-NSAR v3`）分離型ピュア NoPE `4×4 → P=16` インデクサ、`cmp=ON/OFF`・`NVFP4` アブレーション、公式モデルカード実測＆ `BF16 → GGUF v3` エクスポート

![Phase-3 分離型ピュア NoPE インデクサ、cmp/NVFP4 アブレーション、および公式モデルカード実測比較](assets/phase3_indexer_cmp_ablation_and_modelcard.png)

- **`100%` 凍結バックボーンで `16k–128k` RULER ほぼ無劣化（`B=1,024` 以上で NIAH 全域 `100.0%`）**：外部データゼロのネイティブ `BF16` セルフリプレイ `197 万` トークン（`16k–128k`、LoRA 不要）のみで 13 層の分離型ピュア NoPE `4×4 → P=16` インデクサ（`Exact-Q Tile-Max`＋`4`-トークンサブブロック平均キー）を並列学習し、Phase-2B の 4 大検索盲点を解消。**`128k` RULER** を Landmark-1 比で **`+69.2 pp`（`@ 512`：`78.5%` vs. `9.2%`）**、**`+61.1 pp`（`@ 1,024`：`96.9%` `cmp=OFF` / `94.6%` `cmp=ON` vs. `35.8%`）**、**`+43.1 pp`（`@ 2,048`：`98.5%` `NVFP4` / `96.9%` `BF16` vs. `55.4%`）** 向上させ、**`4,096–32,768` で `100.0%` 完全一致**（4 ホライズン平均：**`87.3% @ 512`、`98.1% @ 1k`、`98.3% @ 2k`、`99.5% @ 4k`、`99.9% @ 8k`、`100.0% @ 16k–32k`**）。厳密ホールドアウト `32k` 5 段階 Full-KL も Landmark-1 比 **`1.9×–11.7×`** 削減しました（`0.0019–0.0435` vs. `0.0220–0.0816`）。
- **同一チェックポイント `cmp=ON` vs. `cmp=OFF` 比較および単位スケール `NVFP4` 要約キャッシュ（HBM `3.56×` 削減）**：
  - **`cmp=OFF`（純粋 GGUF 対応インデクサ、非アンカー枠を `100%` 精密 `P=16` ページへ配分）**：極低 `B=1,024` の 4 ホライズン RULER で首位（`98.1%` vs. `97.5%`）、スパース最高スコアの **`MLCR (AA) @ 2,048`（`46.1×` 圧縮で `75.00%`、Landmark-1 比 `+7.14 pp`、Full BF16 とわずか 1 問差）** を記録、`ScreenSpot-Pro` も `cmp=ON` と同率（`66.67% @ 2k`、`62.50% @ 1k`）で `~7–8%` 高速に動作します。
  - **`cmp=ON`（Stage-2 適応型 `Online-LSE` 粗要約）**：ホールドアウト `32k` で拡散型長文統合タスクの KL を **`-5.6%`〜`-27.5%`** 削減、`128k` `cwe`（`4k–8k` で `100.0%`）を安定化し、**`MMMU Pro @ 1,024`（`95%` スパース稼働）** で `cmp=OFF` を **`+4.99 pp`** 上回ります（**`68.33%`** vs. `63.34%`、`vision 73.33%`）。
  - **単位スケール `NVFP4` 要約キャッシュ（`72 B/vec`）＆ `68.38 MiB` 同梱 FP8 パック**：13 層インデクサキャッシュを **`3.56×`** 圧縮（`128k` で `208.0 MiB → 58.5 MiB`、`1M` で `1.625 GiB → 0.457 GiB`）、`32k` Full-KL 差 `< 0.0006`、RULER `2,048`（`98.3%`）・`MLCR @ 4k`（`71.43%`）・`ScreenSpot-Pro @ 2k`（`66.67%`）で `0.00 pp` 同率を維持。同梱 `68.38 MiB` FP8 重み＋`NVFP4` キャッシュも `128k` で **`98.46% @ 2,048`**・**`99.23% @ 8,192`** を達成しました。
- **公式 `Muse Glimmer 1.5` モデルカード実測（`1.8B ViT-G/14` 完全維持）＆ 30B `BF16 → GGUF v3` 実証**：バックボーンとビジョン塔を `100%` 凍結することで **`MMMU Pro @ 8,192` の厳密 `0.00 pp` ゼロドリフト（`61.66%` vs. `Full BF16 61.66%`）** を保証しつつ、スパース稼働時には **`65.00% @ 2,048`（`+3.34 pp`）**・**`68.33% @ 1,024`（`+6.67 pp`、`vision 73.33%`）** へ伸長。**`ScreenSpot-Pro`** も `@ 2,048` で全 3 モード **`66.67%`（`+4.17 pp` > Full BF16）**、`@ 1,024` で **`62.50%`**（Full BF16 と完全一致）を達成。実機 30B `BF16` 融合では **`max_abs_logit_diff = 0.0`（Top-1 一致率 `100.0%`）**、単体 `127.4 MiB` `F16` GGUF v3（`65/65` テンソル）、および完全統合 `27.69 GiB` 30B `Q8_0`＋`F16` インデクサ GGUF v3（`692` テンソル）を検証済みです。詳細は [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) および [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) セクション 6 をご覧ください。

### 2.6 クロス量子化ゼロショット転移ベンチマーク（`BF16 → ネイティブ NVFP4` ＆ `GGUF Q4_K_M + Q4_0` 要約キャッシュ）

![Phase-3 分離型ピュア NoPE インデクサのネイティブ NVFP4 および GGUF Q4 へのゼロショット転移評価](assets/phase3_nvfp4_and_q4_transfer.png)

- **単一 `32.6 GiB` RTX 5090 で同一 `68.38 MiB` FP8 インデクサを再学習ゼロ（`0` ステップ）で両 4-bit バックボーンへ適用**：両 4-bit 基盤とも **100% 同一の `68.38 MiB` FP8 パック Phase-3 インデクサ**（`weights/hnsar_v3_nope_indexer_fp8.safetensors`、展開後同一 `FP32` 演算精度）をロードし、**Meta 公式ネイティブ `Muse-Glimmer-1.5-30B-NVFP4`**（`14.59 GiB`、`W4A4` MLP＋`W4A16` 注意・LM Head、`72 B/vec` `nvfp4` 要約キャッシュ）および **Meta 公式 `BF16` チェックポイントから当方で `llama.cpp` 仕様に準拠してメモリ内量子化した `GGUF Q4_K_M`**（Meta の公式公開は `BF16` と `NVFP4` のみ、`15.74 GiB`、`340 Q4_K + 78 Q6_K`、FP32 正規化、正規 **`72 B/vec` `GGML Q4_0`** 要約キャッシュ）へゼロショット搭載。39 層の有界 `SWA-2048` KV 退避（`2,047` トークン、`128k` でも SWA KV 合計 `77.96 MiB`）によりピーク VRAM を **`<= 20.66 GiB`**（`NVFP4` `19.57 GiB`、`GGUF Q4` `20.66 GiB`）に厳格制御しました。
- **両 4-bit 基盤での `16k–128k` RULER ほぼ無劣化転移（両密 Attention ベースラインはいずれも `100.00%`）**：
  - **ネイティブ `NVFP4 + Phase-3`**：**`cmp=ON`** は `B=8,192` で 4 ホライズン平均 **`100.00%`**（`16k/32k/64k/128k` 全域満点）、`B=2,048` で **`96.92%`（`128k @ 2k` で `99.23%`、NIAH `100.0%`）**、`B=1,024` で **`91.54%`** を達成。**`cmp=OFF`** も `B=1,024` で **`93.65%`**（`BF16 NVFP4` 参照値と完全一致、`64k @ 1k` `96.15%`）、`B=8,192` で **`99.81%`** を維持。
  - **`GGUF Q4_K_M + Phase-3`（`GGML Q4_0` `72 B/vec` 要約）**：純粋 GGUF ターゲット **`cmp=OFF`** は `B=8,192` で 4 ホライズン平均 **`99.62%`**、`B=2,048` で **`95.58%`（`128k` `96.15%`、NIAH `100.0%`）**、`B=1,024` で **`92.69%`** を記録。**`cmp=ON`** は 4 ホライズン `@ 2,048` を **`98.08%`** へ引き上げ、**`128k @ 2,048`（`98.46%`、NIAH `100.0%`）** で `BF16` と完全同率を達成しました。
- **量子化フロア vs. スパースルーティング KL（`32k` ホールドアウト、`n=8`、4 タスク群）**：滑らかな `BF16` 活性化を保つ `W4A16` **`GGUF Q4_K_M`** は `W4A4` `NVFP4` 比で密量子化フロア KL が **`3.10×`** 低く（`0.0556` vs. `0.1725`）、同一バックボーン内スパース KL も `BF16` に肉薄（**`16k: 0.0056`・`8k: 0.0088`・`1k: 0.0538`**、`W4A4` `NVFP4` の活性化量子化ステップ下限 `0.0291–0.0896` より **`2.0×–5.2×`** 低減）。極限 **`32×` 圧縮（`B=1,024`）** 時でも `GGUF Q4 + Phase-3` のエンドツーエンド KL（`0.1019`）は **密 `Full Attention NVFP4`（`0.1725`）より `1.69×` `BF16_Full` に近い**結果を示しました。詳細数値表は [`reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md`](reports/phase3_decoupled_nope_indexer_and_cmp_ablation_report.md) セクション 6 および [`results/phase3_nvfp4_and_q4_transfer_benchmarks.json`](results/phase3_nvfp4_and_q4_transfer_benchmarks.json) をご参照ください。

---

## 3. クイックスタート：ワンクリック `vLLM` Docker サービング

### 前提条件

- Docker（`>= 24.0`）、Docker Compose v2、および NVIDIA Container Toolkit（`--gpus all`）が導入された Linux ホスト。
- 単一の **32 GB 以上の NVIDIA GPU**（ネイティブ `W4A4` / `W4A16` `NVFP4` TensorCore 実行のため Blackwell `sm_120` を推奨）。
- ローカルに配置された読み取り専用の **`Muse-Glimmer-1.5-30B-NVFP4`** チェックポイントディレクトリ（5 つの safetensors シャード、約 17.4 GB。コンテナ内の `/models/Muse-Glimmer-1.5-30B-NVFP4` へ厳格に `:ro` でマウントされます）。

### 1 コマンドで起動

```bash
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 docker compose up -d
```

便利な CLI ラッパースクリプトも利用できます：

```bash
# 必要に応じてイメージをビルドし、ポート 8000 で OpenAI 互換サーバーをバックグラウンド起動：
MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 ./scripts/run_vllm_docker.sh up

# 起動ログと Global NoPE スパース・テレメトリをリアルタイム確認：
./scripts/run_vllm_docker.sh logs

# /health、/v1/models、/v1/chat/completions、>2.5k トークン Needle、および画像＋テキスト・マルチモーダル検証を自動実行：
./scripts/run_vllm_docker.sh verify

# コンテナを安全に停止・削除：
./scripts/run_vllm_docker.sh down
```

あるいは [`.env.example`](.env.example) を `.env` にコピーして `MODEL_PATH` を設定し、`docker compose up -d` を実行してください。

---

## 4. サービングプリセットと設定

各プリセットは `docker compose up -d` の環境変数として直接渡すか、`.env` に記述して指定できます（全 19 種類の環境変数仕様は [`reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference`](reports/benchmarks_and_configuration.md#3-complete-vllm-docker-serving-environment-variable-reference) を参照）：

- **プリセット A — Phase-3（`H-NSAR v3`）分離型ピュア NoPE インデクサ＋`NVFP4` 要約キャッシュ（推奨：`16k–128k` 最高精度＆ゼロドリフト・マルチモーダル）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar_v3 \
  MUSE_SPARSE_BUDGET=4096 \
  MUSE_SPARSE_ENABLE_CMP=1 \
  MUSE_SPARSE_SUMMARY_KV_MODE=nvfp4 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
  *（`MUSE_SPARSE_ENABLE_CMP=0` を指定すると純粋 GGUF 対応の `100%`-`slc` モードへ切替可能——`MLCR @ 2,048` `75.0%`、4 ホライズン RULER `@ 1,024` `98.1%`。）*
- **プリセット B — 軽量・ほぼ無劣化の汎用・マルチファイル推論（デフォルト `8,192`）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar \
  MUSE_SPARSE_BUDGET=8192 \
  MAX_MODEL_LEN=65536 \
  docker compose up -d
  ```
- **プリセット C — Phase-2B Landmark-1 Pure `QK-Only` LoRA（`r=32`）＋ `H-NSAR` ワンクリック構成（計 `26.03 MiB`）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=hnsar_lora \
  MUSE_SPARSE_BUDGET=8192 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
- **プリセット D — 極限帯域モード（`2,048` または `top_1pct`、ルーター不要の `Quest-Calibrated`）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_MODE=quest_calibrated \
  MUSE_SPARSE_BUDGET=2048 \
  MAX_MODEL_LEN=131072 \
  docker compose up -d
  ```
- **プリセット E — 無改変の密 `vLLM` ベースライン（A/B 比較用トグル）**：
  ```bash
  MODEL_PATH=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  MUSE_SPARSE_ENABLE=0 \
  docker compose up -d
  ```

主な制御項目：`MUSE_SPARSE_MODE`（`hnsar`、`hnsar_v3`、`hnsar_lora`、`quest_calibrated`、`quest_free`）、`MUSE_SPARSE_BUDGET`（`16384`、`8192`、`4096`、`2048`、`1024`、`512`、`top_2pct`、`top_1pct`）、`MUSE_SPARSE_ENABLE_CMP`（`hnsar_v3` 向け `1`/`0` 粗要約切替）、`MUSE_SPARSE_SUMMARY_KV_MODE`（`nvfp4`、`fp8_e4m3`、`bfloat16`）、`MUSE_SPARSE_ENABLE`（`1` または `0`）、`MUSE_SPARSE_LORA_PATH`（`hnsar_lora` 時は同梱重みを自動読込）、`LANGUAGE_MODEL_ONLY`（デフォルト `0` で完全な画像＋テキスト・マルチモーダル対応、`1` でテキスト専用モード）、`LIMIT_MM_PER_PROMPT`（デフォルト `{"image":8,"video":0}`）、`MAX_MODEL_LEN`（デフォルト `65536`）、`GPU_MEMORY_UTILIZATION`（デフォルト `0.88`）、`PORT`（デフォルト `8000`）。全環境変数の詳細については [`reports/benchmarks_and_configuration.md`](reports/benchmarks_and_configuration.md) をご覧ください。

---

## 5. OpenAI 互換 API の呼び出し

### `curl`

```bash
curl -fsS http://localhost:8000/health
curl -s http://localhost:8000/v1/models | python3 -m json.tool

curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b-sparse",
    "messages": [
      {"role": "user", "content": "ハイブリッド SWA + NoPE アーキテクチャが KV ヘッド独立のスパースページルーティングから恩恵を受ける理由を説明してください。"}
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
        {"role": "system", "content": "あなたは簡潔で正確なシステムエンジニアリング・アシスタントです。"},
        {"role": "user", "content": "Online-LSE による互いに素なパーティション統合が、選択済みトークンの二重計上をどのように防ぐか要約してください。"},
    ],
    temperature=0.0,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### 自動 API・ロングコンテキスト Needle・マルチモーダル視覚検証

```bash
python3 scripts/verify_openai_api.py --base-url http://localhost:8000 --needle-test --multimodal-test
```

---

## 6. スタンドアロン Python 利用と研究再現

### PyTorch で同梱 `H-NSAR` ルーターを読み込む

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

### ワンクリック完全 `BF16` 融合＆ `GGUF v3`／`llama-quantize` エクスポート

```bash
# 1. ベースモデルを読み取り専用に保ったまま `model-sparse-indexer.safetensors` 付き BF16 HF ディレクトリを生成：
python3 scripts/export_merged_bf16_and_gguf.py merge-bf16 \
  --base-model-dir /models/Muse-Glimmer-1.5-30B \
  --indexer-path weights/hnsar_v3_nope_indexer_fp8.safetensors \
  --output-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16

# 2. 単体 F16 GGUF v3 インデクサ（127.4 MiB）または完全統合 30B GGUF v3（27.69 GiB Q8_0＋F16 インデクサ）を出力：
python3 scripts/export_merged_bf16_and_gguf.py export-gguf \
  --merged-model-dir ./exports/muse-glimmer-1.5-30b-hnsar-v3-bf16 \
  --out-type q8_0 --indexer-type f16 --top-k 4096 \
  --output-gguf ./exports/muse_glimmer_1_5_30b_hnsar_v3_q8_0.gguf

# 3. 全 65 個のインデクサテンソルを F16 に固定しつつ llama.cpp で量子化：
llama-quantize --leave-output-tensor --tensor-type 'blk\.\d+\.indexer\.=f16' \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_bf16.gguf \
  ./exports/muse_glimmer_1_5_30b_hnsar_v3_Q4_K_M.gguf Q4_K_M
```

### ユニットテスト・Docker アセット・公開リポジトリ健全性チェックの実行（`< 30 s`、`<= 2.0 GiB` VRAM、厳格な読み取り専用）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```

### README チャートの再生成とセルフリプレイ・ベンチマークの完全再現

```bash
# results/t10_final_pareto_metrics.json から assets/*.png を直接再生成：
python3 scripts/generate_readme_charts.py

# セルフリプレイ・アライメント全体（軌跡生成、ルーターウォームアップ、粗粒度要約マージ、エンドツーエンド Logit 蒸留）およびパレート評価スイート：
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

## 7. リポジトリ構成

```text
├── Dockerfile                             # vllm/vllm-openai:nightly ベースに muse_sparse プラグインを統合
├── docker-compose.yml                     # ワンクリック GPU OpenAI API デプロイ（厳格な :ro モデルマウント）
├── .env.example                           # Docker Compose 用環境変数テンプレート
├── assets/                                # 高解像度アーキテクチャ・ヘッドツーヘッド＆ストリーミング速度・パレート・1M チャート
├── scripts/
│   ├── export_merged_bf16_and_gguf.py     # ワンクリック BF16 融合＆ llama.cpp GGUF v3 エクスポータ／検証ツール
│   ├── generate_readme_charts.py          # results/*.json を読み込む再現可能なチャート生成スクリプト
│   ├── plot_phase3_indexer_and_cmp_ablation.py # Phase-3 RULER/cmp/NVFP4/モデルカード 4 パネル図生成スクリプト
│   ├── run_head_to_head_benchmarks.py     # レジューム対応の 11 スイート精度（RULER 16k–128k 含む）＆ 2k–256k ストリーミング速度評価ハーネス
│   ├── run_vllm_docker.sh                 # 補助 CLI（up / build / down / logs / status / verify）
│   └── verify_openai_api.py               # 外部依存なしの /health、/v1/models、チャット、Needle、マルチモーダル検証ツール
├── weights/
│   ├── hnsar_v3_nope_indexer_fp8.safetensors                # Phase-3 チャンピオン 68.38 MiB FP8 同梱ピュア NoPE インデクサ＋cmp（67.76M パラメータ）
│   ├── phase3_nope_indexer_manifest.json                    # Phase-3 SHA-256・セルフリプレイ・マニフェスト
│   ├── hnsar_stage3_routers_bf16.safetensors                # 同梱 12.01 MiB BF16 H-NSAR ルーター重み（6.29M パラメータ）
│   ├── hnsar_phase2b_pure_qk_r32_routers_bf16.safetensors   # Phase-2B Landmark-1 BF16 H-NSAR ルーター（6.29M パラメータ）
│   ├── global_nope_lora_phase2b_pure_qk_r32_bf16.safetensors # Phase-2B Pure QK-Only LoRA r=32（7.35M パラメータ）
│   ├── phase2b_joint_manifest.json                          # Phase-2B SHA-256・ハイパーパラメータ・マニフェスト
│   └── router_manifest.json                                 # Phase-1 ルーターチェックサム・マニフェスト
├── configs/
│   ├── calibrated_qhead_weights.json      # セルフリプレイ較正済み Quest-Calibrated Q ヘッド重み 832 個とオフセット
│   └── selected_architecture_spec.json    # H-NSAR および Quest-Calibrated の完全アーキテクチャ仕様
├── src/muse_sparse/                       # vLLM V1 ページドプラグイン、マルチモーダル逆量子化、H-NSAR v3/v1・Quest カーネル
├── results/                               # Phase-3・Phase-2B・ヘッドツーヘッド・パレート・スケーリング JSON
├── reports/
│   ├── phase3_decoupled_nope_indexer_and_cmp_ablation_report.md # Phase-3 ピュア NoPE インデクサ、cmp/NVFP4 比較、モデルカード＆GGUF レポート
│   ├── phase2_ruler_tuning_and_modelcard_report.md # Phase-2B 512–32k RULER・6 バリアント行列・SVD・モデルカードレポート
│   ├── head_to_head_benchmarks.md         # マルチモーダル 11 スイート精度＆ 2k–256k FULL CUDAGraph ストリーミング速度実測レポート
│   ├── benchmarks_and_configuration.md    # パレート／スケーリング／Phase-2B／Phase-3 完全数値表および環境変数リファレンス
│   └── final_sparse_attention_report.md   # 研究サーベイ・アブレーション・技術レポート全文
└── tests/                                 # 読み取り専用ユニット・数値一致・Docker アセット・ゼロリーク検証テスト
```

---

## ライセンス

本プロジェクトは [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) の下で公開されています（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`、詳細：[`https://github.com/LUOXIAO92/mitnc`](https://github.com/LUOXIAO92/mitnc)）。ベースとなる `Muse-Glimmer-1.5-30B` のモデル重みは引き続きアップストリームのモデルライセンスに従います。
