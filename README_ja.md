# Muse-Glimmer-1.5-30B スパースアテンション（`NoPE-Indexer`）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**[English](README.md)** | **[简体中文](README_zh.md)** | **日本語**

**`NoPE-Indexer`** は、Meta の **`Muse-Glimmer-1.5-30B`** 向けに設計されたドロップイン・スパースアテンション機構、融合 Triton Prefill/Decode ランタイム、ワンクリック・マルチモーダル `vLLM` Docker サーバー、および `BF16 / GGUF v3` エクスポーターです。**13 のグローバル NoPE 層**のみにスパースページ選択を適用し、**`30.5B` 言語バックボーンと `1.8B ViT-G/14` ビジョンエンコーダを 100% 凍結**したまま（LoRA 不要・短文ドリフトゼロ）、単一 32 GB GPU 上で **4-bit `NVFP4` および `GGUF Q4_K_M`** へゼロショット（再学習 `0` ステップ）転移します。

- **エンドツーエンド速度（`1k–256k`）・`39-SWA` 層内訳・4-Bit 量子化ベンチマーク詳細レポート（`±1σ` SE 付き）**：[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md)（生データ：[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json)、[`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）
- **サービング設定および `BF16 / GGUF v3` エクスポート完全ガイド**：[`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)

---

## 主な特長

- **100% 凍結バックボーンと短文ドリフトゼロ**：**39 のローカル・スライディングウィンドウ層**（`SWA-2048`、固定 `78 MiB` KV）および **`1.8B ViT-G/14` ビジョンエンコーダ**を一切変更せず、**13 のグローバル NoPE 層**（`[3, 7, 11, ..., 51]`）のみをルーティングします。`seq_len <= budget` の短い入力では元の Full Attention をそのまま実行するため精度ドリフトは完全にゼロです。
- **単一の `68.38 MiB` `FP8` インデクサーで `BF16` / `NVFP4` / `GGUF Q4_K_M` にゼロショット対応**：同梱の [`weights/nope_indexer_fp8.safetensors`](weights/nope_indexer_fp8.safetensors)（`67.76M` パラメータ、実行時は `FP32` 展開）は再学習 `0` ステップのまま公式 **`NVFP4`**（`14.59 GiB`、`128k` ピーク `20.36 GiB`、単一 32 GB GPU で `256k` 本番 `vLLM` 稼働）および **`GGUF Q4_K_M`**（`15.74 GiB`、ゼロコピー静的 KV＋52 層 `CUDAGraph` で **`256k` ピークわずか `21.66 GiB`**）の双方に収まります。
- **超軽量 `4-Bit Index Cache`（`72 B/vec`）と非圧縮 `BF16` メイン KV キャッシュ**：両量子化エンジンともメインのアテンション KV キャッシュは非圧縮の **`BF16`**（13 グローバル層・`128k` で `1,664 MiB`、`256k` で `3,328 MiB`）で統一し、4 トークン単位のインデクサーキーのみを **`4.5-bit`（`72 B/vec`：`NVFP4` は `FP4`、`GGUF Q4_K_M` は `INT4`）** に圧縮——`128k` でわずか **`58.5 MiB`**（`256k` で `117.0 MiB`、`1M` で `468 MiB`、`BF16` 比 `3.56×` 削減）です。
- **全線形スケール `1k–256k` エンドツーエンド `TTFT`・`Prefilling`・`CUDAGraph Decode TPS`**：
  - **本番 `vLLM V1 + FULL CUDAGraph`（`NVFP4`、`1k–256k`）**：`256k` エンドツーエンド TTFT を `65.9 s` から **`33.8 s`（`4k` 標準、`1.95×`）／`30.9 s`（`4k BG OFF`、`2.13×`）／`29.9 s`（`1k BG OFF`、`2.20×`）** へ短縮し、Full Attention の `-64.6%` プリフィル崩壊（`11.2k → 3.98k tok/s`）を平坦な **`7.77k–8.76k tok/s`** へ転換。さらに `256k` デコード TPS を `58.3` から **`63.8–64.8 tok/s`（`+9.4%..+11.1%`）** へ引き上げます（並列 `64k c=4` で `247.4 vs 234.4 tok/s` `+5.5%`、`128k c=2` で `125.8 vs 118.1 tok/s` `+6.5%`）。
  - **`GGUF Q4_K_M` 静的 KV＋52 層 `CUDAGraph`（`1k–256k`、ピーク `21.66 GiB`）**：`256k` エンドツーエンド TTFT を `107.2 s` から **`79.5 s`（`4k` 標準、`1.35×`）／`78.9 s`（`4k BG OFF`、`1.36×`）／`77.8 s`（`1k BG OFF`、`1.38×`）** へ短縮し、プリフィルを **`3.30k–3.37k tok/s`** に維持（Full は `-31.5%` 低下し `2.44k tok/s`）、`256k` CUDAGraph デコード TPS も `49.1` から **`51.8–52.2 tok/s`（`+5.5%..+6.3%`）** へ向上させます。
- **`39` 層 `SWA-2048` 対 `13` 層グローバル対 `52` 層 MLP の 3 分割実証**：**39 のローカル `SWA-2048` 層**は厳密な線形 `O(N)`（`86.7 ms → 5.68 s`）に留まる一方、わずか **13 のグローバル Full Attention 層**が `64k` で全 39 層の SWA に並び（各 `2.83 s`、`26.8%`）、`128k` では最大ボトルネック（`9.95 s`、`NVFP4` の **`39.2%`**）へ膨張します。`NoPE-Indexer` はこれら 13 層を **`2.63×–3.63×`（`NVFP4`）／`2.69×–3.57×`（`GGUF Q4_K_M`）** 圧縮し、`39-SWA` 未満（`2.74–3.79 s`）へ押し戻します。
- **コミュニティ量子化済み GGUF へのワンクリック無劣化融合**（`inject-gguf`、`61 GB` `BF16` 不要）：`NoPE-Indexer` は `30.5B` バックボーンを 100% 凍結するため、`inject-gguf` により任意の事前量子化済み単一または分割 `*-00001-of-0000N.gguf`（`GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M` など）へ 13 層インデクサーを直接ストリーミング注入可能——**ベース量子化ブロックを 100% ビット完全一致のまま保持**します（逆量子化・再量子化ゼロ、標準 `f16` で `+127.4 MiB`、`--indexer-type q8_0` で `+67.7 MiB`）。
- **`BF16 Full Attention` との統計的パリティ＆同一チェックポイントでの `Background Summary` 切替**：推奨 **`4,096` デフォルト予算**（`128k` 時 `32×` 圧縮）で、`NVFP4`・`GGUF Q4_K_M` ともに 4 段階長 `RULER`（`16k–128k`, `n=52`）で **`98.5%–99.4%`** を達成し、`MLCR 94.4k`（`n=28`）、`MMMU Pro`（`n=60`）、`ScreenSpot-Pro`（`n=48`）すべてで `BF16 Full Attention` の `±1–1.5σ` 内に収まります。`MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` により、極限 **`1,024`（`1k`）** 予算時の分散長文書安定性（`ON`）と最速 Prefill・鋭い局所グラウンディング（`OFF`）を同一重みで切り替え可能です。

---

## 1. NoPE-Indexer の仕組み

![NoPE-Indexer アーキテクチャ図](assets/nope_indexer_architecture.png)

- **`k_proj` ボトルネックを回避し、`6,656` 次元の隠れ状態から直接射影**：`Muse-Glimmer-1.5-30B` の 13 グローバル NoPE 層は `16:1` GQA（`32 Q : 2 KV`、`head_dim = 128`）を採用しており、通常の `k_proj` は `256` 次元まで圧縮されます。`NoPE-Indexer` は正規化後の `6,656` 次元隠れ状態から直接、独立した純粋 NoPE（`rope_theta = 0`）インデクサーヘッド（KV グループあたり `2 Q : 1 KV`、`d = 128`）へ射影し、語彙・エンティティ特徴を損なわずに保持します。
- **厳密単一トークン照合 `Exact-Q 4×4 → P=16`（クエリ平均希釈・偽陽性バウンディングボックスを排除）**：すべてのクエリトークンが厳密な自身の `q_t` で `4` トークン線形平均＋単位 RMS 正規化サブブロックキーをスコアリングし（`16` トークン物理ページあたり `4` サブブロック）、4 サブブロックの最大値をページスコアとします。Prefill 時はドット積計算の*後*に `16` トークンのクエリタイルで因果 **Tile-Max** 集約を行うため、クエリ希釈や高エントロピー干渉による偽陽性を根本から解消します。
- **`4-Bit Index Cache`（`FP4` / `INT4`）＋任意の `Background Summary` Online-LSE 統合**：`4` トークンサブブロックキーを `4.5-bit`（`72 B/vec`）で保持するため `128k` 全 13 層でも `58.5 MiB` に収まり、メインアテンションは非圧縮 `BF16` KV ページを直接参照します。`MUSE_SPARSE_BACKGROUND_SUMMARY=1` では未選択ページを二進ピラミッド `64 × 2^m` の粗要約へ集約し、二重計上ゼロの `Online-LSE` で統合します（`0` 指定時は予算の `100%` を厳密 `16` トークンページへ配分）。

### 適応型 Background Summary と二重計上ゼロ Online-LSE 統合

![Adaptive Background Summary & Zero-Double-Counting Online-LSE Merge](assets/nope_indexer_background_summary.svg)

全 13 個のグローバル NoPE 層 $\ell \in \{3, 7, 11, \dots, 51\}$（$32\text{ Q} : 2\text{ KV}$、GQA グループ $g = \lfloor h/16 \rfloor \in \{0, 1\}$、$d = 128$、$\text{rope\_theta} = 0$）において、凍結バックボーンは正規化後の隠れ状態 $h_t \in \mathbb{R}^{6656}$ をスケール付き `qk_norm` クエリ／キー、バリュー、および出力前シグモイドゲート $\tilde{q}_{t,h} = 3.87\,\text{qk\_norm}(W_Q^{(h)} h_t)$、$\tilde{k}_{j,g} = \text{qk\_norm}(W_K^{(g)} h_j)$、$v_{j,g} = W_V^{(g)} h_j$、$g_{t,h} = \sigma(W_{\text{gate}}^{(h)} h_t)$ へ写像します。$N > B_{\text{eff}}$ かつ `MUSE_SPARSE_BACKGROUND_SUMMARY=1` のとき、厳密 `P = 16` ページ集合 $\mathcal{S}_{t,g} = \mathcal{S}_{\text{anc}} \cup \mathcal{S}_{\text{topk},t,g}$ に含まれない未選択トークンは以下の 4 ステージで圧縮・統合されます：

1. **ステージ 1 —— 64 トークン価値顕著性・ブロック内スロット残差プーリング**：連続する $B_0 = 64$ 個の KV トークン（$4 \times (P{=}16)$ 物理ページ、有効数 $c_n = \min(64, N - 64n) \in [1, 64]$）ごとに、KV ヘッド $g$ 別の価値顕著性重み $\pi_{n,i}^{(g)} = \text{softmax}_{0 \le i < c_n}(\langle w_{\text{dma}}^{(g)}, V_{n,i}^{(g)} \rangle)$（$i \ge c_n$ は $-\infty$ マスク）とゼロ初期化 `SiLU` スロット残差 MLP $\phi_{\{K,V\}}^{(g)}(z) = W_{\text{cmp},\{K,V\}2}^{(g)}\,\text{SiLU}(W_{\text{cmp},\{K,V\}1}^{(g)} z)$（スロット埋め込み $E_{\text{intra},\{K,V\}}^{(g)} \in \mathbb{R}^{64 \times 128}$ 付き）で基底要約を生成します：

$$\bar{K}_n^{(0),(g)} = \sum_{i=0}^{63} \pi_{n,i}^{(g)} \!\left(\tilde{K}_{n,i}^{(g)} + \phi_K^{(g)}\!\left(\tilde{K}_{n,i}^{(g)} + E_{\text{intra},K,i}^{(g)}\right)\right), \qquad \bar{V}_n^{(0),(g)} = \sum_{i=0}^{63} \pi_{n,i}^{(g)} \!\left(V_{n,i}^{(g)} + \phi_V^{(g)}\!\left(V_{n,i}^{(g)} + E_{\text{intra},V,i}^{(g)}\right)\right)$$

2. **ステージ 2 —— 追加パラメータ不要の二進ピラミッドとアクティブ予算保存**：適応型スロット上限 $C_{\max}(B_{\text{eff}}) \in \{64, 128, 512, 1024\}$ および $C_{\text{eff}} = \min(\lceil N/64 \rceil, C_{\max}(B_{\text{eff}}), B_{\text{eff}} - B_{\text{anc}})$ のもと、**追加学習パラメータゼロ**で $m = \max(0, \lceil \log_2(N / (64 \cdot C_{\text{eff}})) \rceil)$ に応じたスパン $B_{\text{bg}} = 64 \cdot 2^m$ の超ブロック（総数 $N_{\text{bg}} = \lceil N / B_{\text{bg}} \rceil \le C_{\text{eff}}$）へ集約し、超長文脈でも厳密 `P = 16` ページ枠を圧迫しません：

$$\bar{K}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u\,\bar{K}_u^{(0),(g)}}{\max\!\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad \bar{V}_b^{(m),(g)} = \frac{\sum_{u \in \mathcal{G}_b} c_u\,\bar{V}_u^{(0),(g)}}{\max\!\left(1, \sum_{u \in \mathcal{G}_b} c_u\right)}, \qquad B_{\text{anc}} + B_{\text{slc,dyn}} + N_{\text{bg}} \le B_{\text{eff}}$$

3. **ステージ 3 —— 非重複残余カウントと二重計上ゼロの対数質量バイアス**：超ブロック $b$ 内の物理ページ集合 $\mathcal{P}_b$ から選択済みページ $\mathcal{S}_{t,g}$ を除外して未選択トークン数 $n_{\text{rem},t,b}^{(g)}$ を算出し（二重計上ゼロ）、さらに現在の Prefill クエリタイル開始位置 $t_{\text{start}}$ 以降と重なるブロックをゼロマスク（未来トークン漏洩ゼロ）したうえで、$n_{\text{rem},t,b}^{(g)} > 0$ のブロックにのみ対数質量バイアス $+\ln(n_{\text{rem},t,b}^{(g)})$ を加算します：

$$n_{\text{rem},t,b}^{(g)} = \mathbb{I}\!\left[(b + 1) B_{\text{bg}} \le t_{\text{start}}\right] \sum_{p \in \mathcal{P}_b \setminus \mathcal{S}_{t,g}} \text{valid\_tok}(p), \qquad s_{t,h,b}^{\text{bg}} = \begin{cases} \alpha_h \dfrac{\langle \tilde{q}_{t,h}, \bar{K}_b^{(m),(g)} \rangle}{\sqrt{d}} + \ln\!\left(n_{\text{rem},t,b}^{(g)}\right), & n_{\text{rem},t,b}^{(g)} > 0 \\ -\infty, & n_{\text{rem},t,b}^{(g)} = 0 \end{cases}$$

$$L_{\text{bg},t}^{(h)} = \ln \sum_{b=0}^{N_{\text{bg}}-1} \exp\!\left(s_{t,h,b}^{\text{bg}}\right), \qquad u_{\text{bg},t}^{(h)} = \sum_{b : n_{\text{rem},t,b}^{(g)} > 0} \exp\!\left(s_{t,h,b}^{\text{bg}} - L_{\text{bg},t}^{(h)}\right) \bar{V}_b^{(m),(g)}$$

4. **ステージ 4 —— ゲート前較正付き Online-LSE 分割統合とランタイム `1|0` 切替**：厳密選択ページ分岐 $(u_{\text{slc},t}^{(h)}, L_{\text{slc},t}^{(h)})$ に長文脈残余スケール $\gamma_{\text{rem},t}^{(g)} = \min(1, B_{\text{slc}} / \max(1, N_{\text{rem},t}^{(g)}))$ とヘッド別クエリ・ゲート較正項 $\psi_{t,h} = \delta_h + \langle w_{\psi,h}, [\tilde{q}_{t,h}; g_{t,h}] \rangle$ を組み合わせ、**凍結乗算ゲート** $g_{t,h} = \sigma(\text{gate\_proj}(h_t))$ および $o_{\text{proj}}$ の**直前**で $O(1)$ レジスタ演算により 2 分割凸結合します：

$$\lambda_{\text{bg},t}^{(h)} = \sigma\!\left(L_{\text{bg},t}^{(h)} + \ln\gamma_{\text{rem},t}^{(g)} + \psi_{t,h} - L_{\text{slc},t}^{(h)}\right), \qquad u_{\text{fused},t}^{(h)} = \left(1 - \lambda_{\text{bg},t}^{(h)}\right) u_{\text{slc},t}^{(h)} + \lambda_{\text{bg},t}^{(h)}\, u_{\text{bg},t}^{(h)}, \qquad y_t = W_O\,\text{concat}_{h=0}^{31}\!\left(g_{t,h} \odot u_{\text{fused},t}^{(h)}\right)$$

同一の `68.38 MiB` チェックポイント上で `MUSE_SPARSE_BACKGROUND_SUMMARY=0` を指定すると $N_{\text{bg}} = 0$ かつ $\lambda_{\text{bg},t}^{(h)} \equiv 0$（$u_{\text{fused},t}^{(h)} \equiv u_{\text{slc},t}^{(h)}$）となり、アクティブ予算 $B_{\text{eff}}$ の `100%` が厳密 `P = 16` ページへ割り当てられます。

---

## 2. エンドツーエンド速度（`1k–256k`）・`39-SWA` 層内訳と 4-Bit 量子化ベンチマーク

![全線形 1k-256k エンドツーエンド速度と 39-SWA 層内訳チャート（±1σ 誤差棒付き）](assets/nope_indexer_e2e_speed_and_breakdown.png)

> **等比例線形 X 軸の視覚比較チャート**（`0→256k` / `0→128k`）：[`assets/nope_indexer_e2e_speed_linear_x_comparison.png`](assets/nope_indexer_e2e_speed_linear_x_comparison.png) —— 真のトークン比例 X 軸＆線形 Y 軸（`≥64k` が `0–256k` 全体の `75%` を占め、`O(N)` 直線と `O(N²)` 放物線の乖離を直感的に可視化）による比較図。

![NoPE-Indexer 4-Bit 量子化ヒーローベンチマーク（±1σ 誤差棒付き）](assets/nope_indexer_quantized_hero.png)

**公平な比較条件とキャッシュ構成の開示**：`NVFP4` と `GGUF Q4_K_M` の両エンジンは、**完全に同一の `68.38 MiB` `FP8` `NoPE-Indexer` 重み**（再学習 `0` ステップ・同一 `FP32` 展開計算）、**完全に同一の非圧縮 `BF16` メイン KV キャッシュ**（`128k` で `1,664 MiB`、`256k` で `3,328 MiB`＋有界 `SWA-2048` 固定 `78 MiB`）、および **完全に同一の `72 B/vec`（`128k` で `58.5 MiB`）`4-Bit Index Cache`**（`FP4` 対 `INT4`）を使用しています。速度・スループット・デコード TPS・層内訳のすべてのパネルで**厳密な線形 Y 軸**（`log10` 圧縮なし）を採用し、**`±1σ` 標準誤差（SE）バー**と正確なサンプル数（`n=...`）を明記しています。

- **`1k → 256k` エンドツーエンド `TTFT` と `Prefilling` スループット（線形 Y 軸、上図パネル A・B）**：
  - **本番 `vLLM V1 + FULL CUDAGraph`（`NVFP4`、プレフィックスキャッシュ `0%`）**：Full Attention のプリフィル速度は `4k` の `11,238 tok/s` から `256k` の `3,977 tok/s` へ **`-64.6%`** 急落し、`256k` TTFT は **`65.9 ± 0.10 s`** に達します。`NoPE-Indexer` は平坦な `O(N)` プラトー（`256k` で `7,765–8,757 tok/s`）を保ち、`256k` TTFT を **`33.8 ± 0.08 s`（`4k` 標準、`1.95×`）**・**`30.9 ± 0.06 s`（`4k BG OFF`、`2.13×`）**・**`29.9 ± 0.13 s`（`1k BG OFF`、`2.20×`）** へと短縮し、1 リクエストあたり **`32.2–36.0 秒`** を削減します。
  - **`GGUF Q4_K_M` 静的 KV＋52 層 `CUDAGraph`（`1k → 256k`、ピーク `21.66 GiB`）**：Full Attention は **`-31.5%`** 低下し（`3,567 → 2,444 tok/s`、`256k` TTFT **`107.2 ± 0.06 s`**）、`NoPE-Indexer` は **`3,298–3,369 tok/s`** の水平速度を保って `256k` TTFT を **`79.5 ± 0.02 s`（`4k` 標準、`1.35×`）**・**`78.9 ± 0.00 s`（`4k BG OFF`、`1.36×`）**・**`77.8 ± 0.01 s`（`1k BG OFF`、`1.38×`）** へ短縮（**`27.7–29.4 秒`** 削減、全 `256k` のピーク VRAM は **`21.27–21.66 GiB`**）。
- **`1k → 256k` エンドツーエンド `CUDAGraph Decode TPS`（線形 Y 軸、パネル C1・C2）**：
  - **単一ストリーム `c=1`（`vLLM NVFP4` と `GGUF Q4_K_M`）**：両エンジンとも `1k → 2k` で同一の段差（`vLLM` `75.1 → 68.8 tok/s`、`GGUF Q4_K_M` `56.1 → 55.0 tok/s`）を示します。これは **39 のローカル `SWA-2048` 層**が `2,048` トークンの窓を飽和（固定 `78 MiB` KV）する正確な境界です。`2k` 以降、Full Attention は 13 グローバル層の `BF16` KV 帯域増大で低下し続けますが（`vLLM` `68.8 → 58.3 tok/s`、`GGUF` `55.0 → 49.1 tok/s`）、`CUDAGraph` 内の融合 4-bit `NoPE-Indexer` は `64k`（`vLLM`）／`128k`（`GGUF`）以降で逆転し、`256k` で **`63.8–64.8 tok/s`（`+9.4%..+11.1%`、`vLLM`）** および **`51.8–52.2 tok/s`（`+5.5%..+6.3%`、`GGUF Q4_K_M`）** を達成します。
  - **並列ストリーム集約 TPS（`vLLM` `c=4`・`c=2`）**：総アクティブ KV `256k` 条件で、`64k (c=4)` は **`243.2–247.4 vs 234.4 tok/s`（`+3.7%..+5.5%`）**、`128k (c=2)` は **`123.4–125.8 vs 118.1 tok/s`（`+4.5%..+6.5%`）** を達成し、並列 TTFT も `34.0 s` から `22.3–25.9 s` へ改善します。
- **`39` 層 `SWA-2048` 対 `13` 層グローバル対 `52` 層 MLP の 3 分割内訳（`1k → 128k`、パネル D1・D2）**：
  - `1k → 128k` にわたり **39 の `SWA-2048` 層**は完全な線形（`NVFP4` `86.7 ms → 5.68 s`、`GGUF Q4_K_M` `85.0 ms → 5.97 s`）を維持します。対照的に、わずか **13 のグローバル Full Attention 層**は `1k` では `39-SWA` の `1/3` 未満（`24.1 ms`、`11.7%` 対 `41.8%`）だったものが、**`64k` で全 39 層の SWA と並び（各 `2.83 s`、`26.8%`）**、`128k` では **`39-SWA`（`22.4%`）と `52-MLP`（`38.5%`）の双方を上回り**第 1 位（`9.95 s`、**`39.2%`**）となります。
  - `NoPE-Indexer` はこれら 13 層を **`NVFP4` で `2.63×–3.63×`（`9.95 s → 3.79 s / 3.27 s / 2.74 s`）**、**`GGUF Q4_K_M` で `2.69×–3.57×`（`10.04 s → 3.74 s / 3.33 s / 2.81 s`）** 圧縮し、再び `39-SWA` 未満に収めます。パネル D2 はアムダールの法則によるエンジン差も明示しています：Blackwell ハードウェア `W4A4` の `NVFP4` は `52-MLP` を **`38.5%`**（`128k` Full、スパース時 `51.0%–53.9%`）に抑える一方、ソフトウェア逆量子化の `GGUF Q4_K_M` は **`65.0%`**（スパース時 `75.5%–77.3%`）を `52-MLP` に費やします（また非グラフ Eager デコードでは `SWA-39` `32–38%`、`MLP-52` `46–55%`、`Global-13` `11–18%` となり、`CUDAGraph` 化でディスパッチ障壁を除くことで帯域利得が顕在化します）。
- **`BF16 Full Attention` 参照値との水平ベンチマーク比較（パネル B、`±1σ` SE）**：
  - **`MLCR 94.4k`（`n=28`、二項 `SE ≈ ±7.8%–8.5%`）**：`BF16 Full` `78.6 ± 7.8%` に対し、`NVFP4 4k` **`75.0 ± 8.2%`**（`Full 71.4 ± 8.5%`）、`GGUF Q4_K_M 4k` **`71.4 ± 8.5%`**（`Full 71.4 ± 8.5%`）。
  - **`MMMU Pro`（`n=60`、二項 `SE ≈ ±5.8%–6.3%`）**：`BF16 Full` `61.7 ± 6.3%` に対し、`NVFP4 4k` **`63.3 ± 6.2%`**（`Full 65.0 ± 6.2%`）、`GGUF Q4_K_M 4k` **`71.7 ± 5.8%`**（`Full 71.7 ± 5.8%`）。
  - **`ScreenSpot-Pro`（`n=48`、二項 `SE ≈ ±6.7%–7.0%`）**：`BF16 Full` `62.5 ± 7.0%` に対し、`NVFP4 4k` **`64.6 ± 6.9%`**（`BG OFF 66.7 ± 6.8%`）、`GGUF Q4_K_M 4k` **`66.7 ± 6.8%`**（`BG OFF 68.8 ± 6.7%`）。
  - **`RULER 128k`（`n=13` サブタスク、`±1σ` サブタスク SEM）**：`BF16 Full` `100.0%` に対し、`NVFP4 4k` **`99.2 ± 0.8%`**、`GGUF Q4_K_M 4k` **`96.2 ± 3.9%`**（`BG OFF 100.0%`）；4 段階長平均（`16k–128k`, `n=52`）は **`99.0 ± 0.8%`**（`NVFP4 4k`）および **`98.5 ± 1.1%`**（`GGUF Q4_K_M 4k`、`BG OFF 99.4 ± 0.6%`）。
  - **有限サンプル分散の誠実な解釈**：`MMMU Pro`（`n=60`）、`ScreenSpot-Pro`（`n=48`）、`MLCR`（`n=28`）では、すべての 4-bit 量子化および `NoPE-Indexer 4k` スコアが `BF16 Full Attention` の **`±1–1.5σ` 誤差範囲**内で重なっています（有限サンプルの二項分散および貪欲 CoT 軌道の分岐による変動）。したがって、4-bit 量子化が `BF16` の知能を上回ると主張するのではなく、**`BF16 Full Attention` と統計的に区別できないパリティを達成**していると解釈するのが正確です。
- **`262,144` トークンのホールドアウト `32k` KL による量子化物理の切り分け（パネル C2）**：4 系統タスクにわたる `n=8` 本の `32k` 軌道（`262,144` トークン位置）では、`GGUF Q4_K_M` の対 `BF16 Full` 稠密量子化フロアは **`0.0556 ± 0.0290`** となり、`NVFP4`（**`0.1724 ± 0.1490`**）より **`3.10×` 低く**、バックボーン内スパース KL も `4k` で **`0.0174`**、`1k` で **`0.0538`**（`NVFP4` の `0.0425` / `0.0896` より `2.0×–5.2×` 低い）を維持します。メイン KV・4-bit インデックスキャッシュ・インデクサー重みが完全に同一であるため、この差は **`W4A16 + Q6_K`** の滑らかな活性化と **`W4A4`** 動的 4-bit MLP 活性化量子化の物理差を純粋に反映しています。
- **極限 `1k`（`1,024` 予算）における `Background Summary ON` 対 `OFF`（パネル D）**：同一チェックポイントで `MUSE_SPARSE_BACKGROUND_SUMMARY=1|0` を切り替えると、**`ON`** は `32k` 分散長文書集約 KL を `NVFP4` で **`-3.1%`（`0.1214` vs `0.1253`）**、`GGUF Q4_K_M` で **`-8.7%`（`0.0772` vs `0.0846`）** 削減し総合推論（`MMMU Pro @ 1k`：`NVFP4` `65.0%` vs `61.7%`、`GGUF Q4_K_M` `66.7%` vs `65.0%`）を支える一方、**`OFF`** は `1,024` トークンの `100%` を厳密 `16` トークンページに割り当て、最速の `256k` `vLLM` TTFT 高速化（**`2.20×`**、`128k` グローバル 13 層 **`3.63×`**）と鋭い UI・局所検索（両バックボーンで `ScreenSpot-Pro @ 1k` `64.6%` vs `60.4%`、`NVFP4` 4 段階長 `RULER` `93.7 ± 3.0%` vs `91.5 ± 3.5%`）を発揮します。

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

## 4. ワンクリック・コミュニティ量子化 GGUF 融合、BF16 パッケージ化と GGUF v3 エクスポート

### 方法 A：事前量子化済みコミュニティ GGUF へのワンクリック融合（`inject-gguf`、推奨：BF16 不要・再量子化ゼロ）

`NoPE-Indexer` は `30.5B` 言語バックボーンを **100% 凍結**するため、`61 GB` の `BF16` チェックポイントを用意したり `BF16` に戻して再量子化したりすることなく、[`scripts/export_merged_bf16_and_gguf.py`](scripts/export_merged_bf16_and_gguf.py) の `inject-gguf` サブコマンドで任意のコミュニティ量子化済み単一 `.gguf` または分割 `*-00001-of-0000N.gguf`（`GSQ-RCO-IQ3_S`、Unsloth Dynamic `UD-Q4_K_XL` / `IQ4_XS`、`Q4_K_M`、`MXFP4` など）へ 13 層インデクサーを直接融合できます。すべてのベース量子化テンソルは **100% ビット完全一致でストリーミング転写**され（ホスト RAM `< 128 MiB`、公式 `0..39` およびカスタム `ggml_type` ブロック・`imatrix`／トークナイザメタデータを完全保持し `general.architecture` を自動検出；標準 `f16` で `+127.4 MiB`、`--indexer-type q8_0` で `+67.7 MiB`、任意の `--include-background-summary` で `+4.3 MiB`）：

```bash
# 1. 単一ファイルのコミュニティ量子化 GGUF へ直接融合（BF16 不要・逆量子化／再量子化ゼロ）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf

# 2. マルチシャード分割コミュニティ GGUF への融合（1..N シャード自動検出、任意の Q8_0 + Background Summary）：
python3 scripts/export_merged_bf16_and_gguf.py inject-gguf \
  --input-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf \
  --output-gguf ./Muse-Glimmer-1.5-30B-UD-Q4_K_XL-NoPE-Indexer.gguf \
  --indexer-type q8_0 --include-background-summary

# 3. ベース量子化ヒストグラムおよび注入された NoPE-Indexer メタデータ・テンソルの検証：
python3 scripts/export_merged_bf16_and_gguf.py verify-gguf \
  --gguf-path ./Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-NoPE-Indexer.gguf
```

### 方法 B：凍結 BF16 パッケージ化と GGUF v3 直接エクスポート（`merge-bf16` / `export-gguf`）

HuggingFace `BF16` ディレクトリから構築する場合は、読み取り専用の凍結ベースシャードを変更せずゼロコピーで `NoPE-Indexer` コンパニオンシャード（`model-sparse-indexer.safetensors`）とパッケージ化し、標準準拠の **`GGUF v3`** バイナリ（`blk.{bid}.indexer.*` テンソルおよび `{arch}.attention.indexer.*` メタデータ付き）をストリーミング出力できます：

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
- `reports/` および `results/`：定量レポート（[`reports/nope_indexer_benchmarks_and_prefill.md`](reports/nope_indexer_benchmarks_and_prefill.md), [`reports/configuration_and_gguf_export.md`](reports/configuration_and_gguf_export.md)）と生ベンチマーク JSON（[`results/nope_indexer_e2e_speed_and_swa_breakdown.json`](results/nope_indexer_e2e_speed_and_swa_breakdown.json), [`results/nope_indexer_quantized_benchmarks.json`](results/nope_indexer_quantized_benchmarks.json)）。
- `tests/`：CPU 実行可能な単体・サービング/Docker・公開衛生・多言語 README 自動テスト（`CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s tests -p "test_*.py"`）。
- *開発履歴の補足*：初期の探索的スパース手法およびネガティブ結果の分析は、参考資料として [`archive/README.md`](archive/README.md) にアーカイブされています。

---

## 6. ライセンス

本プロジェクトは **MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`、仕様：[LUOXIAO92/mitnc](https://github.com/LUOXIAO92/mitnc)）のもとで公開されています。詳細は [`LICENSE`](LICENSE) をご覧ください。Meta のベース `Muse-Glimmer-1.5-30B` チェックポイントは厳格に読み取り専用として扱われ、Meta の上流モデルライセンスに従います。
