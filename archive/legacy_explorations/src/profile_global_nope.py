"""13-Layer Global NoPE Empirical Profiler, `832`-Scalar Calibrator, & Tier-1 Pareto Benchmark.

Executes Task 7 for ``Muse-Glimmer-1.5-30B-NVFP4`` on RTX 5090 (`sm_120`, `<PYTHON_ENV>`):

1. **13-Layer Global NoPE Empirical Profiling (`l in {3, 7, 11, ..., 51}`)**:
   - Measures per-layer (`13`), per-Q-head (`32`), per-KV-group (`2`), and per-family (`4`)
     post-``qk_norm`` (`3.87`) attention entropy, logit ceiling utilization (`<= 43.784`),
     4-band attention mass (`sink [0:64)`, `local_448`, `mid_swa [448:2048)`, `distant >2048`),
     ``16:1`` GQA intra-group & inter-KV-group `P=16` page-overlap Jaccard, GQA 16-head union
     expansion ratio, ``gate_proj`` channel activity ``gamma_{t,h}``, and NoPE ``Quest`` `P=16`
     upper-bound slack & dense-mass recall across `16k -> 2k` equivalent sparsity ratios.

2. **Self-Replay Calibration (`train` split only; `0` held-out `eval` leakage)**:
   - Fits `416` per-Q-head retrieval weights ``w_{l,h} in [0, 1]`` and `416` softmax log-remainder
     offsets ``delta_{l,h}`` (`832` total scalars -> ``configs/calibrated_qhead_weights.json``)
     minimizing exact post-``o_proj`` + ``post_attention_layernorm`` residual error across mixed
     tight budgets.
   - Fits closed-form zero-SGD ``Loki`` (`d = 32`) NoPE Key PCA bases across all `26` Global KV
     heads from accumulated key second-moment matrices (persisted outside Git in
     ``shared_cache/checkpoints/t7_loki_pca_d32.pt``).

3. **Diagnostic Pareto & `sm_120` Latency Suite**:
   - Evaluates **Dense NVFP4**, **Tier-1 Training-Free** (`w=1, delta=0`), **Tier-1 Calibrated**
     (`w_{l,h}, delta_{l,h}`), and **Loki (`d = 32`)** across fixed budgets
     ``[16384, 8192, 4096, 2048]`` and fractional ``top 2%`` / ``top 1%`` budgets on Task 6's
     disjoint held-out ``LongContextEvalSuite`` (`16k, 32k, 64k, 128k`), plus standalone
     ``XAttention`` (`BSR` & `FlexAttention`) prefill TTFT and `2*B` FlashInfer ``xqa`` (`BF16` &
     `NVFP4` KV) decode TPOT microbenchmarks.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from ..runtime.env import (
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from ..attention.baseline_quest_xattention import (
    EXPECTED_TIER1_CALIBRATED_DELTA_SCALARS,
    EXPECTED_TIER1_CALIBRATED_W_SCALARS,
    EXPECTED_TIER1_TOTAL_CALIBRATED_SCALARS,
    CalibratedQHeadParameters,
    Tier1BaselineConfig,
    Tier1MethodMode,
    Tier1QuestXAttentionGlobalAttention,
    compute_tier1_budget_plan,
    fit_loki_pca_basis_from_covariance,
    make_tier1_adapter_factory,
    score_xattention_blocks,
)
from ..kv_cache.hierarchical_paged_kv import HierarchicalPagedKVCache
from ..replay import DEFAULT_MANIFEST_PATH, SelfReplayShardDataset
from ..runtime.nvfp4_linear import FrozenNVFP4Linear, dequantize_nvfp4_weight
from ..runtime.nvfp4_model import MuseGlimmerNVFP4CausalLM
from .long_context_suite import (
    DEFAULT_EVAL_BUCKETS,
    DEFAULT_SHARED_EVAL_CACHE_DIR,
    EvalCaseResult,
    EvalSuiteSummary,
    LongContextEvalSuite,
    compute_global_kv_bytes_per_decode_step,
    compute_window_softcapped_kl_metrics,
    evaluate_needle_exact_match,
    load_held_out_eval_shard,
)

DEFAULT_SHARED_CHECKPOINTS_DIR = DEFAULT_SPARSE_CACHE_DIR / "checkpoints"
DEFAULT_LOKI_PCA_CACHE_PATH = DEFAULT_SHARED_CHECKPOINTS_DIR / "t7_loki_pca_d32.pt"
THEORETICAL_QKNORM_LOGIT_BOUND: float = 3.87 * math.sqrt(128.0)  # 43.78405189107102


def select_stratified_query_positions(
    seq_len: int,
    loss_mask: torch.Tensor | None = None,
    num_queries: int = 64,
    min_pos: int = 2048,
) -> torch.Tensor:
    """Select deterministic long-context query indices ``t in [min_pos, seq_len)``.

    Prioritizes assistant reasoning/synthesis positions (`loss_mask == True`) stratified evenly
    across `[min_pos .. seq_len - 1]` so every depth band (early, mid, deep synthesis tail) is
    represented.
    """
    lo = min(int(min_pos), max(64, seq_len // 4))
    if lo >= seq_len:
        lo = max(0, seq_len - max(1, num_queries))

    if loss_mask is not None:
        valid = torch.nonzero(loss_mask[lo:seq_len], as_tuple=True)[0] + lo
    else:
        valid = torch.arange(lo, seq_len, dtype=torch.long)

    if valid.numel() < max(4, num_queries // 2):
        valid = torch.arange(lo, seq_len, dtype=torch.long)

    if valid.numel() <= num_queries:
        return valid.long()

    lin = torch.linspace(0, valid.numel() - 1, steps=num_queries)
    picked = valid[lin.round().long()]
    return torch.unique(picked, sorted=True)


@torch.no_grad()
def compute_dequantized_o_proj_head_norms(
    o_proj: nn.Module,
    num_qo_heads: int = 32,
    head_dim: int = 128,
) -> torch.Tensor:
    """Extract exact per-head ``o_proj`` column RMS norms ``[32]`` via identity probe (`0.15 ms`)."""
    ref_p = next(o_proj.parameters())
    in_dim = num_qo_heads * head_dim
    eye = torch.eye(in_dim, dtype=torch.bfloat16, device=ref_p.device)
    w_t = o_proj(eye).float()  # [4096, 6656] = W_O.T
    w_blocks = w_t.view(num_qo_heads, head_dim, -1)
    head_norms = w_blocks.norm(p=2, dim=(1, 2)) / math.sqrt(float(head_dim))
    return head_norms


def _pairwise_topk_jaccard_16heads(
    page_mass_16_m_p: torch.Tensor,
    valid_non_anchor_mask_m_p: torch.Tensor,
    k_pages: int,
) -> tuple[float, float, torch.Tensor]:
    """Compute mean pairwise Jaccard across `C(16, 2) = 120` Q-head pairs & 16-head union ratio.

    Args:
        page_mass_16_m_p: ``[16, M_q, P]`` dense attention mass per page for 1 KV group.
        valid_non_anchor_mask_m_p: ``[M_q, P]`` boolean mask of non-anchor causal pages.
        k_pages: Dynamic page budget ``K_dyn``.

    Returns:
        ``(mean_pairwise_jaccard, mean_union_over_k_ratio, group_union_mask [M_q, P])``
    """
    _, m_q, n_p = page_mass_16_m_p.shape
    device = page_mass_16_m_p.device
    avail_counts = valid_non_anchor_mask_m_p.sum(dim=-1)  # [M_q]
    valid_rows = torch.nonzero(avail_counts >= max(4, min(k_pages, 8)), as_tuple=True)[0]
    if valid_rows.numel() == 0:
        empty_u = torch.zeros((m_q, n_p), dtype=torch.bool, device=device)
        return 1.0, 1.0, empty_u

    masked = page_mass_16_m_p[:, valid_rows, :].masked_fill(
        ~valid_non_anchor_mask_m_p[valid_rows].unsqueeze(0), -1.0
    )  # [16, M_v, P]
    m_v = valid_rows.numel()
    sel_bool = torch.zeros((16, m_v, n_p), dtype=torch.bool, device=device)

    for r_i in range(m_v):
        k_eff = min(int(k_pages), int(avail_counts[valid_rows[r_i]].item()))
        if k_eff <= 0:
            continue
        top_idx = torch.topk(masked[:, r_i, :], k=k_eff, dim=-1).indices  # [16, k_eff]
        sel_bool[:, r_i, :].scatter_(-1, top_idx, True)

    sel_f = sel_bool.float()  # [16, M_v, P]
    # Intersection matrix across 16 heads for each query row: [M_v, 16, 16]
    s_perm = sel_f.permute(1, 0, 2)  # [M_v, 16, P]
    inter = torch.bmm(s_perm, s_perm.transpose(1, 2))  # [M_v, 16, 16]
    card = s_perm.sum(dim=-1)  # [M_v, 16]
    union_pair = card.unsqueeze(2) + card.unsqueeze(1) - inter
    tri_i, tri_j = torch.triu_indices(16, 16, offset=1, device=device)
    jacc_pairs = inter[:, tri_i, tri_j] / union_pair[:, tri_i, tri_j].clamp_min(1.0)
    mean_jacc = float(jacc_pairs.mean().item())

    group_union_v = sel_bool.any(dim=0)  # [M_v, P]
    k_row = card.mean(dim=-1).clamp_min(1.0)
    union_ratio = float((group_union_v.float().sum(dim=-1) / k_row).mean().item())

    full_union = torch.zeros((m_q, n_p), dtype=torch.bool, device=device)
    full_union[valid_rows] = group_union_v
    return mean_jacc, union_ratio, full_union


def _stage2_residual_loss(
    y_pred: torch.Tensor,
    delta_h_pred: torch.Tensor,
    y_target: torch.Tensor,
    delta_h_target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact Stage-2 layerwise post-``o_proj`` + ``post_attention_layernorm`` alignment objective."""
    nmse_dh = (delta_h_pred - delta_h_target).pow(2).sum(dim=-1) / (
        delta_h_target.pow(2).sum(dim=-1) + eps
    )
    cos_dh = F.cosine_similarity(delta_h_pred, delta_h_target, dim=-1, eps=eps)
    nmse_y = (y_pred - y_target).pow(2).sum(dim=-1) / (
        y_target.pow(2).sum(dim=-1) + eps
    )
    return (nmse_dh + 0.5 * (1.0 - cos_dh) + 0.25 * nmse_y).mean()


@torch.no_grad()
def _simulate_quest_sparse_snapshots_for_layer(
    q_tilde_mhd: torch.Tensor,
    gate_mhd: torch.Tensor,
    q_pos_m: torch.Tensor,
    k_full_2sd: torch.Tensor,
    v_full_2sd: torch.Tensor,
    w_lh: torch.Tensor | None,
    budget_ratios: Sequence[float] = (0.0625, 0.03125, 0.015625),
) -> list[dict[str, torch.Tensor]]:
    """Simulate exact `Quest P=16` sparse decode on cached `(q_t, K, V, gate_t)` snapshots.

    Default ``budget_ratios = (6.25%, 3.125%, 1.5625%)`` match ``8k, 4k, 2k`` at ``128k`` context!
    Returns per-ratio ``{'u_slc': [M, 32, 128], 'lse_slc': [M, 32], 'n_rem': [M, 2]}``.
    """
    m_q, h_q, dim = q_tilde_mhd.shape
    h_kv, seq_len, _ = k_full_2sd.shape
    grp = h_q // h_kv
    sm_scale = dim**-0.5
    device = q_tilde_mhd.device

    n_pages = (seq_len + 15) // 16
    pad_tok = n_pages * 16 - seq_len
    kf = k_full_2sd.float()
    vf = v_full_2sd.float()
    if pad_tok > 0:
        kf_pad = F.pad(kf, (0, 0, 0, pad_tok), value=0.0)
    else:
        kf_pad = kf

    # Build full-page min/max bounds [2, n_pages, 128] (partial pages at query step handled cleanly):
    k_pages = kf_pad.view(h_kv, n_pages, 16, dim)
    p_min = k_pages.amin(dim=2)  # [2, n_pages, 128]
    p_max = k_pages.amax(dim=2)

    qf = q_tilde_mhd.float().view(m_q, h_kv, grp, dim).permute(1, 2, 0, 3)  # [2, 16, M, 128]
    q_pos_part = F.relu(qf)
    q_neg_part = -F.relu(-qf)
    # Upper bounds over all complete 16-token pages: [2, 16, M, n_pages] -> [M, 2, 16, n_pages]
    ub_all = (
        (
            torch.einsum("ghmd,gpd->ghmp", q_pos_part, p_max)
            + torch.einsum("ghmd,gpd->ghmp", q_neg_part, p_min)
        )
        * sm_scale
    ).permute(2, 0, 1, 3)

    # Exact token logits [M, 2, 16, seq_len] for fast exact u_slc / lse_slc / anchor_lse extraction:
    tok_logits = (
        torch.einsum("ghmd,gsd->mghs", qf, kf) * sm_scale
    )  # [M, 2, 16, S]
    j_idx = torch.arange(seq_len, device=device).view(1, 1, 1, seq_len)
    causal_tok = j_idx <= q_pos_m.view(m_q, 1, 1, 1)
    tok_logits = tok_logits.masked_fill(~causal_tok, float("-inf"))

    gamma = gate_mhd.float().norm(p=2, dim=-1) / math.sqrt(float(dim))  # [M, 32]
    if w_lh is not None:
        gamma = gamma * w_lh.float().to(device).view(1, h_q)
    head_bias = torch.log(gamma + 1e-6).view(m_q, h_kv, grp, 1)

    outputs_per_ratio: list[dict[str, torch.Tensor]] = []
    for rho in budget_ratios:
        u_slc = torch.zeros((m_q, h_q, dim), dtype=torch.float32, device=device)
        lse_slc = torch.zeros((m_q, h_q), dtype=torch.float32, device=device)
        n_rem_out = torch.zeros((m_q, h_kv), dtype=torch.int32, device=device)

        for mi in range(m_q):
            cur_len = int(q_pos_m[mi].item()) + 1
            cur_pages = (cur_len + 15) // 16
            b_tok = max(64, 16 * int(round((rho * cur_len) / 16.0)))
            plan = compute_tier1_budget_plan(seq_len=cur_len, budget_cap=b_tok)
            if plan.is_dense_passthrough or cur_pages <= plan.total_active_pages16:
                lg = tok_logits[mi, :, :, :cur_len]  # [2, 16, cur_len]
                row_lse = torch.logsumexp(lg, dim=-1)
                probs = torch.exp(lg - row_lse.unsqueeze(-1))
                u_m = torch.einsum("ghk,gkd->ghd", probs, vf[:, :cur_len, :])
                u_slc[mi] = u_m.reshape(h_q, dim)
                lse_slc[mi] = row_lse.reshape(h_q)
                n_rem_out[mi] = 0
                continue

            sink_p = min(cur_pages, plan.sink_pages16)
            loc_start_p = max(sink_p, cur_pages - plan.local_pages16)
            anc_mask_tok = torch.zeros((cur_len,), dtype=torch.bool, device=device)
            if sink_p > 0:
                anc_mask_tok[: min(cur_len, sink_p * 16)] = True
            if loc_start_p < cur_pages:
                anc_mask_tok[loc_start_p * 16 : cur_len] = True

            anc_logits = tok_logits[mi, :, :, :cur_len][:, :, anc_mask_tok]
            anc_lse = torch.logsumexp(anc_logits, dim=-1).unsqueeze(-1)  # [2, 16, 1]

            # All candidate pages in [sink_p .. loc_start_p) are strictly complete 16-token pages!
            mid_ub = ub_all[mi, :, :, sink_p:loc_start_p]  # [2, 16, P_mid]
            mid_scores = (mid_ub - anc_lse + head_bias[mi]).amax(dim=1)  # [2, P_mid]
            k_dyn = min(mid_scores.shape[-1], plan.dyn_pages16)

            for g in range(h_kv):
                tok_sel = anc_mask_tok.clone()
                if k_dyn > 0:
                    top_p = torch.topk(mid_scores[g], k=k_dyn, dim=-1).indices + sink_p
                    for pid in top_p.tolist():
                        tok_sel[pid * 16 : min(cur_len, (pid + 1) * 16)] = True
                lg_g = tok_logits[mi, g, :, :cur_len][:, tok_sel]  # [16, N_sel]
                lse_g = torch.logsumexp(lg_g, dim=-1)  # [16]
                probs_g = torch.exp(lg_g - lse_g.unsqueeze(-1))
                v_sel = vf[g, :cur_len, :][tok_sel]  # [N_sel, 128]
                u_slc[mi, g * grp : (g + 1) * grp] = torch.matmul(probs_g, v_sel)
                lse_slc[mi, g * grp : (g + 1) * grp] = lse_g
                n_rem_out[mi, g] = cur_len - int(tok_sel.sum().item())

        outputs_per_ratio.append(
            {"u_slc": u_slc, "lse_slc": lse_slc, "n_rem": n_rem_out}
        )
    return outputs_per_ratio


def profile_and_calibrate_global_nope_layers(
    model: MuseGlimmerNVFP4CausalLM,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    buckets: Sequence[str] = ("16k", "32k"),
    trajectories_per_family: int = 2,
    queries_per_trajectory: int = 48,
    calibration_queries_per_trajectory: int = 24,
    prefill_chunk_size: int = 4096,
    loki_pca_dim: int = 32,
    save_calibrated_json_path: str | Path | None = None,
    save_loki_pca_pt_path: str | Path | None = DEFAULT_LOKI_PCA_CACHE_PATH,
) -> tuple[dict[str, Any], CalibratedQHeadParameters, dict[int, torch.Tensor]]:
    """Run 13-layer Global NoPE empirical profiling, fit `832` Tier-1 scalars, and fit `Loki` PCA.

    Strictly uses ``SelfReplayShardDataset`` (`train` split) with zero access to held-out `eval`.
    """
    t0 = time.time()
    dev = model.device
    model.restore_global_nope_attention()
    model.eval()

    dataset = SelfReplayShardDataset(
        manifest_path=manifest_path,
        buckets=list(buckets),
        verify_checksums=False,
    )
    by_family: dict[str, list[int]] = {}
    for idx, meta in enumerate(dataset.items):
        by_family.setdefault(str(meta["family"]), []).append(idx)

    selected_indices: list[int] = []
    for fam in sorted(by_family.keys()):
        fam_list = by_family[fam]
        # Pick evenly across available buckets (e.g. 16k and 32k) for each family:
        if len(fam_list) <= trajectories_per_family:
            selected_indices.extend(fam_list)
        else:
            step_idx_lin = torch.linspace(
                0, len(fam_list) - 1, steps=trajectories_per_family
            ).round().long().tolist()
            selected_indices.extend(fam_list[i] for i in step_idx_lin)

    layer_indices = list(GLOBAL_NOPE_LAYER_INDICES)
    num_layers = len(layer_indices)
    h_q = 32
    h_kv = 2
    grp = 16
    dim = 128
    sm_scale = dim**-0.5

    # Precompute exact o_proj head Frobenius norms per Global layer:
    o_head_norm_by_layer: dict[int, torch.Tensor] = {}
    for l_idx in layer_indices:
        attn_mod = model.layers[l_idx].self_attn
        o_head_norm_by_layer[l_idx] = compute_dequantized_o_proj_head_norms(
            attn_mod.o_proj
        ).to(dev)

    # Accumulators across all trajectories:
    cov_k_by_layer: dict[int, torch.Tensor] = {
        l_idx: torch.zeros((h_kv, dim, dim), dtype=torch.float64, device=dev)
        for l_idx in layer_indices
    }
    cov_token_count: int = 0

    def _zero_lh() -> dict[int, torch.Tensor]:
        return {
            l_idx: torch.zeros((h_q,), dtype=torch.float64, device="cpu")
            for l_idx in layer_indices
        }

    sum_entropy = _zero_lh()
    sum_norm_entropy = _zero_lh()
    sum_eff_support = _zero_lh()
    sum_max_logit = _zero_lh()
    max_observed_logit = _zero_lh()
    sum_top1_prob = _zero_lh()
    sum_lse_dense = _zero_lh()
    sum_lse_anchor = _zero_lh()
    sum_sink_mass = _zero_lh()
    sum_local448_mass = _zero_lh()
    sum_mid_swa_mass = _zero_lh()
    sum_distant_gt2048_mass = _zero_lh()
    sum_distant_non_anc_mass = _zero_lh()
    sum_gate_mean = _zero_lh()
    sum_gate_sq = _zero_lh()
    sum_gate_low_frac = _zero_lh()
    sum_anc_ablation_err = _zero_lh()
    sum_top64_dist_conc = _zero_lh()
    sum_quest_ub_slack = _zero_lh()

    # Family-stratified distant mass & entropy accumulators:
    fam_stats: dict[str, dict[str, float]] = {}

    # Layer/group Jaccard & mass-recall accumulators:
    jacc_intra_4k: dict[int, list[list[float]]] = {l: [[], []] for l in layer_indices}
    union_ratio_4k: dict[int, list[list[float]]] = {l: [[], []] for l in layer_indices}
    jacc_inter_kv_4k: dict[int, list[float]] = {l: [] for l in layer_indices}
    quest_mass_recall_by_ratio: dict[str, dict[int, list[float]]] = {
        "12.5pct_16k_equiv": {l: [] for l in layer_indices},
        "6.25pct_8k_equiv": {l: [] for l in layer_indices},
        "3.125pct_4k_equiv": {l: [] for l in layer_indices},
        "1.5625pct_2k_equiv": {l: [] for l in layer_indices},
    }

    # Compact CPU calibration snapshots (stored for up to 1 trajectory per family so RAM stays < 600 MiB):
    cal_trajectories_seen_per_fam: dict[str, int] = {}
    cal_snapshots_by_layer: dict[int, list[dict[str, torch.Tensor]]] = {
        l: [] for l in layer_indices
    }

    total_query_snapshots = 0

    for ds_idx in selected_indices:
        item = dataset[ds_idx]
        seq_ids = item["input_ids"].to(device=dev, dtype=torch.long)  # [N]
        loss_mask = item["loss_mask"]
        fam = str(item["family"])
        seq_len = int(seq_ids.shape[0])

        q_positions = select_stratified_query_positions(
            seq_len=seq_len,
            loss_mask=loss_mask,
            num_queries=queries_per_trajectory,
            min_pos=2048,
        ).to(dev)
        m_q = int(q_positions.numel())
        total_query_snapshots += m_q

        # Capture normed hidden_states `x_t` and dense `y_t` ONLY at `q_positions` across the 13 layers:
        captured_x: dict[int, list[torch.Tensor]] = {l: [] for l in layer_indices}
        captured_y: dict[int, list[torch.Tensor]] = {l: [] for l in layer_indices}
        chunk_cursor_holder = [0]

        def _hook_fn(
            layer_id: int,
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Any,
        ) -> None:
            del module
            x_chunk = args[0] if len(args) > 0 else kwargs["hidden_states"]
            y_chunk = output[0] if isinstance(output, tuple) else output
            c0 = chunk_cursor_holder[0]
            c1 = c0 + int(x_chunk.shape[1])
            in_chunk = (q_positions >= c0) & (q_positions < c1)
            if bool(in_chunk.any().item()):
                rel_idx = (q_positions[in_chunk] - c0).long()
                captured_x[layer_id].append(x_chunk[0, rel_idx, :].detach())
                captured_y[layer_id].append(y_chunk[0, rel_idx, :].detach())

        handles = model.register_global_nope_forward_hooks(_hook_fn)
        cache = DynamicCache(config=model.config)
        try:
            with torch.no_grad():
                for c0 in range(0, seq_len, prefill_chunk_size):
                    c1 = min(c0 + prefill_chunk_size, seq_len)
                    chunk_cursor_holder[0] = c0
                    _ = model.text_model(
                        input_ids=seq_ids[c0:c1].unsqueeze(0),
                        past_key_values=cache,
                        use_cache=True,
                    )
        finally:
            for h in handles:
                h.remove()

        cov_token_count += seq_len
        keep_for_cal = cal_trajectories_seen_per_fam.get(fam, 0) < 1
        if keep_for_cal:
            cal_trajectories_seen_per_fam[fam] = (
                cal_trajectories_seen_per_fam.get(fam, 0) + 1
            )

        fam_entry = fam_stats.setdefault(
            fam,
            {
                "num_trajectories": 0.0,
                "num_queries": 0.0,
                "sum_norm_entropy": 0.0,
                "sum_distant_gt2048_mass": 0.0,
                "sum_anchor512_mass": 0.0,
                "sum_gate_activity": 0.0,
            },
        )
        fam_entry["num_trajectories"] += 1.0
        fam_entry["num_queries"] += float(m_q)

        # Analyze all 13 Global NoPE layers from cached post-qk_norm KV + captured_x/y:
        with torch.no_grad():
            for l_idx in layer_indices:
                attn_mod = model.layers[l_idx].self_attn
                post_norm = model.layers[l_idx].post_attention_layernorm

                x_m = torch.cat(captured_x[l_idx], dim=0)  # [M_q, 6656]
                y_m = torch.cat(captured_y[l_idx], dim=0)  # [M_q, 6656]
                dh_m = post_norm(y_m)  # [M_q, 6656]

                k_full = cache.layers[l_idx].keys[0]  # [2, N, 128] bf16 (already post-qk_norm!)
                v_full = cache.layers[l_idx].values[0]  # [2, N, 128] bf16

                # Update exact FP64 NoPE Key PCA second-moment matrix:
                kf64 = k_full.double()
                cov_k_by_layer[l_idx] += torch.bmm(kf64.transpose(1, 2), kf64)
                del kf64

                # Recompute post-qk_norm query & sigmoid gate at the M_q sampled positions:
                q_raw = attn_mod.q_proj(x_m).view(m_q, h_q, dim).transpose(0, 1)  # [32, M_q, 128]
                scale_f = float(getattr(attn_mod, "qk_scale_factor", 3.87))
                q_tilde_hm = (attn_mod.qk_norm(q_raw.unsqueeze(0)) * scale_f).squeeze(0)  # [32, M_q, 128]
                gate_flat = torch.sigmoid(attn_mod.gate_proj(x_m))  # [M_q, 4096]
                gate_mhd = gate_flat.view(m_q, h_q, dim)  # [M_q, 32, 128]

                gamma_mh = gate_mhd.float().norm(p=2, dim=-1) / math.sqrt(float(dim))  # [M_q, 32]
                sum_gate_mean[l_idx] += gamma_mh.sum(dim=0).double().cpu()
                sum_gate_sq[l_idx] += gamma_mh.pow(2).sum(dim=0).double().cpu()
                sum_gate_low_frac[l_idx] += (
                    (gamma_mh < 0.20).double().sum(dim=0).cpu()
                )

                # Exact FP32 causal logits [2, 16, M_q, N]:
                q_grp = q_tilde_hm.float().view(h_kv, grp, m_q, dim)
                kf = k_full.float()
                vf = v_full.float()
                logits = torch.einsum("ghmd,gsd->ghms", q_grp, kf) * sm_scale

                j_grid = torch.arange(seq_len, device=dev).view(1, 1, 1, seq_len)
                t_grid = q_positions.view(1, 1, m_q, 1)
                causal_mask = j_grid <= t_grid
                logits = logits.masked_fill(~causal_mask, float("-inf"))

                max_lg = logits.amax(dim=-1).reshape(h_q, m_q)  # [32, M_q]
                lse_d = torch.logsumexp(logits, dim=-1).reshape(h_q, m_q)  # [32, M_q]
                probs = torch.exp(logits - lse_d.view(h_kv, grp, m_q, 1))  # [2, 16, M_q, N]
                probs_hm = probs.reshape(h_q, m_q, seq_len)

                # Shannon entropy & normalized entropy:
                safe_log_p = torch.where(
                    causal_mask,
                    logits - lse_d.view(h_kv, grp, m_q, 1),
                    torch.zeros_like(logits),
                ).reshape(h_q, m_q, seq_len)
                ent_hm = -(probs_hm * safe_log_p).sum(dim=-1)  # [32, M_q]
                log_len_m = torch.log((q_positions + 1).float()).unsqueeze(0)  # [1, M_q]
                norm_ent_hm = ent_hm / log_len_m
                eff_sup_hm = torch.exp(ent_hm)
                top1_p_hm = probs_hm.amax(dim=-1)

                sum_entropy[l_idx] += ent_hm.sum(dim=-1).double().cpu()
                sum_norm_entropy[l_idx] += norm_ent_hm.sum(dim=-1).double().cpu()
                sum_eff_support[l_idx] += eff_sup_hm.sum(dim=-1).double().cpu()
                sum_max_logit[l_idx] += max_lg.sum(dim=-1).double().cpu()
                max_observed_logit[l_idx] = torch.maximum(
                    max_observed_logit[l_idx], max_lg.amax(dim=-1).double().cpu()
                )
                sum_top1_prob[l_idx] += top1_p_hm.sum(dim=-1).double().cpu()
                sum_lse_dense[l_idx] += lse_d.sum(dim=-1).double().cpu()

                # 4-Band Mass Decomposition:
                j_2d = torch.arange(seq_len, device=dev).view(1, seq_len)
                t_2d = q_positions.view(m_q, 1)
                loc448_start = torch.clamp(t_2d - 447, min=64)
                swa2048_start = torch.clamp(t_2d - 2047, min=64)

                m_sink = (j_2d < 64) & (j_2d <= t_2d)
                m_loc448 = (j_2d >= loc448_start) & (j_2d <= t_2d)
                m_mid_swa = (j_2d >= swa2048_start) & (j_2d < loc448_start)
                m_dist_2048 = (j_2d >= 64) & (j_2d < swa2048_start)
                m_anc512 = m_sink | m_loc448
                m_non_anc = (~m_anc512) & (j_2d <= t_2d)

                sink_mass_hm = (probs_hm * m_sink.unsqueeze(0).float()).sum(dim=-1)
                loc448_mass_hm = (probs_hm * m_loc448.unsqueeze(0).float()).sum(dim=-1)
                mid_swa_mass_hm = (probs_hm * m_mid_swa.unsqueeze(0).float()).sum(dim=-1)
                dist2048_mass_hm = (probs_hm * m_dist_2048.unsqueeze(0).float()).sum(dim=-1)
                non_anc_mass_hm = (probs_hm * m_non_anc.unsqueeze(0).float()).sum(dim=-1)

                sum_sink_mass[l_idx] += sink_mass_hm.sum(dim=-1).double().cpu()
                sum_local448_mass[l_idx] += loc448_mass_hm.sum(dim=-1).double().cpu()
                sum_mid_swa_mass[l_idx] += mid_swa_mass_hm.sum(dim=-1).double().cpu()
                sum_distant_gt2048_mass[l_idx] += dist2048_mass_hm.sum(dim=-1).double().cpu()
                sum_distant_non_anc_mass[l_idx] += non_anc_mass_hm.sum(dim=-1).double().cpu()

                fam_entry["sum_norm_entropy"] += float(norm_ent_hm.mean().item()) * m_q / float(num_layers)
                fam_entry["sum_distant_gt2048_mass"] += float(dist2048_mass_hm.mean().item()) * m_q / float(num_layers)
                fam_entry["sum_anchor512_mass"] += float((sink_mass_hm + loc448_mass_hm).mean().item()) * m_q / float(num_layers)
                fam_entry["sum_gate_activity"] += float(gamma_mh.mean().item()) * m_q / float(num_layers)

                # Anchor LSE & Exact Post-Gate Anchor-Only Ablation Sensitivity:
                anc_logits = logits.masked_fill(~m_anc512.view(1, 1, m_q, seq_len), float("-inf"))
                lse_anc = torch.logsumexp(anc_logits, dim=-1)  # [2, 16, M_q]
                sum_lse_anchor[l_idx] += lse_anc.reshape(h_q, m_q).sum(dim=-1).double().cpu()

                probs_anc = torch.exp(anc_logits - lse_anc.unsqueeze(-1))  # [2, 16, M_q, N]
                u_dense = torch.einsum("ghms,gsd->mghd", probs, vf).reshape(m_q, h_q, dim)
                u_anc = torch.einsum("ghms,gsd->mghd", probs_anc, vf).reshape(m_q, h_q, dim)
                post_gate_diff = ((u_dense - u_anc) * gate_mhd.float()).norm(p=2, dim=-1)  # [M_q, 32]
                weighted_err = post_gate_diff * o_head_norm_by_layer[l_idx].view(1, h_q)
                sum_anc_ablation_err[l_idx] += weighted_err.sum(dim=0).double().cpu()

                # Page-16 aggregation, GQA Jaccard overlap, & Quest upper-bound tightness:
                n_pages = seq_len // 16
                page_probs = probs_hm[:, :, : n_pages * 16].view(h_q, m_q, n_pages, 16).sum(dim=-1)
                p_idx = torch.arange(n_pages, device=dev).view(1, n_pages)
                cur_full_p = ((q_positions + 1) // 16).view(m_q, 1)
                loc_p_start = torch.clamp(cur_full_p - 28, min=4)
                non_anc_page_mask = (p_idx >= 4) & (p_idx < loc_p_start)  # [M_q, n_pages]

                # Top-64 distant page concentration per head:
                non_anc_p_probs = page_probs * non_anc_page_mask.unsqueeze(0).float()
                k_conc = min(64, n_pages)
                top64_mass = torch.topk(non_anc_p_probs, k=k_conc, dim=-1).values.sum(dim=-1)
                tot_non_anc_p = non_anc_p_probs.sum(dim=-1).clamp_min(1e-8)
                conc_ratio = torch.where(
                    non_anc_p_probs.sum(dim=-1) > 1e-4,
                    top64_mass / tot_non_anc_p,
                    torch.zeros_like(top64_mass),
                )
                sum_top64_dist_conc[l_idx] += conc_ratio.sum(dim=-1).double().cpu()

                # 16:1 GQA Intra-Group & Inter-KV-Group Jaccard at 4k/128k dynamic page ratio (~2.8%):
                k_jacc = max(8, int(round(0.028 * n_pages)))
                g_unions: list[torch.Tensor] = []
                for g in range(h_kv):
                    jacc_g, ur_g, u_mask_g = _pairwise_topk_jaccard_16heads(
                        page_mass_16_m_p=page_probs[g * grp : (g + 1) * grp],
                        valid_non_anchor_mask_m_p=non_anc_page_mask,
                        k_pages=k_jacc,
                    )
                    jacc_intra_4k[l_idx][g].append(jacc_g)
                    union_ratio_4k[l_idx][g].append(ur_g)
                    g_unions.append(u_mask_g)

                inter_both = (g_unions[0] & g_unions[1]).float().sum(dim=-1)
                union_both = (g_unions[0] | g_unions[1]).float().sum(dim=-1)
                valid_u = union_both > 0
                if bool(valid_u.any().item()):
                    inter_kv_j = float((inter_both[valid_u] / union_both[valid_u]).mean().item())
                    jacc_inter_kv_4k[l_idx].append(inter_kv_j)

                # Exact Quest NoPE P=16 upper-bound slack `U_p^(h) - max_{j in p} s_{t,j}^(h)`:
                k_p16 = kf[:, : n_pages * 16, :].view(h_kv, n_pages, 16, dim)
                p_min = k_p16.amin(dim=2)
                p_max = k_p16.amax(dim=2)
                q_pos_part = F.relu(q_grp)
                q_neg_part = -F.relu(-q_grp)
                ub_p = (
                    torch.einsum("ghmd,gpd->ghmp", q_pos_part, p_max)
                    + torch.einsum("ghmd,gpd->ghmp", q_neg_part, p_min)
                ) * sm_scale  # [2, 16, M_q, n_pages]
                true_p_max = logits[:, :, :, : n_pages * 16].view(
                    h_kv, grp, m_q, n_pages, 16
                ).amax(dim=-1)
                valid_full_p = (p_idx < cur_full_p).view(1, 1, m_q, n_pages)
                slack = torch.where(
                    valid_full_p,
                    (ub_p - true_p_max).clamp_min(0.0),
                    torch.zeros_like(ub_p),
                ).reshape(h_q, m_q, n_pages)
                n_valid_p = valid_full_p.float().sum(dim=-1).clamp_min(1.0).reshape(1, m_q)
                sum_quest_ub_slack[l_idx] += (
                    (slack.sum(dim=-1) / n_valid_p).sum(dim=-1).double().cpu()
                )

                # Quest training-free dense attention mass recall across 16k/8k/4k/2k equiv ratios:
                head_bias_free = torch.log(gamma_mh.T.view(h_kv, grp, m_q, 1) + 1e-6)
                quest_group_scores = (
                    ub_p - lse_anc.unsqueeze(-1) + head_bias_free
                ).amax(dim=1)  # [2, M_q, n_pages]
                masked_q_scores = quest_group_scores.masked_fill(
                    ~non_anc_page_mask.unsqueeze(0), float("-inf")
                )
                anc_mass_gm = (
                    (sink_mass_hm + loc448_mass_hm).view(h_kv, grp, m_q).mean(dim=1)
                )  # [2, M_q]
                p_probs_gm = page_probs.view(h_kv, grp, m_q, n_pages).mean(dim=1)  # [2, M_q, P]

                for r_key, rho_val in (
                    ("12.5pct_16k_equiv", 0.125),
                    ("6.25pct_8k_equiv", 0.0625),
                    ("3.125pct_4k_equiv", 0.03125),
                    ("1.5625pct_2k_equiv", 0.015625),
                ):
                    recalls_m: list[float] = []
                    for mi in range(m_q):
                        cp = int(cur_full_p[mi, 0].item())
                        if cp <= 36:
                            continue
                        tot_p_b = max(4, int(round(rho_val * cp)))
                        anc_p_b = 32 if tot_p_b >= 48 else min(16, tot_p_b // 2)
                        k_d = min(
                            int(non_anc_page_mask[mi].sum().item()),
                            max(0, tot_p_b - anc_p_b),
                        )
                        if k_d <= 0:
                            recalls_m.append(float(anc_mass_gm[:, mi].mean().item()))
                        else:
                            top_p = torch.topk(masked_q_scores[:, mi, :], k=k_d, dim=-1).indices
                            dyn_captured = torch.gather(p_probs_gm[:, mi, :], 1, top_p).sum(dim=-1)
                            recalls_m.append(
                                float(
                                    (anc_mass_gm[:, mi] + dyn_captured)
                                    .clamp_max(1.0)
                                    .mean()
                                    .item()
                                )
                            )
                    if recalls_m:
                        quest_mass_recall_by_ratio[r_key][l_idx].append(
                            sum(recalls_m) / len(recalls_m)
                        )

                # Store compact calibration snapshot on CPU for 1 trajectory per family:
                if keep_for_cal:
                    cal_step = max(1, m_q // max(1, calibration_queries_per_trajectory))
                    cal_sel = torch.arange(0, m_q, cal_step, device=dev)[
                        :calibration_queries_per_trajectory
                    ]
                    max_cal_len = int(q_positions[cal_sel[-1]].item()) + 1
                    cal_snapshots_by_layer[l_idx].append(
                        {
                            "q_tilde": q_tilde_hm[:, cal_sel, :]
                            .transpose(0, 1)
                            .contiguous()
                            .to(torch.bfloat16)
                            .cpu(),
                            "gate": gate_mhd[cal_sel].contiguous().to(torch.bfloat16).cpu(),
                            "q_pos": q_positions[cal_sel].cpu(),
                            "y_dense": y_m[cal_sel].contiguous().to(torch.bfloat16).cpu(),
                            "dh_dense": dh_m[cal_sel].contiguous().to(torch.bfloat16).cpu(),
                            "k_full": k_full[:, :max_cal_len, :].contiguous().cpu(),
                            "v_full": v_full[:, :max_cal_len, :].contiguous().cpu(),
                        }
                    )

                del logits, probs, probs_hm, safe_log_p, anc_logits, probs_anc

        del cache, captured_x, captured_y
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ========================================================================
    # Fit Closed-Form Zero-SGD Loki PCA (`d = 32`) Across All 13 Global Layers
    # ========================================================================
    loki_pca_by_layer: dict[int, torch.Tensor] = {}
    loki_ev_summary: dict[str, Any] = {}
    for l_idx in layer_indices:
        cov_norm = cov_k_by_layer[l_idx] / float(max(1, cov_token_count))
        basis_32, ev_ratio_32 = fit_loki_pca_basis_from_covariance(
            cov_norm, pca_dim=loki_pca_dim
        )
        _, ev_ratio_full = fit_loki_pca_basis_from_covariance(cov_norm, pca_dim=dim)
        loki_pca_by_layer[l_idx] = basis_32.to(dev)
        loki_ev_summary[str(l_idx)] = {
            "kv0_cum_var_d16": round(float(ev_ratio_full[0, :16].sum().item()), 5),
            "kv0_cum_var_d32": round(float(ev_ratio_32[0].sum().item()), 5),
            "kv0_cum_var_d64": round(float(ev_ratio_full[0, :64].sum().item()), 5),
            "kv1_cum_var_d16": round(float(ev_ratio_full[1, :16].sum().item()), 5),
            "kv1_cum_var_d32": round(float(ev_ratio_32[1].sum().item()), 5),
            "kv1_cum_var_d64": round(float(ev_ratio_full[1, :64].sum().item()), 5),
        }

    if save_loki_pca_pt_path is not None:
        pca_out = assert_not_inside_readonly_models(save_loki_pca_pt_path)
        pca_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pca_dim": int(loki_pca_dim),
                "token_count": int(cov_token_count),
                "bases": {int(k): v.cpu() for k, v in loki_pca_by_layer.items()},
                "explained_variance": loki_ev_summary,
            },
            str(pca_out),
        )

    # ========================================================================
    # Closed-Loop Calibration of `416` `w_{l,h}` + `416` `delta_{l,h}` Scalars
    # ========================================================================
    inv_q = 1.0 / float(max(1, total_query_snapshots))
    w_by_layer: dict[int, torch.Tensor] = {}
    delta_by_layer: dict[int, torch.Tensor] = {}
    calibration_layers_json: dict[str, Any] = {}
    layer_profiles_json: dict[str, Any] = {}

    for l_idx in layer_indices:
        attn_mod = model.layers[l_idx].self_attn
        post_norm = model.layers[l_idx].post_attention_layernorm
        eye_4096 = torch.eye(h_q * dim, dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            w_o_f = attn_mod.o_proj(eye_4096).float().T.contiguous()  # [6656, 4096]
        del eye_4096

        anc_err_h = (sum_anc_ablation_err[l_idx] * inv_q).float()  # [32]
        conc_h = (sum_top64_dist_conc[l_idx] * inv_q).float()  # [32]
        raw_importance = anc_err_h * (0.5 + 0.5 * conc_h)  # [32]

        snaps = cal_snapshots_by_layer[l_idx]
        # Gather dense targets across all calibration snapshots & 3 sparse ratios:
        y_targets_all = torch.cat(
            [s["y_dense"].to(dev).float() for s in snaps], dim=0
        ).repeat(3, 1)
        dh_targets_all = torch.cat(
            [s["dh_dense"].to(dev).float() for s in snaps], dim=0
        ).repeat(3, 1)
        gates_all = torch.cat(
            [s["gate"].to(dev).float() for s in snaps], dim=0
        ).repeat(3, 1, 1)  # [3 * M_tot, 32, 128]

        def _eval_w_candidate(w_cand_cpu: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
            u_by_r: list[list[torch.Tensor]] = [[], [], []]
            lse_by_r: list[list[torch.Tensor]] = [[], [], []]
            nrem_by_r: list[list[torch.Tensor]] = [[], [], []]
            w_dev = w_cand_cpu.to(dev)
            for s in snaps:
                sim_res = _simulate_quest_sparse_snapshots_for_layer(
                    q_tilde_mhd=s["q_tilde"].to(dev),
                    gate_mhd=s["gate"].to(dev),
                    q_pos_m=s["q_pos"].to(dev),
                    k_full_2sd=s["k_full"].to(dev),
                    v_full_2sd=s["v_full"].to(dev),
                    w_lh=w_dev,
                    budget_ratios=(0.0625, 0.03125, 0.015625),
                )
                for ri in range(3):
                    u_by_r[ri].append(sim_res[ri]["u_slc"])
                    lse_by_r[ri].append(sim_res[ri]["lse_slc"])
                    nrem_by_r[ri].append(sim_res[ri]["n_rem"])

            u_cat = torch.cat([torch.cat(u_by_r[ri], dim=0) for ri in range(3)], dim=0)
            lse_cat = torch.cat([torch.cat(lse_by_r[ri], dim=0) for ri in range(3)], dim=0)
            nrem_cat = torch.cat([torch.cat(nrem_by_r[ri], dim=0) for ri in range(3)], dim=0)

            y_pred = F.linear((u_cat * gates_all).reshape(u_cat.shape[0], -1), w_o_f)
            dh_pred = post_norm(y_pred.to(torch.bfloat16)).float()
            loss_val = float(
                _stage2_residual_loss(y_pred, dh_pred, y_targets_all, dh_targets_all).item()
            )
            return loss_val, u_cat, lse_cat, nrem_cat

        # Baseline training-free loss (w = 1, delta inactive):
        w_ones = torch.ones((h_q,), dtype=torch.float32)
        free_loss, best_u, best_lse, best_nrem = _eval_w_candidate(w_ones)
        best_w = w_ones.clone()
        best_w_loss = free_loss
        best_beta = 0.0
        best_w_min = 1.0

        imp_grp = raw_importance.view(h_kv, grp)
        imp_norm = (imp_grp / imp_grp.amax(dim=-1, keepdim=True).clamp_min(1e-8)).reshape(h_q)

        for beta in (0.35, 0.65, 1.0, 1.35, 1.75):
            for w_min in (0.04, 0.10, 0.20):
                w_cand = imp_norm.pow(beta).clamp(w_min, 1.0)
                cand_loss, u_c, lse_c, nrem_c = _eval_w_candidate(w_cand)
                if cand_loss < best_w_loss - 1e-6:
                    best_w_loss = cand_loss
                    best_w = w_cand.clone()
                    best_u = u_c
                    best_lse = lse_c
                    best_nrem = nrem_c
                    best_beta = beta
                    best_w_min = w_min

        # Optimize 32 per-head remainder offsets `delta_{l,h}` via exact Stage-2 residual autograd:
        nrem_q = best_nrem.repeat_interleave(grp, dim=1).float()  # [N_cal, 32]
        has_rem = nrem_q > 0.0
        safe_log_n = torch.log(nrem_q.clamp_min(1.0))

        # Initialize well below `L_slc - log(n_rem)` so initial shrinkage starts near 0.995:
        init_delta = (
            (best_lse - safe_log_n).median(dim=0).values.detach() - 5.0
        ).clamp(-18.0, 8.0)
        delta_param = nn.Parameter(init_delta.clone())
        opt = torch.optim.Adam([delta_param], lr=0.08)

        for _ in range(220):
            opt.zero_grad()
            keep_s = torch.where(
                has_rem,
                torch.sigmoid(best_lse - (delta_param.unsqueeze(0) + safe_log_n)),
                torch.ones_like(best_lse),
            )
            u_cal = best_u * keep_s.unsqueeze(-1)
            y_cal = F.linear((u_cal * gates_all).reshape(u_cal.shape[0], -1), w_o_f)
            dh_cal = post_norm(y_cal.to(torch.bfloat16)).float()
            loss = _stage2_residual_loss(y_cal, dh_cal, y_targets_all, dh_targets_all)
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta_param.clamp_(-20.0, 12.0)

        with torch.no_grad():
            keep_s = torch.where(
                has_rem,
                torch.sigmoid(best_lse - (delta_param.unsqueeze(0) + safe_log_n)),
                torch.ones_like(best_lse),
            )
            u_cal = best_u * keep_s.unsqueeze(-1)
            y_cal = F.linear((u_cal * gates_all).reshape(u_cal.shape[0], -1), w_o_f)
            dh_cal = post_norm(y_cal.to(torch.bfloat16)).float()
            final_cal_loss = float(
                _stage2_residual_loss(y_cal, dh_cal, y_targets_all, dh_targets_all).item()
            )
            if final_cal_loss >= best_w_loss:
                final_delta = torch.full((h_q,), -20.0, dtype=torch.float32)
                final_cal_loss = best_w_loss
                mean_keep_scale = 1.0
            else:
                final_delta = delta_param.detach().cpu().float()
                mean_keep_scale = float(keep_s[has_rem].mean().item()) if bool(has_rem.any()) else 1.0

        w_by_layer[l_idx] = best_w.to(dev)
        delta_by_layer[l_idx] = final_delta.to(dev)

        # Assemble per-layer empirical profile & calibration summary:
        ent_mean = (sum_entropy[l_idx] * inv_q).tolist()
        norm_ent_mean = (sum_norm_entropy[l_idx] * inv_q).tolist()
        eff_sup_mean = (sum_eff_support[l_idx] * inv_q).tolist()
        max_lg_mean = (sum_max_logit[l_idx] * inv_q).tolist()
        top1_mean = (sum_top1_prob[l_idx] * inv_q).tolist()
        sink_mean = (sum_sink_mass[l_idx] * inv_q).tolist()
        loc448_mean = (sum_local448_mass[l_idx] * inv_q).tolist()
        mid_swa_mean = (sum_mid_swa_mass[l_idx] * inv_q).tolist()
        dist2048_mean = (sum_distant_gt2048_mass[l_idx] * inv_q).tolist()
        non_anc_mean = (sum_distant_non_anc_mass[l_idx] * inv_q).tolist()
        gate_mean_h = (sum_gate_mean[l_idx] * inv_q).tolist()
        gate_var_h = (
            (sum_gate_sq[l_idx] * inv_q) - (sum_gate_mean[l_idx] * inv_q).pow(2)
        ).clamp_min(0.0)
        gate_std_h = gate_var_h.sqrt().tolist()
        gate_low_h = (sum_gate_low_frac[l_idx] * inv_q).tolist()
        ub_slack_h = (sum_quest_ub_slack[l_idx] * inv_q).tolist()

        # Correlation between gate activity and distant (>512) retrieval sensitivity across the 32 heads:
        g_t = torch.tensor(gate_mean_h, dtype=torch.float64)
        e_t = anc_err_h.double()
        g_c = g_t - g_t.mean()
        e_c = e_t - e_t.mean()
        denom_corr = float((g_c.norm() * e_c.norm()).item())
        gate_err_corr = float((g_c @ e_c).item() / denom_corr) if denom_corr > 1e-12 else 0.0

        def _grp_stats(vals: list[float]) -> tuple[float, float]:
            return (
                round(sum(vals[:16]) / 16.0, 5),
                round(sum(vals[16:]) / 16.0, 5),
            )

        g0_ent, g1_ent = _grp_stats(norm_ent_mean)
        g0_dist, g1_dist = _grp_stats(dist2048_mean)
        g0_sink, g1_sink = _grp_stats(sink_mean)
        g0_gate, g1_gate = _grp_stats(gate_mean_h)

        layer_profiles_json[str(l_idx)] = {
            "layer_idx": l_idx,
            "mean_shannon_entropy_nats": round(sum(ent_mean) / 32.0, 5),
            "mean_normalized_entropy": round(sum(norm_ent_mean) / 32.0, 5),
            "mean_effective_token_support": round(sum(eff_sup_mean) / 32.0, 2),
            "mean_max_logit": round(sum(max_lg_mean) / 32.0, 4),
            "max_observed_logit": round(float(max_observed_logit[l_idx].max().item()), 4),
            "qk_norm_logit_ceiling_utilization": round(
                float(max_observed_logit[l_idx].max().item()) / THEORETICAL_QKNORM_LOGIT_BOUND,
                5,
            ),
            "mean_top1_token_prob": round(sum(top1_mean) / 32.0, 5),
            "mass_breakdown": {
                "sink_0_64": round(sum(sink_mean) / 32.0, 5),
                "local_tail_448": round(sum(loc448_mean) / 32.0, 5),
                "anchor_512_total": round((sum(sink_mean) + sum(loc448_mean)) / 32.0, 5),
                "mid_local_swa_448_2048": round(sum(mid_swa_mean) / 32.0, 5),
                "distant_beyond_swa_gt2048": round(sum(dist2048_mean) / 32.0, 5),
                "distant_non_anchor_gt512": round(sum(non_anc_mean) / 32.0, 5),
            },
            "kv_group_comparison": {
                "kv0": {
                    "mean_normalized_entropy": g0_ent,
                    "sink_0_64_mass": g0_sink,
                    "distant_gt2048_mass": g0_dist,
                    "mean_gate_activity_gamma": g0_gate,
                    "intra_group_p16_jaccard_at_4k_ratio": round(
                        sum(jacc_intra_4k[l_idx][0]) / max(1, len(jacc_intra_4k[l_idx][0])),
                        5,
                    ),
                    "gqa_16head_union_over_k_ratio": round(
                        sum(union_ratio_4k[l_idx][0]) / max(1, len(union_ratio_4k[l_idx][0])),
                        4,
                    ),
                },
                "kv1": {
                    "mean_normalized_entropy": g1_ent,
                    "sink_0_64_mass": g1_sink,
                    "distant_gt2048_mass": g1_dist,
                    "mean_gate_activity_gamma": g1_gate,
                    "intra_group_p16_jaccard_at_4k_ratio": round(
                        sum(jacc_intra_4k[l_idx][1]) / max(1, len(jacc_intra_4k[l_idx][1])),
                        5,
                    ),
                    "gqa_16head_union_over_k_ratio": round(
                        sum(union_ratio_4k[l_idx][1]) / max(1, len(union_ratio_4k[l_idx][1])),
                        4,
                    ),
                },
                "inter_kv0_kv1_union_jaccard": round(
                    sum(jacc_inter_kv_4k[l_idx]) / max(1, len(jacc_inter_kv_4k[l_idx])),
                    5,
                ),
            },
            "gate_proj_activity": {
                "mean_gamma": round(sum(gate_mean_h) / 32.0, 5),
                "mean_std_gamma": round(sum(gate_std_h) / 32.0, 5),
                "low_activity_lt020_frac": round(sum(gate_low_h) / 32.0, 5),
                "corr_with_non_anchor_ablation_err": round(gate_err_corr, 5),
            },
            "quest_nope_p16_diagnostics": {
                "mean_upper_bound_slack_logits": round(sum(ub_slack_h) / 32.0, 5),
                "dense_mass_recall_by_budget_ratio": {
                    rk: round(
                        sum(quest_mass_recall_by_ratio[rk][l_idx])
                        / max(1, len(quest_mass_recall_by_ratio[rk][l_idx])),
                        5,
                    )
                    for rk in quest_mass_recall_by_ratio
                },
            },
            "per_q_head_summary": {
                "normalized_entropy": [round(x, 5) for x in norm_ent_mean],
                "distant_gt2048_mass": [round(x, 5) for x in dist2048_mean],
                "sink_0_64_mass": [round(x, 5) for x in sink_mean],
                "gate_gamma_mean": [round(x, 5) for x in gate_mean_h],
                "non_anchor_ablation_err": [round(float(x), 5) for x in anc_err_h.tolist()],
            },
        }

        calibration_layers_json[str(l_idx)] = {
            "q_head_weights_w_lh": [round(float(x), 6) for x in best_w.tolist()],
            "remainder_offsets_delta_lh": [round(float(x), 6) for x in final_delta.tolist()],
            "calibration_diagnostics": {
                "selected_beta": best_beta,
                "selected_w_min": best_w_min,
                "stage2_loss_training_free": round(free_loss, 6),
                "stage2_loss_after_w_lh": round(best_w_loss, 6),
                "stage2_loss_after_w_and_delta": round(final_cal_loss, 6),
                "relative_loss_reduction_pct": round(
                    100.0 * (free_loss - final_cal_loss) / max(1e-8, free_loss), 3
                ),
                "mean_keep_scale_sigma": round(mean_keep_scale, 5),
            },
        }

    del cal_snapshots_by_layer
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    calibrated_payload = {
        "schema_version": "1.0",
        "task_id": "7",
        "calibration_source": "SelfReplayShardDataset (train split only; 0 held-out eval overlap)",
        "buckets_profiled": list(buckets),
        "num_trajectories_profiled": len(selected_indices),
        "total_query_snapshots_per_layer": total_query_snapshots,
        "num_global_layers": num_layers,
        "num_qo_heads": h_q,
        "num_kv_heads": h_kv,
        "total_w_lh_scalars": EXPECTED_TIER1_CALIBRATED_W_SCALARS,
        "total_delta_lh_scalars": EXPECTED_TIER1_CALIBRATED_DELTA_SCALARS,
        "total_calibrated_scalars": EXPECTED_TIER1_TOTAL_CALIBRATED_SCALARS,
        "remainder_scale_with_log_n_rem": True,
        "remainder_formula": "u_t^(h) <- sigmoid(L_slc^(h) - (delta_{l,h} + log(n_rem))) * u_slc^(h) for n_rem > 0",
        "layers": calibration_layers_json,
    }

    if save_calibrated_json_path is not None:
        cal_path = assert_not_inside_readonly_models(save_calibrated_json_path)
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump(calibrated_payload, f, indent=2)

    cal_params = CalibratedQHeadParameters(
        w_by_layer={k: v.detach().clone() for k, v in w_by_layer.items()},
        delta_by_layer={k: v.detach().clone() for k, v in delta_by_layer.items()},
        remainder_scale_with_log_n_rem=True,
    )

    family_summary_json = {
        fam: {
            "num_trajectories": int(st["num_trajectories"]),
            "num_queries": int(st["num_queries"]),
            "mean_normalized_entropy": round(
                st["sum_norm_entropy"] / max(1.0, st["num_queries"]), 5
            ),
            "mean_distant_gt2048_mass": round(
                st["sum_distant_gt2048_mass"] / max(1.0, st["num_queries"]), 5
            ),
            "mean_anchor512_mass": round(
                st["sum_anchor512_mass"] / max(1.0, st["num_queries"]), 5
            ),
            "mean_gate_activity_gamma": round(
                st["sum_gate_activity"] / max(1.0, st["num_queries"]), 5
            ),
        }
        for fam, st in sorted(fam_stats.items())
    }

    # Global 13-layer averages:
    all_l = list(layer_profiles_json.values())
    mean_intra_jacc = sum(
        0.5
        * (
            lp["kv_group_comparison"]["kv0"]["intra_group_p16_jaccard_at_4k_ratio"]
            + lp["kv_group_comparison"]["kv1"]["intra_group_p16_jaccard_at_4k_ratio"]
        )
        for lp in all_l
    ) / float(num_layers)
    mean_union_exp = sum(
        0.5
        * (
            lp["kv_group_comparison"]["kv0"]["gqa_16head_union_over_k_ratio"]
            + lp["kv_group_comparison"]["kv1"]["gqa_16head_union_over_k_ratio"]
        )
        for lp in all_l
    ) / float(num_layers)
    mean_inter_kv_jacc = sum(
        lp["kv_group_comparison"]["inter_kv0_kv1_union_jaccard"] for lp in all_l
    ) / float(num_layers)

    profile_report = {
        "num_global_layers": num_layers,
        "global_layer_indices": layer_indices,
        "num_trajectories_profiled": len(selected_indices),
        "total_tokens_for_key_covariance": cov_token_count,
        "total_query_snapshots_per_layer": total_query_snapshots,
        "theoretical_qknorm_logit_bound": round(THEORETICAL_QKNORM_LOGIT_BOUND, 5),
        "aggregate_13layer_means": {
            "mean_normalized_entropy": round(
                sum(lp["mean_normalized_entropy"] for lp in all_l) / num_layers, 5
            ),
            "sink_0_64_mass": round(
                sum(lp["mass_breakdown"]["sink_0_64"] for lp in all_l) / num_layers, 5
            ),
            "local_tail_448_mass": round(
                sum(lp["mass_breakdown"]["local_tail_448"] for lp in all_l) / num_layers, 5
            ),
            "mid_local_swa_448_2048_mass": round(
                sum(lp["mass_breakdown"]["mid_local_swa_448_2048"] for lp in all_l) / num_layers,
                5,
            ),
            "distant_beyond_swa_gt2048_mass": round(
                sum(lp["mass_breakdown"]["distant_beyond_swa_gt2048"] for lp in all_l)
                / num_layers,
                5,
            ),
            "distant_non_anchor_gt512_mass": round(
                sum(lp["mass_breakdown"]["distant_non_anchor_gt512"] for lp in all_l)
                / num_layers,
                5,
            ),
            "mean_intra_group_p16_jaccard_at_4k_ratio": round(mean_intra_jacc, 5),
            "mean_gqa_16head_union_over_k_ratio": round(mean_union_exp, 4),
            "mean_inter_kv0_kv1_union_jaccard": round(mean_inter_kv_jacc, 5),
            "mean_gate_activity_gamma": round(
                sum(lp["gate_proj_activity"]["mean_gamma"] for lp in all_l) / num_layers,
                5,
            ),
            "mean_quest_p16_upper_bound_slack_logits": round(
                sum(
                    lp["quest_nope_p16_diagnostics"]["mean_upper_bound_slack_logits"]
                    for lp in all_l
                )
                / num_layers,
                5,
            ),
            "quest_dense_mass_recall_by_ratio": {
                rk: round(
                    sum(
                        lp["quest_nope_p16_diagnostics"]["dense_mass_recall_by_budget_ratio"][rk]
                        for lp in all_l
                    )
                    / num_layers,
                    5,
                )
                for rk in quest_mass_recall_by_ratio
            },
        },
        "per_family_summary": family_summary_json,
        "loki_pca_d32_explained_variance": loki_ev_summary,
        "per_layer_profiles": layer_profiles_json,
        "calibration_overview": {
            "total_calibrated_scalars": EXPECTED_TIER1_TOTAL_CALIBRATED_SCALARS,
            "mean_stage2_loss_training_free": round(
                sum(
                    c["calibration_diagnostics"]["stage2_loss_training_free"]
                    for c in calibration_layers_json.values()
                )
                / num_layers,
                6,
            ),
            "mean_stage2_loss_calibrated": round(
                sum(
                    c["calibration_diagnostics"]["stage2_loss_after_w_and_delta"]
                    for c in calibration_layers_json.values()
                )
                / num_layers,
                6,
            ),
            "mean_relative_loss_reduction_pct": round(
                sum(
                    c["calibration_diagnostics"]["relative_loss_reduction_pct"]
                    for c in calibration_layers_json.values()
                )
                / num_layers,
                3,
            ),
        },
        "profiling_elapsed_seconds": round(time.time() - t0, 2),
    }
    return profile_report, cal_params, loki_pca_by_layer


@torch.no_grad()
def evaluate_model_shared_prefix_fast(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    buckets: Sequence[int | str] = DEFAULT_EVAL_BUCKETS,
    max_cases_per_bucket: int | None = None,
    model_tag: str = "tier1_quest",
    active_global_budget: int | None = None,
    active_budget_ratio: float | None = None,
    global_kv_mode: Literal["bfloat16", "nvfp4"] = "bfloat16",
    reuse_dense_cases_by_bucket: Mapping[str, list[dict[str, Any]]] | None = None,
) -> EvalSuiteSummary:
    """Bit-exact ``LongContextEvalSuite`` runner eliminating duplicate prefill on shared-prefix cases.

    1. When ``reuse_dense_cases_by_bucket`` supplies cached dense cases for a bucket where
       ``B_eff(seq_len) >= seq_len`` (e.g. `16k @ B = 16384`), reuses exact dense case results.
    2. Whenever ``decode_prompt_ids`` equals ``seq_ids[:ans_start]``, shares a single chunked
       prefill of ``seq_ids[:ans_start - 1]`` across BOTH greedy decode (`48` tokens) and the
       trailing teacher-forced softcapped KL window (`128` tokens) via exact SWA + tail-page restore.
    """
    dev = model.device
    case_results: list[EvalCaseResult] = []
    bucket_labels_evaluated: list[str] = []

    for b_spec in buckets:
        shard = load_held_out_eval_shard(b_spec, eval_cache_dir=suite.eval_cache_dir)
        b_label = str(shard["bucket_label"])
        seq_len = int(shard["seq_len"])
        bucket_labels_evaluated.append(b_label)

        eff_budget_for_bucket: int | None
        if active_budget_ratio is not None:
            plan_b = compute_tier1_budget_plan(
                seq_len=seq_len,
                budget_cap=active_global_budget,
                budget_ratio=active_budget_ratio,
            )
            eff_budget_for_bucket = plan_b.effective_budget
            is_dense_equiv = plan_b.is_dense_passthrough
        elif active_global_budget is not None:
            eff_budget_for_bucket = min(seq_len, int(active_global_budget))
            is_dense_equiv = int(active_global_budget) >= seq_len
        else:
            eff_budget_for_bucket = None
            is_dense_equiv = True

        records: list[dict[str, Any]] = list(shard["records"])
        n_cases = (
            min(len(records), int(max_cases_per_bucket))
            if max_cases_per_bucket is not None
            else len(records)
        )

        if (
            is_dense_equiv
            and reuse_dense_cases_by_bucket is not None
            and b_label in reuse_dense_cases_by_bucket
        ):
            for c_dict in reuse_dense_cases_by_bucket[b_label][:n_cases]:
                case_results.append(EvalCaseResult(**c_dict))
            continue

        input_ids_all: torch.Tensor = shard["input_ids"]
        cached_teacher_h: torch.Tensor | None = shard.get("teacher_window_hidden")
        cached_win_bounds: torch.Tensor | None = shard.get("teacher_window_bounds")

        eos_cfg = getattr(model.config, "eos_token_id", None)
        eos_set = (
            {int(eos_cfg)}
            if isinstance(eos_cfg, int)
            else ({int(x) for x in eos_cfg} if eos_cfg is not None else {200001, 200008})
        )

        for idx in range(n_cases):
            rec = records[idx]
            seq_ids = input_ids_all[idx].long()
            case_id = str(rec["case_id"])
            task_type = str(rec["task_type"])
            needle_count = int(rec.get("needle_count", 0))
            ans_start = int(
                rec.get("answer_token_start", max(1, seq_len - suite.kl_window_tokens - 1))
            )
            ans_end = int(rec.get("answer_token_end", seq_len))

            if cached_win_bounds is not None and cached_teacher_h is not None:
                w_start = int(cached_win_bounds[idx, 0].item())
                w_end = int(cached_win_bounds[idx, 1].item())
                t_hidden = cached_teacher_h[idx, : (w_end - w_start)].to(torch.bfloat16)
            else:
                w_end = min(seq_len - 1, max(ans_start + 1, ans_end - 1))
                w_start = max(0, w_end - suite.kl_window_tokens)
                t_hidden, _, _ = suite._prefill_and_extract_window_hidden(
                    model=model,
                    seq_ids=seq_ids,
                    window_start=w_start,
                    window_end=w_end,
                )

            decode_budget = int(rec.get("max_eval_decode_tokens", suite.decode_eval_tokens))
            decode_prompt_ids = suite._build_decode_prompt_ids(seq_ids, rec)
            p_len = int(decode_prompt_ids.shape[0])

            can_share_prefix = (
                p_len == ans_start
                and p_len >= 2
                and (p_len - 1) <= w_start
                and bool((decode_prompt_ids == seq_ids[:p_len]).all().item())
            )

            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            if not can_share_prefix:
                s_hidden, prefill_kl_ms, _ = suite._prefill_and_extract_window_hidden(
                    model=model,
                    seq_ids=seq_ids,
                    window_start=w_start,
                    window_end=w_end,
                )
                gen_ids, ttft_ms, tpot_ms = suite._greedy_decode_from_prompt(
                    model=model,
                    prompt_ids_1d=decode_prompt_ids,
                    max_new_tokens=decode_budget,
                )
            else:
                # Shared-prefix single-prefill path (`0 .. prefix_end` run once for both decode & KL!):
                prefix_end = p_len - 1
                cache = DynamicCache(config=model.config)
                ids_full = seq_ids[:w_end].to(device=dev, dtype=torch.long).unsqueeze(0)

                ev_p0 = torch.cuda.Event(enable_timing=True)
                ev_p1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(dev)
                ev_p0.record()

                for c0 in range(0, prefix_end, suite.prefill_chunk_size):
                    c1 = min(c0 + suite.prefill_chunk_size, prefix_end)
                    _ = model.text_model(
                        input_ids=ids_full[:, c0:c1],
                        past_key_values=cache,
                        use_cache=True,
                    )
                    if ((c0 // suite.prefill_chunk_size) + 1) % 16 == 0 and dev.type == "cuda":
                        torch.cuda.empty_cache()

                # Snapshot 39 SWA layers (`~78 MiB`) + Global tail page (`104 KiB`) at `prefix_end`:
                swa_snap: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
                for s_idx in SLIDING_ROPE_LAYER_INDICES:
                    if s_idx < len(cache.layers):
                        sl = cache.layers[s_idx]
                        swa_snap[s_idx] = (
                            sl.keys.clone(),
                            sl.values.clone(),
                            getattr(sl, "cumulative_length", None),
                        )

                tail_log_p = prefix_end // 16
                global_page_snap: dict[int, dict[str, Any]] = {}
                for g_idx in GLOBAL_NOPE_LAYER_INDICES:
                    mod_g = model.layers[g_idx].self_attn
                    if isinstance(mod_g, Tier1QuestXAttentionGlobalAttention) and mod_g._paged_kv is not None:
                        pkv = mod_g._paged_kv
                        pp = int(pkv.page_table[0, tail_log_p].item())
                        snap_entry: dict[str, Any] = {
                            "pp": pp,
                            "k_page": pkv.k_cache[pp].clone(),
                            "v_page": pkv.v_cache[pp].clone(),
                            "k_min": pkv.k_min[pp].clone(),
                            "k_max": pkv.k_max[pp].clone(),
                        }
                        if pkv.k_scale is not None and pkv.v_scale is not None:
                            snap_entry["ks_page"] = pkv.k_scale[pp].clone()
                            snap_entry["vs_page"] = pkv.v_scale[pp].clone()
                        if mod_g._loki_k_pages is not None:
                            snap_entry["loki_page"] = mod_g._loki_k_pages[pp].clone()
                        global_page_snap[g_idx] = snap_entry

                # Step A: First token + greedy decode (`decode_budget` steps):
                first_out = model.forward(
                    input_ids=ids_full[:, prefix_end:p_len],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                assert first_out.logits is not None
                next_tok = first_out.logits[:, -1, :].argmax(dim=-1)
                ev_p1.record()
                torch.cuda.synchronize(dev)
                ttft_ms = float(ev_p0.elapsed_time(ev_p1))
                prefill_kl_ms = ttft_ms

                gen_ids = [int(next_tok.item())]
                decode_steps = max(0, decode_budget - 1)
                if decode_steps > 0 and gen_ids[0] not in eos_set:
                    ev_d0 = torch.cuda.Event(enable_timing=True)
                    ev_d1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(dev)
                    ev_d0.record()
                    steps_run = 0
                    cur_tok = next_tok.unsqueeze(1)
                    for _ in range(decode_steps):
                        out_d = model.forward(
                            input_ids=cur_tok,
                            past_key_values=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        assert out_d.logits is not None
                        nt = out_d.logits[:, -1, :].argmax(dim=-1)
                        steps_run += 1
                        tid = int(nt.item())
                        gen_ids.append(tid)
                        if tid in eos_set:
                            break
                        cur_tok = nt.unsqueeze(1)
                    ev_d1.record()
                    torch.cuda.synchronize(dev)
                    tpot_ms = float(ev_d0.elapsed_time(ev_d1)) / float(max(1, steps_run))
                else:
                    tpot_ms = 0.0

                # Step B: Restore exact state at `prefix_end` and run trailing `[prefix_end : w_end]` for KL:
                max_dec_len = prefix_end + len(gen_ids) + 2
                max_touched_p = (max_dec_len + 15) // 16
                for s_idx, (sk, sv, scum) in swa_snap.items():
                    sl = cache.layers[s_idx]
                    sl.keys = sk
                    sl.values = sv
                    if scum is not None and hasattr(sl, "cumulative_length"):
                        sl.cumulative_length = scum

                for g_idx in GLOBAL_NOPE_LAYER_INDICES:
                    gl = cache.layers[g_idx]
                    gl.keys = gl.keys[:, :, :prefix_end, :]
                    gl.values = gl.values[:, :, :prefix_end, :]
                    mod_g = model.layers[g_idx].self_attn
                    if g_idx in global_page_snap and isinstance(
                        mod_g, Tier1QuestXAttentionGlobalAttention
                    ):
                        pkv = mod_g._paged_kv
                        assert pkv is not None
                        for lp_clear in range(
                            tail_log_p + 1, min(max_touched_p + 1, pkv.max_pages_per_seq)
                        ):
                            pp_c = int(pkv.page_table[0, lp_clear].item())
                            pkv.k_min[pp_c].fill_(float("inf"))
                            pkv.k_max[pp_c].fill_(float("-inf"))
                        se = global_page_snap[g_idx]
                        pp = se["pp"]
                        pkv.k_cache[pp].copy_(se["k_page"])
                        pkv.v_cache[pp].copy_(se["v_page"])
                        pkv.k_min[pp].copy_(se["k_min"])
                        pkv.k_max[pp].copy_(se["k_max"])
                        if "ks_page" in se and pkv.k_scale is not None and pkv.v_scale is not None:
                            pkv.k_scale[pp].copy_(se["ks_page"])
                            pkv.v_scale[pp].copy_(se["vs_page"])
                        if "loki_page" in se and mod_g._loki_k_pages is not None:
                            mod_g._loki_k_pages[pp].copy_(se["loki_page"])
                        pkv.seq_lens.fill_(prefix_end)

                del swa_snap, global_page_snap

                tail_slices: list[torch.Tensor] = []
                for c0 in range(prefix_end, w_end, suite.prefill_chunk_size):
                    c1 = min(c0 + suite.prefill_chunk_size, w_end)
                    out_t = model.text_model(
                        input_ids=ids_full[:, c0:c1],
                        past_key_values=cache,
                        use_cache=True,
                    )
                    ov0 = max(c0, w_start)
                    ov1 = min(c1, w_end)
                    if ov0 < ov1:
                        tail_slices.append(
                            out_t.last_hidden_state[0, ov0 - c0 : ov1 - c0].detach().cpu()
                        )
                    del out_t
                s_hidden = torch.cat(tail_slices, dim=0)
                del cache

            target_window = seq_ids[w_start + 1 : w_end + 1]
            kl_metrics = compute_window_softcapped_kl_metrics(
                student_hidden_window=s_hidden,
                teacher_hidden_window=t_hidden,
                target_token_ids_window=target_window,
                lm_head=model.lm_head,
                output_multiplier=model.output_multiplier,
                final_logit_softcapping=model.final_logit_softcapping,
            )

            gen_text = suite.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if task_type == "needle_retrieval":
                gen_text = "VAL-" + gen_text

            needle_recall: float | None = None
            all_em: float | None = None
            diffuse_recall: float | None = None
            if task_type in ("needle_retrieval", "multihop_retrieval"):
                em_res = evaluate_needle_exact_match(
                    generated_text=gen_text,
                    target_values=rec.get("target_values", []),
                    needle_depths=rec.get("needle_depths"),
                )
                needle_recall = float(em_res["needle_recall"])
                all_em = float(em_res["all_exact_match"])
            elif task_type == "diffuse_global_aggregation":
                expected_facts = rec.get("target_values", [])
                if expected_facts:
                    em_res = evaluate_needle_exact_match(
                        generated_text=gen_text,
                        target_values=expected_facts,
                    )
                    diffuse_recall = float(em_res["needle_recall"])

            peak_vram_gib = (
                float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
                if dev.type == "cuda"
                else 0.0
            )
            kv_bw = compute_global_kv_bytes_per_decode_step(
                context_len=ans_start,
                active_global_budget=eff_budget_for_bucket,
                global_kv_mode=global_kv_mode,
            )
            total_kv_bytes = kv_bw["total_kv_read_mib"] * float(1024**2)
            eff_bw_gbps = (
                (total_kv_bytes / 1.0e9) / (tpot_ms / 1.0e3) if tpot_ms > 0.0 else 0.0
            )

            case_results.append(
                EvalCaseResult(
                    case_id=case_id,
                    bucket_label=b_label,
                    seq_len=seq_len,
                    task_type=task_type,
                    needle_count=needle_count,
                    forward_kl=kl_metrics["forward_kl"],
                    reverse_kl=kl_metrics["reverse_kl"],
                    jsd=kl_metrics["jsd"],
                    top1_agreement=kl_metrics["top1_agreement"],
                    top5_overlap=kl_metrics["top5_overlap"],
                    teacher_nll=kl_metrics["teacher_nll"],
                    student_nll=kl_metrics["student_nll"],
                    nll_drift=kl_metrics["nll_drift"],
                    needle_recall=needle_recall,
                    all_exact_match=all_em,
                    diffuse_fact_recall=diffuse_recall,
                    prefill_ttft_ms=ttft_ms if ttft_ms > 0 else prefill_kl_ms,
                    decode_tpot_ms=tpot_ms,
                    peak_vram_gib=peak_vram_gib,
                    global_kv_read_mib=kv_bw["global_kv_read_mib"],
                    effective_global_kv_bw_gbps=eff_bw_gbps,
                )
            )
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return suite._summarize_results(
        model_tag=model_tag,
        active_global_budget=active_global_budget,
        global_kv_mode=global_kv_mode,
        buckets_evaluated=bucket_labels_evaluated,
        cases=case_results,
    )


@torch.no_grad()
def benchmark_sm120_tier1_attention_kernels(
    device: str | torch.device = "cuda",
    seq_lens: Sequence[int] = (16384, 32768, 65536, 131072),
    budgets: Sequence[int] = (16384, 8192, 4096, 2048),
    num_global_layers: int = 13,
) -> dict[str, Any]:
    """Benchmark standalone `sm_120` 13-Global-layer `XAttention` prefill & `2*B xqa` decode latency.

    Isolates pure Global NoPE attention kernel time (`13 x` single-layer CUDA-event timing) from
    the fixed 52-layer MLP/SWA backbone across `16k .. 128k` for:
    1. Dense `FlashAttention-2` full prefill vs `XAttention + FlashInfer BSR` vs `XAttention + FlexAttention`
    2. Dense `2*B xqa` paged decode vs `Quest P=16 + 2*B xqa` sparse decode (`BF16` & `NVFP4` KV)
    """
    from ..runtime.env import compat_flash_attn_func as flash_attn_func

    from ..attention.baseline_quest_xattention import (
        _SharedTier1KernelWorkspaces,
        build_tier1_prefill_block_mask,
        score_pages_quest_fast_b1_bf16,
    )
    from ..attention.hnsar_attention import (
        _get_compiled_flex_attention,
        build_flex_block_mask_from_2kv,
    )

    dev = torch.device(device)
    sm_scale = 128**-0.5

    prefill_results: dict[str, Any] = {}
    decode_results: dict[str, Any] = {}

    def _time_cuda(fn, warmup: int = 2, iters: int = 5) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize(dev)
        return float(e0.elapsed_time(e1)) / float(iters)

    # 1. Standalone Full-Sequence Prefill (`16k, 32k, 64k`; `128k` chunked-4k BSR vs FA2):
    for n_tok in seq_lens:
        label = f"{n_tok // 1024}k"
        entry_p: dict[str, Any] = {"seq_len": n_tok, "budgets": {}}

        if n_tok <= 65536:
            q = torch.randn((1, 32, n_tok, 128), dtype=torch.bfloat16, device=dev)
            k = torch.randn((1, 2, n_tok, 128), dtype=torch.bfloat16, device=dev)
            v = torch.randn((1, 2, n_tok, 128), dtype=torch.bfloat16, device=dev)
            g = torch.sigmoid(torch.randn((1, 32, n_tok, 128), dtype=torch.bfloat16, device=dev))

            q_bshd = q.transpose(1, 2).contiguous()
            k_bshd = k.transpose(1, 2).contiguous()
            v_bshd = v.transpose(1, 2).contiguous()
            dense_1l_ms = _time_cuda(
                lambda: flash_attn_func(q_bshd, k_bshd, v_bshd, causal=True, softmax_scale=sm_scale),
                warmup=2,
                iters=4,
            )
            entry_p["dense_fa2_13layers_ms"] = round(dense_1l_ms * num_global_layers, 3)

            bsr = _SharedTier1KernelWorkspaces.get_bsr_wrapper(dev)
            compiled_flex = _get_compiled_flex_attention()

            for b_cap in budgets:
                if b_cap >= n_tok:
                    entry_p["budgets"][str(b_cap)] = {
                        "is_dense_passthrough": True,
                        "xattention_bsr_13layers_ms": round(dense_1l_ms * num_global_layers, 3),
                        "speedup_vs_dense_fa2": 1.0,
                    }
                    continue

                cfg = Tier1BaselineConfig(budget_cap=b_cap)
                stride = 16 if b_cap >= 16384 else 8

                def _run_xattn_bsr() -> None:
                    scores, qb0, _ = score_xattention_blocks(
                        q, k, gate_bhsd=g, stride=stride, mb_chunk=32
                    )
                    m_2kv = build_tier1_prefill_block_mask(scores, qb0, n_tok, cfg)
                    nb = m_2kv.shape[-1]
                    qb_i = torch.arange(nb, device=dev).view(nb, 1)
                    kb_i = torch.arange(nb, device=dev).view(1, nb)
                    for gv in range(2):
                        mg = m_2kv[0, gv] & (kb_i <= qb_i)
                        cnt = mg.sum(dim=-1, dtype=torch.int32)
                        indptr = torch.zeros((nb + 1,), dtype=torch.int32, device=dev)
                        indptr[1:] = torch.cumsum(cnt, dim=0)
                        _, cols = torch.nonzero(mg, as_tuple=True)
                        bsr.plan(
                            indptr,
                            cols.to(torch.int32).contiguous(),
                            M=n_tok,
                            N=n_tok,
                            R=64,
                            C=64,
                            num_qo_heads=16,
                            num_kv_heads=1,
                            head_dim=128,
                            causal=True,
                            pos_encoding_mode="NONE",
                            sm_scale=sm_scale,
                            q_data_type=torch.bfloat16,
                            kv_data_type=torch.bfloat16,
                            o_data_type=torch.bfloat16,
                        )
                        _ = bsr.run(
                            q[0, gv * 16 : (gv + 1) * 16].transpose(0, 1).contiguous(),
                            k[0, gv : gv + 1].transpose(0, 1).contiguous(),
                            v[0, gv : gv + 1].transpose(0, 1).contiguous(),
                            return_lse=False,
                        )

                bsr_1l_ms = _time_cuda(_run_xattn_bsr, warmup=2, iters=3)
                b_rec: dict[str, Any] = {
                    "is_dense_passthrough": False,
                    "xattention_stride": stride,
                    "xattention_bsr_13layers_ms": round(bsr_1l_ms * num_global_layers, 3),
                    "speedup_vs_dense_fa2": round(dense_1l_ms / max(1e-6, bsr_1l_ms), 3),
                }

                if n_tok <= 32768:
                    def _run_xattn_flex() -> None:
                        scores, qb0, _ = score_xattention_blocks(
                            q, k, gate_bhsd=g, stride=stride, mb_chunk=32
                        )
                        m_2kv = build_tier1_prefill_block_mask(scores, qb0, n_tok, cfg)
                        bm = build_flex_block_mask_from_2kv(m_2kv, seq_len=n_tok)
                        _ = compiled_flex(
                            q,
                            k,
                            v,
                            block_mask=bm,
                            scale=sm_scale,
                            enable_gqa=True,
                            kernel_options={"BLOCK_M": 64, "BLOCK_N": 64},
                        )

                    flex_1l_ms = _time_cuda(_run_xattn_flex, warmup=2, iters=3)
                    b_rec["xattention_flex_13layers_ms"] = round(
                        flex_1l_ms * num_global_layers, 3
                    )
                    b_rec["flex_speedup_vs_dense_fa2"] = round(
                        dense_1l_ms / max(1e-6, flex_1l_ms), 3
                    )

                entry_p["budgets"][str(b_cap)] = b_rec

            del q, k, v, g, q_bshd, k_bshd, v_bshd
        else:
            # At 128k, benchmark the last 4096-token chunk (`q_offset = 126976, k_len = 131072`) * 32 chunks
            # (or steady-state 128k tail chunk latency * 13 layers):
            q_c = torch.randn((1, 32, 4096, 128), dtype=torch.bfloat16, device=dev)
            k_f = torch.randn((1, 2, n_tok, 128), dtype=torch.bfloat16, device=dev)
            v_f = torch.randn((1, 2, n_tok, 128), dtype=torch.bfloat16, device=dev)
            g_c = torch.sigmoid(torch.randn((1, 32, 4096, 128), dtype=torch.bfloat16, device=dev))
            q_c_bshd = q_c.transpose(1, 2).contiguous()
            k_f_bshd = k_f.transpose(1, 2).contiguous()
            v_f_bshd = v_f.transpose(1, 2).contiguous()

            dense_tail4k_ms = _time_cuda(
                lambda: flash_attn_func(q_c_bshd, k_f_bshd, v_f_bshd, causal=True, softmax_scale=sm_scale),
                warmup=2,
                iters=4,
            )
            entry_p["dense_fa2_tail4k_chunk_13layers_ms"] = round(
                dense_tail4k_ms * num_global_layers, 3
            )
            bsr = _SharedTier1KernelWorkspaces.get_bsr_wrapper(dev)
            for b_cap in budgets:
                cfg = Tier1BaselineConfig(budget_cap=b_cap)
                stride = 16 if b_cap >= 16384 else 8

                def _run_128k_tail4k() -> None:
                    scores, qb0, _ = score_xattention_blocks(
                        q_c, k_f, gate_bhsd=g_c, q_offset=n_tok - 4096, stride=stride, mb_chunk=32
                    )
                    m_2kv = build_tier1_prefill_block_mask(scores, qb0, n_tok, cfg)
                    mb, nb = m_2kv.shape[2], m_2kv.shape[3]
                    qb_g = torch.arange(qb0, qb0 + mb, device=dev).view(mb, 1)
                    kb_g = torch.arange(nb, device=dev).view(1, nb)
                    for gv in range(2):
                        mg = m_2kv[0, gv] & (kb_g < qb_g)
                        cnt = mg.sum(dim=-1, dtype=torch.int32)
                        indptr = torch.zeros((mb + 1,), dtype=torch.int32, device=dev)
                        indptr[1:] = torch.cumsum(cnt, dim=0)
                        _, cols = torch.nonzero(mg, as_tuple=True)
                        bsr.plan(
                            indptr,
                            cols.to(torch.int32).contiguous(),
                            M=4096,
                            N=n_tok,
                            R=64,
                            C=64,
                            num_qo_heads=16,
                            num_kv_heads=1,
                            head_dim=128,
                            causal=False,
                            pos_encoding_mode="NONE",
                            sm_scale=sm_scale,
                            q_data_type=torch.bfloat16,
                            kv_data_type=torch.bfloat16,
                            o_data_type=torch.bfloat16,
                        )
                        _ = bsr.run(
                            q_c[0, gv * 16 : (gv + 1) * 16].transpose(0, 1).contiguous(),
                            k_f[0, gv : gv + 1].transpose(0, 1).contiguous(),
                            v_f[0, gv : gv + 1].transpose(0, 1).contiguous(),
                            return_lse=True,
                        )

                sp_tail4k_ms = _time_cuda(_run_128k_tail4k, warmup=2, iters=4)
                entry_p["budgets"][str(b_cap)] = {
                    "xattention_stride": stride,
                    "xattention_bsr_tail4k_chunk_13layers_ms": round(
                        sp_tail4k_ms * num_global_layers, 3
                    ),
                    "speedup_vs_dense_fa2": round(
                        dense_tail4k_ms / max(1e-6, sp_tail4k_ms), 3
                    ),
                }
            del q_c, k_f, v_f, g_c, q_c_bshd, k_f_bshd, v_f_bshd

        prefill_results[label] = entry_p
        torch.cuda.empty_cache()

    # 2. Standalone `2*B` FlashInfer `xqa` Paged Decode (`BF16` and `NVFP4` KV modes across `16k..128k`):
    ws = _SharedTier1KernelWorkspaces.get_decode_workspace(dev)
    q_dec = torch.randn((1, 32, 128), dtype=torch.bfloat16, device=dev)
    g_dec = torch.sigmoid(torch.randn((1, 32, 128), dtype=torch.bfloat16, device=dev))

    for kv_mode in ("bfloat16", "nvfp4"):
        mode_res: dict[str, Any] = {}
        kv_cache = HierarchicalPagedKVCache(
            batch_size=1,
            max_seq_len=max(seq_lens),
            kv_mode=kv_mode,
            device=dev,
            workspace_buffer=ws,
        )
        cur_filled = 0
        for n_tok in sorted(seq_lens):
            add_len = n_tok - cur_filled
            if add_len > 0:
                k_add = F.normalize(
                    torch.randn((1, 2, add_len, 128), dtype=torch.bfloat16, device=dev),
                    dim=-1,
                ) * math.sqrt(128.0)
                v_add = torch.randn((1, 2, add_len, 128), dtype=torch.bfloat16, device=dev)
                kv_cache.append(k_add, v_add, kv_input_layout="BHSD")
                del k_add, v_add
                cur_filled = n_tok

            label = f"{n_tok // 1024}k"
            dense_xqa_1l_ms = _time_cuda(
                lambda: kv_cache.decode_dense(q_dec, return_lse=False),
                warmup=4,
                iters=15,
            )
            b_dict: dict[str, Any] = {}
            for b_cap in budgets:
                plan = compute_tier1_budget_plan(seq_len=n_tok, budget_cap=b_cap)
                if plan.is_dense_passthrough:
                    b_dict[str(b_cap)] = {
                        "quest_xqa_13layers_ms": round(dense_xqa_1l_ms * num_global_layers, 3),
                        "xqa_kernel_only_13layers_ms": round(
                            dense_xqa_1l_ms * num_global_layers, 3
                        ),
                        "e2e_router_plus_xqa_speedup_vs_dense": 1.0,
                        "xqa_kernel_only_speedup_vs_dense": 1.0,
                    }
                    continue

                # End-to-end (BF16 TensorCore Quest margin scoring + top_k_page_table_transform + 2*B xqa):
                e2e_1l_ms = _time_cuda(
                    lambda: kv_cache.decode_sparse(
                        query=q_dec,
                        top_k_pages=plan.total_active_pages16,
                        page_scores=score_pages_quest_fast_b1_bf16(
                            kv_cache,
                            q_dec,
                            gate_bhd=g_dec,
                            sink_pages=plan.sink_pages16,
                            recent_pages=plan.local_pages16,
                        ),
                        sink_pages=plan.sink_pages16,
                        recent_pages=plan.local_pages16,
                        pin_anchors=True,
                        return_lse=False,
                    ),
                    warmup=4,
                    iters=15,
                )
                # Pre-selected 2*B xqa kernel-only time:
                sc = score_pages_quest_fast_b1_bf16(
                    kv_cache,
                    q_dec,
                    gate_bhd=g_dec,
                    sink_pages=plan.sink_pages16,
                    recent_pages=plan.local_pages16,
                )
                bt_2b, sl_2b = kv_cache.select_topk_page_tables_2b(
                    sc, top_k_pages=plan.total_active_pages16
                )
                xqa_only_1l_ms = _time_cuda(
                    lambda: kv_cache.decode_with_page_tables_2b(
                        q_dec, bt_2b, sl_2b, return_lse=False
                    ),
                    warmup=4,
                    iters=20,
                )
                b_dict[str(b_cap)] = {
                    "quest_xqa_13layers_ms": round(e2e_1l_ms * num_global_layers, 3),
                    "xqa_kernel_only_13layers_ms": round(xqa_only_1l_ms * num_global_layers, 3),
                    "e2e_router_plus_xqa_speedup_vs_dense": round(
                        dense_xqa_1l_ms / max(1e-6, e2e_1l_ms), 3
                    ),
                    "xqa_kernel_only_speedup_vs_dense": round(
                        dense_xqa_1l_ms / max(1e-6, xqa_only_1l_ms), 3
                    ),
                }

            mode_res[label] = {
                "seq_len": n_tok,
                "dense_xqa_13layers_ms": round(dense_xqa_1l_ms * num_global_layers, 3),
                "budgets": b_dict,
            }
        decode_results[kv_mode] = mode_res
        del kv_cache
        torch.cuda.empty_cache()

    return {
        "prefill_13_global_layers": prefill_results,
        "decode_2b_xqa_13_global_layers": decode_results,
    }


def _compact_summary_dict(summary: EvalSuiteSummary) -> dict[str, Any]:
    """Serialize ``EvalSuiteSummary`` concisely while retaining full per-bucket & per-task metrics."""
    d = asdict(summary)
    # Keep concise per-case scalar metrics (omit any bulky fields):
    return d


def run_full_task7_profiling_and_pareto(
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    eval_cache_dir: str | Path = DEFAULT_SHARED_EVAL_CACHE_DIR,
    eval_buckets: Sequence[str] = ("16k", "32k", "64k", "128k"),
    max_cases_per_bucket: int | None = None,
    prefill_chunk_size: int = 4096,
    trajectories_per_family: int = 2,
    calibrated_json_path: str | Path = "configs/calibrated_qhead_weights.json",
    output_pareto_json_path: str | Path = "results/t7_tier1_baseline_pareto.json",
    partial_checkpoint_path: str | Path = ".scratch/t7_tier1_pareto_partial.json",
) -> dict[str, Any]:
    """Run end-to-end Task 7 profiling, `832`-scalar calibration, kernel benchmarks, and Pareto sweep."""
    t_start = time.time()
    cal_out = assert_not_inside_readonly_models(calibrated_json_path)
    pareto_out = assert_not_inside_readonly_models(output_pareto_json_path)
    partial_out = assert_not_inside_readonly_models(partial_checkpoint_path)
    partial_out.parent.mkdir(parents=True, exist_ok=True)

    print("[Task 7] Loading MuseGlimmerNVFP4CausalLM (14.59 GiB text-only NVFP4)...", flush=True)
    model = MuseGlimmerNVFP4CausalLM.from_pretrained(
        checkpoint_dir=checkpoint_dir,
        device="cuda",
        attn_implementation="flash_attention_2",
    )
    mem_rep = model.memory_report()
    print(
        f"[Task 7] Model loaded: params={mem_rep.parameter_gib:.3f} GiB, "
        f"cuda_alloc={mem_rep.cuda_allocated_gib:.3f} GiB",
        flush=True,
    )

    # 1. Empirical 13-layer Global NoPE profiling + 832-scalar calibration + Loki PCA:
    print("[Task 7] Running 13-layer Global NoPE profiling & 832-scalar calibration...", flush=True)
    profile_report, cal_params, loki_pca_by_layer = profile_and_calibrate_global_nope_layers(
        model=model,
        manifest_path=manifest_path,
        buckets=("16k", "32k"),
        trajectories_per_family=trajectories_per_family,
        prefill_chunk_size=prefill_chunk_size,
        save_calibrated_json_path=cal_out,
        save_loki_pca_pt_path=DEFAULT_LOKI_PCA_CACHE_PATH,
    )
    print(
        f"[Task 7] Profiling & calibration finished in {profile_report['profiling_elapsed_seconds']}s "
        f"(Stage-2 residual loss reduced by "
        f"{profile_report['calibration_overview']['mean_relative_loss_reduction_pct']:.2f}%)",
        flush=True,
    )

    # 2. Standalone sm_120 Global NoPE kernel latency benchmarks (BSR/Flex prefill + BF16/NVFP4 xqa decode):
    print("[Task 7] Benchmarking standalone sm_120 Global NoPE prefill & 2*B xqa decode kernels...", flush=True)
    kernel_benchmarks = benchmark_sm120_tier1_attention_kernels(device=model.device)

    # 3. Held-out LongContextEvalSuite Pareto evaluation:
    suite = LongContextEvalSuite(
        eval_cache_dir=eval_cache_dir,
        checkpoint_dir=checkpoint_dir,
        prefill_chunk_size=prefill_chunk_size,
    )

    # Resume support from `.scratch/t7_tier1_pareto_partial.json` if interrupted:
    saved_runs: dict[str, Any] = {}
    if partial_out.is_file():
        try:
            with open(partial_out, "r", encoding="utf-8") as f:
                prev = json.load(f)
            if (
                prev.get("eval_buckets") == list(eval_buckets)
                and prev.get("max_cases_per_bucket") == max_cases_per_bucket
            ):
                saved_runs = dict(prev.get("runs", {}))
        except Exception:
            saved_runs = {}

    def _persist_partial() -> None:
        with open(partial_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "eval_buckets": list(eval_buckets),
                    "max_cases_per_bucket": max_cases_per_bucket,
                    "runs": saved_runs,
                },
                f,
                indent=2,
            )

    # 3a. Dense NVFP4 baseline:
    model.restore_global_nope_attention()
    if "dense" not in saved_runs:
        t_d = time.time()
        print(f"[Task 7] Evaluating dense NVFP4 across {list(eval_buckets)}...", flush=True)
        dense_summary = evaluate_model_shared_prefix_fast(
            suite=suite,
            model=model,
            buckets=eval_buckets,
            max_cases_per_bucket=max_cases_per_bucket,
            model_tag="dense_nvfp4",
            active_global_budget=None,
            global_kv_mode="bfloat16",
        )
        saved_runs["dense"] = _compact_summary_dict(dense_summary)
        saved_runs["dense"]["wall_seconds"] = round(time.time() - t_d, 2)
        _persist_partial()
        print(
            f"[Task 7] Dense done in {saved_runs['dense']['wall_seconds']}s: "
            f"KL={dense_summary.mean_forward_kl:.6f}, top1={dense_summary.mean_top1_agreement:.4f}, "
            f"needles={dense_summary.needle_recall_by_variant}",
            flush=True,
        )

    dense_cases_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for c_item in saved_runs["dense"]["cases"]:
        dense_cases_by_bucket.setdefault(str(c_item["bucket_label"]), []).append(
            copy.deepcopy(c_item)
        )

    budget_specs: list[tuple[str, int | None, float | None]] = [
        ("16384", 16384, None),
        ("8192", 8192, None),
        ("4096", 4096, None),
        ("2048", 2048, None),
        ("top_2pct", None, 0.02),
        ("top_1pct", None, 0.01),
    ]
    method_specs: list[tuple[str, Tier1MethodMode, bool]] = [
        ("tier1_training_free", "quest_xattention", False),
        ("tier1_calibrated", "quest_xattention", True),
        ("loki_d32", "loki", False),
    ]

    budgets_matrix: dict[str, dict[str, Any]] = {}

    for b_key, b_cap, b_rat in budget_specs:
        budgets_matrix[b_key] = {
            "budget_cap": b_cap,
            "budget_ratio": b_rat,
            "methods": {},
        }
        for m_name, m_mode, is_cal in method_specs:
            run_id = f"{b_key}::{m_name}"
            if run_id not in saved_runs:
                t_m = time.time()
                print(
                    f"[Task 7] Evaluating {m_name} @ budget={b_key} across {list(eval_buckets)}...",
                    flush=True,
                )
                cfg = Tier1BaselineConfig(
                    method_mode=m_mode,
                    calibrated=is_cal,
                    budget_cap=b_cap,
                    budget_ratio=b_rat,
                    fractional_min_budget=0,
                    fractional_hard_cap=16384,
                    prefill_backend="flashinfer_bsr",
                )
                factory = make_tier1_adapter_factory(
                    config=cfg,
                    calibrated_params=cal_params if is_cal else None,
                    loki_pca_by_layer=loki_pca_by_layer if m_mode == "loki" else None,
                )
                model.replace_global_nope_attention(factory)
                try:
                    summ = evaluate_model_shared_prefix_fast(
                        suite=suite,
                        model=model,
                        buckets=eval_buckets,
                        max_cases_per_bucket=max_cases_per_bucket,
                        model_tag=f"{m_name}_{b_key}",
                        active_global_budget=b_cap,
                        active_budget_ratio=b_rat,
                        global_kv_mode="bfloat16",
                        reuse_dense_cases_by_bucket=dense_cases_by_bucket,
                    )
                finally:
                    model.restore_global_nope_attention()
                    gc.collect()
                    torch.cuda.empty_cache()

                rec_out = _compact_summary_dict(summ)
                rec_out["wall_seconds"] = round(time.time() - t_m, 2)
                saved_runs[run_id] = rec_out
                _persist_partial()
                print(
                    f"[Task 7] {run_id} done in {rec_out['wall_seconds']}s: "
                    f"KL={summ.mean_forward_kl:.5f}, top1={summ.mean_top1_agreement:.4f}, "
                    f"diffuse_nll_drift={summ.diffuse_nll_drift:+.4f}, "
                    f"needles={summ.needle_recall_by_variant}",
                    flush=True,
                )
            budgets_matrix[b_key]["methods"][m_name] = saved_runs[run_id]

    final_payload = {
        "schema_version": "1.0",
        "task_id": "7",
        "task_name": "nope-profiling-and-tier1-quest-xattention-baseline",
        "checkpoint_readonly": str(checkpoint_dir),
        "eval_buckets": list(eval_buckets),
        "prefill_chunk_size": int(prefill_chunk_size),
        "dense": saved_runs["dense"],
        "budgets": budgets_matrix,
        "global_nope_profile": profile_report,
        "calibrated_scalars_file": str(calibrated_json_path),
        "kernel_latency_sm120": kernel_benchmarks,
        "total_elapsed_seconds": round(time.time() - t_start, 2),
    }

    pareto_out.parent.mkdir(parents=True, exist_ok=True)
    with open(pareto_out, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    return final_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 7: Profile 13 Global NoPE layers, calibrate 832 scalars, and benchmark Tier-1 Pareto."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_NVFP4_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B-NVFP4 directory.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to configs/self_replay_manifest.json.",
    )
    parser.add_argument(
        "--eval-cache-dir",
        type=str,
        default=str(DEFAULT_SHARED_EVAL_CACHE_DIR),
        help="Path to held-out evaluation shards in shared_cache/replay_cache/eval.",
    )
    parser.add_argument(
        "--buckets",
        type=str,
        nargs="+",
        default=["16k", "32k", "64k", "128k"],
        help="Held-out evaluation buckets.",
    )
    parser.add_argument(
        "--max-cases-per-bucket",
        type=int,
        default=None,
        help="Optional cap on cases per bucket.",
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=4096,
        help="Prefill chunk size (default 4096 for optimal sm_120 CUTLASS FP4 Tensor Core occupancy).",
    )
    parser.add_argument(
        "--trajectories-per-family",
        type=int,
        default=2,
        help="Number of training trajectories per family for 13-layer profiling & calibration.",
    )
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Run only 13-layer profiling + 832-scalar calibration + Loki PCA (skip eval sweep).",
    )
    parser.add_argument(
        "--calibrated-json",
        type=str,
        default="configs/calibrated_qhead_weights.json",
        help="Output path for the 832 calibrated scalars JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/t7_tier1_baseline_pareto.json",
        help="Output path for Task 7 Pareto & profiling metrics JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.profile_only:
        model = MuseGlimmerNVFP4CausalLM.from_pretrained(
            checkpoint_dir=args.checkpoint_dir,
            device="cuda",
            attn_implementation="flash_attention_2",
        )
        prof, _, _ = profile_and_calibrate_global_nope_layers(
            model=model,
            manifest_path=args.manifest_path,
            trajectories_per_family=args.trajectories_per_family,
            prefill_chunk_size=args.prefill_chunk_size,
            save_calibrated_json_path=args.calibrated_json,
        )
        print(json.dumps(prof["aggregate_13layer_means"], indent=2))
        print(json.dumps(prof["calibration_overview"], indent=2))
        return

    res = run_full_task7_profiling_and_pareto(
        checkpoint_dir=args.checkpoint_dir,
        manifest_path=args.manifest_path,
        eval_cache_dir=args.eval_cache_dir,
        eval_buckets=args.buckets,
        max_cases_per_bucket=args.max_cases_per_bucket,
        prefill_chunk_size=args.prefill_chunk_size,
        trajectories_per_family=args.trajectories_per_family,
        calibrated_json_path=args.calibrated_json,
        output_pareto_json_path=args.output_json,
    )
    print(
        f"[Task 7] Complete in {res['total_elapsed_seconds']}s -> {args.output_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
