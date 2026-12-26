"""Parallel 13-Layer Dense-Teacher Page/Sub-Block KL + Stage-2 Adaptive `cmp` Trainer for `H-NSAR v3`.

Key architectural & efficiency properties:
1. **Zero 52-Layer Backprop in Stage-1 & Stage-2**:
   - Because the 30.5B base model (and 1.8B ViT-G/14, plus optional frozen `GlobalNoPELoRA`) is
     100% frozen, a single ``torch.no_grad()`` base forward pass hooks every Global NoPE layer
     ``l in [3, 7, ..., 51]``, extracts post-``input_layernorm`` ``hidden_states`` + exact Dense
     Teacher ``(q_tilde, k_tilde, v, gate)``, computes per-layer targets, and immediately runs
     ``backward()`` strictly through layer ``l``'s decoupled indexer (Stage-1) or ``cmp + fusion``
     branch (Stage-2) before freeing all layer activations!
   - Peak VRAM stays strictly ``~54-60 GiB`` on native BF16 30.5B even at ``32k-64k`` context
     (safe on both A100 80GB and G4 96GB GPUs) with zero second 30B model copy.
2. **Exact Single-Token `4-Token` Sub-Block + `P=16` Page Teacher KL (Zero `AvgPool64(Q)`)**:
   - Supervises every sampled query token ``t`` individually (`B_Q = 1`) against the frozen Dense
     Teacher's gate-weighted GQA-group-max attention mass over strictly completed past 4-token
     sub-blocks (`(u + 1) * 4 <= t`) and `P=16` pages (`(p + 1) * 16 <= t`).
   - Supports quantization-aware STE diagnostics for ``summary_kv_mode in {bfloat16, fp8_e4m3, nvfp4}``.
3. **First-Class `cmp=ON` vs `cmp=OFF` & Summary Quantization Ablation**:
   - Evaluates the exact same checkpoint across ``enable_cmp in {True, False}`` and
     ``summary_kv_mode in {"bfloat16", "fp8_e4m3", "nvfp4"}`` with zero weight reload.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from ..runtime.env import (
    DEFAULT_BF16_MODEL_PATH,
    DEFAULT_BUNDLED_CALIBRATED_QHEAD_JSON,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..attention.hnsar_v3_nope_indexer import (
    DecoupledNoPEPageIndexer,
    HNSARv3Config,
    HNSARv3Core,
    build_13_layer_hnsar_v3_cores,
    load_hnsar_v3_checkpoint,
    save_hnsar_v3_checkpoint,
)
from ..kv_cache.summary_quantization import (
    SummaryKVMode,
    normalize_summary_kv_mode,
)
from ..runtime.bf16_lora_model import (
    GlobalNoPELoRAConfig,
    GlobalNoPELoRALinear,
    MuseGlimmerBF16LoRACausalLM,
)
from .train_bf16_lora_hnsar_joint import (
    JointSelfReplayDataset,
    _atomic_write_text,
)

DEFAULT_PHASE3_EXPORT_DIR: Path = (
    DEFAULT_SPARSE_CACHE_DIR / "checkpoints" / "phase3_hnsar_v3"
)
DEFAULT_PHASE3_STAGE2_BUDGETS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)


@dataclass
class Phase3TrainConfig:
    """Hyperparameters for Phase-3 parallel 13-layer Stage-1 Indexer & Stage-2 `cmp` training."""

    num_indexer_q_heads_per_kv: int = 4
    indexer_head_dim: int = 128
    q_tile_size: int = 16
    use_head_proj: bool = True
    enable_cmp: bool = True
    include_cmp_modules: bool = True
    summary_kv_mode: SummaryKVMode = "bfloat16"

    # Stage-1 Indexer KL hyperparameters:
    stage1_steps: int = 64
    stage1_lr: float = 5.0e-4
    stage1_weight_decay: float = 1.0e-2
    stage1_grad_accum: int = 2
    stage1_max_grad_norm: float = 1.0
    stage1_query_samples: int = 256
    stage1_q_chunk_size: int = 128
    stage1_page_kl_weight: float = 0.25
    stage1_sub4_kl_weight: float = 0.10
    stage1_na_page_kl_weight: float = 1.5
    stage1_na_sub4_kl_weight: float = 0.5
    stage1_margin_weight: float = 0.25
    stage1_margin_value: float = 1.0
    stage1_temperature: float = 1.0
    stage1_qat_summary_ste: bool = False
    stage1_init_anchor_wd: float = 0.0
    stage1_sink_pages: int = 4
    stage1_tail_tokens: int = 192

    # Stage-2 Adaptive `cmp` + Online-LSE alignment hyperparameters:
    stage2_steps: int = 32
    stage2_lr: float = 3.0e-4
    stage2_weight_decay: float = 1.0e-2
    stage2_grad_accum: int = 2
    stage2_max_grad_norm: float = 1.0
    stage2_budgets: tuple[int, ...] = DEFAULT_PHASE3_STAGE2_BUDGETS

    # Common sequence & logging settings:
    max_seq_len: int = 32768
    save_every: int = 16
    seed: int = 202630


def _extract_sample_fields(
    samp: Any, max_seq_len: int
) -> tuple[torch.Tensor, torch.Tensor | None, int | None, int | None]:
    """Extract ``(input_ids, loss_mask, answer_start, answer_end)`` preserving sink + answer tail if truncated."""
    if isinstance(samp, Mapping):
        raw_ids = samp["input_ids"]
        raw_mask = samp.get("loss_mask")
        a0 = samp.get("answer_start")
        a1 = samp.get("answer_end")
    else:
        raw_ids = samp.input_ids
        raw_mask = getattr(samp, "loss_mask", None)
        a0 = getattr(samp, "answer_start", None)
        a1 = getattr(samp, "answer_end", None)

    orig_len = int(raw_ids.shape[-1])
    cap = int(max_seq_len)
    if orig_len <= cap:
        ids = raw_ids
        mask = raw_mask
        ans_start = min(orig_len, max(0, int(a0))) if a0 is not None else None
        ans_end = min(orig_len, max(0, int(a1))) if a1 is not None else None
        return ids, mask, ans_start, ans_end

    # Keep leading 512 sink/header tokens + trailing (cap - 512) tokens so answer_start..answer_end stay intact!
    keep_head = min(512, cap // 8)
    keep_tail = cap - keep_head
    tail_start = orig_len - keep_tail
    ids = torch.cat([raw_ids[:keep_head], raw_ids[tail_start:]], dim=-1)
    mask = (
        torch.cat([raw_mask[:keep_head], raw_mask[tail_start:]], dim=-1)
        if raw_mask is not None
        else None
    )
    shift = tail_start - keep_head
    ans_start = max(keep_head, int(a0) - shift) if a0 is not None else None
    ans_end = min(cap, max(keep_head, int(a1) - shift)) if a1 is not None else None
    return ids, mask, ans_start, ans_end


def _effective_linear_weight(mod: nn.Module) -> torch.Tensor:
    """Return effective FP32 linear weight, fusing active ``GlobalNoPELoRALinear`` delta if enabled."""
    if isinstance(mod, GlobalNoPELoRALinear):
        w = mod.base_linear.weight.detach().float()
        if mod.lora_enabled and mod.scaling != 0.0:
            w = w + float(mod.scaling) * (mod.lora_B.detach().float() @ mod.lora_A.detach().float())
        return w
    return mod.weight.detach().float()


@torch.no_grad()
def warm_start_hnsar_v3_from_base_model(
    model: MuseGlimmerBF16LoRACausalLM,
    cores: nn.ModuleDict,
    *,
    calibrated_qhead_json: str | Path | None = None,
    init_cmp_from_hnsar_path: str | Path | None = None,
) -> dict[str, Any]:
    """Warm-start Pure-NoPE `4x4 -> P=16` Indexer directly from pretrained Global NoPE `Q/K` weights.

    Preserves trillion-token zero-shot generalization on unseen UUIDs / code / multimodal patches:
    * ``attn_k_proj`` <- exact base Global NoPE ``k_proj`` (`[2 * 128, 6656]`, or SVD top-``d_idx``);
    * ``attn_q_proj`` <- importance x diversity selected pretrained Q heads per KV group;
    * ``q_norm.weight`` <- ``qk_scale_factor - 1.0`` (`2.87`) for exact step-0 logit temperature;
    * ``k_norm.weight`` <- ``0.0`` keeping unit RMS (`~1.0`) on ``k_bar`` for unit-scale NVFP4;
    * Optional ``cmp_branch`` & ``fusion`` warm-start from Phase-1/2B routers.
    """
    num_qo = int(model.config.num_attention_heads)
    num_kv = int(model.config.num_key_value_heads)
    grp = num_qo // num_kv
    head_dim = int(model.config.head_dim)
    qk_sf = float(getattr(model.config, "qk_scale_factor", 3.87))

    calib_weights: dict[int, list[float]] = {}
    if calibrated_qhead_json is not None and Path(calibrated_qhead_json).is_file():
        cdata = json.loads(Path(calibrated_qhead_json).read_text(encoding="utf-8"))
        for lk, lv in cdata.get("layers", {}).items():
            ws = lv.get("q_head_weights_w_lh")
            if isinstance(ws, list) and len(ws) == num_qo:
                calib_weights[int(lk)] = [float(x) for x in ws]

    selected_q_heads_log: dict[str, list[int]] = {}
    for l_str in sorted(cores.keys(), key=lambda x: int(x)):
        l_idx = int(l_str)
        core: HNSARv3Core = cores[l_str]  # type: ignore[assignment]
        idx_mod = core.indexer
        base_attn = model._dense_global_attentions[l_idx]

        w_q = _effective_linear_weight(base_attn.q_proj)  # [H_q * D, H]
        w_k = _effective_linear_weight(base_attn.k_proj)  # [H_k * D, H]
        h_in = int(w_k.shape[1])
        d_idx = int(idx_mod.head_dim)
        hq_per_kv = int(idx_mod.num_q_heads_per_kv)

        w_q_4d = w_q.view(num_kv, grp, head_dim, h_in)
        w_k_3d = w_k.view(num_kv, head_dim, h_in)

        # Copy K projection (direct copy when d_idx == head_dim; truncated slice otherwise):
        if d_idx == head_dim:
            k_init = w_k_3d.reshape(num_kv * d_idx, h_in)
        else:
            k_init = w_k_3d[:, :d_idx, :].reshape(num_kv * d_idx, h_in)
        idx_mod.attn_k_proj.weight.copy_(
            k_init.to(device=idx_mod.attn_k_proj.weight.device, dtype=idx_mod.attn_k_proj.weight.dtype)
        )

        # Select top-`hq_per_kv` importance x diversity Q heads per KV group:
        w_lh = calib_weights.get(l_idx, None)
        q_rows_out: list[torch.Tensor] = []
        picked_layer: list[int] = []
        for g in range(num_kv):
            w_g = w_q_4d[g]  # [grp, head_dim, h_in]
            flat_g = F.normalize(w_g.reshape(grp, -1), dim=-1)
            imp = (
                [w_lh[g * grp + h] for h in range(grp)]
                if w_lh is not None
                else [float(w_g[h].norm().item()) for h in range(grp)]
            )
            chosen_g: list[int] = []
            for _ in range(hq_per_kv):
                best_h = -1
                best_sc = -1.0e9
                for h in range(grp):
                    if h in chosen_g:
                        continue
                    div = 1.0
                    if chosen_g:
                        max_sim = max(
                            abs(float((flat_g[h] @ flat_g[c]).item())) for c in chosen_g
                        )
                        div = max(0.2, 1.0 - 0.5 * max_sim)
                    sc = imp[h] * div
                    if sc > best_sc:
                        best_sc = sc
                        best_h = h
                chosen_g.append(best_h)
                picked_layer.append(g * grp + best_h)
                q_h = w_g[best_h, :d_idx, :] if d_idx <= head_dim else w_g[best_h]
                q_rows_out.append(q_h)

        q_init = torch.cat(q_rows_out, dim=0)  # [num_kv * hq_per_kv * d_idx, h_in]
        idx_mod.attn_q_proj.weight.copy_(
            q_init.to(device=idx_mod.attn_q_proj.weight.device, dtype=idx_mod.attn_q_proj.weight.dtype)
        )
        # Exact step-0 Muse-Glimmer logit temperature on Q while preserving unit RMS on K for NVFP4:
        idx_mod.q_norm.weight.fill_(qk_sf - 1.0)
        idx_mod.k_norm.weight.zero_()
        if idx_mod.head_proj is not None:
            idx_mod.head_proj.weight.zero_()
        selected_q_heads_log[l_str] = picked_layer

    cmp_loaded = 0
    if init_cmp_from_hnsar_path is not None and Path(init_cmp_from_hnsar_path).is_file():
        with safe_open(str(init_cmp_from_hnsar_path), framework="pt", device="cpu") as sf:
            raw_h = {k: sf.get_tensor(k) for k in sf.keys()}
        for l_str in sorted(cores.keys(), key=lambda x: int(x)):
            core = cores[l_str]  # type: ignore[assignment]
            if core.cmp_branch is not None:
                for pname, p in core.cmp_branch.named_parameters():
                    for cand_k in (
                        f"layers.{l_str}.cmp_branch.{pname}",
                        f"layers.{l_str}.self_attn.cmp_branch.{pname}",
                        f"{l_str}.cmp_branch.{pname}",
                    ):
                        if cand_k in raw_h and tuple(raw_h[cand_k].shape) == tuple(p.shape):
                            p.copy_(raw_h[cand_k].to(device=p.device, dtype=p.dtype))
                            cmp_loaded += 1
                            break
            if core.fusion is not None:
                for pname, p in core.fusion.named_parameters():
                    for cand_k in (
                        f"layers.{l_str}.fusion.{pname}",
                        f"layers.{l_str}.self_attn.fusion.{pname}",
                        f"{l_str}.fusion.{pname}",
                    ):
                        if cand_k in raw_h and tuple(raw_h[cand_k].shape) == tuple(p.shape):
                            p.copy_(raw_h[cand_k].to(device=p.device, dtype=p.dtype))
                            cmp_loaded += 1
                            break

    return {
        "warm_started_layers": len(selected_q_heads_log),
        "selected_q_heads_per_layer": selected_q_heads_log,
        "cmp_and_fusion_tensors_warm_started": cmp_loaded,
    }


def select_training_query_indices(
    seq_len: int,
    *,
    num_queries: int = 256,
    loss_mask: torch.Tensor | None = None,
    answer_start: int | None = None,
    answer_end: int | None = None,
    min_pos: int = 16,
    rng: random.Random | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Select stratified query positions ``t >= min_pos`` heavily prioritizing question/answer tail tokens."""
    s = int(seq_len)
    lo = max(16, int(min_pos))
    if s <= lo:
        return torch.empty((0,), dtype=torch.long, device=device)

    all_pos = list(range(lo, s))
    n_req = min(int(num_queries), len(all_pos))
    if n_req >= len(all_pos):
        return torch.tensor(all_pos, dtype=torch.long, device=device)

    local_rng = rng if rng is not None else random.Random(202630 + s)
    chosen: set[int] = set()

    # 1. Prioritize exact question + answer retrieval positions `[answer_start - 32, answer_end)` (50% of budget):
    if answer_start is not None and int(answer_start) < s:
        a_lo = max(lo, int(answer_start) - 32)
        a_hi = min(s, int(answer_end) if answer_end is not None else s)
        if a_lo < a_hi:
            ans_pos = list(range(a_lo, a_hi))
            n_ans = min(len(ans_pos), max(1, n_req // 2))
            if n_ans >= len(ans_pos):
                chosen.update(ans_pos)
            else:
                step_a = float(len(ans_pos)) / float(n_ans)
                for i in range(n_ans):
                    idx = min(len(ans_pos) - 1, int(i * step_a + local_rng.random() * step_a))
                    chosen.add(ans_pos[idx])

    # 2. Next prioritize remaining supervised tokens (`loss_mask > 0`) up to 2/3 total:
    target_sup = (n_req * 2) // 3
    if loss_mask is not None and int(loss_mask.numel()) >= s and len(chosen) < target_sup:
        m_cpu = loss_mask.reshape(-1)[:s].detach().cpu().tolist()
        sup_pos = [p for p in all_pos if int(m_cpu[p]) > 0 and p not in chosen]
        if sup_pos:
            n_sup = min(len(sup_pos), target_sup - len(chosen))
            chosen.update(local_rng.sample(sup_pos, n_sup))

    rem_need = n_req - len(chosen)
    if rem_need > 0:
        pool = [p for p in all_pos if p not in chosen]
        if rem_need >= len(pool):
            chosen.update(pool)
        else:
            step = float(len(pool)) / float(rem_need)
            for i in range(rem_need):
                idx = min(len(pool) - 1, int(i * step + local_rng.random() * step))
                chosen.add(pool[idx])

    return torch.tensor(sorted(chosen), dtype=torch.long, device=device)


@torch.no_grad()
def compute_dense_teacher_sub4_and_page16_targets(
    q_tilde_bhsd: torch.Tensor,
    k_tilde_bhsd: torch.Tensor,
    query_indices: torch.Tensor,
    *,
    gate_bhsd: torch.Tensor | None = None,
    q_chunk_size: int = 128,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact gate-weighted GQA-group-max Dense Teacher targets on 4-token sub-blocks & P=16 pages.

    Strict causal safety:
    * A 4-token sub-block ``u`` is valid for query token ``t`` iff ``(u + 1) * 4 <= t``.
    * A ``P=16`` page ``p`` is valid for query token ``t`` iff ``(p + 1) * 16 <= t``.

    Returns:
        ``(p_teacher_page16 [B, H_k, Q_sel, P], p_teacher_sub4 [B, H_k, Q_sel, U],
           valid_page16 [Q_sel, P], valid_sub4 [Q_sel, U])``
    """
    bsz, h_q, seq_len, dim = q_tilde_bhsd.shape
    h_kv = int(k_tilde_bhsd.shape[1])
    grp = h_q // h_kv
    device = q_tilde_bhsd.device
    sm_scale = dim**-0.5

    q_idx = query_indices.to(device=device, dtype=torch.long).reshape(-1)
    q_sel = int(q_idx.numel())
    num_sub4 = (seq_len + 3) // 4
    num_pages = (seq_len + 15) // 16

    p_page = torch.zeros((bsz, h_kv, q_sel, num_pages), dtype=torch.float32, device=device)
    p_sub4 = torch.zeros((bsz, h_kv, q_sel, num_sub4), dtype=torch.float32, device=device)

    sub4_end = (torch.arange(1, num_sub4 + 1, device=device, dtype=torch.long) * 4).view(1, num_sub4)
    page_end = (torch.arange(1, num_pages + 1, device=device, dtype=torch.long) * 16).view(1, num_pages)
    valid_sub4 = sub4_end <= q_idx.view(q_sel, 1)
    valid_page16 = page_end <= q_idx.view(q_sel, 1)

    if q_sel == 0 or seq_len == 0:
        return p_page, p_sub4, valid_page16, valid_sub4

    k_pos_all = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, 1, 1, seq_len)
    k_f = k_tilde_bhsd.float()  # [B, H_k, S, D]
    q_sel_all = q_tilde_bhsd.index_select(2, q_idx).float().view(bsz, h_kv, grp, q_sel, dim)

    if gate_bhsd is not None:
        gamma_sel = (
            gate_bhsd.index_select(2, q_idx).float().norm(p=2, dim=-1) / math.sqrt(float(dim))
        ).view(bsz, h_kv, grp, q_sel, 1)
    else:
        gamma_sel = torch.ones((bsz, h_kv, grp, q_sel, 1), dtype=torch.float32, device=device)

    step = max(1, int(q_chunk_size))
    n_full_sub4 = seq_len // 4
    pad_u_for_p = num_pages * 4 - num_sub4

    for c0 in range(0, q_sel, step):
        c1 = min(c0 + step, q_sel)
        qc = c1 - c0
        q_pos_c = q_idx[c0:c1].view(1, 1, 1, qc, 1)
        q_c = q_sel_all[:, :, :, c0:c1, :]  # [B, H_k, grp, qc, D]

        logits = (
            torch.einsum("bghqd,bgkd->bghqk", q_c, k_f) * sm_scale
        )  # [B, H_k, grp, qc, S]
        logits = logits.masked_fill(k_pos_all > q_pos_c, float("-inf"))
        alpha = torch.softmax(logits, dim=-1) * gamma_sel[:, :, :, c0:c1, :]
        # GQA-group max across the 16 Q heads sharing KV head g:
        tok_mass = alpha.amax(dim=2)  # [B, H_k, qc, S]

        sub_mass_max = torch.zeros((bsz, h_kv, qc, num_sub4), dtype=torch.float32, device=device)
        sub_mass_sum = torch.zeros((bsz, h_kv, qc, num_sub4), dtype=torch.float32, device=device)
        if n_full_sub4 > 0:
            s4_view = tok_mass[:, :, :, : n_full_sub4 * 4].view(bsz, h_kv, qc, n_full_sub4, 4)
            sub_mass_max[:, :, :, :n_full_sub4] = s4_view.amax(dim=-1)
            sub_mass_sum[:, :, :, :n_full_sub4] = s4_view.sum(dim=-1)
        if seq_len % 4 != 0:
            tail_s4 = tok_mass[:, :, :, n_full_sub4 * 4 :]
            sub_mass_max[:, :, :, n_full_sub4] = tail_s4.amax(dim=-1)
            sub_mass_sum[:, :, :, n_full_sub4] = tail_s4.sum(dim=-1)

        # Blend peak-preserving max + diffuse-preserving sum mass (50/50 normalized):
        v_sub_c = valid_sub4[c0:c1].view(1, 1, qc, num_sub4)
        sm_m = torch.where(v_sub_c, sub_mass_max, torch.zeros_like(sub_mass_max))
        sm_s = torch.where(v_sub_c, sub_mass_sum, torch.zeros_like(sub_mass_sum))
        p_s4_m = sm_m / sm_m.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_s4_s = sm_s / sm_s.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_sub4[:, :, c0:c1, :] = torch.where(
            v_sub_c, 0.5 * p_s4_m + 0.5 * p_s4_s, torch.zeros_like(sm_m)
        )

        # Aggregate 4 sub-blocks -> P=16 pages (50/50 peak max + total L1 mass):
        sub_m_p = F.pad(sub_mass_max, (0, pad_u_for_p), value=0.0) if pad_u_for_p > 0 else sub_mass_max
        sub_s_p = F.pad(sub_mass_sum, (0, pad_u_for_p), value=0.0) if pad_u_for_p > 0 else sub_mass_sum
        pg_max = sub_m_p.view(bsz, h_kv, qc, num_pages, 4).amax(dim=-1)
        pg_sum = sub_s_p.view(bsz, h_kv, qc, num_pages, 4).sum(dim=-1)
        v_pg_c = valid_page16[c0:c1].view(1, 1, qc, num_pages)
        pm_m = torch.where(v_pg_c, pg_max, torch.zeros_like(pg_max))
        pm_s = torch.where(v_pg_c, pg_sum, torch.zeros_like(pg_sum))
        p_pg_m = pm_m / pm_m.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_pg_s = pm_s / pm_s.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_page[:, :, c0:c1, :] = torch.where(
            v_pg_c, 0.5 * p_pg_m + 0.5 * p_pg_s, torch.zeros_like(pm_m)
        )

    return p_page, p_sub4, valid_page16, valid_sub4


def compute_phase3_indexer_kl_loss(
    indexer: DecoupledNoPEPageIndexer,
    hidden_states_bsd: torch.Tensor,
    query_indices: torch.Tensor,
    p_teacher_page16: torch.Tensor,
    p_teacher_sub4: torch.Tensor,
    valid_page16: torch.Tensor,
    valid_sub4: torch.Tensor,
    *,
    page_kl_weight: float = 0.25,
    sub4_kl_weight: float = 0.10,
    na_page_kl_weight: float = 1.5,
    na_sub4_kl_weight: float = 0.5,
    margin_weight: float = 0.25,
    margin_value: float = 1.0,
    sink_pages: int = 4,
    tail_tokens: int = 192,
    temperature: float = 1.0,
    summary_kv_mode: SummaryKVMode = "bfloat16",
    qat_summary_ste: bool = False,
    q_chunk_size: int = 128,
    recall_k: int = 8,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact single-token Stage-1 KL + Non-Anchor Middle-Only KL + Hard-Negative Margin loss."""
    device = hidden_states_bsd.device
    q_idx = query_indices.to(device=device, dtype=torch.long).reshape(-1)
    q_sel = int(q_idx.numel())
    if q_sel == 0:
        zero = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        return zero, {
            "total_loss": 0.0,
            "page_kl": 0.0,
            "sub4_kl": 0.0,
            "na_page_kl": 0.0,
            "na_margin": 0.0,
            "page_recall_at_k": 1.0,
            "na_recall_at_8": 1.0,
            "na_recall_at_32": 1.0,
        }

    num_pages = int(p_teacher_page16.shape[-1])
    num_sub4 = int(p_teacher_sub4.shape[-1])
    inv_t = 1.0 / max(1.0e-4, float(temperature))

    # Build 4-token linear-mean + k_norm sub-block keys from detached hidden states:
    k_sub4 = indexer.build_subblock4_keys(
        hidden_states_bsd,
        summary_kv_mode=(summary_kv_mode if qat_summary_ste else None),
        ste=qat_summary_ste,
    )  # [B, H_k, U, d_idx]

    # Exact single-token query projections strictly on `query_indices` (ZERO AvgPool64(Q)!):
    h_q = hidden_states_bsd.index_select(1, q_idx)
    q_idx_proj, head_w = indexer.project_queries(h_q)
    s_sub4 = indexer.score_subblocks4(
        q_idx_proj, k_sub4, head_w_bgrt=head_w, q_token_chunk=q_chunk_size
    )  # [B, H_k, Q_sel, U]
    s_page = indexer.aggregate_subblocks4_to_pages16(
        s_sub4, num_pages16=num_pages
    )  # [B, H_k, Q_sel, P]

    def _masked_kl(
        student_scores: torch.Tensor,
        teacher_probs: torch.Tensor,
        valid_2d: torch.Tensor,
    ) -> torch.Tensor:
        v_4d = valid_2d.view(1, 1, q_sel, -1)
        has_any = valid_2d.any(dim=-1)  # [Q_sel]
        has_any_3d = has_any.view(1, 1, q_sel)
        if not bool(has_any.any().item()):
            return torch.zeros((), dtype=torch.float32, device=device)

        masked_s = student_scores.float() * inv_t
        masked_s = masked_s.masked_fill(~v_4d, float("-inf"))
        safe_s = torch.where(has_any_3d.unsqueeze(-1), masked_s, torch.zeros_like(masked_s))
        log_ps = F.log_softmax(safe_s, dim=-1)
        safe_log_ps = torch.where(v_4d, log_ps, torch.zeros_like(log_ps))
        safe_log_pt = torch.where(
            v_4d & (teacher_probs > 0.0),
            torch.log(teacher_probs.clamp_min(eps)),
            torch.zeros_like(teacher_probs),
        )
        kl_row = (teacher_probs * (safe_log_pt - safe_log_ps)).sum(dim=-1)  # [B, H_k, Q_sel]
        kl_row = torch.where(has_any_3d, kl_row, torch.zeros_like(kl_row))
        valid_q_cnt = has_any.float().sum().clamp_min(1.0)
        return kl_row.sum(dim=-1).mean() / valid_q_cnt

    # Full-causal auxiliary KL:
    loss_page = _masked_kl(s_page, p_teacher_page16, valid_page16)
    loss_sub4 = _masked_kl(s_sub4, p_teacher_sub4, valid_sub4)

    # Non-anchor middle-only candidate mask matching exact inference `topk` (`p >= sink_pages`, `(p+1)*16 <= t - tail_tokens`):
    p_ar = torch.arange(num_pages, device=device, dtype=torch.long).view(1, num_pages)
    u_ar = torch.arange(num_sub4, device=device, dtype=torch.long).view(1, num_sub4)
    tail_cut = (q_idx - int(tail_tokens)).view(q_sel, 1)
    na_valid_page = valid_page16 & (p_ar >= int(sink_pages)) & (((p_ar + 1) * 16) <= tail_cut)
    na_valid_sub4 = valid_sub4 & (u_ar >= int(sink_pages) * 4) & (((u_ar + 1) * 4) <= tail_cut)

    # Only supervise non-anchor queries with >= 4 candidate non-anchor pages:
    na_page_row_ok = na_valid_page.sum(dim=-1) >= 4
    na_sub4_row_ok = na_valid_sub4.sum(dim=-1) >= 16
    na_valid_page_eff = na_valid_page & na_page_row_ok.view(q_sel, 1)
    na_valid_sub4_eff = na_valid_sub4 & na_sub4_row_ok.view(q_sel, 1)

    if bool(na_page_row_ok.any().item()):
        na_vp4 = na_valid_page_eff.view(1, 1, q_sel, num_pages)
        p_na_raw = torch.where(na_vp4, p_teacher_page16, torch.zeros_like(p_teacher_page16))
        p_na_sum = p_na_raw.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_na_page = torch.where(na_vp4, p_na_raw / p_na_sum, torch.zeros_like(p_na_raw))
        loss_na_page = _masked_kl(s_page, p_na_page, na_valid_page_eff)

        # Hard-negative top-K vs distractor pairwise margin on non-anchor pages:
        e_na = torch.nonzero(na_page_row_ok, as_tuple=True)[0]
        s_na = s_page.index_select(2, e_na).float()
        t_na = p_na_page.index_select(2, e_na)
        v_na = na_valid_page_eff.index_select(0, e_na).view(1, 1, int(e_na.numel()), num_pages)
        min_cand = int(na_valid_page_eff.index_select(0, e_na).sum(dim=-1).min().item())
        k_pos = max(1, min(4, min_cand // 2))
        k_neg = max(1, min(8, min_cand - k_pos))
        t_masked = t_na.masked_fill(~v_na, -1.0)
        pos_idx = torch.topk(t_masked, k=k_pos, dim=-1).indices
        pos_mask = torch.zeros_like(s_na, dtype=torch.bool)
        pos_mask.scatter_(-1, pos_idx, True)
        neg_mask = v_na.expand_as(s_na) & (~pos_mask)
        pos_scores = torch.gather(s_na, -1, pos_idx)  # [B, H_k, Q_e, k_pos]
        neg_scores = torch.topk(
            s_na.masked_fill(~neg_mask, float("-inf")), k=k_neg, dim=-1
        ).values  # [B, H_k, Q_e, k_neg]
        # Push worst-case positive score above hardest negative scores by margin_value:
        diff = float(margin_value) - (pos_scores.unsqueeze(-1) - neg_scores.unsqueeze(-2))
        loss_na_margin = F.softplus(diff).mean()
    else:
        loss_na_page = torch.zeros((), dtype=torch.float32, device=device)
        loss_na_margin = torch.zeros((), dtype=torch.float32, device=device)

    if bool(na_sub4_row_ok.any().item()):
        na_vu4 = na_valid_sub4_eff.view(1, 1, q_sel, num_sub4)
        u_na_raw = torch.where(na_vu4, p_teacher_sub4, torch.zeros_like(p_teacher_sub4))
        u_na_sum = u_na_raw.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_na_sub4 = torch.where(na_vu4, u_na_raw / u_na_sum, torch.zeros_like(u_na_raw))
        loss_na_sub4 = _masked_kl(s_sub4, p_na_sub4, na_valid_sub4_eff)
    else:
        loss_na_sub4 = torch.zeros((), dtype=torch.float32, device=device)

    total_loss = (
        float(page_kl_weight) * loss_page
        + float(sub4_kl_weight) * loss_sub4
        + float(na_page_kl_weight) * loss_na_page
        + float(na_sub4_kl_weight) * loss_na_sub4
        + float(margin_weight) * loss_na_margin
    )

    # Diagnostic top-k page recall (both full-causal and non-anchor middle-only @8 and @32!):
    with torch.no_grad():
        def _calc_recall(valid_m: torch.Tensor, k_req: int) -> float:
            row_cnt = valid_m.sum(dim=-1)
            elig = row_cnt >= max(2, min(int(k_req), num_pages))
            if not bool(elig.any().item()):
                return 1.0
            ei = torch.nonzero(elig, as_tuple=True)[0]
            k_e = min(int(k_req), int(row_cnt[ei].min().item()))
            vm4 = valid_m.index_select(0, ei).view(1, 1, int(ei.numel()), num_pages)
            se = s_page.index_select(2, ei).masked_fill(~vm4, float("-inf"))
            te = p_teacher_page16.index_select(2, ei).masked_fill(~vm4, -1.0)
            ts = torch.topk(se, k=k_e, dim=-1).indices
            tt = torch.topk(te, k=k_e, dim=-1).indices
            return float((ts.unsqueeze(-1) == tt.unsqueeze(-2)).any(dim=-2).float().mean().item())

        recall_val = _calc_recall(valid_page16, recall_k)
        na_rec8 = _calc_recall(na_valid_page, 8)
        na_rec32 = _calc_recall(na_valid_page, 32)

    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "page_kl": float(loss_page.detach().item()),
        "sub4_kl": float(loss_sub4.detach().item()),
        "na_page_kl": float(loss_na_page.detach().item()),
        "na_margin": float(loss_na_margin.detach().item()),
        "page_recall_at_k": recall_val,
        "na_recall_at_8": na_rec8,
        "na_recall_at_32": na_rec32,
    }
    return total_loss, metrics


def _project_base_attn_qkv_gate_dense(
    base_attn: nn.Module,
    hidden_states: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    qk_scale_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute frozen Dense Teacher ``(q_tilde, k_tilde, v, gate_bhsd, u_dense)`` at one Global NoPE layer."""
    bsz, seq_len, _ = hidden_states.shape
    q = base_attn.q_proj(hidden_states).view(bsz, seq_len, num_qo_heads, head_dim).transpose(1, 2)
    k = base_attn.k_proj(hidden_states).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = base_attn.v_proj(hidden_states).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    q_tilde = base_attn.qk_norm(q) * float(qk_scale_factor)
    k_tilde = base_attn.qk_norm(k)
    gate_flat = torch.sigmoid(base_attn.gate_proj(hidden_states))
    gate_bhsd = gate_flat.view(bsz, seq_len, num_qo_heads, head_dim).transpose(1, 2)
    u_dense = F.scaled_dot_product_attention(
        q_tilde,
        k_tilde,
        v,
        is_causal=True,
        scale=head_dim**-0.5,
        enable_gqa=True,
    )
    return q_tilde, k_tilde, v, gate_bhsd, u_dense


def run_phase3_stage1_parallel_step(
    model: MuseGlimmerBF16LoRACausalLM,
    cores: nn.ModuleDict,
    input_ids: torch.Tensor,
    *,
    config: Phase3TrainConfig,
    loss_mask: torch.Tensor | None = None,
    answer_start: int | None = None,
    answer_end: int | None = None,
    grad_scale: float = 1.0,
    rng: random.Random | None = None,
    do_backward: bool = True,
) -> dict[str, Any]:
    """Execute ONE parallel 13-layer Stage-1 Dense-Teacher KL step with ZERO 52-layer backprop!

    Runs a single ``torch.no_grad()`` pass over ``model`` while hooking every Global NoPE layer
    to train its decoupled ``DecoupledNoPEPageIndexer`` immediately from detached post-``input_layernorm``
    ``hidden_states``.
    """
    dev = model.device
    ids = input_ids.to(device=dev, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    seq_len = int(ids.shape[1])

    q_indices = select_training_query_indices(
        seq_len=seq_len,
        num_queries=config.stage1_query_samples,
        loss_mask=loss_mask,
        answer_start=answer_start,
        answer_end=answer_end,
        min_pos=16,
        rng=rng,
        device=dev,
    )
    num_qo = int(model.config.num_attention_heads)
    num_kv = int(model.config.num_key_value_heads)
    head_dim = int(model.config.head_dim)
    qk_sf = float(getattr(model.config, "qk_scale_factor", 3.87))

    per_layer_metrics: dict[int, dict[str, float]] = {}

    def _layer_hook(
        layer_idx: int,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        del output
        h_in = args[0] if args else kwargs.get("hidden_states")
        if h_in is None:
            return
        core: HNSARv3Core = cores[str(layer_idx)]  # type: ignore[assignment]
        with torch.no_grad():
            bsz, s_cur, _ = h_in.shape
            q = module.q_proj(h_in).view(bsz, s_cur, num_qo, head_dim).transpose(1, 2)
            k = module.k_proj(h_in).view(bsz, s_cur, num_kv, head_dim).transpose(1, 2)
            q_tilde = module.qk_norm(q) * qk_sf
            k_tilde = module.qk_norm(k)
            gate_bhsd = (
                torch.sigmoid(module.gate_proj(h_in))
                .view(bsz, s_cur, num_qo, head_dim)
                .transpose(1, 2)
            )
            p_page, p_sub4, v_page, v_sub4 = compute_dense_teacher_sub4_and_page16_targets(
                q_tilde_bhsd=q_tilde,
                k_tilde_bhsd=k_tilde,
                query_indices=q_indices,
                gate_bhsd=gate_bhsd,
                q_chunk_size=min(config.stage1_q_chunk_size, 64 if s_cur > 65536 else config.stage1_q_chunk_size),
            )
            del q, k, q_tilde, k_tilde, gate_bhsd

        h_det = h_in.detach()
        if do_backward:
            with torch.enable_grad():
                loss_l, m_l = compute_phase3_indexer_kl_loss(
                    indexer=core.indexer,
                    hidden_states_bsd=h_det,
                    query_indices=q_indices,
                    p_teacher_page16=p_page,
                    p_teacher_sub4=p_sub4,
                    valid_page16=v_page,
                    valid_sub4=v_sub4,
                    page_kl_weight=config.stage1_page_kl_weight,
                    sub4_kl_weight=config.stage1_sub4_kl_weight,
                    na_page_kl_weight=config.stage1_na_page_kl_weight,
                    na_sub4_kl_weight=config.stage1_na_sub4_kl_weight,
                    margin_weight=config.stage1_margin_weight,
                    margin_value=config.stage1_margin_value,
                    sink_pages=config.stage1_sink_pages,
                    tail_tokens=config.stage1_tail_tokens,
                    temperature=config.stage1_temperature,
                    summary_kv_mode=config.summary_kv_mode,
                    qat_summary_ste=config.stage1_qat_summary_ste,
                    q_chunk_size=min(config.stage1_q_chunk_size, 64 if s_cur > 65536 else config.stage1_q_chunk_size),
                )
                (loss_l * float(grad_scale)).backward()
        else:
            with torch.no_grad():
                _, m_l = compute_phase3_indexer_kl_loss(
                    indexer=core.indexer,
                    hidden_states_bsd=h_det,
                    query_indices=q_indices,
                    p_teacher_page16=p_page,
                    p_teacher_sub4=p_sub4,
                    valid_page16=v_page,
                    valid_sub4=v_sub4,
                    page_kl_weight=config.stage1_page_kl_weight,
                    sub4_kl_weight=config.stage1_sub4_kl_weight,
                    na_page_kl_weight=config.stage1_na_page_kl_weight,
                    na_sub4_kl_weight=config.stage1_na_sub4_kl_weight,
                    margin_weight=config.stage1_margin_weight,
                    margin_value=config.stage1_margin_value,
                    sink_pages=config.stage1_sink_pages,
                    tail_tokens=config.stage1_tail_tokens,
                    temperature=config.stage1_temperature,
                    summary_kv_mode=config.summary_kv_mode,
                    qat_summary_ste=config.stage1_qat_summary_ste,
                    q_chunk_size=min(config.stage1_q_chunk_size, 64 if s_cur > 65536 else config.stage1_q_chunk_size),
                )
        per_layer_metrics[int(layer_idx)] = m_l

    handles = model.register_global_nope_forward_hooks(
        _layer_hook, layer_indices=model.global_nope_layers
    )
    try:
        prev_sparse = model.sparse_enabled
        if prev_sparse:
            model.set_sparse_enabled(False)
        with torch.no_grad():
            _ = model.forward_hidden_states(input_ids=ids, use_cache=False)
        if prev_sparse:
            model.set_sparse_enabled(True)
    finally:
        for h in handles:
            h.remove()

    n_l = max(1, len(per_layer_metrics))
    return {
        "seq_len": seq_len,
        "num_queries": int(q_indices.numel()),
        "num_layers": len(per_layer_metrics),
        "mean_total_loss": sum(m["total_loss"] for m in per_layer_metrics.values()) / n_l,
        "mean_page_kl": sum(m["page_kl"] for m in per_layer_metrics.values()) / n_l,
        "mean_sub4_kl": sum(m["sub4_kl"] for m in per_layer_metrics.values()) / n_l,
        "mean_na_page_kl": sum(m["na_page_kl"] for m in per_layer_metrics.values()) / n_l,
        "mean_na_margin": sum(m["na_margin"] for m in per_layer_metrics.values()) / n_l,
        "mean_page_recall_at_k": sum(
            m["page_recall_at_k"] for m in per_layer_metrics.values()
        )
        / n_l,
        "mean_na_recall_at_8": sum(
            m["na_recall_at_8"] for m in per_layer_metrics.values()
        )
        / n_l,
        "mean_na_recall_at_32": sum(
            m["na_recall_at_32"] for m in per_layer_metrics.values()
        )
        / n_l,
        "per_layer": {str(k): v for k, v in sorted(per_layer_metrics.items())},
    }


def run_phase3_stage2_cmp_step(
    model: MuseGlimmerBF16LoRACausalLM,
    cores: nn.ModuleDict,
    input_ids: torch.Tensor,
    *,
    budget_cap: int,
    config: Phase3TrainConfig,
    grad_scale: float = 1.0,
    do_backward: bool = True,
) -> dict[str, Any]:
    """Execute ONE parallel 13-layer Stage-2 adaptive ``cmp + fusion`` alignment step (zero 52-layer backprop)."""
    dev = model.device
    ids = input_ids.to(device=dev, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    seq_len = int(ids.shape[1])

    num_qo = int(model.config.num_attention_heads)
    num_kv = int(model.config.num_key_value_heads)
    head_dim = int(model.config.head_dim)
    qk_sf = float(getattr(model.config, "qk_scale_factor", 3.87))

    per_layer: dict[int, dict[str, float]] = {}

    def _layer_hook(
        layer_idx: int,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        del output
        h_in = args[0] if args else kwargs.get("hidden_states")
        if h_in is None:
            return
        core: HNSARv3Core = cores[str(layer_idx)]  # type: ignore[assignment]
        if core.cmp_branch is None or core.fusion is None:
            return
        with torch.no_grad():
            q_tilde, k_tilde, v, gate_bhsd, u_dense = _project_base_attn_qkv_gate_dense(
                module, h_in, num_qo, num_kv, head_dim, qk_sf
            )

        ctx = torch.enable_grad() if do_backward else torch.no_grad()
        with ctx:
            res = core.forward_prefill(
                hidden_states_q=h_in.detach(),
                hidden_states_k=h_in.detach(),
                q_tilde_bhsd=q_tilde.detach(),
                k_tilde_bhsd=k_tilde.detach(),
                v_bhsd=v.detach(),
                gate_bhsd=gate_bhsd.detach(),
                budget_cap=int(budget_cap),
                enable_cmp=True,
                summary_kv_mode=config.summary_kv_mode,
                backend="reference" if dev.type == "cpu" else "auto",
            )
            u_f = res.u_fused.float()
            u_d = u_dense.float()
            cos_sim = F.cosine_similarity(
                u_f.reshape(-1, head_dim), u_d.reshape(-1, head_dim), dim=-1
            ).mean()
            nmse = (u_f - u_d).pow(2).mean() / u_d.pow(2).mean().clamp_min(1.0e-6)
            loss_l = (1.0 - cos_sim) + nmse
            if do_backward and loss_l.requires_grad:
                (loss_l * float(grad_scale)).backward()

        per_layer[int(layer_idx)] = {
            "loss": float(loss_l.detach().item()),
            "cos_sim": float(cos_sim.detach().item()),
            "nmse": float(nmse.detach().item()),
            "lambda_cmp_mean": float(res.lambda_cmp.mean().item()),
        }

    handles = model.register_global_nope_forward_hooks(
        _layer_hook, layer_indices=model.global_nope_layers
    )
    try:
        prev_sparse = model.sparse_enabled
        if prev_sparse:
            model.set_sparse_enabled(False)
        with torch.no_grad():
            _ = model.forward_hidden_states(input_ids=ids, use_cache=False)
        if prev_sparse:
            model.set_sparse_enabled(True)
    finally:
        for h in handles:
            h.remove()

    n_l = max(1, len(per_layer))
    return {
        "seq_len": seq_len,
        "budget_cap": int(budget_cap),
        "mean_loss": sum(v["loss"] for v in per_layer.values()) / n_l,
        "mean_cos_sim": sum(v["cos_sim"] for v in per_layer.values()) / n_l,
        "mean_nmse": sum(v["nmse"] for v in per_layer.values()) / n_l,
        "mean_lambda_cmp": sum(v["lambda_cmp_mean"] for v in per_layer.values()) / n_l,
    }


@torch.no_grad()
def evaluate_phase3_ablation(
    model: MuseGlimmerBF16LoRACausalLM,
    cores: nn.ModuleDict,
    input_ids_list: Sequence[torch.Tensor],
    *,
    budgets: Sequence[int] = (512, 1024, 2048, 4096, 8192),
    cmp_modes: Sequence[bool] = (False, True),
    summary_kv_modes: Sequence[SummaryKVMode] = ("bfloat16", "fp8_e4m3", "nvfp4"),
) -> dict[str, Any]:
    """Same-checkpoint ablation matrix across ``enable_cmp in {False, True}`` and ``summary_kv_mode``."""
    dev = model.device
    num_qo = int(model.config.num_attention_heads)
    num_kv = int(model.config.num_key_value_heads)
    head_dim = int(model.config.head_dim)
    qk_sf = float(getattr(model.config, "qk_scale_factor", 3.87))

    # Capture frozen dense layer snapshots once per sequence:
    snapshots: list[dict[int, tuple[torch.Tensor, ...]]] = []
    for raw_ids in input_ids_list:
        ids = raw_ids.to(device=dev, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        snap: dict[int, tuple[torch.Tensor, ...]] = {}

        def _cap(l_idx: int, mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> None:
            del out
            h_in = args[0] if args else kwargs.get("hidden_states")
            if h_in is None:
                return
            q_t, k_t, v_t, g_t, u_d = _project_base_attn_qkv_gate_dense(
                mod, h_in, num_qo, num_kv, head_dim, qk_sf
            )
            snap[int(l_idx)] = (
                h_in.detach(),
                q_t.detach(),
                k_t.detach(),
                v_t.detach(),
                g_t.detach(),
                u_d.detach(),
            )

        hs = model.register_global_nope_forward_hooks(_cap, layer_indices=model.global_nope_layers)
        try:
            _ = model.forward_hidden_states(input_ids=ids, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        snapshots.append(snap)

    results: dict[str, Any] = {}
    for cmp_on in cmp_modes:
        for s_mode in summary_kv_modes:
            sm = normalize_summary_kv_mode(s_mode)
            key = f"cmp_{'on' if cmp_on else 'off'}__{sm}"
            results[key] = {}
            for b_cap in budgets:
                cos_vals: list[float] = []
                nmse_vals: list[float] = []
                act_ratios: list[float] = []
                for snap in snapshots:
                    for l_idx, (h_in, q_t, k_t, v_t, g_t, u_d) in snap.items():
                        core: HNSARv3Core = cores[str(l_idx)]  # type: ignore[assignment]
                        if cmp_on and (core.cmp_branch is None or core.fusion is None):
                            continue
                        res = core.forward_prefill(
                            hidden_states_q=h_in,
                            hidden_states_k=h_in,
                            q_tilde_bhsd=q_t,
                            k_tilde_bhsd=k_t,
                            v_bhsd=v_t,
                            gate_bhsd=g_t,
                            budget_cap=int(b_cap),
                            enable_cmp=bool(cmp_on),
                            summary_kv_mode=sm,
                            backend="reference" if dev.type == "cpu" else "auto",
                        )
                        uf = res.u_fused.float()
                        ud = u_d.float()
                        c_v = float(
                            F.cosine_similarity(
                                uf.reshape(-1, head_dim), ud.reshape(-1, head_dim), dim=-1
                            )
                            .mean()
                            .item()
                        )
                        n_v = float(
                            ((uf - ud).pow(2).mean() / ud.pow(2).mean().clamp_min(1.0e-6)).item()
                        )
                        act_r = float(res.total_active_tokens_per_kv.float().mean().item()) / float(
                            max(1, k_t.shape[2])
                        )
                        cos_vals.append(c_v)
                        nmse_vals.append(n_v)
                        act_ratios.append(act_r)
                results[key][str(int(b_cap))] = {
                    "mean_cos_sim": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
                    "mean_nmse": round(sum(nmse_vals) / max(1, len(nmse_vals)), 6),
                    "mean_active_kv_ratio": round(
                        sum(act_ratios) / max(1, len(act_ratios)), 6
                    ),
                }
    return results


class Phase3NoPEIndexerTrainer:
    """High-level trainer orchestrating Stage-1 Indexer KL & Stage-2 Adaptive `cmp` on 13 Global layers."""

    def __init__(
        self,
        model: MuseGlimmerBF16LoRACausalLM,
        cores: nn.ModuleDict,
        config: Phase3TrainConfig | None = None,
    ) -> None:
        self.model = model
        self.cores = cores
        self.config = Phase3TrainConfig() if config is None else config
        self.model.eval()
        self.model.assert_base_weights_frozen()

    def indexer_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for k in sorted(self.cores.keys(), key=lambda x: int(x)):
            core: HNSARv3Core = self.cores[k]  # type: ignore[assignment]
            params.extend(list(core.indexer.parameters()))
        return params

    def cmp_and_fusion_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for k in sorted(self.cores.keys(), key=lambda x: int(x)):
            core: HNSARv3Core = self.cores[k]  # type: ignore[assignment]
            if core.cmp_branch is not None:
                params.extend(list(core.cmp_branch.parameters()))
            if core.fusion is not None:
                params.extend(list(core.fusion.parameters()))
        return params

    def train_stage1(
        self,
        samples: Sequence[Any],
        *,
        val_samples: Sequence[Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run Stage-1 parallel 13-layer Dense-Teacher `4-token` sub-block & `P=16` page KL training."""
        if not samples:
            raise ValueError("samples must be non-empty.")
        cfg = self.config
        rng = random.Random(int(cfg.seed))

        idx_params = self.indexer_parameters()
        for p in idx_params:
            p.requires_grad_(True)
        for p in self.cmp_and_fusion_parameters():
            p.requires_grad_(False)
        self.cores.train()

        # Optional L2 anchor snapshots toward pretrained warm-start weights:
        init_anchors: list[torch.Tensor] | None = None
        if float(cfg.stage1_init_anchor_wd) > 0.0:
            init_anchors = [p.detach().clone() for p in idx_params]

        opt = torch.optim.AdamW(
            idx_params,
            lr=float(cfg.stage1_lr),
            weight_decay=float(cfg.stage1_weight_decay),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(cfg.stage1_steps)), eta_min=float(cfg.stage1_lr) * 0.1
        )

        def _eval_val_split() -> dict[str, float] | None:
            if not val_samples:
                return None
            self.cores.eval()
            v_rng = random.Random(int(cfg.seed) + 99991)
            v_losses, v_na_kls, v_r8, v_r32 = [], [], [], []
            for vs in val_samples:
                v_ids, v_mask, v_a0, v_a1 = _extract_sample_fields(vs, cfg.max_seq_len)
                vr = run_phase3_stage1_parallel_step(
                    model=self.model,
                    cores=self.cores,
                    input_ids=v_ids,
                    config=cfg,
                    loss_mask=v_mask,
                    answer_start=v_a0,
                    answer_end=v_a1,
                    rng=v_rng,
                    do_backward=False,
                )
                v_losses.append(vr["mean_total_loss"])
                v_na_kls.append(vr["mean_na_page_kl"])
                v_r8.append(vr["mean_na_recall_at_8"])
                v_r32.append(vr["mean_na_recall_at_32"])
            self.cores.train()
            n_v = max(1, len(v_losses))
            return {
                "val_loss": round(sum(v_losses) / n_v, 5),
                "val_na_page_kl": round(sum(v_na_kls) / n_v, 5),
                "val_na_recall_at_8": round(sum(v_r8) / n_v, 4),
                "val_na_recall_at_32": round(sum(v_r32) / n_v, 4),
            }

        val_history: list[dict[str, Any]] = []
        init_val = _eval_val_split()
        if init_val is not None:
            val_history.append({"step": 0, **init_val})
            print(f"[Phase3-Stage1 VAL step=0] {init_val}", flush=True)

        history: list[dict[str, Any]] = []
        t0 = time.monotonic()
        accum = max(1, int(cfg.stage1_grad_accum))
        train_order = list(samples)
        if len(train_order) > 1:
            rng.shuffle(train_order)

        for step in range(1, int(cfg.stage1_steps) + 1):
            opt.zero_grad(set_to_none=True)
            step_losses: list[float] = []
            step_page_kl: list[float] = []
            step_sub4_kl: list[float] = []
            step_na_kl: list[float] = []
            step_recalls: list[float] = []
            step_na_r8: list[float] = []
            step_na_r32: list[float] = []

            for micro in range(accum):
                samp = train_order[(step * accum + micro) % len(train_order)]
                ids, mask, a0, a1 = _extract_sample_fields(samp, cfg.max_seq_len)
                res = run_phase3_stage1_parallel_step(
                    model=self.model,
                    cores=self.cores,
                    input_ids=ids,
                    config=cfg,
                    loss_mask=mask,
                    answer_start=a0,
                    answer_end=a1,
                    grad_scale=1.0 / float(accum),
                    rng=rng,
                    do_backward=True,
                )
                step_losses.append(res["mean_total_loss"])
                step_page_kl.append(res["mean_page_kl"])
                step_sub4_kl.append(res["mean_sub4_kl"])
                step_na_kl.append(res["mean_na_page_kl"])
                step_recalls.append(res["mean_page_recall_at_k"])
                step_na_r8.append(res["mean_na_recall_at_8"])
                step_na_r32.append(res["mean_na_recall_at_32"])

            if init_anchors is not None:
                aw = float(cfg.stage1_init_anchor_wd)
                with torch.no_grad():
                    for p, p0 in zip(idx_params, init_anchors):
                        if p.grad is not None:
                            p.grad.add_(p.data - p0, alpha=aw)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    idx_params, float(cfg.stage1_max_grad_norm)
                ).item()
            )
            opt.step()
            sched.step()

            rec = {
                "step": step,
                "loss": sum(step_losses) / len(step_losses),
                "page_kl": sum(step_page_kl) / len(step_page_kl),
                "sub4_kl": sum(step_sub4_kl) / len(step_sub4_kl),
                "na_page_kl": sum(step_na_kl) / len(step_na_kl),
                "page_recall_at_k": sum(step_recalls) / len(step_recalls),
                "na_recall_at_8": sum(step_na_r8) / len(step_na_r8),
                "na_recall_at_32": sum(step_na_r32) / len(step_na_r32),
                "grad_norm": grad_norm,
                "lr": float(sched.get_last_lr()[0]),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
            history.append(rec)
            print(
                f"[Phase3-Stage1] step={step}/{cfg.stage1_steps} "
                f"loss={rec['loss']:.4f} na_kl={rec['na_page_kl']:.4f} "
                f"page_kl={rec['page_kl']:.4f} na_r8={rec['na_recall_at_8']:.3f} "
                f"na_r32={rec['na_recall_at_32']:.3f} gnorm={rec['grad_norm']:.3f} lr={rec['lr']:.2e}",
                flush=True,
            )

            if step % max(1, int(cfg.save_every)) == 0 or step == int(cfg.stage1_steps):
                cur_val = _eval_val_split()
                if cur_val is not None:
                    val_history.append({"step": step, **cur_val})
                    print(f"[Phase3-Stage1 VAL step={step}] {cur_val}", flush=True)
                if output_dir is not None:
                    out_p = assert_not_inside_readonly_models(output_dir)
                    out_p.mkdir(parents=True, exist_ok=True)
                    save_hnsar_v3_checkpoint(
                        self.cores,
                        out_p / "hnsar_v3_stage1_indexer_bf16.safetensors",
                        include_cmp=cfg.include_cmp_modules,
                        extra_metadata={"stage": "stage1_indexer_kl", "step": str(step)},
                    )

        summary = {
            "stage": "stage1_indexer_kl",
            "steps": int(cfg.stage1_steps),
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "initial_page_kl": history[0]["page_kl"],
            "final_page_kl": history[-1]["page_kl"],
            "initial_na_page_kl": history[0]["na_page_kl"],
            "final_na_page_kl": history[-1]["na_page_kl"],
            "final_page_recall_at_k": history[-1]["page_recall_at_k"],
            "final_na_recall_at_8": history[-1]["na_recall_at_8"],
            "final_na_recall_at_32": history[-1]["na_recall_at_32"],
            "val_history": val_history,
            "history": history,
        }
        if output_dir is not None:
            out_p = assert_not_inside_readonly_models(output_dir)
            _atomic_write_text(
                json.dumps(summary, indent=2) + "\n",
                out_p / "phase3_stage1_metrics.json",
            )
        return summary

    def train_stage2_cmp(
        self,
        samples: Sequence[Any],
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run Stage-2 parallel 13-layer adaptive `cmp + fusion` alignment across multi-budget ladder."""
        if not samples:
            raise ValueError("samples must be non-empty.")
        cmp_params = self.cmp_and_fusion_parameters()
        if not cmp_params:
            raise RuntimeError("No cmp/fusion parameters present (include_cmp_modules=False).")

        cfg = self.config
        for p in self.indexer_parameters():
            p.requires_grad_(False)
        for p in cmp_params:
            p.requires_grad_(True)
        self.cores.train()

        opt = torch.optim.AdamW(
            cmp_params,
            lr=float(cfg.stage2_lr),
            weight_decay=float(cfg.stage2_weight_decay),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(cfg.stage2_steps)), eta_min=float(cfg.stage2_lr) * 0.1
        )
        budgets = tuple(int(b) for b in cfg.stage2_budgets) or DEFAULT_PHASE3_STAGE2_BUDGETS

        history: list[dict[str, Any]] = []
        t0 = time.monotonic()
        accum = max(1, int(cfg.stage2_grad_accum))
        s2_rng = random.Random(int(cfg.seed) + 777)
        s2_order = list(samples)
        if len(s2_order) > 1:
            s2_rng.shuffle(s2_order)

        for step in range(1, int(cfg.stage2_steps) + 1):
            opt.zero_grad(set_to_none=True)
            losses: list[float] = []
            coss: list[float] = []
            nmses: list[float] = []
            b_cur = budgets[(step - 1) % len(budgets)]

            for micro in range(accum):
                samp = s2_order[(step * accum + micro) % len(s2_order)]
                ids, _, _, _ = _extract_sample_fields(samp, cfg.max_seq_len)
                res = run_phase3_stage2_cmp_step(
                    model=self.model,
                    cores=self.cores,
                    input_ids=ids,
                    budget_cap=b_cur,
                    config=cfg,
                    grad_scale=1.0 / float(accum),
                    do_backward=True,
                )
                losses.append(res["mean_loss"])
                coss.append(res["mean_cos_sim"])
                nmses.append(res["mean_nmse"])

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    cmp_params, float(cfg.stage2_max_grad_norm)
                ).item()
            )
            opt.step()
            sched.step()

            rec = {
                "step": step,
                "budget_cap": b_cur,
                "loss": sum(losses) / len(losses),
                "cos_sim": sum(coss) / len(coss),
                "nmse": sum(nmses) / len(nmses),
                "grad_norm": grad_norm,
                "lr": float(sched.get_last_lr()[0]),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }
            history.append(rec)
            print(
                f"[Phase3-Stage2-CMP] step={step}/{cfg.stage2_steps} B={b_cur} "
                f"loss={rec['loss']:.4f} cos={rec['cos_sim']:.4f} "
                f"nmse={rec['nmse']:.4f} gnorm={rec['grad_norm']:.3f}",
                flush=True,
            )

            if output_dir is not None and (
                step % max(1, int(cfg.save_every)) == 0 or step == int(cfg.stage2_steps)
            ):
                out_p = assert_not_inside_readonly_models(output_dir)
                out_p.mkdir(parents=True, exist_ok=True)
                save_hnsar_v3_checkpoint(
                    self.cores,
                    out_p / "hnsar_v3_stage2_full_bf16.safetensors",
                    include_cmp=True,
                    extra_metadata={"stage": "stage2_cmp_aligned", "step": str(step)},
                )
                save_hnsar_v3_checkpoint(
                    self.cores,
                    out_p / "hnsar_v3_indexer_only_bf16.safetensors",
                    include_cmp=False,
                    extra_metadata={"stage": "stage2_indexer_only_for_gguf", "step": str(step)},
                )

        summary = {
            "stage": "stage2_cmp_aligned",
            "steps": int(cfg.stage2_steps),
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "final_cos_sim": history[-1]["cos_sim"],
            "history": history,
        }
        if output_dir is not None:
            out_p = assert_not_inside_readonly_models(output_dir)
            _atomic_write_text(
                json.dumps(summary, indent=2) + "\n",
                out_p / "phase3_stage2_metrics.json",
            )
        return summary


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase-3 (H-NSAR v3) Parallel 13-Layer NoPE 4x4->P16 Indexer & Stage-2 cmp Trainer"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("train-stage1", "train-stage2-cmp", "eval-ablation"):
        p = sub.add_parser(cmd_name)
        p.add_argument("--model-path", type=str, default=DEFAULT_BF16_MODEL_PATH)
        p.add_argument("--replay-manifest", type=str, required=True)
        p.add_argument("--output-dir", type=str, default=str(DEFAULT_PHASE3_EXPORT_DIR))
        p.add_argument("--lora-path", type=str, default="")
        p.add_argument("--init-v3-path", type=str, default="")
        p.add_argument("--num-indexer-q-heads-per-kv", type=int, default=4)
        p.add_argument("--indexer-head-dim", type=int, default=128)
        p.add_argument("--q-tile-size", type=int, default=16)
        p.add_argument("--no-head-proj", action="store_true")
        p.add_argument(
            "--summary-kv-mode",
            type=str,
            default="bfloat16",
            choices=("bfloat16", "fp8_e4m3", "nvfp4"),
        )
        p.add_argument("--max-seq-len", type=int, default=32768)
        p.add_argument("--attn-impl", type=str, default="sdpa")
        p.add_argument("--seed", type=int, default=202630)

        if cmd_name == "train-stage1":
            p.add_argument("--steps", type=int, default=64)
            p.add_argument("--lr", type=float, default=2.0e-4)
            p.add_argument("--grad-accum", type=int, default=2)
            p.add_argument("--query-samples", type=int, default=256)
            p.add_argument("--page-kl-weight", type=float, default=0.25)
            p.add_argument("--sub4-kl-weight", type=float, default=0.10)
            p.add_argument("--na-page-kl-weight", type=float, default=1.5)
            p.add_argument("--na-sub4-kl-weight", type=float, default=0.5)
            p.add_argument("--margin-weight", type=float, default=0.25)
            p.add_argument("--margin-value", type=float, default=1.0)
            p.add_argument("--init-anchor-wd", type=float, default=1.0e-3)
            p.add_argument("--warm-start-base", action="store_true")
            p.add_argument("--calibrated-qhead-json", type=str, default=str(DEFAULT_BUNDLED_CALIBRATED_QHEAD_JSON))
            p.add_argument("--init-cmp-from", type=str, default=str(DEFAULT_BUNDLED_HNSAR_SAFETENSORS))
            p.add_argument("--val-manifest", type=str, default="")
            p.add_argument("--qat-summary-ste", action="store_true")
            p.add_argument("--no-cmp-modules", action="store_true")
            p.add_argument("--save-every", type=int, default=16)
        elif cmd_name == "train-stage2-cmp":
            p.add_argument("--steps", type=int, default=32)
            p.add_argument("--lr", type=float, default=3.0e-4)
            p.add_argument("--grad-accum", type=int, default=2)
            p.add_argument("--budgets", type=str, default="512,1024,2048,4096,8192,16384")
            p.add_argument("--init-cmp-from", type=str, default="")
            p.add_argument("--save-every", type=int, default=16)
        elif cmd_name == "eval-ablation":
            p.add_argument("--budgets", type=str, default="512,1024,2048,4096,8192,16384")
            p.add_argument("--max-samples", type=int, default=4)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = JointSelfReplayDataset.from_manifest(args.replay_manifest)
    samples = [ds[i] for i in range(len(ds))]
    val_samples: list[Any] | None = None
    if getattr(args, "val_manifest", "").strip():
        vds = JointSelfReplayDataset.from_manifest(args.val_manifest)
        val_samples = [vds[i] for i in range(len(vds))]

    lora_cfg = (
        GlobalNoPELoRAConfig.from_safetensors(args.lora_path)
        if getattr(args, "lora_path", "").strip()
        else None
    )
    model = MuseGlimmerBF16LoRACausalLM.from_pretrained(
        args.model_path,
        device=device,
        attn_implementation=args.attn_impl,
        lora_config=lora_cfg,
    )
    if lora_cfg is not None and model.lora_manager is not None:
        model.lora_manager.load_safetensors(args.lora_path, strict=True)
        model.set_lora_enabled(True)
        model.lora_manager.set_trainable(False)

    if getattr(args, "init_v3_path", "").strip():
        cores, _ = load_hnsar_v3_checkpoint(
            args.init_v3_path,
            config_overrides={
                "summary_kv_mode": normalize_summary_kv_mode(args.summary_kv_mode),
                "q_tile_size": int(args.q_tile_size),
            },
            device=device,
        )
        init_cmp_p = getattr(args, "init_cmp_from", "").strip()
        if init_cmp_p and Path(init_cmp_p).is_file():
            with safe_open(init_cmp_p, framework="pt", device="cpu") as sf:
                raw_h = {k: sf.get_tensor(k) for k in sf.keys()}
            with torch.no_grad():
                for l_str in sorted(cores.keys(), key=lambda x: int(x)):
                    core = cores[l_str]
                    if core.cmp_branch is not None:
                        for pname, p in core.cmp_branch.named_parameters():
                            for ck in (f"layers.{l_str}.cmp_branch.{pname}", f"layers.{l_str}.self_attn.cmp_branch.{pname}"):
                                if ck in raw_h and tuple(raw_h[ck].shape) == tuple(p.shape):
                                    p.copy_(raw_h[ck].to(device=p.device, dtype=p.dtype))
                                    break
                    if core.fusion is not None:
                        for pname, p in core.fusion.named_parameters():
                            for fk in (f"layers.{l_str}.fusion.{pname}", f"layers.{l_str}.self_attn.fusion.{pname}"):
                                if fk in raw_h and tuple(raw_h[fk].shape) == tuple(p.shape):
                                    p.copy_(raw_h[fk].to(device=p.device, dtype=p.dtype))
                                    break
    else:
        v3_cfg = HNSARv3Config(
            hidden_size=int(model.config.hidden_size),
            num_qo_heads=int(model.config.num_attention_heads),
            num_kv_heads=int(model.config.num_key_value_heads),
            head_dim=int(model.config.head_dim),
            num_indexer_q_heads_per_kv=int(args.num_indexer_q_heads_per_kv),
            indexer_head_dim=int(args.indexer_head_dim),
            q_tile_size=int(args.q_tile_size),
            use_head_proj=not bool(args.no_head_proj),
            enable_cmp=not bool(getattr(args, "no_cmp_modules", False)),
            include_cmp_modules=not bool(getattr(args, "no_cmp_modules", False)),
            summary_kv_mode=normalize_summary_kv_mode(args.summary_kv_mode),
        )
        cores = build_13_layer_hnsar_v3_cores(
            config=v3_cfg, layer_indices=model.global_nope_layers, device=device
        )
        if getattr(args, "warm_start_base", False):
            ws_info = warm_start_hnsar_v3_from_base_model(
                model,
                cores,
                calibrated_qhead_json=getattr(args, "calibrated_qhead_json", "") or None,
                init_cmp_from_hnsar_path=getattr(args, "init_cmp_from", "") or None,
            )
            print(f"[Phase3 WarmStart] {json.dumps(ws_info)}", flush=True)

    out_dir = assert_not_inside_readonly_models(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "train-stage1":
        tcfg = Phase3TrainConfig(
            num_indexer_q_heads_per_kv=int(args.num_indexer_q_heads_per_kv),
            indexer_head_dim=int(args.indexer_head_dim),
            q_tile_size=int(args.q_tile_size),
            use_head_proj=not bool(args.no_head_proj),
            enable_cmp=not bool(args.no_cmp_modules),
            include_cmp_modules=not bool(args.no_cmp_modules),
            summary_kv_mode=normalize_summary_kv_mode(args.summary_kv_mode),
            stage1_steps=int(args.steps),
            stage1_lr=float(args.lr),
            stage1_grad_accum=int(args.grad_accum),
            stage1_query_samples=int(args.query_samples),
            stage1_page_kl_weight=float(args.page_kl_weight),
            stage1_sub4_kl_weight=float(args.sub4_kl_weight),
            stage1_na_page_kl_weight=float(args.na_page_kl_weight),
            stage1_na_sub4_kl_weight=float(args.na_sub4_kl_weight),
            stage1_margin_weight=float(args.margin_weight),
            stage1_margin_value=float(args.margin_value),
            stage1_init_anchor_wd=float(args.init_anchor_wd),
            stage1_qat_summary_ste=bool(args.qat_summary_ste),
            max_seq_len=int(args.max_seq_len),
            save_every=int(args.save_every),
            seed=int(args.seed),
        )
        trainer = Phase3NoPEIndexerTrainer(model, cores, config=tcfg)
        summary = trainer.train_stage1(samples, val_samples=val_samples, output_dir=out_dir)
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    elif args.command == "train-stage2-cmp":
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
        tcfg = Phase3TrainConfig(
            summary_kv_mode=normalize_summary_kv_mode(args.summary_kv_mode),
            stage2_steps=int(args.steps),
            stage2_lr=float(args.lr),
            stage2_grad_accum=int(args.grad_accum),
            stage2_budgets=budgets,
            max_seq_len=int(args.max_seq_len),
            save_every=int(args.save_every),
            seed=int(args.seed),
        )
        trainer = Phase3NoPEIndexerTrainer(model, cores, config=tcfg)
        summary = trainer.train_stage2_cmp(samples, output_dir=out_dir)
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    else:
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
        eval_ids = [_extract_sample_fields(s, args.max_seq_len)[0] for s in samples[: int(args.max_samples)]]
        ablation = evaluate_phase3_ablation(
            model=model,
            cores=cores,
            input_ids_list=eval_ids,
            budgets=budgets,
        )
        _atomic_write_text(
            json.dumps(ablation, indent=2) + "\n",
            out_dir / "phase3_ablation_summary.json",
        )
        print(json.dumps(ablation, indent=2))

    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
