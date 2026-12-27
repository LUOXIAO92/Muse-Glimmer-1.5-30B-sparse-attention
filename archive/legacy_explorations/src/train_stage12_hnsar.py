"""Stage 1 (GQA Block-64 KL) & Stage 2 (Layerwise Residual Alignment + Fusion Ablation) for H-NSAR.

Trains Tier-2 ``H-NSAR`` (`6,287,840` trainable parameters across the 13 Global NoPE layers
``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]``) strictly on Task 6's self-replay
``train`` split (zero external datasets, zero held-out ``eval/`` shard access):

1. **Seeding from Task 7 Calibration**:
   - Seeds per-Q-head retrieval vote weights ``w_{l,h}`` and conservative initial remainder
     offsets ``delta_{l,h}`` from ``configs/calibrated_qhead_weights.json``.

2. **Stage 1 — 13-Layer GQA Block-64 Attention KL Warmup**:
   - Streams stratified self-replay trajectories across all 4 families through frozen
     ``MuseGlimmerNVFP4CausalLM`` (`4,096`-token chunked ``DynamicCache`` prefill, `< 18.5 GiB`
     peak VRAM, `0` NVFP4 backbone backward) and trains ``SeerAttentionRAttnGate``
     (``W_Q^g, W_K^g, log_q_head_weights``) via gate-weighted teacher block-max attention KL ``L_S1``.
   - Saves persistent checkpoint ``stage1_hnsar_routers.pt`` to ``shared_cache/checkpoints/``.

3. **Stage 2 — Layerwise Residual-Update Alignment & Controlled Fusion Ablation**:
   - Freezes ``AttnGate`` at Stage-1 weights so ``slc`` selects identical blocks/pages for both
     fusion modes, then trains ``HNSARCoarseCompressionBranch`` (`cmp`: InfLLM-v2 mean-pool
     warm-start + ``E_intra_K/V`` + DMA V-salience + zero-init residual SiLU MLP) and
     ``HNSARBranchFusion`` across mixed sparse budgets ``[16384, 8192, 4096, 2048]`` supervising
     both post-``o_proj`` ``y_t`` and ``post_attention_layernorm`` ``Delta_h_t``.
   - Runs a strictly controlled ablation under identical sequences, budgets, and optimizer steps
     comparing ``fusion_mode="online_lse"`` (Convex Online-LSE Partition Merge with ``log(n_rem)``
     zero double-counting) vs ``fusion_mode="nsa_sigmoid"`` (standard NSA independent sigmoid gates).
   - Saves persistent checkpoints ``stage2_online_lse_routers.pt`` and
     ``stage2_nsa_sigmoid_routers.pt`` to ``shared_cache/checkpoints/``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..runtime.env import (
    DEFAULT_BUNDLED_HNSAR_MANIFEST,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    DEFAULT_NVFP4_CHECKPOINT,
    DEFAULT_SPARSE_CACHE_DIR,
    GLOBAL_NOPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from ..attention.hnsar_attention import (
    EXPECTED_ATTNGATE_PARAMS_13_LAYERS,
    EXPECTED_CMP_PARAMS_13_LAYERS,
    EXPECTED_FUSION_PARAMS_13_LAYERS,
    EXPECTED_TOTAL_PARAMS_13_LAYERS,
    FusionMode,
    HNSARConfig,
    HNSARCore,
    build_13_layer_hnsar_cores,
    compute_hnsar_budget_plan,
    count_trainable_parameters,
    seed_hnsar_cores_from_calibrated_json,
)
from ..replay import DEFAULT_MANIFEST_PATH, SelfReplayShardDataset, compute_file_sha256
from ..runtime.nvfp4_model import MuseGlimmerNVFP4CausalLM

DEFAULT_PERSISTENT_CHECKPOINT_DIR = DEFAULT_SPARSE_CACHE_DIR / "checkpoints"
DEFAULT_CALIBRATED_QHEAD_JSON = Path("configs/calibrated_qhead_weights.json")


def stage2_residual_alignment_loss(
    y_pred: torch.Tensor,
    delta_h_pred: torch.Tensor,
    y_target: torch.Tensor,
    delta_h_target: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Stage-2 layerwise post-``o_proj`` & ``post_attention_layernorm`` loss.

    Formula (Section 5.1 of ``reports/t3_synthesis_and_design_decision.md``):
    ``nmse(Delta_h) + 0.5 * (1 - cos(Delta_h)) + 0.25 * nmse(y_t)``.
    """
    yf = y_pred.float()
    dhf = delta_h_pred.float()
    yt = y_target.float()
    dht = delta_h_target.float()

    nmse_dh = (dhf - dht).pow(2).sum(dim=-1) / (dht.pow(2).sum(dim=-1) + eps)
    cos_dh = F.cosine_similarity(dhf, dht, dim=-1, eps=eps)
    nmse_y = (yf - yt).pow(2).sum(dim=-1) / (yt.pow(2).sum(dim=-1) + eps)

    loss_vec = nmse_dh + 0.5 * (1.0 - cos_dh) + 0.25 * nmse_y
    total = loss_vec.mean()
    stats = {
        "total": float(total.detach().item()),
        "nmse_dh": float(nmse_dh.mean().detach().item()),
        "cos_dh": float(cos_dh.mean().detach().item()),
        "nmse_y": float(nmse_y.mean().detach().item()),
    }
    return total, stats


def save_hnsar_router_checkpoint(
    cores: nn.ModuleDict,
    checkpoint_path: str | Path,
    stage: str,
    fusion_mode: FusionMode,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist 13-layer ``HNSARCore`` weights (`~12.6..25.2 MiB`) and return path + SHA256 metadata."""
    out_path = assert_not_inside_readonly_models(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_state = {k: v.detach().cpu() for k, v in cores.state_dict().items()}
    total_params = sum(t.numel() for t in cpu_state.values())
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": str(stage),
        "fusion_mode": str(fusion_mode),
        "global_layer_indices": list(GLOBAL_NOPE_LAYER_INDICES),
        "num_parameters": int(total_params),
        "state_dict": cpu_state,
        "metadata": dict(extra_metadata) if extra_metadata is not None else {},
    }
    torch.save(payload, str(out_path))
    sha = compute_file_sha256(out_path)
    size_bytes = int(out_path.stat().st_size)
    return {
        "path": str(out_path.resolve()),
        "sha256": sha,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / float(1024**2), 3),
        "num_parameters": int(total_params),
        "stage": str(stage),
        "fusion_mode": str(fusion_mode),
    }


def load_hnsar_router_checkpoint(
    checkpoint_path: str | Path = DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    fusion_mode: FusionMode | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    device: str | torch.device = "cuda",
    strict: bool = True,
) -> tuple[nn.ModuleDict, dict[str, Any]]:
    """Load a persisted 13-layer ``HNSARCore`` checkpoint (``.safetensors`` or ``.pt``)."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"H-NSAR router checkpoint not found: {path}")

    if path.suffix.lower() == ".safetensors":
        from safetensors import safe_open

        raw_sd: dict[str, torch.Tensor] = {}
        header_meta: dict[str, str] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if f.metadata() is not None:
                header_meta = dict(f.metadata())
            for k in f.keys():
                raw_sd[k] = f.get_tensor(k)

        manifest_meta: dict[str, Any] = {}
        sibling_manifest = path.with_name("router_manifest.json")
        if sibling_manifest.is_file():
            with open(sibling_manifest, "r", encoding="utf-8") as mf:
                manifest_meta = json.load(mf)
        elif DEFAULT_BUNDLED_HNSAR_MANIFEST.is_file() and (
            path.resolve() == DEFAULT_BUNDLED_HNSAR_SAFETENSORS.resolve()
        ):
            with open(DEFAULT_BUNDLED_HNSAR_MANIFEST, "r", encoding="utf-8") as mf:
                manifest_meta = json.load(mf)

        default_fusion = str(
            manifest_meta.get(
                "fusion_mode", header_meta.get("fusion_mode", "online_lse")
            )
        )
        resolved_fusion = (
            fusion_mode if fusion_mode is not None else default_fusion  # type: ignore[assignment]
        )
        cfg_kwargs: dict[str, Any] = {"fusion_mode": resolved_fusion}
        if "fine16_budget_threshold" in manifest_meta:
            cfg_kwargs["fine16_budget_threshold"] = int(manifest_meta["fine16_budget_threshold"])
        elif "fine16_budget_threshold" in header_meta:
            cfg_kwargs["fine16_budget_threshold"] = int(header_meta["fine16_budget_threshold"])
        if "page_continuity_alpha" in manifest_meta:
            cfg_kwargs["page_continuity_alpha"] = float(manifest_meta["page_continuity_alpha"])
        elif "page_continuity_alpha" in header_meta:
            cfg_kwargs["page_continuity_alpha"] = float(header_meta["page_continuity_alpha"])
        if config_overrides is not None:
            cfg_kwargs.update(config_overrides)
        cfg = HNSARConfig(**cfg_kwargs)
        cores = build_13_layer_hnsar_cores(config=cfg, device=device)

        # Cast BF16 storage tensors back to each parameter's runtime dtype (FP32) for bit-exact parity:
        target_dtypes = {k: v.dtype for k, v in cores.state_dict().items()}
        cast_sd = {
            k: v.to(dtype=target_dtypes.get(k, cfg.param_dtype))
            for k, v in raw_sd.items()
        }
        cores.load_state_dict(cast_sd, strict=strict)

        total_params = sum(int(t.numel()) for t in cast_sd.values())
        payload: dict[str, Any] = {
            "schema_version": str(
                manifest_meta.get(
                    "schema_version", header_meta.get("schema_version", "1.0")
                )
            ),
            "stage": str(
                manifest_meta.get(
                    "stage",
                    header_meta.get("stage", "stage3_e2e_softcapped_kl_and_gkd"),
                )
            ),
            "fusion_mode": str(resolved_fusion),
            "fine16_budget_threshold": int(
                manifest_meta.get(
                    "fine16_budget_threshold",
                    header_meta.get("fine16_budget_threshold", 8192),
                )
            ),
            "page_continuity_alpha": float(
                manifest_meta.get(
                    "page_continuity_alpha",
                    header_meta.get("page_continuity_alpha", 0.0),
                )
            ),
            "global_layer_indices": list(
                manifest_meta.get(
                    "global_layer_indices", list(GLOBAL_NOPE_LAYER_INDICES)
                )
            ),
            "num_parameters": int(total_params),
            "state_dict": cast_sd,
            "metadata": manifest_meta,
        }
        return cores, payload

    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    resolved_fusion = (
        fusion_mode
        if fusion_mode is not None
        else str(payload.get("fusion_mode", "online_lse"))  # type: ignore[assignment]
    )
    cfg_kwargs = {"fusion_mode": resolved_fusion}
    if config_overrides is not None:
        cfg_kwargs.update(config_overrides)
    cfg = HNSARConfig(**cfg_kwargs)
    cores = build_13_layer_hnsar_cores(config=cfg, device=device)
    target_dtypes = {k: v.dtype for k, v in cores.state_dict().items()}
    cast_sd = {
        k: v.to(dtype=target_dtypes.get(k, cfg.param_dtype))
        for k, v in payload["state_dict"].items()
    }
    cores.load_state_dict(cast_sd, strict=strict)
    return cores, payload


def copy_attngate_weights_(
    dst_cores: nn.ModuleDict,
    src_cores: nn.ModuleDict,
) -> None:
    """Copy ``SeerAttentionRAttnGate`` weights across all 13 Global layers in-place."""
    with torch.no_grad():
        for l_key, src_mod in src_cores.items():
            assert isinstance(src_mod, HNSARCore)
            dst_mod = dst_cores[str(l_key)]
            assert isinstance(dst_mod, HNSARCore)
            dst_mod.attn_gate.load_state_dict(src_mod.attn_gate.state_dict())


def extract_sink_and_tail_window(
    input_ids_1d: torch.Tensor,
    loss_mask_1d: torch.Tensor,
    max_window_tokens: int,
    sink_keep_tokens: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract a long-context training window preserving both initial sink/prompt and deep tail."""
    n_tok = int(input_ids_1d.shape[0])
    if n_tok <= max_window_tokens:
        return input_ids_1d, loss_mask_1d
    keep_sink = min(int(sink_keep_tokens), max_window_tokens // 4)
    keep_tail = max_window_tokens - keep_sink
    win_ids = torch.cat(
        [input_ids_1d[:keep_sink], input_ids_1d[n_tok - keep_tail :]], dim=0
    )
    win_mask = torch.cat(
        [loss_mask_1d[:keep_sink], loss_mask_1d[n_tok - keep_tail :]], dim=0
    )
    return win_ids, win_mask


def build_stratified_replay_schedule(
    dataset: SelfReplayShardDataset,
    num_steps: int,
    seed: int = 20260901,
    min_seq_len: int = 8192,
) -> list[int]:
    """Build a balanced round-robin schedule across all 4 self-replay families & eligible buckets."""
    rng = random.Random(int(seed))
    by_family: dict[str, list[int]] = {}
    for idx, meta in enumerate(dataset.items):
        if int(meta["seq_len"]) >= int(min_seq_len):
            by_family.setdefault(str(meta["family"]), []).append(idx)

    if not by_family:
        raise ValueError(
            f"No self-replay sequences found with seq_len >= {min_seq_len}"
        )

    families = sorted(by_family.keys())
    fam_orders: dict[str, list[int]] = {}
    fam_cursors: dict[str, int] = {}
    for fam in families:
        pool = list(by_family[fam])
        rng.shuffle(pool)
        fam_orders[fam] = pool
        fam_cursors[fam] = 0

    schedule: list[int] = []
    for step_i in range(int(num_steps)):
        fam = families[step_i % len(families)]
        cur = fam_cursors[fam]
        if cur >= len(fam_orders[fam]):
            pool = list(by_family[fam])
            rng.shuffle(pool)
            fam_orders[fam] = pool
            cur = 0
        schedule.append(fam_orders[fam][cur])
        fam_cursors[fam] = cur + 1
    return schedule


@torch.no_grad()
def capture_dense_teacher_global_snapshots(
    model: MuseGlimmerNVFP4CausalLM,
    seq_ids_1d: torch.Tensor,
    capture_positions_1d: torch.Tensor,
    prefill_chunk_size: int = 4096,
    capture_y_output: bool = True,
) -> tuple[DynamicCache, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Run `4,096`-chunked ``DynamicCache`` dense prefill (`< 18.0 GiB` VRAM even at `36k..64k`).

    Returns:
        * ``cache``: ``DynamicCache`` containing exact post-``qk_norm`` ``keys [1, 2, S, 128]`` and
          ``values [1, 2, S, 128]`` for all 13 Global NoPE layers.
        * ``x_by_layer``: ``{layer_idx: x_sub [1, M_cap, 6656] bf16}`` at ``capture_positions_1d``.
        * ``y_by_layer``: ``{layer_idx: y_sub [1, M_cap, 6656] bf16}`` at ``capture_positions_1d``
          (empty dict when ``capture_y_output=False``).
    """
    dev = model.device
    model.restore_global_nope_attention()
    model.eval()

    ids_gpu = seq_ids_1d.to(device=dev, dtype=torch.long)
    seq_len = int(ids_gpu.shape[0])
    cap_pos = capture_positions_1d.to(device=dev, dtype=torch.long)

    x_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in GLOBAL_NOPE_LAYER_INDICES}
    y_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in GLOBAL_NOPE_LAYER_INDICES}
    cursor_box = [0]

    def _hook(
        layer_id: int,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        del module
        x_c = args[0] if len(args) > 0 else kwargs["hidden_states"]
        c0 = cursor_box[0]
        c1 = c0 + int(x_c.shape[1])
        in_c = (cap_pos >= c0) & (cap_pos < c1)
        if bool(in_c.any().item()):
            rel = (cap_pos[in_c] - c0).long()
            x_chunks[layer_id].append(x_c[:, rel, :].detach())
            if capture_y_output:
                y_c = output[0] if isinstance(output, tuple) else output
                y_chunks[layer_id].append(y_c[:, rel, :].detach())

    cache = DynamicCache(config=model.config)
    handles = model.register_global_nope_forward_hooks(_hook)
    try:
        for c0 in range(0, seq_len, prefill_chunk_size):
            c1 = min(c0 + prefill_chunk_size, seq_len)
            cursor_box[0] = c0
            _ = model.text_model(
                input_ids=ids_gpu[c0:c1].unsqueeze(0),
                past_key_values=cache,
                use_cache=True,
            )
    finally:
        for h in handles:
            h.remove()

    x_by_layer = {l: torch.cat(x_chunks[l], dim=1) for l in GLOBAL_NOPE_LAYER_INDICES}
    y_by_layer = (
        {l: torch.cat(y_chunks[l], dim=1) for l in GLOBAL_NOPE_LAYER_INDICES}
        if capture_y_output
        else {}
    )
    return cache, x_by_layer, y_by_layer


def _select_stratified_stage1_query_blocks(
    num_blocks: int,
    min_qb: int = 8,
    max_qbs: int = 32,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    lo = min(int(min_qb), max(0, num_blocks - 1))
    avail = num_blocks - lo
    if avail <= max_qbs:
        return torch.arange(lo, num_blocks, device=device, dtype=torch.long)
    lin = torch.linspace(lo, num_blocks - 1, steps=max_qbs, device=device)
    return torch.unique(lin.round().long(), sorted=True)


def _compute_stage1_loss_on_sampled_qblocks(
    core_l: HNSARCore,
    attn_mod: nn.Module,
    x_qblks: torch.Tensor,
    k_tilde_full: torch.Tensor,
    qb_sel: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact Stage-1 Block-64 KL over ``M_qb`` sampled 64-token query blocks (`x_qblks [1, M_qb*64, 6656]`)."""
    bsz, t_tot, _ = x_qblks.shape
    blk = core_l.config.base_block_size
    m_qb = int(qb_sel.numel())
    seq_len = int(k_tilde_full.shape[2])
    nb = (seq_len + blk - 1) // blk
    dim = 128
    sm_scale = dim**-0.5
    device = x_qblks.device

    with torch.no_grad():
        q = attn_mod.q_proj(x_qblks).view(bsz, t_tot, 32, dim).transpose(1, 2)
        sf = float(getattr(attn_mod, "qk_scale_factor", 3.87))
        q_tilde_sub = (attn_mod.qk_norm(q) * sf).detach()  # [1, 32, M_qb*64, 128]
        gate_sub = (
            torch.sigmoid(attn_mod.gate_proj(x_qblks))
            .view(bsz, t_tot, 32, dim)
            .transpose(1, 2)
            .detach()
        )
        del q

        # Teacher block-max probabilities via BF16 TensorCore GEMMs:
        k_bf16 = k_tilde_full.to(torch.bfloat16).reshape(bsz * 2, seq_len, dim)
        gamma_sub = (
            gate_sub.float().norm(p=2, dim=-1) / math.sqrt(float(dim))
        ).reshape(bsz, 2, 16, m_qb, blk, 1)

        teacher_probs = torch.zeros((bsz, 2, m_qb, nb), dtype=torch.float32, device=device)
        tok_pos_all = torch.arange(seq_len, device=device)
        qb_list = qb_sel.tolist()

        for m_i, qb in enumerate(qb_list):
            t0 = qb * blk
            t1 = min(seq_len, (qb + 1) * blk)
            tq = t1 - t0
            k_end = t1
            q_m = (
                q_tilde_sub[:, :, m_i * blk : m_i * blk + tq, :]
                .to(torch.bfloat16)
                .reshape(bsz * 2, 16 * tq, dim)
            )
            k_m = k_bf16[:, :k_end, :]
            lg = (
                torch.bmm(q_m, k_m.transpose(1, 2))
                .float()
                .view(bsz, 2, 16, tq, k_end)
                * sm_scale
            )
            q_pos = tok_pos_all[t0:t1].view(1, 1, 1, tq, 1)
            k_pos = tok_pos_all[:k_end].view(1, 1, 1, 1, k_end)
            lg = lg.masked_fill(k_pos > q_pos, float("-inf"))
            alpha = torch.softmax(lg, dim=-1) * gamma_sub[:, :, :, m_i, :tq, :]
            blk_tok_max = alpha.amax(dim=(2, 3))  # [B, 2, k_end]

            n_full_kb = k_end // blk
            if n_full_kb > 0:
                teacher_probs[:, :, m_i, :n_full_kb] = (
                    blk_tok_max[:, :, : n_full_kb * blk]
                    .view(bsz, 2, n_full_kb, blk)
                    .amax(dim=-1)
                )
            if k_end % blk != 0:
                teacher_probs[:, :, m_i, n_full_kb] = blk_tok_max[
                    :, :, n_full_kb * blk : k_end
                ].amax(dim=-1)

        teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(eps)

    # Differentiable student AttnGate forward on `qb_sel` against `k_tilde_full`:
    k_gate = core_l.attn_gate.compute_block64_key_gate(k_tilde_full)  # [1, 2, NB, 64]
    q_blk_mean = q_tilde_sub.float().reshape(bsz, 32, m_qb, blk, dim).mean(dim=3)  # [1, 32, M_qb, 128]
    q_proj = core_l.attn_gate.project_queries(q_blk_mean).reshape(bsz, 2, 16, m_qb, 64)
    blk_gamma = (
        gate_sub.float().norm(p=2, dim=-1).reshape(bsz, 32, m_qb, blk).mean(dim=3)
        / math.sqrt(float(dim))
    )
    w_lh = core_l.attn_gate.q_head_weights().view(1, 32, 1)
    head_bias = torch.log(w_lh * blk_gamma + 1e-6).view(bsz, 2, 16, m_qb, 1)
    group_scores = (
        torch.einsum("bghmf,bgnf->bghmn", q_proj, k_gate.float())
        * core_l.attn_gate.gate_scale
        + head_bias
    ).amax(dim=2)  # [1, 2, M_qb, NB]

    q_idx = qb_sel.view(1, 1, m_qb, 1)
    k_idx = torch.arange(nb, device=device).view(1, 1, 1, nb)
    causal_blk = k_idx <= q_idx

    masked_student = group_scores.masked_fill(~causal_blk, float("-inf"))
    log_p_student = F.log_softmax(masked_student, dim=-1)
    safe_log_p_student = torch.where(
        causal_blk, log_p_student, torch.zeros_like(log_p_student)
    )
    safe_log_p_teacher = torch.where(
        causal_blk & (teacher_probs > 0.0),
        torch.log(teacher_probs.clamp_min(eps)),
        torch.zeros_like(teacher_probs),
    )
    kl_per_row = (teacher_probs * (safe_log_p_teacher - safe_log_p_student)).sum(dim=-1)
    return kl_per_row.sum(dim=1).mean()


@torch.no_grad()
def evaluate_attngate_block_mass_recall(
    model: MuseGlimmerNVFP4CausalLM,
    cores: nn.ModuleDict,
    eval_items: Sequence[dict[str, Any]],
    budget_cap: int = 4096,
    max_window_tokens: int = 16384,
) -> dict[str, Any]:
    """Measure Stage-1 ``AttnGate`` block-KL and dense-attention-mass recall on held-aside train sequences."""
    dev = model.device
    cores.eval()
    layer_indices = list(GLOBAL_NOPE_LAYER_INDICES)
    kl_by_layer: dict[int, list[float]] = {l: [] for l in layer_indices}
    recall_by_layer: dict[int, list[float]] = {l: [] for l in layer_indices}

    for item in eval_items:
        seq_ids, _ = extract_sink_and_tail_window(
            item["input_ids"], item["loss_mask"], max_window_tokens=max_window_tokens
        )
        s_len = (int(seq_ids.shape[0]) // 64) * 64
        seq_ids = seq_ids[:s_len]
        nb = s_len // 64
        qb_sel = _select_stratified_stage1_query_blocks(
            num_blocks=nb, min_qb=max(8, budget_cap // 64), max_qbs=16, device=dev
        )
        cap_pos = (
            qb_sel.unsqueeze(1) * 64 + torch.arange(64, device=dev).unsqueeze(0)
        ).reshape(-1)

        cache, x_by_layer, _ = capture_dense_teacher_global_snapshots(
            model=model,
            seq_ids_1d=seq_ids,
            capture_positions_1d=cap_pos,
            prefill_chunk_size=4096,
            capture_y_output=False,
        )

        for l_idx in layer_indices:
            core_l = cores[str(l_idx)]
            assert isinstance(core_l, HNSARCore)
            attn_mod = model.layers[l_idx].self_attn
            k_full = cache.layers[l_idx].keys  # [1, 2, S, 128]
            x_sub = x_by_layer[l_idx]  # [1, M_qb*64, 6656]

            kl_val = _compute_stage1_loss_on_sampled_qblocks(
                core_l=core_l,
                attn_mod=attn_mod,
                x_qblks=x_sub,
                k_tilde_full=k_full,
                qb_sel=qb_sel,
            )
            kl_by_layer[l_idx].append(float(kl_val.item()))

            # Dense attention mass recall at `budget_cap`:
            m_qb = int(qb_sel.numel())
            q = attn_mod.q_proj(x_sub).view(1, m_qb * 64, 32, 128).transpose(1, 2)
            sf = float(getattr(attn_mod, "qk_scale_factor", 3.87))
            q_tilde_sub = attn_mod.qk_norm(q) * sf
            gate_sub = (
                torch.sigmoid(attn_mod.gate_proj(x_sub))
                .view(1, m_qb * 64, 32, 128)
                .transpose(1, 2)
            )
            k_gate = core_l.attn_gate.compute_block64_key_gate(k_full)
            q_blk_mean = q_tilde_sub.float().reshape(1, 32, m_qb, 64, 128).mean(dim=3)
            q_proj = core_l.attn_gate.project_queries(q_blk_mean).reshape(1, 2, 16, m_qb, 64)
            blk_gamma = (
                gate_sub.float().norm(p=2, dim=-1).reshape(1, 32, m_qb, 64).mean(dim=3)
                / math.sqrt(128.0)
            )
            w_lh = core_l.attn_gate.q_head_weights().view(1, 32, 1)
            head_bias = torch.log(w_lh * blk_gamma + 1e-6).view(1, 2, 16, m_qb, 1)
            group_scores = (
                torch.einsum("bghmf,bgnf->bghmn", q_proj, k_gate.float())
                * core_l.attn_gate.gate_scale
                + head_bias
            ).amax(dim=2)  # [1, 2, M_qb, NB]

            plan = compute_hnsar_budget_plan(seq_len=s_len, budget_cap=budget_cap)
            sink_b = (plan.sink_tokens + 63) // 64
            tail_b = max(1, (plan.tail_tokens + 63) // 64)
            kf = k_full.to(torch.bfloat16).squeeze(0)  # [2, S, 128]
            sm_scale = 128.0**-0.5
            mass_hits: list[float] = []

            for m_i, qb_i in enumerate(qb_sel.tolist()):
                t_probe = qb_i * 64 + 31
                q_vec = q_tilde_sub[0, :, m_i * 64 + 31, :].to(torch.bfloat16).reshape(2, 16, 128)
                lg = torch.bmm(q_vec, kf[:, : t_probe + 1, :].transpose(1, 2)).float() * sm_scale
                probs = torch.softmax(lg, dim=-1)  # [2, 16, t_probe+1]

                k_idx = torch.arange(qb_i + 1, device=dev)
                anc_m = (k_idx < sink_b) | (k_idx >= (qb_i - tail_b + 1))
                cand_m = ~anc_m
                avail_c = int(cand_m.sum().item())
                r_plan = compute_hnsar_budget_plan(
                    seq_len=(qb_i + 1) * 64,
                    budget_cap=budget_cap,
                    decode_granularity="block64_as_4x16",
                )
                k_take = min(avail_c, r_plan.slc_dyn_blocks64)
                kb_of_tok = torch.arange(t_probe + 1, device=dev) // 64
                for g in range(2):
                    sel_b = anc_m.clone()
                    if k_take > 0:
                        sc_g = group_scores[0, g, m_i, : qb_i + 1].masked_fill(~cand_m, float("-inf"))
                        top_b = torch.topk(sc_g, k=k_take, dim=-1).indices
                        sel_b.scatter_(0, top_b, True)
                    sel_tok = sel_b[kb_of_tok]
                    mass_hits.append(float(probs[g, :, sel_tok].sum(dim=-1).mean().item()))
            if mass_hits:
                recall_by_layer[l_idx].append(sum(mass_hits) / len(mass_hits))

        del cache, x_by_layer

    per_layer = {
        str(l): {
            "mean_block_kl": round(sum(kl_by_layer[l]) / max(1, len(kl_by_layer[l])), 5),
            "mean_dense_mass_recall_at_4k": round(
                sum(recall_by_layer[l]) / max(1, len(recall_by_layer[l])), 5
            ),
        }
        for l in layer_indices
    }
    return {
        "mean_13layer_block_kl": round(
            sum(v["mean_block_kl"] for v in per_layer.values()) / len(layer_indices), 5
        ),
        "mean_13layer_dense_mass_recall_at_4k": round(
            sum(v["mean_dense_mass_recall_at_4k"] for v in per_layer.values())
            / len(layer_indices),
            5,
        ),
        "per_layer": per_layer,
    }


def run_stage1_block_kl_warmup(
    model: MuseGlimmerNVFP4CausalLM,
    dataset: SelfReplayShardDataset,
    cores: nn.ModuleDict,
    num_steps: int = 100,
    lr: float = 1.5e-3,
    min_lr: float = 1.5e-4,
    weight_decay: float = 1e-4,
    max_window_tokens: int = 16384,
    sampled_qblocks_per_step: int = 32,
    seed: int = 20260901,
    val_holdout_count: int = 4,
) -> dict[str, Any]:
    """Train ``SeerAttentionRAttnGate`` across all 13 Global layers (`< 18.5 GiB` VRAM, `0` NVFP4 bwd)."""
    t0 = time.time()
    dev = model.device

    for core_mod in cores.values():
        assert isinstance(core_mod, HNSARCore)
        for p in core_mod.attn_gate.parameters():
            p.requires_grad_(True)
        for p in core_mod.cmp_branch.parameters():
            p.requires_grad_(False)
        for p in core_mod.fusion.parameters():
            p.requires_grad_(False)

    active_params = count_trainable_parameters(cores)
    if active_params != EXPECTED_ATTNGATE_PARAMS_13_LAYERS:
        raise RuntimeError(
            f"Expected {EXPECTED_ATTNGATE_PARAMS_13_LAYERS} active Stage-1 AttnGate params, got {active_params}"
        )

    by_fam_val: dict[str, int] = {}
    val_indices: set[int] = set()
    for idx, meta in enumerate(dataset.items):
        fam = str(meta["family"])
        if int(meta["seq_len"]) >= 16384 and fam not in by_fam_val and len(val_indices) < val_holdout_count:
            by_fam_val[fam] = idx
            val_indices.add(idx)
    val_items = [dataset[i] for i in sorted(val_indices)]

    full_sched = build_stratified_replay_schedule(
        dataset=dataset,
        num_steps=num_steps + len(val_indices) * 4,
        seed=seed,
        min_seq_len=8192,
    )
    train_sched = [i for i in full_sched if i not in val_indices][:num_steps]
    if len(train_sched) < num_steps:
        train_sched = full_sched[:num_steps]

    pre_eval = evaluate_attngate_block_mass_recall(
        model=model,
        cores=cores,
        eval_items=val_items,
        budget_cap=4096,
        max_window_tokens=min(16384, max_window_tokens),
    )
    print(
        f"[Stage 1] Pre-warmup val: block_kl={pre_eval['mean_13layer_block_kl']:.4f}, "
        f"mass_recall@4k={pre_eval['mean_13layer_dense_mass_recall_at_4k']:.4f}",
        flush=True,
    )

    optimizers: dict[int, torch.optim.AdamW] = {
        l_idx: torch.optim.AdamW(
            cores[str(l_idx)].attn_gate.parameters(),  # type: ignore[union-attr]
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )
        for l_idx in GLOBAL_NOPE_LAYER_INDICES
    }

    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    cores.train()
    warmup_steps = max(1, min(10, num_steps // 8))
    loss_curve: list[dict[str, Any]] = []
    tokens_streamed = 0

    for step_idx, ds_idx in enumerate(train_sched):
        if step_idx < warmup_steps:
            cur_lr = lr * float(step_idx + 1) / float(warmup_steps)
        else:
            prog = float(step_idx - warmup_steps) / float(
                max(1, num_steps - warmup_steps)
            )
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

        for opt in optimizers.values():
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        item = dataset[ds_idx]
        seq_ids, _ = extract_sink_and_tail_window(
            item["input_ids"], item["loss_mask"], max_window_tokens=max_window_tokens
        )
        seq_len = (int(seq_ids.shape[0]) // 64) * 64
        seq_ids = seq_ids[:seq_len]
        tokens_streamed += seq_len

        nb = seq_len // 64
        qb_sel = _select_stratified_stage1_query_blocks(
            num_blocks=nb,
            min_qb=8 if seq_len >= 2048 else 0,
            max_qbs=sampled_qblocks_per_step,
            device=dev,
        )
        cap_pos = (
            qb_sel.unsqueeze(1) * 64 + torch.arange(64, device=dev).unsqueeze(0)
        ).reshape(-1)

        cache, x_by_layer, _ = capture_dense_teacher_global_snapshots(
            model=model,
            seq_ids_1d=seq_ids,
            capture_positions_1d=cap_pos,
            prefill_chunk_size=4096,
            capture_y_output=False,
        )

        step_layer_losses: dict[int, float] = {}
        for l_idx in GLOBAL_NOPE_LAYER_INDICES:
            core_l = cores[str(l_idx)]
            assert isinstance(core_l, HNSARCore)
            opt_l = optimizers[l_idx]
            opt_l.zero_grad(set_to_none=True)

            loss_l = _compute_stage1_loss_on_sampled_qblocks(
                core_l=core_l,
                attn_mod=model.layers[l_idx].self_attn,
                x_qblks=x_by_layer[l_idx],
                k_tilde_full=cache.layers[l_idx].keys,
                qb_sel=qb_sel,
            )
            loss_l.backward()
            torch.nn.utils.clip_grad_norm_(core_l.attn_gate.parameters(), max_norm=1.0)
            opt_l.step()
            step_layer_losses[l_idx] = float(loss_l.detach().item())
            del loss_l

        del cache, x_by_layer

        mean_loss = sum(step_layer_losses.values()) / float(len(step_layer_losses))
        loss_curve.append(
            {
                "step": step_idx + 1,
                "seq_len": seq_len,
                "family": str(item["family"]),
                "bucket": str(item["bucket"]),
                "lr": round(cur_lr, 7),
                "mean_13layer_block_kl": round(mean_loss, 5),
                "l3_kl": round(step_layer_losses[3], 5),
                "l27_kl": round(step_layer_losses[27], 5),
                "l51_kl": round(step_layer_losses[51], 5),
            }
        )
        if (step_idx + 1) % max(1, min(10, num_steps // 5)) == 0 or step_idx == 0:
            print(
                f"[Stage 1] step {step_idx + 1:3d}/{num_steps} | S={seq_len:5d} ({item['family'][:14]}) | "
                f"lr={cur_lr:.2e} | mean_KL={mean_loss:.4f} (L3={step_layer_losses[3]:.4f}, "
                f"L27={step_layer_losses[27]:.4f}, L51={step_layer_losses[51]:.4f})",
                flush=True,
            )
        if (step_idx + 1) % 16 == 0 and dev.type == "cuda":
            torch.cuda.empty_cache()

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        if dev.type == "cuda"
        else 0.0
    )
    post_eval = evaluate_attngate_block_mass_recall(
        model=model,
        cores=cores,
        eval_items=val_items,
        budget_cap=4096,
        max_window_tokens=min(16384, max_window_tokens),
    )
    print(
        f"[Stage 1] Post-warmup val: block_kl={post_eval['mean_13layer_block_kl']:.4f} "
        f"(vs {pre_eval['mean_13layer_block_kl']:.4f}), "
        f"mass_recall@4k={post_eval['mean_13layer_dense_mass_recall_at_4k']:.4f} "
        f"(vs {pre_eval['mean_13layer_dense_mass_recall_at_4k']:.4f}) | "
        f"peak_VRAM={peak_vram_gib:.2f} GiB | {time.time() - t0:.1f}s",
        flush=True,
    )

    for p in cores.parameters():
        p.requires_grad_(True)

    return {
        "num_steps": int(num_steps),
        "tokens_streamed": int(tokens_streamed),
        "trainable_params_active": int(active_params),
        "lr_init": float(lr),
        "lr_final": float(min_lr),
        "max_window_tokens": int(max_window_tokens),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "elapsed_seconds": round(time.time() - t0, 2),
        "pre_warmup_val": pre_eval,
        "post_warmup_val": post_eval,
        "loss_curve": loss_curve,
    }


def _select_active_sparse_query_blocks(
    seq_len: int,
    budget_cap: int,
    loss_mask_1d: torch.Tensor,
    max_query_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    """Pick up to ``max_query_blocks`` complete 64-token query blocks in the sparse tail (``t >= budget_cap``)."""
    nb_full = seq_len // 64
    qb_min = min(max(1, int(budget_cap) // 64), max(0, nb_full - 1))
    mask_blk = (
        loss_mask_1d[: nb_full * 64]
        .to(device=device, dtype=torch.bool)
        .view(nb_full, 64)
        .any(dim=-1)
    )
    cand = torch.nonzero(mask_blk[qb_min:nb_full], as_tuple=True)[0] + qb_min
    if cand.numel() < 4:
        cand = torch.arange(qb_min, nb_full, device=device, dtype=torch.long)
    if cand.numel() <= max_query_blocks:
        return cand.long()
    lin = torch.linspace(0, cand.numel() - 1, steps=max_query_blocks, device=device)
    return torch.unique(cand[lin.round().long()], sorted=True)


@torch.no_grad()
def _compute_exact_block_sparse_slc_on_qblocks(
    core_l: HNSARCore,
    q_sub_bhsd: torch.Tensor,
    gate_sub_bhsd: torch.Tensor,
    k_full_bhsd: torch.Tensor,
    v_full_bhsd: torch.Tensor,
    qb_sel: torch.Tensor,
    budget_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute exact block-sparse ``(u_slc_sub, lse_slc_sub, blk_mask_rows, dyadic_m)`` on ``qb_sel``.

    Scores ONLY the ``M_qb`` sampled query blocks (`M_qb * 64` tokens, e.g. `8 * 64 = 512` tokens)
    against ``k_full_bhsd`` (`<= 36k`) via BF16 TensorCore GEMMs (`~0.8 ms/layer`, `0` 400-MiB BSR
    workspace allocation!).
    """
    bsz, h_q, m_tok, dim = q_sub_bhsd.shape
    seq_len = int(k_full_bhsd.shape[2])
    blk = core_l.config.base_block_size
    m_qb = int(qb_sel.numel())
    nb = (seq_len + blk - 1) // blk
    sm_scale = dim**-0.5
    device = q_sub_bhsd.device

    plan = compute_hnsar_budget_plan(seq_len=seq_len, budget_cap=budget_cap)
    k_gate = core_l.attn_gate.compute_block64_key_gate(k_full_bhsd)  # [1, 2, NB, 64]

    q_blk_mean = q_sub_bhsd.float().reshape(bsz, h_q, m_qb, blk, dim).mean(dim=3)
    q_proj = core_l.attn_gate.project_queries(q_blk_mean).reshape(bsz, 2, 16, m_qb, 64)
    blk_gamma = (
        gate_sub_bhsd.float().norm(p=2, dim=-1).reshape(bsz, h_q, m_qb, blk).mean(dim=3)
        / math.sqrt(float(dim))
    )
    w_lh = core_l.attn_gate.q_head_weights().view(1, h_q, 1)
    head_bias = torch.log(w_lh * blk_gamma + 1e-6).view(bsz, 2, 16, m_qb, 1)
    group_scores = (
        torch.einsum("bghmf,bgnf->bghmn", q_proj, k_gate.float())
        * core_l.attn_gate.gate_scale
        + head_bias
    ).amax(dim=2)  # [1, 2, M_qb, NB]

    # Build exact causal block mask [1, 2, M_qb, NB] for the selected query blocks `qb_sel`:
    sink_blks = (plan.sink_tokens + 63) // 64
    tail_blks = max(1, (plan.tail_tokens + 63) // 64)
    q_idx = qb_sel.view(m_qb, 1)
    k_idx = torch.arange(nb, device=device).view(1, nb)
    causal_2d = k_idx <= q_idx
    anchor_2d = causal_2d & ((k_idx < sink_blks) | (k_idx >= (q_idx - tail_blks + 1)))
    blk_mask_sub = anchor_2d.view(1, 1, m_qb, nb).expand(bsz, 2, m_qb, nb).clone()

    if not plan.is_dense_passthrough:
        cand_2d = causal_2d & (~anchor_2d)
        masked_sc = group_scores.masked_fill(~cand_2d.view(1, 1, m_qb, nb), float("-inf"))
        for r_i, qb_g in enumerate(qb_sel.tolist()):
            r_plan = compute_hnsar_budget_plan(
                seq_len=min(seq_len, (qb_g + 1) * blk),
                budget_cap=budget_cap,
                decode_granularity="block64_as_4x16",
            )
            if r_plan.is_dense_passthrough:
                blk_mask_sub[:, :, r_i, : qb_g + 1] = True
                continue
            avail = int(cand_2d[r_i].sum().item())
            k_take = min(avail, r_plan.slc_dyn_blocks64)
            if k_take <= 0:
                continue
            if k_take >= avail:
                blk_mask_sub[:, :, r_i, :] = blk_mask_sub[:, :, r_i, :] | cand_2d[r_i].view(1, 1, nb)
            else:
                top_idx = torch.topk(masked_sc[:, :, r_i, : qb_g + 1], k=k_take, dim=-1).indices
                blk_mask_sub[:, :, r_i, : qb_g + 1].scatter_(-1, top_idx, True)
    else:
        blk_mask_sub = causal_2d.view(1, 1, m_qb, nb).expand(bsz, 2, m_qb, nb).contiguous()

    # Execute exact block-masked attention on `q_sub_bhsd` (`M_qb * 64` tokens) via BF16 TensorCore GEMMs:
    u_slc = torch.zeros((bsz, h_q, m_tok, dim), dtype=torch.bfloat16, device=device)
    lse_slc = torch.zeros((bsz, h_q, m_tok), dtype=torch.float32, device=device)

    q_bf16 = q_sub_bhsd.to(torch.bfloat16).reshape(bsz, 2, 16, m_qb, blk, dim)
    k_bf16 = k_full_bhsd.to(torch.bfloat16).contiguous()
    v_bf16 = v_full_bhsd.to(torch.bfloat16).contiguous()
    intra_off = torch.arange(blk, device=device, dtype=torch.long).unsqueeze(0)

    for r_i, qb_g in enumerate(qb_sel.tolist()):
        t0 = qb_g * blk
        t1 = t0 + blk
        q_pos_r = torch.arange(t0, t1, device=device).view(1, blk, 1)
        for b in range(bsz):
            for g in range(2):
                sel_kb = torch.nonzero(blk_mask_sub[b, g, r_i], as_tuple=True)[0]
                cand_tok = (sel_kb.unsqueeze(1) * blk + intra_off).reshape(-1)
                valid_tok = cand_tok[cand_tok < seq_len]
                k_sel = k_bf16[b, g].index_select(0, valid_tok)  # [N_sel, 128]
                v_sel = v_bf16[b, g].index_select(0, valid_tok)
                q_r = q_bf16[b, g, :, r_i, :, :].reshape(16 * blk, dim)
                lg = (
                    torch.matmul(q_r, k_sel.T).float().view(16, blk, valid_tok.numel())
                    * sm_scale
                )
                lg = lg.masked_fill(valid_tok.view(1, 1, -1) > q_pos_r, float("-inf"))
                row_lse = torch.logsumexp(lg, dim=-1)  # [16, 64]
                probs = torch.exp(lg - row_lse.unsqueeze(-1)).to(torch.bfloat16)
                out_r = torch.matmul(probs.reshape(16 * blk, -1), v_sel).view(16, blk, dim)
                u_slc[b, g * 16 : (g + 1) * 16, r_i * blk : (r_i + 1) * blk, :] = out_r
                lse_slc[b, g * 16 : (g + 1) * 16, r_i * blk : (r_i + 1) * blk] = row_lse

    return u_slc, lse_slc, blk_mask_sub, plan.dyadic_level_m


def _compute_n_rem_for_selected_qblocks(
    blk_mask_sub: torch.Tensor,
    qb_sel: torch.Tensor,
    valid_counts64: torch.Tensor,
    dyadic_level_m: int,
) -> torch.Tensor:
    """Exact ``n_rem [B, 2, M_qb, N_cmp]`` (`int32`) for sampled query blocks ``qb_sel``."""
    bsz, n_kv, m_qb, nb = blk_mask_sub.shape
    device = blk_mask_sub.device
    q_idx = qb_sel.view(1, 1, m_qb, 1)
    k_idx = torch.arange(nb, device=device).view(1, 1, 1, nb)

    past_unselected = (k_idx < q_idx) & (~blk_mask_sub)
    rem_64 = torch.where(
        past_unselected,
        valid_counts64.view(1, 1, 1, nb),
        torch.zeros((1, 1, 1, 1), dtype=torch.int32, device=device),
    )
    if dyadic_level_m <= 0:
        return rem_64

    group = 1 << int(dyadic_level_m)
    n_super = (nb + group - 1) // group
    pad_b = n_super * group - nb
    if pad_b > 0:
        rem_64 = F.pad(rem_64, (0, pad_b), value=0)
    rem_super = rem_64.view(bsz, n_kv, m_qb, n_super, group).sum(dim=-1).to(torch.int32)
    super_end = torch.arange(1, n_super + 1, device=device).view(1, 1, 1, n_super) * group
    return torch.where(super_end <= q_idx, rem_super, torch.zeros_like(rem_super))


def _forward_stage2_cmp_and_fusion_qblocks(
    core_l: HNSARCore,
    o_proj: nn.Module,
    post_norm: nn.Module,
    q_sub: torch.Tensor,
    gate_sub_bhsd: torch.Tensor,
    gate_sub_flat: torch.Tensor,
    u_slc_sub: torch.Tensor,
    lse_slc_sub: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    blk_mask_sub: torch.Tensor,
    qb_sel: torch.Tensor,
    dyadic_level_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Stage-2 ``cmp`` + ``fusion`` + ``o_proj`` + ``post_attention_layernorm``."""
    bsz, h_q, m_tok, dim = q_sub.shape
    blk = core_l.config.base_block_size

    k_cmp64, v_cmp64, valid_counts64 = core_l.cmp_branch.compress_base_blocks64(
        k_full, v_full
    )
    k_cmp, v_cmp = core_l.cmp_branch.pool_dyadic_pyramid(
        k_cmp64,
        v_cmp64,
        dyadic_level_m=dyadic_level_m,
        valid_counts64=valid_counts64,
    )
    n_rem_sub = _compute_n_rem_for_selected_qblocks(
        blk_mask_sub=blk_mask_sub,
        qb_sel=qb_sel,
        valid_counts64=valid_counts64,
        dyadic_level_m=dyadic_level_m,
    )  # [1, 2, M_qb, N_cmp]

    # Each block of 64 tokens in `q_sub` corresponds consecutively to row `0..M_qb-1` of `n_rem_sub`!
    fusion_res = core_l.fusion.forward_prefill(
        q_tilde_bhsd=q_sub,
        gate_bhsd=gate_sub_bhsd,
        u_slc_bhsd=u_slc_sub,
        lse_slc_bhs=lse_slc_sub,
        k_cmp_bgnd=k_cmp,
        v_cmp_bgnd=v_cmp,
        n_rem_per_qblk_bgmn=n_rem_sub,
        base_block_size=blk,
        q_token_chunk=max(blk, m_tok),
        router_ste_per_qblk_bhm=None,
        out_dtype=q_sub.dtype,
    )
    u_flat = fusion_res.u_fused.transpose(1, 2).reshape(bsz, m_tok, h_q * dim).contiguous()
    y_pred = o_proj(u_flat * gate_sub_flat)
    dh_pred = post_norm(y_pred)
    return y_pred, dh_pred, fusion_res.lambda_cmp


@torch.no_grad()
def evaluate_stage2_fusion_ablation_layerwise(
    model: MuseGlimmerNVFP4CausalLM,
    cores_online_lse: nn.ModuleDict,
    cores_nsa_sigmoid: nn.ModuleDict,
    eval_items: Sequence[dict[str, Any]],
    budgets: Sequence[int] = (16384, 8192, 4096, 2048),
    max_window_tokens: int = 36864,
    eval_qblocks: int = 8,
) -> dict[str, Any]:
    """Compare ``slc_only (cmp=0)`` vs ``nsa_sigmoid`` vs ``online_lse`` residual fidelity (`< 18.5 GiB`)."""
    dev = model.device
    cores_online_lse.eval()
    cores_nsa_sigmoid.eval()

    results_by_budget: dict[str, Any] = {}

    for b_cap in budgets:
        target_win = max(min(max_window_tokens, int(b_cap) * 2), min(max_window_tokens, 16384))
        eligible = [it for it in eval_items if int(it["seq_len"]) > int(b_cap)]
        if not eligible:
            eligible = list(eval_items)

        acc: dict[str, dict[str, list[float]]] = {
            m: {"total": [], "nmse_dh": [], "cos_dh": [], "nmse_y": [], "mean_lambda_cmp": []}
            for m in ("slc_only_no_cmp", "nsa_sigmoid", "online_lse")
        }
        per_layer_acc: dict[int, dict[str, list[float]]] = {
            l: {"slc_only_no_cmp": [], "nsa_sigmoid": [], "online_lse": []}
            for l in GLOBAL_NOPE_LAYER_INDICES
        }

        for item in eligible:
            seq_ids, loss_mask = extract_sink_and_tail_window(
                item["input_ids"], item["loss_mask"], max_window_tokens=target_win
            )
            s_len = (int(seq_ids.shape[0]) // 64) * 64
            if s_len <= int(b_cap):
                continue
            seq_ids = seq_ids[:s_len]
            loss_mask = loss_mask[:s_len]

            qb_sel = _select_active_sparse_query_blocks(
                seq_len=s_len,
                budget_cap=b_cap,
                loss_mask_1d=loss_mask,
                max_query_blocks=eval_qblocks,
                device=dev,
            )
            cap_pos = (
                qb_sel.unsqueeze(1) * 64 + torch.arange(64, device=dev).unsqueeze(0)
            ).reshape(-1)

            cache, x_by_layer, y_by_layer = capture_dense_teacher_global_snapshots(
                model=model,
                seq_ids_1d=seq_ids,
                capture_positions_1d=cap_pos,
                prefill_chunk_size=4096,
                capture_y_output=True,
            )

            for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                attn_mod = model.layers[l_idx].self_attn
                post_norm = model.layers[l_idx].post_attention_layernorm
                x_sub = x_by_layer[l_idx]
                y_tgt = y_by_layer[l_idx]
                dh_tgt = post_norm(y_tgt)
                k_full = cache.layers[l_idx].keys
                v_full = cache.layers[l_idx].values

                m_tok = int(x_sub.shape[1])
                q = attn_mod.q_proj(x_sub).view(1, m_tok, 32, 128).transpose(1, 2)
                sf = float(getattr(attn_mod, "qk_scale_factor", 3.87))
                q_sub = attn_mod.qk_norm(q) * sf
                g_flat = torch.sigmoid(attn_mod.gate_proj(x_sub))
                g_bhsd = g_flat.view(1, m_tok, 32, 128).transpose(1, 2)

                core_o = cores_online_lse[str(l_idx)]
                core_n = cores_nsa_sigmoid[str(l_idx)]
                assert isinstance(core_o, HNSARCore) and isinstance(core_n, HNSARCore)

                u_slc_sub, lse_slc_sub, blk_mask_sub, dyadic_m = (
                    _compute_exact_block_sparse_slc_on_qblocks(
                        core_l=core_o,
                        q_sub_bhsd=q_sub,
                        gate_sub_bhsd=g_bhsd,
                        k_full_bhsd=k_full,
                        v_full_bhsd=v_full,
                        qb_sel=qb_sel,
                        budget_cap=b_cap,
                    )
                )

                # 1. Pure slc-only (`cmp = 0`):
                u_slc_flat = u_slc_sub.transpose(1, 2).reshape(1, m_tok, 4096).contiguous()
                y_slc = attn_mod.o_proj(u_slc_flat * g_flat)
                dh_slc = post_norm(y_slc)
                _, st_slc = stage2_residual_alignment_loss(y_slc, dh_slc, y_tgt, dh_tgt)
                for km, vm in st_slc.items():
                    acc["slc_only_no_cmp"][km].append(vm)
                acc["slc_only_no_cmp"]["mean_lambda_cmp"].append(0.0)
                per_layer_acc[l_idx]["slc_only_no_cmp"].append(st_slc["total"])

                # 2. NSA independent sigmoid gate:
                y_nsa, dh_nsa, lam_nsa = _forward_stage2_cmp_and_fusion_qblocks(
                    core_l=core_n,
                    o_proj=attn_mod.o_proj,
                    post_norm=post_norm,
                    q_sub=q_sub,
                    gate_sub_bhsd=g_bhsd,
                    gate_sub_flat=g_flat,
                    u_slc_sub=u_slc_sub,
                    lse_slc_sub=lse_slc_sub,
                    k_full=k_full,
                    v_full=v_full,
                    blk_mask_sub=blk_mask_sub,
                    qb_sel=qb_sel,
                    dyadic_level_m=dyadic_m,
                )
                _, st_nsa = stage2_residual_alignment_loss(y_nsa, dh_nsa, y_tgt, dh_tgt)
                for km, vm in st_nsa.items():
                    acc["nsa_sigmoid"][km].append(vm)
                acc["nsa_sigmoid"]["mean_lambda_cmp"].append(float(lam_nsa.mean().item()))
                per_layer_acc[l_idx]["nsa_sigmoid"].append(st_nsa["total"])

                # 3. Convex Online-LSE Partition Merge:
                y_olse, dh_olse, lam_olse = _forward_stage2_cmp_and_fusion_qblocks(
                    core_l=core_o,
                    o_proj=attn_mod.o_proj,
                    post_norm=post_norm,
                    q_sub=q_sub,
                    gate_sub_bhsd=g_bhsd,
                    gate_sub_flat=g_flat,
                    u_slc_sub=u_slc_sub,
                    lse_slc_sub=lse_slc_sub,
                    k_full=k_full,
                    v_full=v_full,
                    blk_mask_sub=blk_mask_sub,
                    qb_sel=qb_sel,
                    dyadic_level_m=dyadic_m,
                )
                _, st_olse = stage2_residual_alignment_loss(y_olse, dh_olse, y_tgt, dh_tgt)
                for km, vm in st_olse.items():
                    acc["online_lse"][km].append(vm)
                acc["online_lse"]["mean_lambda_cmp"].append(float(lam_olse.mean().item()))
                per_layer_acc[l_idx]["online_lse"].append(st_olse["total"])

            del cache, x_by_layer, y_by_layer

        def _sum_m(mk: str) -> dict[str, float]:
            return {
                k: round(sum(vals) / max(1, len(vals)), 6) for k, vals in acc[mk].items()
            }

        s_slc = _sum_m("slc_only_no_cmp")
        s_nsa = _sum_m("nsa_sigmoid")
        s_olse = _sum_m("online_lse")
        results_by_budget[str(b_cap)] = {
            "slc_only_no_cmp": s_slc,
            "nsa_sigmoid": s_nsa,
            "online_lse": s_olse,
            "online_lse_loss_reduction_vs_slc_only_pct": round(
                100.0 * (s_slc["total"] - s_olse["total"]) / max(1e-8, s_slc["total"]),
                3,
            ),
            "online_lse_loss_reduction_vs_nsa_sigmoid_pct": round(
                100.0 * (s_nsa["total"] - s_olse["total"]) / max(1e-8, s_nsa["total"]),
                3,
            ),
            "per_layer_loss": {
                str(l): {
                    mk: round(
                        sum(per_layer_acc[l][mk]) / max(1, len(per_layer_acc[l][mk])),
                        6,
                    )
                    for mk in ("slc_only_no_cmp", "nsa_sigmoid", "online_lse")
                }
                for l in GLOBAL_NOPE_LAYER_INDICES
            },
        }

    return results_by_budget


def run_stage2_residual_alignment_and_ablation(
    model: MuseGlimmerNVFP4CausalLM,
    dataset: SelfReplayShardDataset,
    stage1_cores: nn.ModuleDict,
    num_steps: int = 160,
    lr: float = 2.0e-3,
    min_lr: float = 2.0e-4,
    weight_decay: float = 1e-4,
    budgets: Sequence[int] = (16384, 8192, 4096, 2048),
    max_window_tokens: int = 36864,
    train_qblocks_per_step: int = 12,
    seed: int = 20260902,
    val_holdout_count: int = 4,
) -> tuple[nn.ModuleDict, nn.ModuleDict, dict[str, Any]]:
    """Run paired Stage-2 residual alignment for ``online_lse`` and ``nsa_sigmoid`` (`< 18.5 GiB` VRAM)."""
    t0 = time.time()
    dev = model.device

    cores_online_lse = build_13_layer_hnsar_cores(
        HNSARConfig(fusion_mode="online_lse", prefill_backend="flashinfer_bsr"),
        device=dev,
    )
    cores_online_lse.load_state_dict(stage1_cores.state_dict())

    cores_nsa_sigmoid = build_13_layer_hnsar_cores(
        HNSARConfig(fusion_mode="nsa_sigmoid", prefill_backend="flashinfer_bsr"),
        device=dev,
    )
    copy_attngate_weights_(cores_nsa_sigmoid, stage1_cores)

    for cores_m in (cores_online_lse, cores_nsa_sigmoid):
        for core_mod in cores_m.values():
            assert isinstance(core_mod, HNSARCore)
            for p in core_mod.attn_gate.parameters():
                p.requires_grad_(False)
            for p in core_mod.cmp_branch.parameters():
                p.requires_grad_(True)
            for p in core_mod.fusion.parameters():
                p.requires_grad_(True)

    active_olse_params = count_trainable_parameters(cores_online_lse)
    expected_s2_olse = EXPECTED_CMP_PARAMS_13_LAYERS + EXPECTED_FUSION_PARAMS_13_LAYERS
    if active_olse_params != expected_s2_olse:
        raise RuntimeError(
            f"Expected {expected_s2_olse} active Stage-2 online_lse params, got {active_olse_params}"
        )

    by_fam_val: dict[str, int] = {}
    val_indices: set[int] = set()
    for idx, meta in enumerate(dataset.items):
        fam = str(meta["family"])
        if int(meta["seq_len"]) >= 32768 and fam not in by_fam_val and len(val_indices) < val_holdout_count:
            by_fam_val[fam] = idx
            val_indices.add(idx)
    val_items = [dataset[i] for i in sorted(val_indices)]

    pre_s2_eval = evaluate_stage2_fusion_ablation_layerwise(
        model=model,
        cores_online_lse=cores_online_lse,
        cores_nsa_sigmoid=cores_nsa_sigmoid,
        eval_items=val_items,
        budgets=budgets,
        max_window_tokens=max_window_tokens,
    )
    print(
        "[Stage 2] Pre-train layerwise val @ 4k: "
        f"slc_only={pre_s2_eval.get('4096', {}).get('slc_only_no_cmp', {}).get('total', 0.0):.5f}, "
        f"nsa_sigmoid={pre_s2_eval.get('4096', {}).get('nsa_sigmoid', {}).get('total', 0.0):.5f}, "
        f"online_lse={pre_s2_eval.get('4096', {}).get('online_lse', {}).get('total', 0.0):.5f}",
        flush=True,
    )

    sched_gt16k = [
        i
        for i in build_stratified_replay_schedule(
            dataset, num_steps=num_steps * 2, seed=seed + 11, min_seq_len=32768
        )
        if i not in val_indices
    ]
    sched_gt8k = [
        i
        for i in build_stratified_replay_schedule(
            dataset, num_steps=num_steps * 2, seed=seed + 23, min_seq_len=16384
        )
        if i not in val_indices
    ]
    sched_all = [
        i
        for i in build_stratified_replay_schedule(
            dataset, num_steps=num_steps * 2, seed=seed + 37, min_seq_len=8192
        )
        if i not in val_indices
    ]
    if not sched_gt16k:
        sched_gt16k = build_stratified_replay_schedule(
            dataset, num_steps=num_steps, seed=seed + 11, min_seq_len=8192
        )
    if not sched_gt8k:
        sched_gt8k = sched_gt16k
    if not sched_all:
        sched_all = sched_gt8k

    opt_olse: dict[int, torch.optim.AdamW] = {}
    opt_nsa: dict[int, torch.optim.AdamW] = {}
    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
        c_o = cores_online_lse[str(l_idx)]
        c_n = cores_nsa_sigmoid[str(l_idx)]
        opt_olse[l_idx] = torch.optim.AdamW(
            [p for p in c_o.parameters() if p.requires_grad],
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )
        opt_nsa[l_idx] = torch.optim.AdamW(
            [p for p in c_n.parameters() if p.requires_grad],
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )

    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    cores_online_lse.train()
    cores_nsa_sigmoid.train()

    b_set = [int(b) for b in budgets]
    pattern = (
        [8192, 4096, 2048, 16384, 4096, 8192, 2048, 4096]
        if set(b_set) >= {16384, 8192, 4096, 2048}
        else list(b_set)
    )
    budget_cycle = [pattern[i % len(pattern)] for i in range(num_steps)]

    warmup_steps = max(1, min(12, num_steps // 8))
    cur_16k, cur_8k, cur_all = 0, 0, 0
    loss_curve: list[dict[str, Any]] = []
    tokens_streamed = 0

    for step_idx in range(num_steps):
        if step_idx < warmup_steps:
            cur_lr = lr * float(step_idx + 1) / float(warmup_steps)
        else:
            prog = float(step_idx - warmup_steps) / float(
                max(1, num_steps - warmup_steps)
            )
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

        for opt_map in (opt_olse, opt_nsa):
            for opt in opt_map.values():
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

        b_cap = budget_cycle[step_idx]
        if b_cap >= 16384:
            ds_idx = sched_gt16k[cur_16k % len(sched_gt16k)]
            cur_16k += 1
            win_cap = min(max_window_tokens, 32768)
        elif b_cap >= 8192:
            ds_idx = sched_gt8k[cur_8k % len(sched_gt8k)]
            cur_8k += 1
            win_cap = min(max_window_tokens, 24576)
        else:
            if step_idx % 4 == 3 and len(sched_gt16k) > 0:
                ds_idx = sched_gt16k[cur_16k % len(sched_gt16k)]
                cur_16k += 1
                win_cap = max_window_tokens
            else:
                ds_idx = sched_all[cur_all % len(sched_all)]
                cur_all += 1
                win_cap = min(max_window_tokens, 16384)

        item = dataset[ds_idx]
        seq_ids, loss_mask = extract_sink_and_tail_window(
            item["input_ids"], item["loss_mask"], max_window_tokens=win_cap
        )
        s_len = (int(seq_ids.shape[0]) // 64) * 64
        seq_ids = seq_ids[:s_len]
        loss_mask = loss_mask[:s_len]
        eff_b = b_cap if b_cap < s_len else max(1024, s_len // 2)
        tokens_streamed += s_len

        qb_sel = _select_active_sparse_query_blocks(
            seq_len=s_len,
            budget_cap=eff_b,
            loss_mask_1d=loss_mask,
            max_query_blocks=train_qblocks_per_step,
            device=dev,
        )
        cap_pos = (
            qb_sel.unsqueeze(1) * 64 + torch.arange(64, device=dev).unsqueeze(0)
        ).reshape(-1)

        cache, x_by_layer, y_by_layer = capture_dense_teacher_global_snapshots(
            model=model,
            seq_ids_1d=seq_ids,
            capture_positions_1d=cap_pos,
            prefill_chunk_size=4096,
            capture_y_output=True,
        )

        step_olse_losses: dict[int, float] = {}
        step_nsa_losses: dict[int, float] = {}
        step_lam_olse: list[float] = []
        step_lam_nsa: list[float] = []

        for l_idx in GLOBAL_NOPE_LAYER_INDICES:
            attn_mod = model.layers[l_idx].self_attn
            post_norm = model.layers[l_idx].post_attention_layernorm
            x_sub = x_by_layer[l_idx]
            y_tgt = y_by_layer[l_idx]
            k_full = cache.layers[l_idx].keys
            v_full = cache.layers[l_idx].values

            with torch.no_grad():
                dh_tgt = post_norm(y_tgt).detach()
                m_tok = int(x_sub.shape[1])
                q = attn_mod.q_proj(x_sub).view(1, m_tok, 32, 128).transpose(1, 2)
                sf = float(getattr(attn_mod, "qk_scale_factor", 3.87))
                q_sub = (attn_mod.qk_norm(q) * sf).detach()
                g_flat = torch.sigmoid(attn_mod.gate_proj(x_sub)).detach()
                g_bhsd = g_flat.view(1, m_tok, 32, 128).transpose(1, 2).detach()
                del q

                core_o = cores_online_lse[str(l_idx)]
                core_n = cores_nsa_sigmoid[str(l_idx)]
                assert isinstance(core_o, HNSARCore) and isinstance(core_n, HNSARCore)

                u_slc_sub, lse_slc_sub, blk_mask_sub, dyadic_m = (
                    _compute_exact_block_sparse_slc_on_qblocks(
                        core_l=core_o,
                        q_sub_bhsd=q_sub,
                        gate_sub_bhsd=g_bhsd,
                        k_full_bhsd=k_full,
                        v_full_bhsd=v_full,
                        qb_sel=qb_sel,
                        budget_cap=eff_b,
                    )
                )

            # 1. Step `online_lse`:
            oo = opt_olse[l_idx]
            oo.zero_grad(set_to_none=True)
            y_o, dh_o, lam_o = _forward_stage2_cmp_and_fusion_qblocks(
                core_l=core_o,
                o_proj=attn_mod.o_proj,
                post_norm=post_norm,
                q_sub=q_sub,
                gate_sub_bhsd=g_bhsd,
                gate_sub_flat=g_flat,
                u_slc_sub=u_slc_sub,
                lse_slc_sub=lse_slc_sub,
                k_full=k_full,
                v_full=v_full,
                blk_mask_sub=blk_mask_sub,
                qb_sel=qb_sel,
                dyadic_level_m=dyadic_m,
            )
            loss_o, _ = stage2_residual_alignment_loss(y_o, dh_o, y_tgt, dh_tgt)
            loss_o.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in core_o.parameters() if p.requires_grad], max_norm=1.0
            )
            oo.step()
            step_olse_losses[l_idx] = float(loss_o.detach().item())
            step_lam_olse.append(float(lam_o.detach().mean().item()))
            del y_o, dh_o, lam_o, loss_o

            # 2. Step `nsa_sigmoid` on identical inputs:
            on = opt_nsa[l_idx]
            on.zero_grad(set_to_none=True)
            y_n, dh_n, lam_n = _forward_stage2_cmp_and_fusion_qblocks(
                core_l=core_n,
                o_proj=attn_mod.o_proj,
                post_norm=post_norm,
                q_sub=q_sub,
                gate_sub_bhsd=g_bhsd,
                gate_sub_flat=g_flat,
                u_slc_sub=u_slc_sub,
                lse_slc_sub=lse_slc_sub,
                k_full=k_full,
                v_full=v_full,
                blk_mask_sub=blk_mask_sub,
                qb_sel=qb_sel,
                dyadic_level_m=dyadic_m,
            )
            loss_n, _ = stage2_residual_alignment_loss(y_n, dh_n, y_tgt, dh_tgt)
            loss_n.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in core_n.parameters() if p.requires_grad], max_norm=1.0
            )
            on.step()
            step_nsa_losses[l_idx] = float(loss_n.detach().item())
            step_lam_nsa.append(float(lam_n.detach().mean().item()))
            del y_n, dh_n, lam_n, loss_n, q_sub, g_flat, g_bhsd, u_slc_sub, lse_slc_sub, blk_mask_sub

        del cache, x_by_layer, y_by_layer

        mean_o = sum(step_olse_losses.values()) / float(len(step_olse_losses))
        mean_n = sum(step_nsa_losses.values()) / float(len(step_nsa_losses))
        lam_o_avg = sum(step_lam_olse) / float(len(step_lam_olse))
        lam_n_avg = sum(step_lam_nsa) / float(len(step_lam_nsa))

        loss_curve.append(
            {
                "step": step_idx + 1,
                "seq_len": s_len,
                "budget_cap": eff_b,
                "family": str(item["family"]),
                "bucket": str(item["bucket"]),
                "lr": round(cur_lr, 7),
                "online_lse_loss": round(mean_o, 6),
                "nsa_sigmoid_loss": round(mean_n, 6),
                "online_lse_mean_lambda_cmp": round(lam_o_avg, 5),
                "nsa_sigmoid_mean_lambda_cmp": round(lam_n_avg, 5),
            }
        )
        if (step_idx + 1) % max(1, min(10, num_steps // 6)) == 0 or step_idx == 0:
            print(
                f"[Stage 2] step {step_idx + 1:3d}/{num_steps} | S={s_len:5d} B={eff_b:5d} "
                f"({item['family'][:12]}) | online_lse={mean_o:.5f} (lam={lam_o_avg:.3f}) vs "
                f"nsa_sigmoid={mean_n:.5f} (lam={lam_n_avg:.3f})",
                flush=True,
            )
        if (step_idx + 1) % 16 == 0 and dev.type == "cuda":
            torch.cuda.empty_cache()

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        if dev.type == "cuda"
        else 0.0
    )

    post_s2_eval = evaluate_stage2_fusion_ablation_layerwise(
        model=model,
        cores_online_lse=cores_online_lse,
        cores_nsa_sigmoid=cores_nsa_sigmoid,
        eval_items=val_items,
        budgets=budgets,
        max_window_tokens=max_window_tokens,
    )
    for b_str, b_res in post_s2_eval.items():
        print(
            f"[Stage 2] Post-train val @ B={b_str}: "
            f"slc_only={b_res['slc_only_no_cmp']['total']:.5f}, "
            f"nsa_sigmoid={b_res['nsa_sigmoid']['total']:.5f}, "
            f"online_lse={b_res['online_lse']['total']:.5f} "
            f"(online_lse beats slc_only by {b_res['online_lse_loss_reduction_vs_slc_only_pct']:+.2f}%, "
            f"beats nsa_sigmoid by {b_res['online_lse_loss_reduction_vs_nsa_sigmoid_pct']:+.2f}%)",
            flush=True,
        )

    for cores_m in (cores_online_lse, cores_nsa_sigmoid):
        for p in cores_m.parameters():
            p.requires_grad_(True)
        cores_m.eval()

    summary = {
        "num_steps": int(num_steps),
        "tokens_streamed": int(tokens_streamed),
        "budgets_trained": [int(b) for b in budgets],
        "trainable_params_online_lse_stage2": int(active_olse_params),
        "total_params_online_lse_13layers": count_trainable_parameters(cores_online_lse),
        "total_params_nsa_sigmoid_13layers": count_trainable_parameters(cores_nsa_sigmoid),
        "lr_init": float(lr),
        "lr_final": float(min_lr),
        "max_window_tokens": int(max_window_tokens),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "elapsed_seconds": round(time.time() - t0, 2),
        "pre_train_layerwise_val": pre_s2_eval,
        "post_train_layerwise_val": post_s2_eval,
        "loss_curve": loss_curve,
    }
    return cores_online_lse, cores_nsa_sigmoid, summary


def run_stage12_pipeline(
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    calibrated_qhead_json: str | Path = DEFAULT_CALIBRATED_QHEAD_JSON,
    persistent_checkpoint_dir: str | Path = DEFAULT_PERSISTENT_CHECKPOINT_DIR,
    stage1_steps: int = 100,
    stage2_steps: int = 160,
    stage1_lr: float = 1.5e-3,
    stage2_lr: float = 2.0e-3,
    stage1_max_window: int = 16384,
    stage2_max_window: int = 36864,
    output_metrics_json: str | Path | None = None,
    model: MuseGlimmerNVFP4CausalLM | None = None,
) -> dict[str, Any]:
    """Execute full Stage 1 + Stage 2 + Controlled Fusion Ablation and save persistent `.pt` routers."""
    t_all = time.time()
    ckpt_root = assert_not_inside_readonly_models(persistent_checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    owns_model = model is None
    if model is None:
        print(
            "[Stage 1-2] Loading frozen MuseGlimmerNVFP4CausalLM (14.594 GiB text-only NVFP4)...",
            flush=True,
        )
        model = MuseGlimmerNVFP4CausalLM.from_pretrained(
            checkpoint_dir=checkpoint_dir,
            device="cuda",
            attn_implementation="flash_attention_2",
        )

    dataset = SelfReplayShardDataset(
        manifest_path=manifest_path,
        verify_checksums=False,
    )
    print(
        f"[Stage 1-2] Loaded SelfReplayShardDataset (train split only): "
        f"{len(dataset)} trajectories, {dataset.manifest['total_tokens']:,} tokens.",
        flush=True,
    )

    base_cores = build_13_layer_hnsar_cores(
        HNSARConfig(fusion_mode="online_lse", prefill_backend="flex"),
        device=model.device,
    )
    if count_trainable_parameters(base_cores) != EXPECTED_TOTAL_PARAMS_13_LAYERS:
        raise RuntimeError(
            f"H-NSAR parameter count mismatch: {count_trainable_parameters(base_cores)} != {EXPECTED_TOTAL_PARAMS_13_LAYERS}"
        )
    seed_meta = seed_hnsar_cores_from_calibrated_json(
        base_cores, calibrated_qhead_json, seed_delta_lh=True
    )
    print(f"[Stage 1-2] Seeded 13 Global routers from {calibrated_qhead_json}: {seed_meta}", flush=True)

    s1_metrics = run_stage1_block_kl_warmup(
        model=model,
        dataset=dataset,
        cores=base_cores,
        num_steps=stage1_steps,
        lr=stage1_lr,
        min_lr=stage1_lr * 0.1,
        max_window_tokens=stage1_max_window,
    )
    s1_ckpt_meta = save_hnsar_router_checkpoint(
        cores=base_cores,
        checkpoint_path=ckpt_root / "stage1_hnsar_routers.pt",
        stage="stage1_block_kl_warmup",
        fusion_mode="online_lse",
        extra_metadata={
            "seed_info": seed_meta,
            "pre_warmup_val": s1_metrics["pre_warmup_val"],
            "post_warmup_val": s1_metrics["post_warmup_val"],
        },
    )
    print(f"[Stage 1] Saved checkpoint: {s1_ckpt_meta}", flush=True)

    cores_online_lse, cores_nsa_sigmoid, s2_metrics = (
        run_stage2_residual_alignment_and_ablation(
            model=model,
            dataset=dataset,
            stage1_cores=base_cores,
            num_steps=stage2_steps,
            lr=stage2_lr,
            min_lr=stage2_lr * 0.1,
            budgets=(16384, 8192, 4096, 2048),
            max_window_tokens=stage2_max_window,
        )
    )
    s2_olse_ckpt_meta = save_hnsar_router_checkpoint(
        cores=cores_online_lse,
        checkpoint_path=ckpt_root / "stage2_online_lse_routers.pt",
        stage="stage2_residual_alignment",
        fusion_mode="online_lse",
        extra_metadata={
            "post_train_layerwise_val": s2_metrics["post_train_layerwise_val"],
        },
    )
    s2_nsa_ckpt_meta = save_hnsar_router_checkpoint(
        cores=cores_nsa_sigmoid,
        checkpoint_path=ckpt_root / "stage2_nsa_sigmoid_routers.pt",
        stage="stage2_residual_alignment_ablation",
        fusion_mode="nsa_sigmoid",
        extra_metadata={
            "post_train_layerwise_val": s2_metrics["post_train_layerwise_val"],
        },
    )
    print(f"[Stage 2] Saved online_lse checkpoint: {s2_olse_ckpt_meta}", flush=True)
    print(f"[Stage 2] Saved nsa_sigmoid checkpoint: {s2_nsa_ckpt_meta}", flush=True)

    payload = {
        "schema_version": "1.0",
        "seeding": seed_meta,
        "checkpoints": {
            "stage1_hnsar_routers": s1_ckpt_meta,
            "stage2_online_lse_routers": s2_olse_ckpt_meta,
            "stage2_nsa_sigmoid_routers": s2_nsa_ckpt_meta,
        },
        "stage1_warmup": s1_metrics,
        "stage2_residual_and_fusion_ablation": s2_metrics,
        "stage12_total_elapsed_seconds": round(time.time() - t_all, 2),
    }

    if output_metrics_json is not None:
        out_json = assert_not_inside_readonly_models(output_metrics_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if owns_model:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 9 (Stages 1 & 2): H-NSAR GQA Block-64 KL warmup, Stage-2 residual alignment, and Online-LSE vs NSA-Sigmoid ablation."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_NVFP4_CHECKPOINT,
        help="Read-only Muse-Glimmer-1.5-30B-NVFP4 checkpoint directory.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to configs/self_replay_manifest.json.",
    )
    parser.add_argument(
        "--calibrated-json",
        type=str,
        default=str(DEFAULT_CALIBRATED_QHEAD_JSON),
        help="Path to Task 7 calibrated_qhead_weights.json.",
    )
    parser.add_argument(
        "--persistent-checkpoint-dir",
        type=str,
        default=str(DEFAULT_PERSISTENT_CHECKPOINT_DIR),
        help="Persistent directory outside task worktree for trained router .pt files.",
    )
    parser.add_argument("--stage1-steps", type=int, default=100)
    parser.add_argument("--stage2-steps", type=int, default=160)
    parser.add_argument("--stage1-lr", type=float, default=1.5e-3)
    parser.add_argument("--stage2-lr", type=float, default=2.0e-3)
    parser.add_argument("--stage1-max-window", type=int, default=16384)
    parser.add_argument("--stage2-max-window", type=int, default=36864)
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save Stage 1-2 training & ablation JSON summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    res = run_stage12_pipeline(
        checkpoint_dir=args.checkpoint_dir,
        manifest_path=args.manifest_path,
        calibrated_qhead_json=args.calibrated_json,
        persistent_checkpoint_dir=args.persistent_checkpoint_dir,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        stage1_max_window=args.stage1_max_window,
        stage2_max_window=args.stage2_max_window,
        output_metrics_json=args.output_json,
    )
    print(
        f"[Stage 1-2] Complete in {res['stage12_total_elapsed_seconds']}s | "
        f"Stage-1 peak VRAM={res['stage1_warmup']['peak_vram_gib']} GiB, "
        f"Stage-2 peak VRAM={res['stage2_residual_and_fusion_ablation']['peak_vram_gib']} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
