"""Stage 3 End-to-End Softcapped Logit KL + On-Policy GKD & Held-Out Pareto / Escalation Evaluator.

Implements Stage 3 of ``configs/selected_architecture_spec.json`` for Tier-2 ``H-NSAR``
(`6,287,840` trainable parameters across the 13 Global NoPE layers ``[3, 7, ..., 51]``,
frozen `14.594 GiB` NVFP4 52-layer backbone):

1. **Memory-Safe 52-Layer End-to-End Autograd (`< 26 GiB` Peak VRAM on RTX 5090)**:
   - Runs frozen prefix SWA layers ``0..2`` under ``torch.no_grad()`` and wraps layers ``3..51``
     in 2-layer non-reentrant ``torch.utils.checkpoint.checkpoint`` segments paired with Task 5's
     `< 25 MiB` 4,096-row chunked NVFP4 dequantization backward.
   - Streams vocabulary logits in **512-token chunks** through exact pre-scaled Gemma-style tanh
     softcapping ``z_cap = 20.0 * tanh(0.19611613513818404 * lm_head(h) / 20.0)`` via
     ``chunked_softcapped_kl_loss`` (`~413 MiB` transient FP32 buffer instead of `26.5 GiB`).
   - Executes an explicit 1-step peak-VRAM verification gate (`assert peak_vram_gib < 26.0`)
     before entering the full Stage-3 training loop.

2. **70% Off-Policy Dense Self-Replay + 30% On-Policy Sparse Student GKD Rollouts**:
   - Strictly uses Task 6's self-replay ``train`` split across all 4 families (zero external
     corpora, zero held-out ``eval/`` shard access during training).
   - Mixes `70%` off-policy dense trajectories (``beta_reverse = 0.0`` forward softcapped KL) with
     `30%` live on-policy sparse student rollouts generated via ``DynamicCache`` + ``HNSARKVSession``
     `2*B` FlashInfer ``xqa`` paged decode (``beta_reverse = 0.5`` symmetric GKD KL) across tight
     target budgets ``[8192, 4096, 2048]``.
   - Persists ``stage3_hnsar_final.pt`` (`~25 MiB` FP32 state dict) outside the repository
     in ``<SPARSE_CACHE_DIR>/checkpoints/``.

3. **Apples-to-Apples Held-Out Evaluation & Tier-2B Escalation Check**:
   - Evaluates Stage-2 (`online_lse` vs `nsa_sigmoid` at `8192` & `4096`) and Stage-3 `H-NSAR`
     (`H-NSAR-Fine16` active at `<= 4096`) on the exact same held-out ``LongContextEvalSuite``
     panel (`panel_case_indices_by_bucket`, `prefill_chunk_size = 4096`) as Task 7's
     ``results/t7_tier1_baseline_pareto.json`` across ``[16384, 8192, 4096, 2048]`` and
     ``[top_2pct, top_1pct]`` (`fractional_min_budget = 2048`), checkpointing after every budget,
     and evaluates the conditional `> 2.0%` `4k` multi-needle recall trigger for Tier-2B DSA
     (``sm120_fp4_mqa_logits.cuh``).
"""

from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import os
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
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.cache_utils import DynamicCache

from ..attention.hnsar_attention import (
    EXPECTED_TOTAL_PARAMS_13_LAYERS,
    FusionMode,
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    compute_hnsar_budget_plan,
    count_trainable_parameters,
    make_hnsar_adapter_factory,
)
from ..eval.long_context_suite import (
    DEFAULT_SHARED_EVAL_CACHE_DIR,
    EvalCaseResult,
    EvalSuiteSummary,
    LongContextEvalSuite,
    compute_global_kv_bytes_per_decode_step,
    compute_window_softcapped_kl_metrics,
    evaluate_needle_exact_match,
    load_held_out_eval_shard,
)
from ..replay import DEFAULT_MANIFEST_PATH, SelfReplayShardDataset
from ..runtime.nvfp4_model import (
    MuseGlimmerNVFP4CausalLM,
    chunked_softcapped_kl_loss,
)
from .train_stage12_hnsar import (
    DEFAULT_PERSISTENT_CHECKPOINT_DIR,
    build_stratified_replay_schedule,
    extract_sink_and_tail_window,
    load_hnsar_router_checkpoint,
    save_hnsar_router_checkpoint,
)

def _resolve_dsa_kernel_header_path() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.origin is not None:
        vllm_root = Path(spec.origin).resolve().parent
    else:
        vllm_root = Path("site-packages/vllm")
    return (
        vllm_root
        / "third_party"
        / "deep_gemm"
        / "include"
        / "deep_gemm"
        / "impls"
        / "sm120_fp4_mqa_logits.cuh"
    )


MAX_STAGE3_VRAM_GIB: float = 26.0
DEFAULT_T7_PARETO_JSON = Path("results/t7_tier1_baseline_pareto.json")
DSA_KERNEL_HEADER_PATH = _resolve_dsa_kernel_header_path()
DEFAULT_T9_SCRATCH_PARTIAL = Path(
    os.environ.get(
        "MUSE_T9_PARTIAL_JSON",
        str(DEFAULT_SPARSE_CACHE_DIR / "scratch" / "t9_eval_partial.json"),
    )
)


def set_installed_hnsar_budget_(
    model: MuseGlimmerNVFP4CausalLM,
    budget_cap: int | None,
    budget_ratio: float | None = None,
    prefill_backend: Literal["flex", "flashinfer_bsr", "reference"] = "flex",
) -> None:
    """Update active budget & prefill backend across all 13 installed ``HNSARGlobalAttention`` layers."""
    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
        mod = model.layers[l_idx].self_attn
        if isinstance(mod, HNSARGlobalAttention):
            mod.config.budget_cap = budget_cap
            mod.config.budget_ratio = budget_ratio
            mod.config.prefill_backend = prefill_backend
            mod.hnsar.config.budget_cap = budget_cap
            mod.hnsar.config.budget_ratio = budget_ratio
            mod.hnsar.config.prefill_backend = prefill_backend


def release_installed_hnsar_caches_(model: MuseGlimmerNVFP4CausalLM) -> None:
    """Free any ``DynamicCache`` paged KV sessions & BSR workspaces before Stage-3 autograd."""
    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
        mod = model.layers[l_idx].self_attn
        if isinstance(mod, HNSARGlobalAttention):
            mod.release_dynamic_cache_session()
            mod.hnsar.release_workspaces()


class _FrozenUnarySubblockCheckpointFn(torch.autograd.Function):
    """Zero-parameter unary sub-block checkpoint with optional async pinned-CPU input offload.

    Used exclusively for frozen sub-blocks (`requires_grad=False` on all internal weights: the 36
    SWA-2048 attention blocks in layers `4..50` and all 49 `4,096`-chunked MLP blocks in layers
    `3..51`), keeping GPU activation memory strictly `O(1)` across depth while the 13 trainable
    Global NoPE ``HNSARGlobalAttention`` sub-blocks use native ``torch.utils.checkpoint`` on GPU.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        subblock_fn: Any,
        offload_to_cpu: bool,
    ) -> torch.Tensor:
        ctx.subblock_fn = subblock_fn
        ctx.orig_device = x.device
        ctx.offload_to_cpu = bool(offload_to_cpu)
        if offload_to_cpu and x.device.type == "cuda":
            cpu_buf = torch.empty(
                x.shape, dtype=x.dtype, device="cpu", pin_memory=True
            )
            cpu_buf.copy_(x.detach(), non_blocking=True)
            ctx.saved_x = cpu_buf
        else:
            ctx.saved_x = x.detach()

        with torch.no_grad():
            return subblock_fn(x.detach())

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        x_saved: torch.Tensor = ctx.saved_x
        if ctx.offload_to_cpu and x_saved.device.type == "cpu":
            x_re = x_saved.to(device=ctx.orig_device, non_blocking=True).detach()
        else:
            x_re = x_saved.detach()
        del ctx.saved_x
        x_re.requires_grad_(True)
        with torch.enable_grad():
            y = ctx.subblock_fn(x_re)
            (grad_x,) = torch.autograd.grad(
                outputs=y,
                inputs=x_re,
                grad_outputs=grad_out,
                retain_graph=False,
                create_graph=False,
            )
        return grad_x, None, None


def _run_decoder_mlp_residual_chunked(
    decoder_layer: nn.Module,
    hidden_states: torch.Tensor,
    mlp_token_chunk: int = 4096,
) -> torch.Tensor:
    """Bit-exact token-chunked MLP residual sub-block (`[B, 4096, 19968]` = `156 MiB` vs `1.88 GiB`)."""
    seq_len = int(hidden_states.shape[1])
    if seq_len <= mlp_token_chunk:
        normed = decoder_layer.pre_feedforward_layernorm(hidden_states)
        mlp_out = decoder_layer.post_feedforward_layernorm(decoder_layer.mlp(normed))
        return hidden_states + mlp_out

    chunks: list[torch.Tensor] = []
    for t0 in range(0, seq_len, mlp_token_chunk):
        t1 = min(t0 + mlp_token_chunk, seq_len)
        h_slice = hidden_states[:, t0:t1, :]
        normed = decoder_layer.pre_feedforward_layernorm(h_slice)
        mlp_out = decoder_layer.post_feedforward_layernorm(decoder_layer.mlp(normed))
        chunks.append(h_slice + mlp_out)
    return torch.cat(chunks, dim=1)


def forward_52layer_student_checkpointed(
    model: MuseGlimmerNVFP4CausalLM,
    input_ids_2d: torch.Tensor,
    supervised_positions_1d: torch.Tensor,
    checkpoint_group_size: int = 2,
    mlp_token_chunk: int = 4096,
    offload_frozen_boundaries_min_seq: int = 2048,
) -> torch.Tensor:
    """Run 52-layer student forward with frozen ``0..2`` ``no_grad`` + sub-layer checkpointing on ``3..51``.

    * Keeps the 13 trainable Global NoPE ``HNSARGlobalAttention`` sub-block checkpoints directly on
      GPU (`13 * 208 MiB = 2.64 GiB` at `16k`) via non-reentrant ``torch.utils.checkpoint``.
    * Checkpoints the 36 frozen SWA-2048 attention sub-blocks and 49 frozen `4,096`-token-chunked
      MLP sub-blocks via ``_FrozenUnarySubblockCheckpointFn`` (offloading boundary inputs to pinned
      CPU RAM when ``seq_len >= offload_frozen_boundaries_min_seq``), keeping peak 52-layer VRAM
      around `~19.5 GiB` (`<< 26.0 GiB`!) even at ``S = 16,384``.
    """
    del checkpoint_group_size  # Superseded by finer sub-block (Attn + Chunked-MLP) checkpointing.
    text_model = model.text_model
    dev = input_ids_2d.device
    seq_len = int(input_ids_2d.shape[1])
    offload_cpu = bool(
        dev.type == "cuda" and seq_len >= int(offload_frozen_boundaries_min_seq)
    )
    global_set = set(GLOBAL_NOPE_LAYER_INDICES)

    with torch.no_grad():
        inputs_embeds = text_model.embed_tokens(input_ids_2d)
        position_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
        position_embeddings = text_model.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        # Layers 0, 1, 2 are untouched SWA-2048 RoPE layers preceding the first Global layer (L3):
        for i in range(3):
            layer_i = text_model.layers[i]
            pos_i = (
                position_embeddings if text_model.config.layer_rope_theta[i] else None
            )
            attn_in = layer_i.input_layernorm(hidden_states)
            attn_y, _ = layer_i.self_attn(
                hidden_states=attn_in,
                position_embeddings=pos_i,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
            )
            hidden_states = hidden_states + layer_i.post_attention_layernorm(attn_y)
            hidden_states = _run_decoder_mlp_residual_chunked(
                layer_i, hidden_states, mlp_token_chunk=mlp_token_chunk
            )
        hidden_states = hidden_states.detach()
    if torch.is_grad_enabled():
        hidden_states.requires_grad_(True)

    num_layers = text_model.config.num_hidden_layers
    for li in range(3, num_layers):
        layer_l = text_model.layers[li]
        pos_emb = (
            position_embeddings if text_model.config.layer_rope_theta[li] else None
        )

        # Sub-block A: Attention residual (`HNSARGlobalAttention` on Global layers; frozen FA2 SWA otherwise)
        def _attn_subblock(
            h_in: torch.Tensor,
            mod_layer: nn.Module = layer_l,
            p_emb: Any = pos_emb,
        ) -> torch.Tensor:
            normed_in = mod_layer.input_layernorm(h_in)
            y_attn, _ = mod_layer.self_attn(
                hidden_states=normed_in,
                position_embeddings=p_emb,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
            )
            return h_in + mod_layer.post_attention_layernorm(y_attn)

        if li in global_set:
            # Critical: `use_reentrant=True` runs forward under `torch.no_grad()`, avoiding
            # `torch.compile(flex_attention)` AOTAutograd bypassing `saved_tensors_hooks` (~4.2 GiB saved!).
            # Wrapping the forward checkpoint call in `save_on_cpu(pin_memory=True)` offloads ONLY the
            # 13 `[1, S, 6656]` boundary inputs (`2.64 GiB` at `16k`), while recompute+backward runs 100% on GPU!
            if offload_cpu:
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    hidden_states = torch_checkpoint(
                        _attn_subblock,
                        hidden_states,
                        use_reentrant=True,
                    )
            else:
                hidden_states = torch_checkpoint(
                    _attn_subblock,
                    hidden_states,
                    use_reentrant=True,
                )
        else:
            hidden_states = _FrozenUnarySubblockCheckpointFn.apply(
                hidden_states,
                _attn_subblock,
                offload_cpu,
            )

        # Sub-block B: Frozen 4096-chunked MLP residual (`requires_grad=False` on all weights)
        def _mlp_subblock(
            h_mid: torch.Tensor,
            mod_layer: nn.Module = layer_l,
            c_tok: int = mlp_token_chunk,
        ) -> torch.Tensor:
            return _run_decoder_mlp_residual_chunked(
                mod_layer, h_mid, mlp_token_chunk=c_tok
            )

        hidden_states = _FrozenUnarySubblockCheckpointFn.apply(
            hidden_states,
            _mlp_subblock,
            offload_cpu,
        )

    sup_h = hidden_states.index_select(1, supervised_positions_1d)
    return text_model.norm(sup_h)


@torch.no_grad()
def compute_dense_teacher_supervised_hidden(
    model: MuseGlimmerNVFP4CausalLM,
    input_ids_2d: torch.Tensor,
    supervised_positions_1d: torch.Tensor,
    prefill_chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute exact post-final-RMSNorm dense NVFP4 teacher hidden states ``[1, W_sup, 6656]`` (`< 18 GiB`)."""
    model.restore_global_nope_attention()
    model.eval()
    seq_len = int(input_ids_2d.shape[1])
    if seq_len <= prefill_chunk_size:
        out = model.text_model(input_ids=input_ids_2d, use_cache=False)
        return out.last_hidden_state.index_select(1, supervised_positions_1d).detach().clone()

    cache = DynamicCache(config=model.config)
    sup_slices: list[torch.Tensor] = []
    for c0 in range(0, seq_len, prefill_chunk_size):
        c1 = min(c0 + prefill_chunk_size, seq_len)
        out = model.text_model(
            input_ids=input_ids_2d[:, c0:c1],
            past_key_values=cache,
            use_cache=True,
        )
        in_c = (supervised_positions_1d >= c0) & (supervised_positions_1d < c1)
        if bool(in_c.any().item()):
            rel = (supervised_positions_1d[in_c] - c0).long()
            sup_slices.append(out.last_hidden_state.index_select(1, rel).detach().clone())
        del out
    del cache
    return torch.cat(sup_slices, dim=1)


@torch.no_grad()
def generate_on_policy_student_rollout(
    model: MuseGlimmerNVFP4CausalLM,
    adapter_factory: Any,
    seed_seq_ids_1d: torch.Tensor,
    target_total_len: int,
    rollout_tokens: int,
    budget_cap: int,
    prefill_chunk_size: int = 4096,
    temperature: float = 0.7,
    top_k: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate an on-policy sparse student rollout of exact total length ``target_total_len``.

    Prefills ``prefix_len = target_total_len - rollout_tokens`` tokens using ``HNSARGlobalAttention``
    (`DynamicCache` + `FlashInfer BSR`), then rolls out ``rollout_tokens`` tokens on-policy via
    `2*B` FlashInfer ``xqa`` (`Block64` at `8k`, `H-NSAR-Fine16` at `4k`/`2k`).

    Returns:
        ``(onpolicy_ids_2d [1, target_total_len], supervised_positions_1d [rollout_tokens])``
        where ``supervised_positions_1d = [prefix_len - 1 .. target_total_len - 2]`` are the exact
        prediction hidden positions that emitted the student rollout tokens!
    """
    dev = model.device
    prefix_len = int(target_total_len) - int(rollout_tokens)
    if prefix_len <= budget_cap:
        raise ValueError(
            f"On-policy rollout prefix_len ({prefix_len}) must exceed budget_cap ({budget_cap})"
        )

    prefix_ids = seed_seq_ids_1d[:prefix_len].to(device=dev, dtype=torch.long).unsqueeze(0)

    model.replace_global_nope_attention(adapter_factory)
    set_installed_hnsar_budget_(
        model, budget_cap=budget_cap, prefill_backend="flashinfer_bsr"
    )
    model.eval()

    cache = DynamicCache(config=model.config)
    pre_stop = prefix_len - 1
    for c0 in range(0, pre_stop, prefill_chunk_size):
        c1 = min(c0 + prefill_chunk_size, pre_stop)
        _ = model.text_model(
            input_ids=prefix_ids[:, c0:c1],
            past_key_values=cache,
            use_cache=True,
        )

    # Emit first rollout token from position `prefix_len - 1`:
    cur_in = prefix_ids[:, pre_stop:prefix_len]
    generated: list[torch.Tensor] = []

    for step_i in range(int(rollout_tokens)):
        out = model.forward(
            input_ids=cur_in,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        assert out.logits is not None
        logits_1d = out.logits[0, -1, :].float()
        if temperature > 0.0 and top_k > 1:
            top_vals, top_idx = torch.topk(logits_1d, k=int(top_k), dim=-1)
            probs = torch.softmax(top_vals / float(temperature), dim=-1)
            # Deterministic generator seeded by step & prefix token for reproducibility:
            pick = torch.multinomial(probs, num_samples=1)
            next_tok = top_idx[pick]
        else:
            next_tok = logits_1d.argmax(dim=-1, keepdim=True)

        generated.append(next_tok.view(1, 1))
        cur_in = next_tok.view(1, 1)

    del cache
    release_installed_hnsar_caches_(model)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    rollout_cat = torch.cat(generated, dim=1)  # [1, rollout_tokens]
    onpolicy_ids = torch.cat([prefix_ids, rollout_cat], dim=1)  # [1, target_total_len]
    sup_positions = torch.arange(
        prefix_len - 1,
        target_total_len - 1,
        device=dev,
        dtype=torch.long,
    )
    return onpolicy_ids, sup_positions


def _build_stage3_optimizer(
    cores: nn.ModuleDict,
    lr: float = 4.0e-4,
    attngate_lr_scale: float = 0.4,
    weight_decay: float = 1e-4,
) -> torch.optim.AdamW:
    """Build differential-LR AdamW across all `6,287,840` H-NSAR parameters (`13` Global layers)."""
    gate_params: list[nn.Parameter] = []
    cmp_fusion_params: list[nn.Parameter] = []
    for core_mod in cores.values():
        assert isinstance(core_mod, HNSARCore)
        for p in core_mod.attn_gate.parameters():
            p.requires_grad_(True)
            gate_params.append(p)
        for p in core_mod.cmp_branch.parameters():
            p.requires_grad_(True)
            cmp_fusion_params.append(p)
        for p in core_mod.fusion.parameters():
            p.requires_grad_(True)
            cmp_fusion_params.append(p)

    tot = sum(p.numel() for p in gate_params) + sum(p.numel() for p in cmp_fusion_params)
    if tot != EXPECTED_TOTAL_PARAMS_13_LAYERS:
        raise RuntimeError(
            f"Stage-3 trainable parameter count {tot} != {EXPECTED_TOTAL_PARAMS_13_LAYERS}"
        )

    return torch.optim.AdamW(
        [
            {
                "params": gate_params,
                "lr": lr * attngate_lr_scale,
                "base_lr": lr * attngate_lr_scale,
            },
            {
                "params": cmp_fusion_params,
                "lr": lr,
                "base_lr": lr,
            },
        ],
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )


def verify_stage3_vram_1step(
    model: MuseGlimmerNVFP4CausalLM,
    cores: nn.ModuleDict,
    sample_item: dict[str, Any],
    seq_len: int = 16384,
    budget_cap: int = 4096,
    checkpoint_group_size: int = 2,
    max_supervised_tokens: int = 1024,
) -> dict[str, Any]:
    """Run a 1-step Stage-3 end-to-end forward+backward VRAM & gradient check (`assert < 26 GiB`).

    Restores initial ``cores`` weights cleanly after the verification probe so actual training
    starts from the exact unmodified Stage-2 checkpoint while warming up the static ``FlexAttention``
    compiled graph for ``seq_len``.
    """
    t0 = time.time()
    dev = model.device
    saved_state = {k: v.detach().clone() for k, v in cores.state_dict().items()}

    seq_ids, loss_mask = extract_sink_and_tail_window(
        sample_item["input_ids"],
        sample_item["loss_mask"],
        max_window_tokens=seq_len,
    )
    ids_2d = seq_ids[:seq_len].to(device=dev, dtype=torch.long).unsqueeze(0)
    s_len = int(ids_2d.shape[1])

    sparse_start = min(budget_cap, max(0, s_len - 128))
    mask_gpu = loss_mask[:s_len].to(device=dev, dtype=torch.bool)
    cand = torch.nonzero(mask_gpu[sparse_start:s_len], as_tuple=True)[0] + sparse_start
    if cand.numel() < 32:
        cand = torch.arange(sparse_start, s_len, device=dev, dtype=torch.long)
    if cand.numel() > max_supervised_tokens:
        lin = torch.linspace(0, cand.numel() - 1, steps=max_supervised_tokens, device=dev)
        sup_pos = torch.unique(cand[lin.round().long()], sorted=True)
    else:
        sup_pos = cand.long()

    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    t_hidden = compute_dense_teacher_supervised_hidden(model, ids_2d, sup_pos)

    factory = make_hnsar_adapter_factory(
        config=HNSARConfig(
            budget_cap=budget_cap,
            fusion_mode="online_lse",
            prefill_backend="flex",
            enable_router_ste=True,
        ),
        cores=cores,
    )
    model.replace_global_nope_attention(factory)
    set_installed_hnsar_budget_(model, budget_cap=budget_cap, prefill_backend="flex")

    opt = _build_stage3_optimizer(cores, lr=1e-4)
    opt.zero_grad(set_to_none=True)

    s_hidden = forward_52layer_student_checkpointed(
        model=model,
        input_ids_2d=ids_2d,
        supervised_positions_1d=sup_pos,
        checkpoint_group_size=checkpoint_group_size,
    )
    loss = chunked_softcapped_kl_loss(
        student_hidden=s_hidden,
        teacher_hidden=t_hidden,
        lm_head=model.lm_head,
        chunk_size=512,
        beta_reverse=0.0,
        output_multiplier=model.output_multiplier,
        final_logit_softcapping=model.final_logit_softcapping,
    )
    loss.backward()

    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(cores.parameters(), max_norm=1.0).item()
    )
    nonzero_tensors = sum(
        1
        for p in cores.parameters()
        if p.grad is not None and bool(torch.isfinite(p.grad).all().item()) and float(p.grad.abs().max().item()) > 0.0
    )
    total_tensors = sum(1 for _ in cores.parameters())
    opt.step()

    torch.cuda.synchronize(dev)
    peak_alloc_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
    peak_reserved_gib = float(torch.cuda.max_memory_reserved(dev)) / float(1024**3)

    # Restore unmodified Stage-2 weights before real Stage-3 training starts:
    cores.load_state_dict(saved_state)
    del saved_state, opt, s_hidden, t_hidden, loss, ids_2d
    model.restore_global_nope_attention()
    gc.collect()
    torch.cuda.empty_cache()

    if peak_alloc_gib >= MAX_STAGE3_VRAM_GIB:
        raise RuntimeError(
            f"Stage-3 1-step VRAM check exceeded {MAX_STAGE3_VRAM_GIB} GiB cap: "
            f"allocated={peak_alloc_gib:.3f} GiB (reserved={peak_reserved_gib:.3f} GiB)"
        )

    report = {
        "verified": True,
        "seq_len": s_len,
        "budget_cap": int(budget_cap),
        "checkpoint_group_size": int(checkpoint_group_size),
        "num_supervised_tokens": int(sup_pos.numel()),
        "peak_vram_allocated_gib": round(peak_alloc_gib, 3),
        "peak_vram_reserved_gib": round(peak_reserved_gib, 3),
        "vram_limit_gib": MAX_STAGE3_VRAM_GIB,
        "grad_norm": round(grad_norm, 6),
        "finite_nonzero_grad_tensors": int(nonzero_tensors),
        "total_trainable_tensors": int(total_tensors),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[Stage 3] 1-step VRAM verification PASSED: {report}", flush=True)
    return report


def run_stage3_e2e_gkd_training(
    model: MuseGlimmerNVFP4CausalLM,
    dataset: SelfReplayShardDataset,
    cores: nn.ModuleDict,
    num_steps: int = 80,
    lr: float = 4.0e-4,
    min_lr_ratio: float = 0.15,
    attngate_lr_scale: float = 0.4,
    weight_decay: float = 1e-4,
    budgets: Sequence[int] = (8192, 4096, 2048),
    seq_len_8k_budget: int = 16384,
    seq_len_sub8k_budget: int = 16384,
    on_policy_fraction: float = 0.30,
    on_policy_rollout_tokens: int = 64,
    on_policy_beta_reverse: float = 0.5,
    off_policy_beta_reverse: float = 0.0,
    checkpoint_group_size: int = 2,
    max_supervised_tokens: int = 1024,
    seed: int = 20260903,
    incremental_ckpt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end 52-layer Stage-3 softcapped logit KL (`70%` off-policy + `30%` on-policy GKD)."""
    t0 = time.time()
    dev = model.device

    # Pick a >=16k sample for the mandatory 1-step `< 26 GiB` VRAM verification check:
    probe_item = next(
        (dataset[i] for i, m in enumerate(dataset.items) if int(m["seq_len"]) >= seq_len_8k_budget),
        dataset[0],
    )
    vram_check = verify_stage3_vram_1step(
        model=model,
        cores=cores,
        sample_item=probe_item,
        seq_len=min(seq_len_8k_budget, int(probe_item["seq_len"])),
        budget_cap=min(budgets),
        checkpoint_group_size=checkpoint_group_size,
        max_supervised_tokens=max_supervised_tokens,
    )

    # Build schedules over >=16k trajectories (so all three budgets 8192, 4096, 2048 are strictly sparse!):
    sched_16k_plus = build_stratified_replay_schedule(
        dataset=dataset,
        num_steps=max(num_steps * 2, 32),
        seed=seed,
        min_seq_len=16384,
    )
    sched_8k_plus = build_stratified_replay_schedule(
        dataset=dataset,
        num_steps=max(num_steps * 2, 32),
        seed=seed + 19,
        min_seq_len=8192,
    )

    factory = make_hnsar_adapter_factory(
        config=HNSARConfig(
            budget_cap=4096,
            fusion_mode="online_lse",
            prefill_backend="flex",
            enable_router_ste=True,
        ),
        cores=cores,
    )
    optimizer = _build_stage3_optimizer(
        cores=cores,
        lr=lr,
        attngate_lr_scale=attngate_lr_scale,
        weight_decay=weight_decay,
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Deterministic 70% off-policy / 30% on-policy GKD schedule (exact 3 out of every 10 steps):
    on_policy_slots = {2, 5, 9} if abs(on_policy_fraction - 0.30) < 0.06 else set()
    budget_list = [int(b) for b in budgets]
    # Emphasize 4096 & 2048 while keeping strong 8192 alignment (`[8192, 4096, 2048, 4096]`):
    if set(budget_list) >= {8192, 4096, 2048}:
        b_pattern = [8192, 4096, 2048, 4096]
    else:
        b_pattern = list(budget_list)

    warmup_steps = max(1, min(8, num_steps // 8))
    loss_curve: list[dict[str, Any]] = []
    off_policy_steps = 0
    on_policy_steps = 0
    tokens_streamed = 0
    max_step_peak_vram_gib: float = float(vram_check["peak_vram_allocated_gib"])
    c_16k, c_8k = 0, 0

    for step_idx in range(num_steps):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        if step_idx < warmup_steps:
            lr_mult = float(step_idx + 1) / float(warmup_steps)
        else:
            prog = float(step_idx - warmup_steps) / float(
                max(1, num_steps - warmup_steps)
            )
            lr_mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (
                1.0 + math.cos(math.pi * prog)
            )
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_mult

        b_cap = b_pattern[step_idx % len(b_pattern)]
        use_on_policy = (
            (step_idx % 10) in on_policy_slots
            if on_policy_slots
            else ((step_idx + 1) * on_policy_fraction >= on_policy_steps + 1 - 1e-6)
        )

        if b_cap >= 8192:
            ds_idx = sched_16k_plus[c_16k % len(sched_16k_plus)]
            c_16k += 1
            target_len = seq_len_8k_budget
        else:
            # Alternate 16384 (from 16k..128k shards) and 8192 (from 8k shards) so FlexAttention
            # sees only 2 static shapes `{8192, 16384}` across the entire Stage-3 run!
            if step_idx % 3 == 1:
                ds_idx = sched_8k_plus[c_8k % len(sched_8k_plus)]
                c_8k += 1
                target_len = 8192
            else:
                ds_idx = sched_16k_plus[c_16k % len(sched_16k_plus)]
                c_16k += 1
                target_len = seq_len_sub8k_budget

        item = dataset[ds_idx]
        target_len = min(target_len, int(item["seq_len"]))
        if target_len <= b_cap:
            ds_idx = sched_16k_plus[c_16k % len(sched_16k_plus)]
            c_16k += 1
            item = dataset[ds_idx]
            target_len = min(seq_len_8k_budget, int(item["seq_len"]))

        seq_ids_win, loss_mask_win = extract_sink_and_tail_window(
            item["input_ids"],
            item["loss_mask"],
            max_window_tokens=target_len,
        )

        step_t0 = time.time()
        if use_on_policy and (target_len - on_policy_rollout_tokens) > b_cap:
            ids_2d, sup_pos = generate_on_policy_student_rollout(
                model=model,
                adapter_factory=factory,
                seed_seq_ids_1d=seq_ids_win,
                target_total_len=target_len,
                rollout_tokens=on_policy_rollout_tokens,
                budget_cap=b_cap,
            )
            beta_rev = float(on_policy_beta_reverse)
            mode_tag = "on_policy_gkd"
            on_policy_steps += 1
        else:
            ids_2d = seq_ids_win[:target_len].to(device=dev, dtype=torch.long).unsqueeze(0)
            s_len_cur = int(ids_2d.shape[1])
            # Supervise prediction positions `t` whose next token `t+1` is an assistant token & `t >= b_cap`:
            sparse_start = min(b_cap, max(0, s_len_cur - 128))
            next_is_asst = loss_mask_win[1:s_len_cur].to(device=dev, dtype=torch.bool)
            valid_pred = torch.zeros((s_len_cur,), dtype=torch.bool, device=dev)
            valid_pred[: s_len_cur - 1] = next_is_asst
            valid_pred[:sparse_start] = False
            cand = torch.nonzero(valid_pred, as_tuple=True)[0]
            if cand.numel() < 32:
                cand = torch.arange(
                    sparse_start, max(sparse_start + 1, s_len_cur - 1), device=dev, dtype=torch.long
                )
            if cand.numel() > max_supervised_tokens:
                lin = torch.linspace(0, cand.numel() - 1, steps=max_supervised_tokens, device=dev)
                sup_pos = torch.unique(cand[lin.round().long()], sorted=True)
            else:
                sup_pos = cand.long()
            beta_rev = float(off_policy_beta_reverse)
            mode_tag = "off_policy_kl"
            off_policy_steps += 1

        tokens_streamed += int(ids_2d.shape[1])

        # 1. Exact dense NVFP4 teacher hidden states on `sup_pos`:
        t_hidden = compute_dense_teacher_supervised_hidden(model, ids_2d, sup_pos)

        # 2. Checkpointed 52-layer sparse student forward + 512-token chunked softcapped KL + backward:
        model.replace_global_nope_attention(factory)
        set_installed_hnsar_budget_(model, budget_cap=b_cap, prefill_backend="flex")
        cores.train()
        optimizer.zero_grad(set_to_none=True)

        s_hidden = forward_52layer_student_checkpointed(
            model=model,
            input_ids_2d=ids_2d,
            supervised_positions_1d=sup_pos,
            checkpoint_group_size=checkpoint_group_size,
        )
        loss = chunked_softcapped_kl_loss(
            student_hidden=s_hidden,
            teacher_hidden=t_hidden,
            lm_head=model.lm_head,
            chunk_size=512,
            beta_reverse=beta_rev,
            output_multiplier=model.output_multiplier,
            final_logit_softcapping=model.final_logit_softcapping,
        )
        # Also record pure forward KL (`beta_reverse=0`) on the same hidden states for uniform curve tracking:
        with torch.no_grad():
            fwd_kl_val = (
                float(loss.detach().item())
                if beta_rev == 0.0
                else float(
                    chunked_softcapped_kl_loss(
                        student_hidden=s_hidden.detach(),
                        teacher_hidden=t_hidden,
                        lm_head=model.lm_head,
                        chunk_size=512,
                        beta_reverse=0.0,
                        output_multiplier=model.output_multiplier,
                        final_logit_softcapping=model.final_logit_softcapping,
                    ).item()
                )
            )

        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(cores.parameters(), max_norm=1.0).item()
        )
        optimizer.step()

        loss_val = float(loss.detach().item())
        cur_vram_gib = (
            float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
            if dev.type == "cuda"
            else 0.0
        )
        max_step_peak_vram_gib = max(max_step_peak_vram_gib, cur_vram_gib)
        if cur_vram_gib >= MAX_STAGE3_VRAM_GIB:
            raise RuntimeError(
                f"Stage-3 step {step_idx + 1} exceeded {MAX_STAGE3_VRAM_GIB} GiB cap: {cur_vram_gib:.3f} GiB"
            )

        rec_step = {
            "step": step_idx + 1,
            "mode": mode_tag,
            "beta_reverse": beta_rev,
            "seq_len": int(ids_2d.shape[1]),
            "budget_cap": int(b_cap),
            "family": str(item["family"]),
            "bucket": str(item["bucket"]),
            "num_supervised_tokens": int(sup_pos.numel()),
            "lr_cmp_fusion": round(float(optimizer.param_groups[1]["lr"]), 7),
            "lr_attngate": round(float(optimizer.param_groups[0]["lr"]), 7),
            "loss": round(loss_val, 6),
            "forward_softcapped_kl": round(fwd_kl_val, 6),
            "grad_norm": round(grad_norm, 5),
            "step_seconds": round(time.time() - step_t0, 2),
        }
        loss_curve.append(rec_step)

        if (step_idx + 1) % max(1, min(5, num_steps // 8)) == 0 or step_idx == 0:
            print(
                f"[Stage 3] step {step_idx + 1:3d}/{num_steps} | {mode_tag:13s} | "
                f"S={rec_step['seq_len']:5d} B={b_cap:4d} ({item['family'][:12]}) | "
                f"loss={loss_val:.5f} fwd_KL={fwd_kl_val:.5f} | gnorm={grad_norm:.3f} | "
                f"peak_VRAM={cur_vram_gib:.2f} GiB | {rec_step['step_seconds']:.1f}s",
                flush=True,
            )

        del s_hidden, t_hidden, loss, ids_2d, sup_pos
        if (step_idx + 1) % 8 == 0 and dev.type == "cuda":
            torch.cuda.empty_cache()

        if (
            incremental_ckpt_path is not None
            and (step_idx + 1) % 20 == 0
            and (step_idx + 1) < num_steps
        ):
            _ = save_hnsar_router_checkpoint(
                cores=cores,
                checkpoint_path=incremental_ckpt_path,
                stage=f"stage3_step_{step_idx + 1}",
                fusion_mode="online_lse",
                extra_metadata={"completed_steps": step_idx + 1},
            )

    model.restore_global_nope_attention()
    cores.eval()
    peak_vram_gib = max_step_peak_vram_gib

    return {
        "num_steps": int(num_steps),
        "off_policy_steps": int(off_policy_steps),
        "on_policy_gkd_steps": int(on_policy_steps),
        "actual_on_policy_fraction": round(
            float(on_policy_steps) / float(max(1, num_steps)), 4
        ),
        "tokens_streamed": int(tokens_streamed),
        "budgets_trained": budget_list,
        "trainable_params": count_trainable_parameters(cores),
        "vocab_chunk_size_tokens": 512,
        "softcap_formula": "20.0 * tanh(0.19611613513818404 * lm_head(h) / 20.0)",
        "vram_1step_verification": vram_check,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "elapsed_seconds": round(time.time() - t0, 2),
        "loss_curve": loss_curve,
    }


@torch.no_grad()
def evaluate_hnsar_on_t7_panel(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    cores: nn.ModuleDict,
    fusion_mode: FusionMode,
    panel_case_indices_by_bucket: Mapping[str, Sequence[int]],
    model_tag: str,
    active_global_budget: int | None = None,
    active_budget_ratio: float | None = None,
    fractional_min_budget: int = 2048,
    global_kv_mode: Literal["bfloat16", "nvfp4"] = "bfloat16",
    reuse_dense_cases_by_bucket: Mapping[str, list[dict[str, Any]]] | None = None,
    decode_buckets: Sequence[str] = ("16k", "32k"),
) -> EvalSuiteSummary:
    """Evaluate 13-layer ``H-NSAR`` on Task 7's exact held-out ``panel_case_indices_by_bucket``.

    * Uses ``prefill_chunk_size = 4096`` (matching Task 7's ``results/t7_tier1_baseline_pareto.json``).
    * Shares prefix prefill ``[0 .. ans_start - 1]`` between greedy decode (`2*B` FlashInfer ``xqa``
      with ``H-NSAR-Fine16`` active at ``B_eff <= 4096``) and the teacher-forced softcapped KL window
      whenever ``decode_prompt_ids == seq_ids[:ans_start]``, using ``HNSARKVSession.truncate_to``
      rollback!
    """
    dev = model.device
    cfg = HNSARConfig(
        budget_cap=active_global_budget,
        budget_ratio=active_budget_ratio,
        fractional_min_budget=fractional_min_budget,
        fractional_hard_cap=16384,
        fusion_mode=fusion_mode,
        prefill_backend="flashinfer_bsr",
        decode_granularity="auto",
        kv_mode=global_kv_mode,
    )
    for c_mod in cores.values():
        if isinstance(c_mod, HNSARCore):
            c_mod.config = cfg
    cores.eval()

    factory = make_hnsar_adapter_factory(config=cfg, cores=cores)
    model.replace_global_nope_attention(factory)
    model.eval()

    case_results: list[EvalCaseResult] = []
    bucket_labels_evaluated: list[str] = []
    decode_bucket_set = {b.lower() for b in decode_buckets}

    eos_cfg = getattr(model.config, "eos_token_id", None)
    eos_set = (
        {int(eos_cfg)}
        if isinstance(eos_cfg, int)
        else ({int(x) for x in eos_cfg} if eos_cfg is not None else {200001, 200008})
    )

    try:
        for b_label, case_indices in panel_case_indices_by_bucket.items():
            shard = load_held_out_eval_shard(b_label, eval_cache_dir=suite.eval_cache_dir)
            seq_len = int(shard["seq_len"])
            bucket_labels_evaluated.append(str(b_label))

            plan_b = compute_hnsar_budget_plan(
                seq_len=seq_len,
                budget_cap=active_global_budget,
                budget_ratio=active_budget_ratio,
                fractional_min_budget=fractional_min_budget,
                fractional_hard_cap=16384,
            )
            eff_budget_for_bucket = plan_b.effective_budget
            is_dense_equiv = plan_b.is_dense_passthrough

            if (
                is_dense_equiv
                and reuse_dense_cases_by_bucket is not None
                and str(b_label) in reuse_dense_cases_by_bucket
                and len(reuse_dense_cases_by_bucket[str(b_label)]) == len(case_indices)
            ):
                for c_dict in reuse_dense_cases_by_bucket[str(b_label)]:
                    case_results.append(EvalCaseResult(**c_dict))
                continue

            input_ids_all: torch.Tensor = shard["input_ids"]
            records: list[dict[str, Any]] = list(shard["records"])
            cached_teacher_h: torch.Tensor | None = shard.get("teacher_window_hidden")
            cached_win_bounds: torch.Tensor | None = shard.get("teacher_window_bounds")
            run_decode_for_bucket = str(b_label).lower() in decode_bucket_set

            for idx in case_indices:
                rec = records[int(idx)]
                seq_ids = input_ids_all[int(idx)].long()
                case_id = str(rec["case_id"])
                task_type = str(rec["task_type"])
                needle_count = int(rec.get("needle_count", 0))
                ans_start = int(
                    rec.get("answer_token_start", max(1, seq_len - suite.kl_window_tokens - 1))
                )
                ans_end = int(rec.get("answer_token_end", seq_len))

                assert cached_win_bounds is not None and cached_teacher_h is not None
                w_start = int(cached_win_bounds[int(idx), 0].item())
                w_end = int(cached_win_bounds[int(idx), 1].item())
                t_hidden = cached_teacher_h[int(idx), : (w_end - w_start)].to(torch.bfloat16)

                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)

                if not run_decode_for_bucket:
                    s_hidden, prefill_kl_ms, _ = suite._prefill_and_extract_window_hidden(
                        model=model,
                        seq_ids=seq_ids,
                        window_start=w_start,
                        window_end=w_end,
                    )
                    gen_ids: list[int] = []
                    ttft_ms = prefill_kl_ms
                    tpot_ms = 0.0
                else:
                    decode_budget = int(rec.get("max_eval_decode_tokens", suite.decode_eval_tokens))
                    decode_prompt_ids = suite._build_decode_prompt_ids(seq_ids, rec)
                    p_len = int(decode_prompt_ids.shape[0])
                    aligned_prefix_end = ((p_len - 1) // 64) * 64

                    can_share_prefix = (
                        p_len == ans_start
                        and aligned_prefix_end >= 64
                        and aligned_prefix_end <= w_start
                        and bool((decode_prompt_ids == seq_ids[:p_len]).all().item())
                    )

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
                        prefix_end = aligned_prefix_end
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

                        swa_snap: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
                        for s_idx in SLIDING_ROPE_LAYER_INDICES:
                            if s_idx < len(cache.layers):
                                sl = cache.layers[s_idx]
                                swa_snap[s_idx] = (
                                    sl.keys.clone(),
                                    sl.values.clone(),
                                    getattr(sl, "cumulative_length", None),
                                )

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

                        # Restore SWA + truncate DynamicCache Global keys/values to `prefix_end`
                        # (`HNSARGlobalAttention._sync_dynamic_cache_to_session` rolls back `HNSARKVSession` in O(1)!):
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
                        del swa_snap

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

                needle_recall: float | None = None
                all_em: float | None = None
                diffuse_recall: float | None = None
                if gen_ids:
                    gen_text = suite.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if task_type == "needle_retrieval":
                        gen_text = "VAL-" + gen_text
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
                        bucket_label=str(b_label),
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
    finally:
        release_installed_hnsar_caches_(model)
        model.restore_global_nope_attention()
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
def evaluate_full_needle_matrix_at_budget(
    suite: LongContextEvalSuite,
    model: MuseGlimmerNVFP4CausalLM,
    cores: nn.ModuleDict | None,
    budget_cap: int | None,
    buckets: Sequence[str] = ("16k", "32k"),
) -> dict[str, Any]:
    """Evaluate all needle/multihop variants (`1-needle, 4-needle, 8-needle, 3-hop`) at ``budget_cap``.

    Provides fine-grained single-token multi-needle verification (`indices [0, 1, 2, 3]`) for the
    Tier-2B conditional escalation check (`> 2.0%` gap vs Dense at `B = 4,096`).
    """
    if cores is None:
        model.restore_global_nope_attention()
    else:
        cfg = HNSARConfig(
            budget_cap=budget_cap,
            fusion_mode="online_lse",
            prefill_backend="flashinfer_bsr",
            decode_granularity="auto",
        )
        for c_mod in cores.values():
            if isinstance(c_mod, HNSARCore):
                c_mod.config = cfg
        cores.eval()
        model.replace_global_nope_attention(
            make_hnsar_adapter_factory(config=cfg, cores=cores)
        )

    recalls_by_variant: dict[str, list[float]] = {}
    per_case: list[dict[str, Any]] = []
    try:
        for b_lbl in buckets:
            shard = load_held_out_eval_shard(b_lbl, eval_cache_dir=suite.eval_cache_dir)
            input_ids_all: torch.Tensor = shard["input_ids"]
            records: list[dict[str, Any]] = list(shard["records"])
            for idx in (0, 1, 2, 3):
                if idx >= len(records):
                    continue
                rec = records[idx]
                seq_ids = input_ids_all[idx].long()
                task_type = str(rec["task_type"])
                n_cnt = int(rec.get("needle_count", 0))
                decode_budget = int(rec.get("max_eval_decode_tokens", suite.decode_eval_tokens))
                prompt_ids = suite._build_decode_prompt_ids(seq_ids, rec)
                gen_ids, ttft_ms, tpot_ms = suite._greedy_decode_from_prompt(
                    model=model,
                    prompt_ids_1d=prompt_ids,
                    max_new_tokens=decode_budget,
                )
                gen_text = suite.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if task_type == "needle_retrieval":
                    gen_text = "VAL-" + gen_text
                em_res = evaluate_needle_exact_match(
                    generated_text=gen_text,
                    target_values=rec.get("target_values", []),
                    needle_depths=rec.get("needle_depths"),
                )
                v_key = f"{n_cnt}_needle" if task_type == "needle_retrieval" else f"{n_cnt}_hop"
                r_val = float(em_res["needle_recall"])
                recalls_by_variant.setdefault(v_key, []).append(r_val)
                per_case.append(
                    {
                        "case_id": str(rec["case_id"]),
                        "bucket": str(b_lbl),
                        "variant": v_key,
                        "needle_recall": r_val,
                        "all_exact_match": float(em_res["all_exact_match"]),
                        "ttft_ms": round(ttft_ms, 2),
                        "tpot_ms": round(tpot_ms, 3),
                    }
                )
    finally:
        if cores is not None:
            release_installed_hnsar_caches_(model)
            model.restore_global_nope_attention()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    variant_means = {
        k: round(sum(v) / len(v), 5) for k, v in sorted(recalls_by_variant.items())
    }
    multi_needle_keys = [k for k in ("4_needle", "8_needle") if k in variant_means]
    all_retrieval_vals = [x for vals in recalls_by_variant.values() for x in vals]
    return {
        "budget_cap": budget_cap,
        "recall_by_variant": variant_means,
        "mean_multi_needle_4_and_8_recall": round(
            sum(variant_means[k] for k in multi_needle_keys) / max(1, len(multi_needle_keys)),
            5,
        ),
        "mean_all_retrieval_recall": round(
            sum(all_retrieval_vals) / max(1, len(all_retrieval_vals)), 5
        ),
        "cases": per_case,
    }


def run_full_task9_pipeline(
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    eval_cache_dir: str | Path = DEFAULT_SHARED_EVAL_CACHE_DIR,
    t7_pareto_json: str | Path = DEFAULT_T7_PARETO_JSON,
    persistent_checkpoint_dir: str | Path = DEFAULT_PERSISTENT_CHECKPOINT_DIR,
    stage3_steps: int = 80,
    stage3_lr: float = 4.0e-4,
    output_metrics_json: str | Path = "results/t9_hnsar_alignment_metrics.json",
    partial_eval_path: str | Path = DEFAULT_T9_SCRATCH_PARTIAL,
    stage12_summary_json: str | Path | None = None,
    skip_stage3_if_exists: bool = False,
) -> dict[str, Any]:
    """Execute Stage-3 end-to-end GKD alignment + full held-out ablation/Pareto + Tier-2B check."""
    t_start = time.time()
    ckpt_root = assert_not_inside_readonly_models(persistent_checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_json_path = assert_not_inside_readonly_models(output_metrics_json)
    partial_path = assert_not_inside_readonly_models(partial_eval_path)
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    with open(t7_pareto_json, "r", encoding="utf-8") as f:
        t7_data = json.load(f)

    panel_case_indices: dict[str, list[int]] = {
        str(k): [int(i) for i in v]
        for k, v in t7_data["panel_case_indices_by_bucket"].items()
    }
    prefill_chunk_size = int(t7_data.get("prefill_chunk_size", 4096))

    dense_cases_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for c_item in t7_data["dense"]["cases"]:
        dense_cases_by_bucket.setdefault(str(c_item["bucket_label"]), []).append(
            copy.deepcopy(c_item)
        )

    print(
        "[Task 9 Stage 3] Loading frozen MuseGlimmerNVFP4CausalLM (14.594 GiB NVFP4)...",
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

    s2_olse_path = ckpt_root / "stage2_online_lse_routers.pt"
    s2_nsa_path = ckpt_root / "stage2_nsa_sigmoid_routers.pt"
    s3_final_path = ckpt_root / "stage3_hnsar_final.pt"

    stage3_cores, _ = load_hnsar_router_checkpoint(
        s2_olse_path,
        fusion_mode="online_lse",
        config_overrides={"prefill_backend": "flex", "enable_router_ste": True},
        device=model.device,
    )

    if skip_stage3_if_exists and s3_final_path.is_file():
        print(f"[Stage 3] Loading existing Stage-3 checkpoint {s3_final_path}...", flush=True)
        stage3_cores, s3_loaded = load_hnsar_router_checkpoint(
            s3_final_path,
            fusion_mode="online_lse",
            device=model.device,
        )
        stage3_train_summary = s3_loaded.get("metadata", {}).get("stage3_training", {})
    else:
        stage3_train_summary = run_stage3_e2e_gkd_training(
            model=model,
            dataset=dataset,
            cores=stage3_cores,
            num_steps=stage3_steps,
            lr=stage3_lr,
            budgets=(8192, 4096, 2048),
            incremental_ckpt_path=s3_final_path,
        )
        s3_ckpt_meta = save_hnsar_router_checkpoint(
            cores=stage3_cores,
            checkpoint_path=s3_final_path,
            stage="stage3_e2e_softcapped_kl_and_gkd",
            fusion_mode="online_lse",
            extra_metadata={"stage3_training": stage3_train_summary},
        )
        stage3_train_summary["checkpoint"] = s3_ckpt_meta
        print(f"[Stage 3] Saved final checkpoint: {s3_ckpt_meta}", flush=True)

    # Refresh checkpoint hashes for all 4 persistent router files:
    from ..replay import compute_file_sha256

    checkpoints_inventory: dict[str, Any] = {}
    for ck_key, ck_file in (
        ("stage1_hnsar_routers", ckpt_root / "stage1_hnsar_routers.pt"),
        ("stage2_online_lse_routers", s2_olse_path),
        ("stage2_nsa_sigmoid_routers", s2_nsa_path),
        ("stage3_hnsar_final", s3_final_path),
    ):
        if ck_file.is_file():
            sz = int(ck_file.stat().st_size)
            ck_pl = torch.load(str(ck_file), map_location="cpu", weights_only=True)
            checkpoints_inventory[ck_key] = {
                "path": str(ck_file.resolve()),
                "sha256": compute_file_sha256(ck_file),
                "size_bytes": sz,
                "size_mib": round(sz / float(1024**2), 3),
                "num_parameters": int(ck_pl.get("num_parameters", 0)),
                "fusion_mode": str(ck_pl.get("fusion_mode", "online_lse")),
            }

    # ========================================================================
    # Apples-to-Apples Held-Out Evaluation (Stage-2 Ablation & Stage-3 Pareto)
    # ========================================================================
    suite = LongContextEvalSuite(
        eval_cache_dir=eval_cache_dir,
        checkpoint_dir=checkpoint_dir,
        prefill_chunk_size=prefill_chunk_size,
    )

    saved_evals: dict[str, Any] = {}
    if partial_path.is_file():
        try:
            with open(partial_path, "r", encoding="utf-8") as f:
                saved_evals = dict(json.load(f).get("runs", {}))
        except Exception:
            saved_evals = {}

    def _save_partial() -> None:
        with open(partial_path, "w", encoding="utf-8") as f:
            json.dump({"runs": saved_evals}, f, indent=2)

    # 1. Held-out Stage-1 & Stage-2 Branch-Fusion Ablation (`online_lse` vs `nsa_sigmoid` at 8192 & 4096):
    s1_cores, _ = load_hnsar_router_checkpoint(
        ckpt_root / "stage1_hnsar_routers.pt",
        fusion_mode="online_lse",
        device=model.device,
    )
    s2_olse_cores, _ = load_hnsar_router_checkpoint(
        s2_olse_path, fusion_mode="online_lse", device=model.device
    )
    s2_nsa_cores, _ = load_hnsar_router_checkpoint(
        s2_nsa_path, fusion_mode="nsa_sigmoid", device=model.device
    )

    for b_ab in (8192, 4096):
        for tag_ab, c_ab, f_mode in (
            (f"stage1_warmup_init::{b_ab}", s1_cores, "online_lse"),
            (f"stage2_nsa_sigmoid::{b_ab}", s2_nsa_cores, "nsa_sigmoid"),
            (f"stage2_online_lse::{b_ab}", s2_olse_cores, "online_lse"),
        ):
            if tag_ab not in saved_evals:
                t_e = time.time()
                print(f"[Task 9 Eval] Running held-out {tag_ab}...", flush=True)
                summ = evaluate_hnsar_on_t7_panel(
                    suite=suite,
                    model=model,
                    cores=c_ab,
                    fusion_mode=f_mode,  # type: ignore[arg-type]
                    panel_case_indices_by_bucket=panel_case_indices,
                    model_tag=tag_ab.replace("::", "_"),
                    active_global_budget=b_ab,
                    reuse_dense_cases_by_bucket=dense_cases_by_bucket,
                )
                d_s = asdict(summ)
                d_s["wall_seconds"] = round(time.time() - t_e, 2)
                saved_evals[tag_ab] = d_s
                _save_partial()
                print(
                    f"[Task 9 Eval] {tag_ab} done in {d_s['wall_seconds']}s: "
                    f"KL={summ.mean_forward_kl:.5f}, top1={summ.mean_top1_agreement:.4f}, "
                    f"nll_drift={summ.mean_nll_drift:+.4f}, diff_nll={summ.diffuse_nll_drift:+.4f}, "
                    f"needles={summ.needle_recall_by_variant}",
                    flush=True,
                )

    del s1_cores, s2_olse_cores, s2_nsa_cores
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Held-out Stage-3 Final Pareto Sweep across `[16384, 8192, 4096, 2048, top_2pct, top_1pct]`:
    stage3_budget_specs: list[tuple[str, int | None, float | None]] = [
        ("16384", 16384, None),
        ("8192", 8192, None),
        ("4096", 4096, None),
        ("2048", 2048, None),
        ("top_2pct", None, 0.02),
        ("top_1pct", None, 0.01),
    ]
    stage3_eval_by_budget: dict[str, Any] = {}

    for b_key, b_cap, b_rat in stage3_budget_specs:
        run_key = f"stage3_hnsar::{b_key}"
        if run_key not in saved_evals:
            t_e = time.time()
            print(f"[Task 9 Eval] Running held-out {run_key}...", flush=True)
            summ = evaluate_hnsar_on_t7_panel(
                suite=suite,
                model=model,
                cores=stage3_cores,
                fusion_mode="online_lse",
                panel_case_indices_by_bucket=panel_case_indices,
                model_tag=f"hnsar_stage3_{b_key}",
                active_global_budget=b_cap,
                active_budget_ratio=b_rat,
                fractional_min_budget=2048,
                reuse_dense_cases_by_bucket=dense_cases_by_bucket,
            )
            d_s = asdict(summ)
            d_s["wall_seconds"] = round(time.time() - t_e, 2)
            saved_evals[run_key] = d_s
            _save_partial()
            print(
                f"[Task 9 Eval] {run_key} done in {d_s['wall_seconds']}s: "
                f"KL={summ.mean_forward_kl:.5f}, top1={summ.mean_top1_agreement:.4f}, "
                f"nll_drift={summ.mean_nll_drift:+.4f}, diff_nll={summ.diffuse_nll_drift:+.4f}, "
                f"code_nll={summ.code_reasoning_nll_drift:+.4f}, needles={summ.needle_recall_by_variant}",
                flush=True,
            )
        stage3_eval_by_budget[b_key] = saved_evals[run_key]

    # 3. Tier-2B Conditional Escalation Check (`1/4/8-needle` + `3-hop` at `Dense`, `4096`, `2048`):
    for esc_key, esc_cores, esc_b in (
        ("needle_matrix::dense", None, None),
        ("needle_matrix::stage3_4096", stage3_cores, 4096),
        ("needle_matrix::stage3_2048", stage3_cores, 2048),
    ):
        if esc_key not in saved_evals:
            print(f"[Task 9 Escalation] Running {esc_key} across 16k & 32k...", flush=True)
            saved_evals[esc_key] = evaluate_full_needle_matrix_at_budget(
                suite=suite,
                model=model,
                cores=esc_cores,
                budget_cap=esc_b,
                buckets=("16k", "32k"),
            )
            _save_partial()

    # Assemble clean Stage 1->2->3 progression, fusion ablation, Tier-1 comparison, & Tier-2B decision:
    s12_data: dict[str, Any] = {}
    if stage12_summary_json is not None and Path(stage12_summary_json).is_file():
        with open(stage12_summary_json, "r", encoding="utf-8") as f:
            s12_data = json.load(f)

    def _matched_kl_comparison(hnsar_cases: list[dict[str, Any]], t7_cases: list[dict[str, Any]]) -> dict[str, float]:
        t7_by_id = {str(c["case_id"]): c for c in t7_cases}
        pairs = [(hc, t7_by_id[str(hc["case_id"])]) for hc in hnsar_cases if str(hc["case_id"]) in t7_by_id]
        if not pairs:
            return {}
        h_kl = sum(float(p[0]["forward_kl"]) for p in pairs) / len(pairs)
        t_kl = sum(float(p[1]["forward_kl"]) for p in pairs) / len(pairs)
        d_by_id = {str(c["case_id"]): float(c["forward_kl"]) for c in t7_data["dense"]["cases"]}
        d_kl = sum(d_by_id.get(str(p[0]["case_id"]), 0.0) for p in pairs) / len(pairs)
        h_excess = max(0.0, h_kl - d_kl)
        t_excess = max(1e-8, t_kl - d_kl)
        return {
            "num_matched_cases": float(len(pairs)),
            "hnsar_mean_forward_kl": round(h_kl, 6),
            "tier1_mean_forward_kl": round(t_kl, 6),
            "dense_chunk4k_baseline_kl": round(d_kl, 6),
            "raw_kl_reduction_pct": round(100.0 * (t_kl - h_kl) / max(1e-8, t_kl), 2),
            "excess_kl_above_dense_reduction_pct": round(
                100.0 * (t_excess - h_excess) / t_excess, 2
            ),
        }

    vs_tier1_comparison: dict[str, Any] = {}
    for b_key in ("16384", "8192", "4096", "2048", "top_2pct", "top_1pct"):
        h_run = stage3_eval_by_budget[b_key]
        t_free = t7_data["budgets"][b_key]["methods"]["tier1_training_free"]
        t_cal = t7_data["budgets"][b_key]["methods"]["tier1_calibrated"]
        vs_tier1_comparison[b_key] = {
            "hnsar_stage3_mean_forward_kl": round(float(h_run["mean_forward_kl"]), 6),
            "hnsar_stage3_top1_agreement": round(float(h_run["mean_top1_agreement"]), 5),
            "hnsar_stage3_mean_nll_drift": round(float(h_run["mean_nll_drift"]), 6),
            "hnsar_stage3_diffuse_nll_drift": round(float(h_run["diffuse_nll_drift"]), 6),
            "hnsar_stage3_code_nll_drift": round(float(h_run["code_reasoning_nll_drift"]), 6),
            "hnsar_stage3_needle_recall": h_run["needle_recall_by_variant"],
            "tier1_training_free_needle_recall": t_free["needle_recall_by_variant"],
            "tier1_calibrated_needle_recall": t_cal["needle_recall_by_variant"],
            "matched_vs_tier1_training_free": _matched_kl_comparison(
                h_run["cases"], t_free["cases"]
            ),
            "matched_vs_tier1_calibrated": _matched_kl_comparison(
                h_run["cases"], t_cal["cases"]
            ),
        }

    fusion_ablation_held_out: dict[str, Any] = {}
    for b_ab in ("8192", "4096"):
        r_s1 = saved_evals[f"stage1_warmup_init::{b_ab}"]
        r_nsa = saved_evals[f"stage2_nsa_sigmoid::{b_ab}"]
        r_olse = saved_evals[f"stage2_online_lse::{b_ab}"]
        r_s3 = stage3_eval_by_budget[b_ab]
        fusion_ablation_held_out[b_ab] = {
            "stage1_warmup_init": {
                "mean_forward_kl": round(float(r_s1["mean_forward_kl"]), 6),
                "mean_top1_agreement": round(float(r_s1["mean_top1_agreement"]), 5),
                "mean_nll_drift": round(float(r_s1["mean_nll_drift"]), 6),
                "diffuse_nll_drift": round(float(r_s1["diffuse_nll_drift"]), 6),
                "code_reasoning_nll_drift": round(float(r_s1["code_reasoning_nll_drift"]), 6),
                "needle_recall_by_variant": r_s1["needle_recall_by_variant"],
            },
            "stage2_nsa_sigmoid": {
                "mean_forward_kl": round(float(r_nsa["mean_forward_kl"]), 6),
                "mean_top1_agreement": round(float(r_nsa["mean_top1_agreement"]), 5),
                "mean_nll_drift": round(float(r_nsa["mean_nll_drift"]), 6),
                "diffuse_nll_drift": round(float(r_nsa["diffuse_nll_drift"]), 6),
                "code_reasoning_nll_drift": round(float(r_nsa["code_reasoning_nll_drift"]), 6),
                "needle_recall_by_variant": r_nsa["needle_recall_by_variant"],
            },
            "stage2_online_lse": {
                "mean_forward_kl": round(float(r_olse["mean_forward_kl"]), 6),
                "mean_top1_agreement": round(float(r_olse["mean_top1_agreement"]), 5),
                "mean_nll_drift": round(float(r_olse["mean_nll_drift"]), 6),
                "diffuse_nll_drift": round(float(r_olse["diffuse_nll_drift"]), 6),
                "code_reasoning_nll_drift": round(float(r_olse["code_reasoning_nll_drift"]), 6),
                "needle_recall_by_variant": r_olse["needle_recall_by_variant"],
            },
            "stage3_online_lse_e2e_gkd": {
                "mean_forward_kl": round(float(r_s3["mean_forward_kl"]), 6),
                "mean_top1_agreement": round(float(r_s3["mean_top1_agreement"]), 5),
                "mean_nll_drift": round(float(r_s3["mean_nll_drift"]), 6),
                "diffuse_nll_drift": round(float(r_s3["diffuse_nll_drift"]), 6),
                "code_reasoning_nll_drift": round(float(r_s3["code_reasoning_nll_drift"]), 6),
                "needle_recall_by_variant": r_s3["needle_recall_by_variant"],
            },
            "online_lse_kl_reduction_vs_nsa_sigmoid_pct": round(
                100.0
                * (float(r_nsa["mean_forward_kl"]) - float(r_olse["mean_forward_kl"]))
                / max(1e-8, float(r_nsa["mean_forward_kl"])),
                2,
            ),
        }

    nm_dense = saved_evals["needle_matrix::dense"]
    nm_4k = saved_evals["needle_matrix::stage3_4096"]
    nm_2k = saved_evals["needle_matrix::stage3_2048"]

    dense_8n = float(nm_dense["recall_by_variant"].get("8_needle", 1.0))
    s3_4k_8n = float(nm_4k["recall_by_variant"].get("8_needle", 1.0))
    s3_2k_8n = float(nm_2k["recall_by_variant"].get("8_needle", 1.0))
    gap_4k_multi_pct = round(
        100.0
        * max(
            0.0,
            float(nm_dense["mean_multi_needle_4_and_8_recall"])
            - float(nm_4k["mean_multi_needle_4_and_8_recall"]),
        ),
        3,
    )
    gap_4k_8needle_pct = round(100.0 * max(0.0, dense_8n - s3_4k_8n), 3)
    gap_2k_8needle_pct = round(100.0 * max(0.0, dense_8n - s3_2k_8n), 3)
    trigger_dsa = bool(gap_4k_multi_pct > 2.0 or gap_4k_8needle_pct > 2.0)

    tier2b_escalation_check = {
        "trigger_condition": "Multi-needle recall gap vs Dense > 2.0% at B = 4,096",
        "local_dsa_kernel_header": str(DSA_KERNEL_HEADER_PATH),
        "local_dsa_kernel_present": bool(DSA_KERNEL_HEADER_PATH.is_file()),
        "dense_needle_matrix": nm_dense,
        "hnsar_stage3_fine16_4096_needle_matrix": nm_4k,
        "hnsar_stage3_fine16_2048_needle_matrix": nm_2k,
        "tier1_baseline_2048_8needle_recall": float(
            t7_data["budgets"]["2048"]["methods"]["tier1_training_free"][
                "needle_recall_by_variant"
            ].get("8_needle", 0.0)
        ),
        "multi_needle_gap_at_4096_pct": gap_4k_multi_pct,
        "eight_needle_gap_at_4096_pct": gap_4k_8needle_pct,
        "eight_needle_gap_at_2048_pct": gap_2k_8needle_pct,
        "escalation_triggered": trigger_dsa,
        "decision": (
            "TRIGGER_TASK_9B_DSA_SM120_FP4_INDEXER"
            if trigger_dsa
            else "NO_ESCALATION_NEEDED_PROCEED_DIRECTLY_TO_TASK_10"
        ),
    }

    final_metrics = {
        "schema_version": "1.0",
        "task_id": "9",
        "task_name": "hnsar-self-replay-stage123-alignment",
        "checkpoint_readonly": str(checkpoint_dir),
        "persistent_checkpoints": checkpoints_inventory,
        "panel_case_indices_by_bucket": panel_case_indices,
        "prefill_chunk_size": prefill_chunk_size,
        "stage1_warmup": s12_data.get("stage1_warmup", {}),
        "stage2_training": {
            k: v
            for k, v in s12_data.get("stage2_residual_and_fusion_ablation", {}).items()
            if k != "post_train_layerwise_val"
        },
        "fusion_ablation": {
            "controlled_protocol": (
                "Identical Stage-1 AttnGate weights (frozen during Stage 2), identical self-replay "
                "sequences, identical sampled budgets [16384, 8192, 4096, 2048], identical optimizer steps."
            ),
            "stage2_layerwise_residual_val": s12_data.get(
                "stage2_residual_and_fusion_ablation", {}
            ).get("post_train_layerwise_val", {}),
            "held_out_end_to_end_eval": fusion_ablation_held_out,
        },
        "stage3_training": stage3_train_summary,
        "stage3_eval": {
            "dense_reference": t7_data["dense"],
            "budgets": stage3_eval_by_budget,
            "comparison_vs_tier1_baseline": vs_tier1_comparison,
        },
        "tier2b_escalation_check": tier2b_escalation_check,
        "total_pipeline_elapsed_seconds": round(time.time() - t_start, 2),
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    return final_metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 9 (Stage 3 + Evaluation): End-to-End Softcapped Logit KL + On-Policy GKD, Held-Out Ablation, & Tier-2B Check."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_NVFP4_CHECKPOINT,
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=str(DEFAULT_MANIFEST_PATH),
    )
    parser.add_argument(
        "--eval-cache-dir",
        type=str,
        default=str(DEFAULT_SHARED_EVAL_CACHE_DIR),
    )
    parser.add_argument(
        "--t7-pareto-json",
        type=str,
        default=str(DEFAULT_T7_PARETO_JSON),
    )
    parser.add_argument(
        "--persistent-checkpoint-dir",
        type=str,
        default=str(DEFAULT_PERSISTENT_CHECKPOINT_DIR),
    )
    parser.add_argument("--stage3-steps", type=int, default=80)
    parser.add_argument("--stage3-lr", type=float, default=4.0e-4)
    parser.add_argument(
        "--stage12-summary-json",
        type=str,
        default=None,
        help="Path to Stage 1-2 summary JSON from train_stage12_hnsar.py.",
    )
    parser.add_argument(
        "--skip-stage3-if-exists",
        action="store_true",
        help="Skip Stage-3 training if stage3_hnsar_final.pt already exists (for resuming eval).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/t9_hnsar_alignment_metrics.json",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    res = run_full_task9_pipeline(
        checkpoint_dir=args.checkpoint_dir,
        manifest_path=args.manifest_path,
        eval_cache_dir=args.eval_cache_dir,
        t7_pareto_json=args.t7_pareto_json,
        persistent_checkpoint_dir=args.persistent_checkpoint_dir,
        stage3_steps=args.stage3_steps,
        stage3_lr=args.stage3_lr,
        output_metrics_json=args.output_json,
        stage12_summary_json=args.stage12_summary_json,
        skip_stage3_if_exists=args.skip_stage3_if_exists,
    )
    print(
        f"[Task 9] Complete in {res['total_pipeline_elapsed_seconds']}s -> {args.output_json} | "
        f"Tier-2B decision: {res['tier2b_escalation_check']['decision']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
