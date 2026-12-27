"""Frozen Native BF16 ``Muse-Glimmer-1.5-30B`` backbone loader & chunked softcapped Full-KL.

Provides the 100%-frozen native BF16 reference backbone (zero LoRA) used for self-replay
``NoPE-Indexer`` alignment, synthetic CPU/CUDA unit testing, and dense reference validation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .env import (
    DEFAULT_BF16_MODEL_PATH,
    GLOBAL_NOPE_LAYER_INDICES,
    ensure_runtime_path,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerTextConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerTextAttention,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
)

from .nvfp4_model import (
    ATTN_PROJ_NAMES,
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_OUTPUT_MULTIPLIER,
    LAYER_NORM_NAMES,
    MLP_PROJ_NAMES,
    _ReadOnlySafetensorStore,
    apply_logit_softcap,
    chunked_softcapped_lm_head,
    load_text_config,
)


def resolve_global_nope_layer_indices(
    config: MuseGlimmerTextConfig,
) -> tuple[int, ...]:
    """Return all Global NoPE (``full_attention`` / ``rope_theta == 0``) layer indices from ``config``."""
    layer_types = getattr(config, "layer_types", None)
    rope_thetas = getattr(config, "layer_rope_theta", None)
    num_layers = int(config.num_hidden_layers)
    indices: list[int] = []
    for idx in range(num_layers):
        is_full = (
            layer_types is not None
            and idx < len(layer_types)
            and str(layer_types[idx]) == "full_attention"
        )
        is_nope = (
            rope_thetas is not None
            and idx < len(rope_thetas)
            and float(rope_thetas[idx]) == 0.0
        )
        if is_full or (layer_types is None and is_nope):
            indices.append(idx)
    if not indices and num_layers == 52:
        return GLOBAL_NOPE_LAYER_INDICES
    return tuple(indices)


def make_tiny_muse_glimmer_text_config(
    *,
    num_hidden_layers: int = 8,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    vocab_size: int = 512,
    sliding_window: int = 64,
    attn_implementation: str = "sdpa",
) -> MuseGlimmerTextConfig:
    """Create a tiny synthetic ``MuseGlimmerTextConfig`` preserving the `[S, S, S, G]` 3:1 pattern."""
    if num_hidden_layers < 4 or num_hidden_layers % 4 != 0:
        raise ValueError(
            f"num_hidden_layers must be a positive multiple of 4, got {num_hidden_layers}"
        )
    layer_types: list[str] = []
    layer_rope_theta: list[float | int] = []
    for i in range(num_hidden_layers):
        if (i + 1) % 4 == 0:
            layer_types.append("full_attention")
            layer_rope_theta.append(0)
        else:
            layer_types.append("sliding_attention")
            layer_rope_theta.append(500000.0)

    cfg = MuseGlimmerTextConfig(
        vocab_size=int(vocab_size),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_hidden_layers=int(num_hidden_layers),
        num_attention_heads=int(num_attention_heads),
        num_key_value_heads=int(num_key_value_heads),
        head_dim=int(head_dim),
        sliding_window=int(sliding_window),
        layer_types=layer_types,
        layer_rope_theta=layer_rope_theta,
        qk_scale_factor=3.87,
        output_multiplier=DEFAULT_OUTPUT_MULTIPLIER,
        final_logit_softcapping=DEFAULT_FINAL_LOGIT_SOFTCAPPING,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
        attention_bias=False,
        attention_dropout=0.0,
        use_cache=True,
    )
    cfg._attn_implementation = attn_implementation
    return cfg


class _ChunkedSoftcappedFullKLFunction(torch.autograd.Function):
    """Exact ``O(chunk_size * vocab_size)`` chunked softcapped vocabulary KL autograd op."""

    @staticmethod
    def forward(
        ctx: Any,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        lm_head: nn.Module,
        chunk_size: int,
        temperature: float,
        beta_reverse: float,
        token_weights: torch.Tensor | None,
        output_multiplier: float,
        final_logit_softcapping: float,
    ) -> torch.Tensor:
        s_flat = student_hidden.reshape(-1, student_hidden.shape[-1])
        t_flat = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
        if s_flat.shape != t_flat.shape:
            raise ValueError(
                f"Student/teacher hidden shapes must match, got {tuple(s_flat.shape)} "
                f"vs {tuple(t_flat.shape)}"
            )
        total_tokens = int(s_flat.shape[0])
        if total_tokens == 0:
            ctx.save_for_backward(torch.zeros_like(student_hidden))
            return torch.zeros((), dtype=torch.float32, device=s_flat.device)

        if token_weights is not None:
            w_flat = token_weights.reshape(-1).to(device=s_flat.device, dtype=torch.float32)
            if w_flat.shape[0] != total_tokens:
                raise ValueError(
                    f"token_weights length {w_flat.shape[0]} != total_tokens {total_tokens}"
                )
            denom = float(w_flat.sum().clamp_min(1.0e-8).item())
        else:
            w_flat = None
            denom = float(total_tokens)

        temp = float(temperature)
        inv_temp = 1.0 / temp
        temp_sq = temp * temp
        beta_rev = float(beta_reverse)
        need_grad = bool(student_hidden.requires_grad)

        grad_s_flat = torch.zeros_like(s_flat) if need_grad else None
        total_loss = torch.zeros((), dtype=torch.float32, device=s_flat.device)

        for start in range(0, total_tokens, int(chunk_size)):
            end = min(start + int(chunk_size), total_tokens)
            with torch.no_grad():
                z_t = apply_logit_softcap(
                    lm_head(t_flat[start:end]),
                    output_multiplier=output_multiplier,
                    final_logit_softcapping=final_logit_softcapping,
                ).float()
                log_p_t = F.log_softmax(z_t * inv_temp, dim=-1)
                p_t = log_p_t.exp()
                del z_t

            if need_grad:
                h_chunk = s_flat[start:end].detach().requires_grad_(True)
                with torch.enable_grad():
                    z_s = apply_logit_softcap(
                        lm_head(h_chunk),
                        output_multiplier=output_multiplier,
                        final_logit_softcapping=final_logit_softcapping,
                    ).float()
                    log_p_s = F.log_softmax(z_s * inv_temp, dim=-1)
                    fwd_kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
                    if beta_rev > 0.0:
                        p_s = log_p_s.exp()
                        rev_kl = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
                        chunk_kl = (1.0 - beta_rev) * fwd_kl + beta_rev * rev_kl
                    else:
                        chunk_kl = fwd_kl
                    chunk_kl = chunk_kl * temp_sq
                    if w_flat is not None:
                        chunk_kl = chunk_kl * w_flat[start:end]
                    chunk_obj = chunk_kl.sum() / denom
                    (g_chunk,) = torch.autograd.grad(
                        outputs=chunk_obj,
                        inputs=h_chunk,
                        retain_graph=False,
                        create_graph=False,
                    )
                assert grad_s_flat is not None
                grad_s_flat[start:end] = g_chunk.detach().to(dtype=s_flat.dtype)
                total_loss = total_loss + chunk_obj.detach()
                del h_chunk, z_s, log_p_s, fwd_kl, chunk_kl, chunk_obj, g_chunk
            else:
                with torch.no_grad():
                    z_s = apply_logit_softcap(
                        lm_head(s_flat[start:end]),
                        output_multiplier=output_multiplier,
                        final_logit_softcapping=final_logit_softcapping,
                    ).float()
                    log_p_s = F.log_softmax(z_s * inv_temp, dim=-1)
                    fwd_kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
                    if beta_rev > 0.0:
                        p_s = log_p_s.exp()
                        rev_kl = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
                        chunk_kl = (1.0 - beta_rev) * fwd_kl + beta_rev * rev_kl
                    else:
                        chunk_kl = fwd_kl
                    chunk_kl = chunk_kl * temp_sq
                    if w_flat is not None:
                        chunk_kl = chunk_kl * w_flat[start:end]
                    total_loss = total_loss + (chunk_kl.sum() / denom)
                    del z_s, log_p_s, fwd_kl, chunk_kl
            del log_p_t, p_t

        if grad_s_flat is not None:
            ctx.save_for_backward(grad_s_flat.view_as(student_hidden))
        else:
            ctx.save_for_backward(torch.zeros_like(student_hidden))
        return total_loss

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None, None]:
        (grad_s,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return (None,) * 9
        return (
            grad_s * grad_output.to(dtype=grad_s.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_softcapped_full_kl_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head: nn.Module,
    *,
    chunk_size: int = 512,
    temperature: float = 1.0,
    beta_reverse: float = 0.0,
    token_weights: torch.Tensor | None = None,
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    final_logit_softcapping: float = DEFAULT_FINAL_LOGIT_SOFTCAPPING,
) -> torch.Tensor:
    """Compute exact chunked ``512``-token softcapped Full-KL with ``O(1)`` peak logit VRAM."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not (0.0 <= beta_reverse <= 1.0):
        raise ValueError(f"beta_reverse must be in [0, 1], got {beta_reverse}")
    return _ChunkedSoftcappedFullKLFunction.apply(
        student_hidden,
        teacher_hidden,
        lm_head,
        int(chunk_size),
        float(temperature),
        float(beta_reverse),
        token_weights,
        float(output_multiplier),
        float(final_logit_softcapping),
    )


@dataclass
class BF16ModelMemoryReport:
    """Parameter, buffer, and CUDA VRAM accounting for ``MuseGlimmerBF16CausalLM``."""

    total_parameter_bytes: int
    frozen_parameter_bytes: int
    buffer_bytes: int
    cuda_allocated_bytes: int
    cuda_reserved_bytes: int
    cuda_peak_allocated_bytes: int

    @property
    def total_parameter_gib(self) -> float:
        return self.total_parameter_bytes / float(1024**3)

    @property
    def frozen_parameter_gib(self) -> float:
        return self.frozen_parameter_bytes / float(1024**3)

    @property
    def cuda_allocated_gib(self) -> float:
        return self.cuda_allocated_bytes / float(1024**3)


def _populate_bf16_decoder_layer(
    layer: MuseGlimmerTextDecoderLayer,
    layer_idx: int,
    store: _ReadOnlySafetensorStore,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    prefix = f"model.language_model.layers.{layer_idx}"
    for proj_name in ATTN_PROJ_NAMES:
        w = store.get_tensor(f"{prefix}.self_attn.{proj_name}.weight").to(
            device=device, dtype=dtype
        )
        lin = nn.Linear(
            w.shape[1], w.shape[0], bias=False, device=device, dtype=dtype
        )
        lin.weight = nn.Parameter(w, requires_grad=False)
        setattr(layer.self_attn, proj_name, lin)

    for proj_name in MLP_PROJ_NAMES:
        w = store.get_tensor(f"{prefix}.mlp.{proj_name}.weight").to(
            device=device, dtype=dtype
        )
        lin = nn.Linear(
            w.shape[1], w.shape[0], bias=False, device=device, dtype=dtype
        )
        lin.weight = nn.Parameter(w, requires_grad=False)
        setattr(layer.mlp, proj_name, lin)

    for norm_name in LAYER_NORM_NAMES:
        norm_mod = getattr(layer, norm_name)
        w_norm = store.get_tensor(f"{prefix}.{norm_name}.weight").to(
            device=device, dtype=dtype
        )
        norm_mod.weight = nn.Parameter(w_norm, requires_grad=False)


class MuseGlimmerBF16CausalLM(nn.Module):
    """100%-frozen native BF16 ``MuseGlimmerTextModel`` + softcapped ``lm_head``."""

    def __init__(
        self,
        text_model: MuseGlimmerTextModel,
        lm_head: nn.Linear,
        config: MuseGlimmerTextConfig,
        *,
        lm_head_chunk_size: int = 512,
    ) -> None:
        super().__init__()
        self.config = config
        self.text_model = text_model
        self.lm_head = lm_head
        self.lm_head_chunk_size = int(lm_head_chunk_size)
        self.output_multiplier: float = float(
            getattr(config, "output_multiplier", DEFAULT_OUTPUT_MULTIPLIER)
        )
        self.final_logit_softcapping: float = float(
            getattr(config, "final_logit_softcapping", DEFAULT_FINAL_LOGIT_SOFTCAPPING)
        )
        self.global_nope_layers: tuple[int, ...] = resolve_global_nope_layer_indices(
            config
        )
        self.sliding_rope_layers: tuple[int, ...] = tuple(
            i
            for i in range(int(config.num_hidden_layers))
            if i not in set(self.global_nope_layers)
        )
        self._dense_global_attentions: dict[int, MuseGlimmerTextAttention] = {
            idx: self.text_model.layers[idx].self_attn  # type: ignore[misc]
            for idx in self.global_nope_layers
        }
        self._freeze_base_backbone()

    def _freeze_base_backbone(self) -> None:
        for p in self.text_model.parameters():
            p.requires_grad_(False)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)

    @property
    def language_model(self) -> MuseGlimmerTextModel:
        return self.text_model

    @property
    def layers(self) -> nn.ModuleList:
        return self.text_model.layers

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path = DEFAULT_BF16_MODEL_PATH,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        lm_head_chunk_size: int = 512,
    ) -> "MuseGlimmerBF16CausalLM":
        """Load 100%-frozen native BF16 ``Muse-Glimmer-1.5-30B`` text backbone strictly read-only."""
        ensure_runtime_path()
        dev = torch.device(device)
        text_cfg = load_text_config(
            checkpoint_dir, attn_implementation=attn_implementation
        )

        with torch.device("meta"):
            text_model = MuseGlimmerTextModel(text_cfg)

        with _ReadOnlySafetensorStore(checkpoint_dir, device=dev) as store:
            emb_w = store.get_tensor("model.language_model.embed_tokens.weight").to(
                device=dev, dtype=dtype
            )
            text_model.embed_tokens.weight = nn.Parameter(emb_w, requires_grad=False)

            for layer_idx in range(int(text_cfg.num_hidden_layers)):
                _populate_bf16_decoder_layer(
                    text_model.layers[layer_idx],
                    layer_idx=layer_idx,
                    store=store,
                    device=dev,
                    dtype=dtype,
                )

            final_norm_w = store.get_tensor("model.language_model.norm.weight").to(
                device=dev, dtype=dtype
            )
            text_model.norm.weight = nn.Parameter(final_norm_w, requires_grad=False)

            rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg)
            rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
            rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
            text_model.rotary_emb = rotary_emb

            lm_head_w = store.get_tensor("lm_head.weight").to(device=dev, dtype=dtype)
            lm_head = nn.Linear(
                text_cfg.hidden_size,
                text_cfg.vocab_size,
                bias=False,
                device=dev,
                dtype=dtype,
            )
            lm_head.weight = nn.Parameter(lm_head_w, requires_grad=False)

        model = cls(
            text_model=text_model,
            lm_head=lm_head,
            config=text_cfg,
            lm_head_chunk_size=lm_head_chunk_size,
        )
        model._assert_no_meta_tensors()
        model.eval()
        return model

    @classmethod
    def from_config(
        cls,
        config: MuseGlimmerTextConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        seed: int | None = 202635,
        lm_head_chunk_size: int = 512,
    ) -> "MuseGlimmerBF16CausalLM":
        """Build a synthetic BF16 ``MuseGlimmerBF16CausalLM`` from ``config`` for unit tests."""
        dev = torch.device(device)
        if seed is not None:
            torch.manual_seed(int(seed))
        text_model = MuseGlimmerTextModel(config)
        lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        text_model.to(device=dev, dtype=dtype)
        lm_head.to(device=dev, dtype=dtype)

        rotary_emb = MuseGlimmerTextRotaryEmbedding(config)
        rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
        rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
        text_model.rotary_emb = rotary_emb

        model = cls(
            text_model=text_model,
            lm_head=lm_head,
            config=config,
            lm_head_chunk_size=lm_head_chunk_size,
        )
        model._assert_no_meta_tensors()
        model.eval()
        return model

    def _assert_no_meta_tensors(self) -> None:
        for name, param in self.named_parameters():
            if param.is_meta:
                raise RuntimeError(f"Unmaterialized meta parameter remaining: {name}")
        for name, buf in self.named_buffers():
            if buf.is_meta:
                raise RuntimeError(f"Unmaterialized meta buffer remaining: {name}")

    def _validate_global_layer_indices(
        self,
        layer_indices: Sequence[int],
        allow_swa_override: bool = False,
    ) -> tuple[int, ...]:
        indices = tuple(int(i) for i in layer_indices)
        if not allow_swa_override:
            invalid = [i for i in indices if i not in self.global_nope_layers]
            if invalid:
                raise ValueError(
                    f"Refusing to modify SWA-2048 RoPE layers {invalid}; Global NoPE "
                    f"layers are {self.global_nope_layers}."
                )
        for i in indices:
            if not (0 <= i < int(self.config.num_hidden_layers)):
                raise IndexError(
                    f"Layer index {i} out of range [0, {self.config.num_hidden_layers})"
                )
        return indices

    def replace_global_nope_attention(
        self,
        adapter_factory: Callable[[int, MuseGlimmerTextAttention], nn.Module],
        layer_indices: Sequence[int] | None = None,
        allow_swa_override: bool = False,
    ) -> dict[int, nn.Module]:
        """Swap attention modules strictly on the Global NoPE layers."""
        targets = (
            self.global_nope_layers
            if layer_indices is None
            else self._validate_global_layer_indices(
                layer_indices, allow_swa_override=allow_swa_override
            )
        )
        installed: dict[int, nn.Module] = {}
        for idx in targets:
            base_attn = self._dense_global_attentions[idx]
            replacement = adapter_factory(idx, base_attn)
            self.text_model.layers[idx].self_attn = replacement
            installed[idx] = replacement
        return installed

    def restore_global_nope_attention(
        self,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        targets = (
            self.global_nope_layers
            if layer_indices is None
            else tuple(int(i) for i in layer_indices)
        )
        for idx in targets:
            if idx in self._dense_global_attentions:
                self.text_model.layers[idx].self_attn = self._dense_global_attentions[idx]

    def forward_hidden_states(
        self,
        input_ids: torch.LongTensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Cache | None]:
        outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return outputs.last_hidden_state, outputs.past_key_values

    def forward_logits_from_hidden(
        self,
        hidden_states: torch.Tensor,
        logits_to_keep: int | slice | torch.Tensor = 0,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        csize = self.lm_head_chunk_size if chunk_size is None else int(chunk_size)
        return chunked_softcapped_lm_head(
            hidden_states=hidden_states,
            lm_head=self.lm_head,
            chunk_size=csize,
            output_multiplier=self.output_multiplier,
            final_logit_softcapping=self.final_logit_softcapping,
            logits_to_keep=logits_to_keep,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | slice | torch.Tensor = 0,
        return_logits: bool = True,
        **kwargs: Any,
    ) -> MuseGlimmerCausalLMOutputWithPast:
        hidden_states, out_past = self.forward_hidden_states(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits: torch.Tensor | None = None
        if return_logits or labels is not None:
            logits = self.forward_logits_from_hidden(
                hidden_states, logits_to_keep=logits_to_keep
            )

        loss: torch.Tensor | None = None
        if labels is not None and logits is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
            )

        return MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=out_past,
            hidden_states=(hidden_states,) if kwargs.get("output_hidden_states") else None,
            attentions=None,
        )

    def memory_report(self) -> BF16ModelMemoryReport:
        seen: set[int] = set()
        total_b = 0
        frozen_b = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            nb = int(p.nbytes)
            total_b += nb
            if not p.requires_grad:
                frozen_b += nb
        buf_b = 0
        for b in self.buffers():
            ptr = b.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                buf_b += int(b.nbytes)
        dev = self.device
        alloc = int(torch.cuda.memory_allocated(dev)) if dev.type == "cuda" else 0
        resv = int(torch.cuda.memory_reserved(dev)) if dev.type == "cuda" else 0
        peak = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        return BF16ModelMemoryReport(
            total_parameter_bytes=total_b,
            frozen_parameter_bytes=frozen_b,
            buffer_bytes=buf_b,
            cuda_allocated_bytes=alloc,
            cuda_reserved_bytes=resv,
            cuda_peak_allocated_bytes=peak,
        )
