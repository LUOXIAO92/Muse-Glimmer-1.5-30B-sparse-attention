"""Text-only 14.594 GiB MuseGlimmer NVFP4 loader, 512-token softcapped LM head, and Global NoPE hook API."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .env import (
    DEFAULT_BF16_CHECKPOINT,
    DEFAULT_NVFP4_CHECKPOINT,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    ensure_runtime_path,
    resolve_readonly_checkpoint_dir,
)

ensure_runtime_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import Cache, DynamicCache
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

from .nvfp4_linear import (
    FrozenNVFP4Linear,
    NVFP4Mode,
    NVFP4NormedEmbedding,
    dequantize_nvfp4_weight,
)

DEFAULT_OUTPUT_MULTIPLIER: float = 0.19611613513818404
DEFAULT_FINAL_LOGIT_SOFTCAPPING: float = 20.0
ATTN_PROJ_NAMES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
MLP_PROJ_NAMES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
LAYER_NORM_NAMES: tuple[str, ...] = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


class _ReadOnlySafetensorStore:
    """Read-only indexed safetensor reader opening only shards requested for text weights."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str | torch.device = "cuda",
    ) -> None:
        self.root = resolve_readonly_checkpoint_dir(checkpoint_dir)
        self.device_str = str(torch.device(device))
        index_path = self.root / "model.safetensors.index.json"
        with open(index_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.weight_map: dict[str, str] = payload["weight_map"]
        self._stack = ExitStack()
        self._handles: dict[str, Any] = {}

    def __enter__(self) -> "_ReadOnlySafetensorStore":
        self._stack.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._handles.clear()
        self._stack.__exit__(exc_type, exc, tb)

    def _get_handle(self, shard_name: str) -> Any:
        handle = self._handles.get(shard_name)
        if handle is None:
            shard_path = self.root / shard_name
            handle = self._stack.enter_context(
                safe_open(str(shard_path), framework="pt", device=self.device_str)
            )
            self._handles[shard_name] = handle
        return handle

    def has_tensor(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        return self._get_handle(shard_name).get_tensor(key)


def apply_logit_softcap(
    raw_logits: torch.Tensor,
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    final_logit_softcapping: float = DEFAULT_FINAL_LOGIT_SOFTCAPPING,
) -> torch.Tensor:
    """Apply Muse-Glimmer's exact pre-scaled Gemma-style tanh logit softcapping:

    ``z_cap = 20.0 * tanh(0.19611613513818404 * raw_logits / 20.0)``
    """
    scale = output_multiplier / final_logit_softcapping
    return final_logit_softcapping * torch.tanh(raw_logits * scale)


def chunked_softcapped_lm_head(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int = 512,
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    final_logit_softcapping: float = DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    logits_to_keep: int | slice | torch.Tensor = 0,
) -> torch.Tensor:
    """Stream ``lm_head`` + pre-scaled ``tanh`` softcapping in 512-token chunks.

    Bounds transient pre-softcap / post-softcap per-chunk buffers to ``512 x 202,048``
    (`~197 MiB` BF16) while preserving exact PyTorch autograd through ``FrozenNVFP4Linear``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if isinstance(logits_to_keep, int):
        if logits_to_keep > 0:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
    else:
        hidden_states = hidden_states[:, logits_to_keep, :]

    orig_shape = hidden_states.shape
    flat_h = hidden_states.reshape(-1, orig_shape[-1])
    num_tokens = flat_h.shape[0]

    if num_tokens <= chunk_size:
        capped = apply_logit_softcap(
            lm_head(flat_h),
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        )
        return capped.view(*orig_shape[:-1], capped.shape[-1])

    chunks: list[torch.Tensor] = []
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        raw_chunk = lm_head(flat_h[start:end])
        capped_chunk = apply_logit_softcap(
            raw_chunk,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        )
        chunks.append(capped_chunk)
    out = torch.cat(chunks, dim=0)
    return out.view(*orig_shape[:-1], out.shape[-1])


def chunked_softcapped_kl_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int = 512,
    beta_reverse: float = 0.0,
    output_multiplier: float = DEFAULT_OUTPUT_MULTIPLIER,
    final_logit_softcapping: float = DEFAULT_FINAL_LOGIT_SOFTCAPPING,
) -> torch.Tensor:
    """Memory-safe Stage-3 softcapped logit KL / JSD loss streamed in 512-token chunks.

    Never materializes the full ``[B, S, 202048]`` vocabulary logit tensor across long sequences:
    at ``S = 32,768``, peak logit VRAM stays ``~413 MiB`` FP32 instead of ``26.5 GiB``.
    """
    s_flat = student_hidden.reshape(-1, student_hidden.shape[-1])
    t_flat = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    if s_flat.shape != t_flat.shape:
        raise ValueError(
            f"Student/teacher hidden shapes must match, got {s_flat.shape} vs {t_flat.shape}"
        )
    total_tokens = s_flat.shape[0]
    if total_tokens == 0:
        return s_flat.sum() * 0.0

    total_loss = torch.zeros((), dtype=torch.float32, device=s_flat.device)
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        z_s = apply_logit_softcap(
            lm_head(s_flat[start:end]),
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        ).float()
        with torch.no_grad():
            z_t = apply_logit_softcap(
                lm_head(t_flat[start:end]),
                output_multiplier=output_multiplier,
                final_logit_softcapping=final_logit_softcapping,
            ).float()
            log_p_t = F.log_softmax(z_t, dim=-1)
            p_t = log_p_t.exp()
            del z_t

        log_p_s = F.log_softmax(z_s, dim=-1)
        del z_s

        # Forward KL: sum(p_t * (log_p_t - log_p_s)) per token
        fwd_kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        if beta_reverse > 0.0:
            p_s = log_p_s.exp()
            rev_kl = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
            chunk_kl = (1.0 - beta_reverse) * fwd_kl + beta_reverse * rev_kl
        else:
            chunk_kl = fwd_kl
        total_loss = total_loss + chunk_kl.sum()

    return total_loss / float(total_tokens)


def load_text_config(
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    attn_implementation: str = "sdpa",
) -> MuseGlimmerTextConfig:
    """Load read-only ``MuseGlimmerTextConfig`` with deterministic attention backend."""
    ckpt = resolve_readonly_checkpoint_dir(checkpoint_dir)
    full_cfg = AutoConfig.from_pretrained(str(ckpt))
    text_cfg: MuseGlimmerTextConfig = copy.deepcopy(full_cfg.text_config)
    text_cfg._attn_implementation = attn_implementation
    return text_cfg


def _populate_nvfp4_decoder_layer(
    layer: MuseGlimmerTextDecoderLayer,
    layer_idx: int,
    store: _ReadOnlySafetensorStore,
    config: MuseGlimmerTextConfig,
    mlp_mode: NVFP4Mode = "w4a4",
    chunk_rows: int = 4096,
) -> None:
    """Populate a meta-initialized ``MuseGlimmerTextDecoderLayer`` with NVFP4 kernels in-place."""
    prefix = f"model.language_model.layers.{layer_idx}"
    hidden_size = config.hidden_size
    head_dim = config.head_dim
    q_dim = config.num_attention_heads * head_dim
    kv_dim = config.num_key_value_heads * head_dim
    inter_size = config.intermediate_size

    attn_shapes: dict[str, tuple[int, int]] = {
        "q_proj": (hidden_size, q_dim),
        "k_proj": (hidden_size, kv_dim),
        "v_proj": (hidden_size, kv_dim),
        "gate_proj": (hidden_size, q_dim),
        "o_proj": (q_dim, hidden_size),
    }
    for proj_name, (in_f, out_f) in attn_shapes.items():
        p_key = f"{prefix}.self_attn.{proj_name}"
        lin = FrozenNVFP4Linear(
            in_features=in_f,
            out_features=out_f,
            weight=store.get_tensor(f"{p_key}.weight"),
            weight_scale=store.get_tensor(f"{p_key}.weight_scale"),
            weight_scale_2=store.get_tensor(f"{p_key}.weight_scale_2"),
            mode="w4a16",
            chunk_rows=chunk_rows,
        )
        setattr(layer.self_attn, proj_name, lin)

    mlp_shapes: dict[str, tuple[int, int]] = {
        "gate_proj": (hidden_size, inter_size),
        "up_proj": (hidden_size, inter_size),
        "down_proj": (inter_size, hidden_size),
    }
    for proj_name, (in_f, out_f) in mlp_shapes.items():
        p_key = f"{prefix}.mlp.{proj_name}"
        inp_scale = (
            store.get_tensor(f"{p_key}.input_scale") if mlp_mode == "w4a4" else None
        )
        lin = FrozenNVFP4Linear(
            in_features=in_f,
            out_features=out_f,
            weight=store.get_tensor(f"{p_key}.weight"),
            weight_scale=store.get_tensor(f"{p_key}.weight_scale"),
            weight_scale_2=store.get_tensor(f"{p_key}.weight_scale_2"),
            input_scale=inp_scale,
            mode=mlp_mode,
            chunk_rows=chunk_rows,
        )
        setattr(layer.mlp, proj_name, lin)

    for norm_name in LAYER_NORM_NAMES:
        norm_mod = getattr(layer, norm_name)
        w_norm = store.get_tensor(f"{prefix}.{norm_name}.weight").to(torch.bfloat16)
        norm_mod.weight = nn.Parameter(w_norm, requires_grad=False)


def load_single_nvfp4_decoder_layer(
    layer_idx: int = 3,
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    device: str | torch.device = "cuda",
    mlp_mode: NVFP4Mode = "w4a4",
    attn_implementation: str = "sdpa",
    chunk_rows: int = 4096,
) -> tuple[MuseGlimmerTextDecoderLayer, MuseGlimmerTextConfig]:
    """Load a single NVFP4 ``MuseGlimmerTextDecoderLayer`` (e.g., Global NoPE Layer 3) for fast tests."""
    text_cfg = load_text_config(checkpoint_dir, attn_implementation=attn_implementation)
    with torch.device("meta"):
        layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx=layer_idx)
    with _ReadOnlySafetensorStore(checkpoint_dir, device=device) as store:
        _populate_nvfp4_decoder_layer(
            layer,
            layer_idx=layer_idx,
            store=store,
            config=text_cfg,
            mlp_mode=mlp_mode,
            chunk_rows=chunk_rows,
        )
    layer.eval()
    return layer, text_cfg


def load_single_dequant_reference_decoder_layer(
    layer_idx: int = 3,
    checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
    device: str | torch.device = "cuda",
    attn_implementation: str = "sdpa",
    simulate_w4a4_mlp_input: bool = False,
) -> MuseGlimmerTextDecoderLayer:
    """Build an exact BF16 dequantized reference ``MuseGlimmerTextDecoderLayer`` from NVFP4 shards."""
    from vllm._custom_ops import scaled_fp4_quant

    text_cfg = load_text_config(checkpoint_dir, attn_implementation=attn_implementation)
    with torch.device("meta"):
        layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx=layer_idx)

    prefix = f"model.language_model.layers.{layer_idx}"
    with _ReadOnlySafetensorStore(checkpoint_dir, device=device) as store:
        for proj_name in ATTN_PROJ_NAMES:
            p_key = f"{prefix}.self_attn.{proj_name}"
            w_deq = dequantize_nvfp4_weight(
                store.get_tensor(f"{p_key}.weight"),
                store.get_tensor(f"{p_key}.weight_scale"),
                store.get_tensor(f"{p_key}.weight_scale_2"),
                out_dtype=torch.bfloat16,
            )
            mod = nn.Linear(
                w_deq.shape[1], w_deq.shape[0], bias=False, device=device, dtype=torch.bfloat16
            )
            mod.weight = nn.Parameter(w_deq, requires_grad=False)
            setattr(layer.self_attn, proj_name, mod)

        for proj_name in MLP_PROJ_NAMES:
            p_key = f"{prefix}.mlp.{proj_name}"
            w_deq = dequantize_nvfp4_weight(
                store.get_tensor(f"{p_key}.weight"),
                store.get_tensor(f"{p_key}.weight_scale"),
                store.get_tensor(f"{p_key}.weight_scale_2"),
                out_dtype=torch.bfloat16,
            )
            if simulate_w4a4_mlp_input:
                inp_scale = store.get_tensor(f"{p_key}.input_scale").max().to(torch.float32)

                class _ExactDequantW4A4Linear(nn.Module):
                    def __init__(self, w_b16: torch.Tensor, igs: torch.Tensor) -> None:
                        super().__init__()
                        self.w_b16 = nn.Parameter(w_b16, requires_grad=False)
                        self.igs = igs
                        self.igs_inv = (1.0 / igs).to(torch.float32)

                    def forward(self, x: torch.Tensor) -> torch.Tensor:
                        orig = x.shape
                        x2d = x.reshape(-1, orig[-1]).contiguous()
                        x_fp4, x_sf = scaled_fp4_quant(
                            x2d,
                            self.igs_inv,
                            is_sf_swizzled_layout=False,
                            backend="none",
                        )
                        x_deq = dequantize_nvfp4_weight(
                            x_fp4,
                            x_sf.view(torch.float8_e4m3fn),
                            self.igs,
                            out_dtype=torch.bfloat16,
                        )
                        return F.linear(x_deq, self.w_b16).view(*orig[:-1], self.w_b16.shape[0])

                setattr(layer.mlp, proj_name, _ExactDequantW4A4Linear(w_deq, inp_scale))
            else:
                mod = nn.Linear(
                    w_deq.shape[1],
                    w_deq.shape[0],
                    bias=False,
                    device=device,
                    dtype=torch.bfloat16,
                )
                mod.weight = nn.Parameter(w_deq, requires_grad=False)
                setattr(layer.mlp, proj_name, mod)

        for norm_name in LAYER_NORM_NAMES:
            norm_mod = getattr(layer, norm_name)
            w_norm = store.get_tensor(f"{prefix}.{norm_name}.weight").to(torch.bfloat16)
            norm_mod.weight = nn.Parameter(w_norm, requires_grad=False)

    layer.eval()
    return layer


def load_single_bf16_reference_decoder_layer(
    layer_idx: int = 3,
    bf16_checkpoint_dir: str | Path = DEFAULT_BF16_CHECKPOINT,
    device: str | torch.device = "cuda",
    attn_implementation: str = "sdpa",
) -> MuseGlimmerTextDecoderLayer:
    """Load a single BF16 reference ``MuseGlimmerTextDecoderLayer`` strictly read-only (~1.1 GiB)."""
    text_cfg = load_text_config(
        bf16_checkpoint_dir, attn_implementation=attn_implementation
    )
    with torch.device("meta"):
        layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx=layer_idx)

    prefix = f"model.language_model.layers.{layer_idx}"
    with _ReadOnlySafetensorStore(bf16_checkpoint_dir, device=device) as store:
        for proj_name in ATTN_PROJ_NAMES:
            w = store.get_tensor(f"{prefix}.self_attn.{proj_name}.weight").to(
                torch.bfloat16
            )
            mod = nn.Linear(
                w.shape[1], w.shape[0], bias=False, device=device, dtype=torch.bfloat16
            )
            mod.weight = nn.Parameter(w, requires_grad=False)
            setattr(layer.self_attn, proj_name, mod)

        for proj_name in MLP_PROJ_NAMES:
            w = store.get_tensor(f"{prefix}.mlp.{proj_name}.weight").to(torch.bfloat16)
            mod = nn.Linear(
                w.shape[1], w.shape[0], bias=False, device=device, dtype=torch.bfloat16
            )
            mod.weight = nn.Parameter(w, requires_grad=False)
            setattr(layer.mlp, proj_name, mod)

        for norm_name in LAYER_NORM_NAMES:
            norm_mod = getattr(layer, norm_name)
            w_norm = store.get_tensor(f"{prefix}.{norm_name}.weight").to(torch.bfloat16)
            norm_mod.weight = nn.Parameter(w_norm, requires_grad=False)

    layer.eval()
    return layer


@dataclass
class NVFP4ModelMemoryReport:
    """VRAM and parameter byte accounting for ``MuseGlimmerNVFP4CausalLM``."""

    parameter_bytes: int
    buffer_bytes: int
    cuda_allocated_bytes: int
    cuda_reserved_bytes: int

    @property
    def parameter_gib(self) -> float:
        return self.parameter_bytes / float(1024**3)

    @property
    def cuda_allocated_gib(self) -> float:
        return self.cuda_allocated_bytes / float(1024**3)

    @property
    def cuda_reserved_gib(self) -> float:
        return self.cuda_reserved_bytes / float(1024**3)


class MuseGlimmerNVFP4CausalLM(nn.Module):
    """Text-only 52-layer ``MuseGlimmerTextModel`` + softcapped ``lm_head`` in 14.594 GiB VRAM.

    * Skips the 1.612 GiB vision tower completely.
    * Leaves all 39 ``sliding_attention`` (`window = 2048`, `RoPE theta = 500,000`) layers intact.
    * Exposes ``replace_global_nope_attention`` / ``restore_global_nope_attention`` and
      ``register_global_nope_forward_hooks`` strictly scoped to the 13 Global NoPE layers
      ``[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]``.
    """

    GLOBAL_NOPE_LAYERS: tuple[int, ...] = GLOBAL_NOPE_LAYER_INDICES
    SLIDING_ROPE_LAYERS: tuple[int, ...] = SLIDING_ROPE_LAYER_INDICES

    def __init__(
        self,
        text_model: MuseGlimmerTextModel,
        lm_head: FrozenNVFP4Linear,
        config: MuseGlimmerTextConfig,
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
        self._original_global_attentions: dict[int, MuseGlimmerTextAttention] = {}

    @property
    def language_model(self) -> MuseGlimmerTextModel:
        return self.text_model

    @property
    def layers(self) -> nn.ModuleList:
        return self.text_model.layers

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
        device: str | torch.device = "cuda",
        mlp_mode: NVFP4Mode = "w4a4",
        attn_implementation: str = "sdpa",
        chunk_rows: int = 4096,
        lm_head_chunk_size: int = 512,
    ) -> "MuseGlimmerNVFP4CausalLM":
        """Load the full 52-layer text-only NVFP4 model strictly read-only in <= 15.0 GiB VRAM."""
        ensure_runtime_path()
        dev = torch.device(device)
        text_cfg = load_text_config(
            checkpoint_dir, attn_implementation=attn_implementation
        )

        with torch.device("meta"):
            text_model = MuseGlimmerTextModel(text_cfg)

        with _ReadOnlySafetensorStore(checkpoint_dir, device=dev) as store:
            # 1. Row-gather NVFP4 Normed Embedding (721.4 MiB)
            emb_prefix = "model.language_model.embed_tokens"
            text_model.embed_tokens = NVFP4NormedEmbedding(
                num_embeddings=text_cfg.vocab_size,
                embedding_dim=text_cfg.hidden_size,
                weight=store.get_tensor(f"{emb_prefix}.weight"),
                weight_scale=store.get_tensor(f"{emb_prefix}.weight_scale"),
                weight_scale_2=store.get_tensor(f"{emb_prefix}.weight_scale_2"),
                padding_idx=text_cfg.pad_token_id,
                norm_eps=text_cfg.rms_norm_eps,
                out_dtype=torch.bfloat16,
            )

            # 2. All 52 Decoder Layers (39 SWA-2048 RoPE + 13 Global NoPE)
            for layer_idx in range(text_cfg.num_hidden_layers):
                _populate_nvfp4_decoder_layer(
                    text_model.layers[layer_idx],
                    layer_idx=layer_idx,
                    store=store,
                    config=text_cfg,
                    mlp_mode=mlp_mode,
                    chunk_rows=chunk_rows,
                )

            # 3. Final RMSNorm
            final_norm_w = store.get_tensor("model.language_model.norm.weight").to(
                torch.bfloat16
            )
            text_model.norm.weight = nn.Parameter(final_norm_w, requires_grad=False)

            # 4. Re-materialize non-persistent rotary_emb inv_freq buffers on target device
            rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg)
            rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
            rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
            text_model.rotary_emb = rotary_emb

            # 5. NVFP4 W4A16 Marlin LM Head (721.4 MiB)
            lm_head = FrozenNVFP4Linear(
                in_features=text_cfg.hidden_size,
                out_features=text_cfg.vocab_size,
                weight=store.get_tensor("lm_head.weight"),
                weight_scale=store.get_tensor("lm_head.weight_scale"),
                weight_scale_2=store.get_tensor("lm_head.weight_scale_2"),
                mode="w4a16",
                chunk_rows=chunk_rows,
            )

        model = cls(
            text_model=text_model,
            lm_head=lm_head,
            config=text_cfg,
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

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
    ) -> None:
        self.text_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def gradient_checkpointing_disable(self) -> None:
        self.text_model.gradient_checkpointing_disable()

    def set_mlp_small_batch_marlin_fastpath_(self) -> None:
        """Convert all 52 MLP projections in-place to Marlin W4A16 for pure M<=16 decode serving."""
        for layer in self.text_model.layers:
            for proj_name in MLP_PROJ_NAMES:
                proj = getattr(layer.mlp, proj_name)
                if isinstance(proj, FrozenNVFP4Linear):
                    proj.switch_cutlass_to_marlin_w4a16_()

    def _validate_global_layer_indices(
        self,
        layer_indices: Sequence[int],
        allow_swa_override: bool = False,
    ) -> tuple[int, ...]:
        indices = tuple(int(i) for i in layer_indices)
        if not allow_swa_override:
            invalid = [i for i in indices if i not in GLOBAL_NOPE_LAYER_INDICES]
            if invalid:
                raise ValueError(
                    f"Refusing to modify SWA-2048 RoPE layers {invalid}; sparse routing must "
                    f"target only Global NoPE layers {GLOBAL_NOPE_LAYER_INDICES} "
                    f"(pass allow_swa_override=True only if explicitly overriding)."
                )
        for i in indices:
            if not (0 <= i < self.config.num_hidden_layers):
                raise IndexError(f"Layer index {i} out of range [0, {self.config.num_hidden_layers})")
        return indices

    def replace_global_nope_attention(
        self,
        adapter_factory: Callable[[int, MuseGlimmerTextAttention], nn.Module],
        layer_indices: Sequence[int] = GLOBAL_NOPE_LAYER_INDICES,
        allow_swa_override: bool = False,
    ) -> dict[int, nn.Module]:
        """Replace ``layers[l].self_attn`` exclusively on Global NoPE layers (`[3, 7, ..., 51]`).

        ``adapter_factory(layer_idx, orig_self_attn)`` receives the layer index and the frozen
        ``MuseGlimmerTextAttention`` module so adapters reuse ``q_proj, k_proj, v_proj, gate_proj,
        o_proj, qk_norm`` in-place with zero weight duplication while adding trainable router params.
        """
        validated = self._validate_global_layer_indices(
            layer_indices, allow_swa_override=allow_swa_override
        )
        installed: dict[int, nn.Module] = {}
        for idx in validated:
            if idx not in self._original_global_attentions:
                orig = self.text_model.layers[idx].self_attn
                assert isinstance(orig, MuseGlimmerTextAttention)
                self._original_global_attentions[idx] = orig
            base_attn = self._original_global_attentions[idx]
            replacement = adapter_factory(idx, base_attn)
            self.text_model.layers[idx].self_attn = replacement
            installed[idx] = replacement
        return installed

    def restore_global_nope_attention(
        self,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        """Restore original dense ``MuseGlimmerTextAttention`` modules without reloading weights."""
        targets = (
            tuple(self._original_global_attentions.keys())
            if layer_indices is None
            else tuple(int(i) for i in layer_indices)
        )
        for idx in targets:
            orig = self._original_global_attentions.pop(idx, None)
            if orig is not None:
                self.text_model.layers[idx].self_attn = orig

    def register_global_nope_forward_hooks(
        self,
        hook_fn: Callable[[int, nn.Module, tuple[Any, ...], dict[str, Any], Any], Any],
        layer_indices: Sequence[int] = GLOBAL_NOPE_LAYER_INDICES,
        allow_swa_override: bool = False,
    ) -> list[torch.utils.hooks.RemovableHandle]:
        """Register ``with_kwargs=True`` forward hooks exclusively on Global NoPE ``self_attn``."""
        validated = self._validate_global_layer_indices(
            layer_indices, allow_swa_override=allow_swa_override
        )
        handles: list[torch.utils.hooks.RemovableHandle] = []
        for idx in validated:
            attn_mod = self.text_model.layers[idx].self_attn

            def _make_hook(layer_id: int):
                def _wrapped(module, args, kwargs, output):
                    return hook_fn(layer_id, module, args, kwargs, output)

                return _wrapped

            handles.append(
                attn_mod.register_forward_hook(_make_hook(idx), with_kwargs=True)
            )
        return handles

    def memory_report(self) -> NVFP4ModelMemoryReport:
        """Compute exact parameter/buffer byte footprint and current CUDA allocator usage."""
        seen_ptrs: set[int] = set()
        param_bytes = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                param_bytes += p.nbytes
        buf_bytes = 0
        for b in self.buffers():
            ptr = b.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                buf_bytes += b.nbytes
        dev = self.device
        alloc = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
        resv = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
        return NVFP4ModelMemoryReport(
            parameter_bytes=param_bytes,
            buffer_bytes=buf_bytes,
            cuda_allocated_bytes=alloc,
            cuda_reserved_bytes=resv,
        )

    def forward_logits_from_hidden(
        self,
        hidden_states: torch.Tensor,
        logits_to_keep: int | slice | torch.Tensor = 0,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Apply 512-token chunked ``lm_head`` + ``20.0 * tanh(0.19611613513818404 * z / 20.0)``."""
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
        outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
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
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=None,
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        eos_token_id: int | Sequence[int] | None = None,
    ) -> torch.LongTensor:
        """Deterministic KV-cached greedy decoding using ``logits_to_keep=1`` softcapped logits."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, S], got shape {tuple(input_ids.shape)}")
        input_ids = input_ids.to(self.device)
        batch_size = input_ids.shape[0]

        if eos_token_id is None:
            cfg_eos = getattr(self.config, "eos_token_id", None)
            eos_set = (
                {int(cfg_eos)}
                if isinstance(cfg_eos, int)
                else (set(int(x) for x in cfg_eos) if cfg_eos is not None else set())
            )
        elif isinstance(eos_token_id, int):
            eos_set = {int(eos_token_id)}
        else:
            eos_set = {int(x) for x in eos_token_id}

        cache = DynamicCache(config=self.config)
        generated: list[torch.Tensor] = [input_ids]
        unfinished = torch.ones(batch_size, dtype=torch.bool, device=self.device)

        cur_input = input_ids
        for _ in range(max_new_tokens):
            out = self.forward(
                input_ids=cur_input,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert out.logits is not None
            next_tokens = out.logits[:, -1, :].argmax(dim=-1)
            if eos_set and batch_size == 1 and int(next_tokens.item()) in eos_set:
                generated.append(next_tokens.unsqueeze(1))
                break
            if eos_set:
                for eos_id in eos_set:
                    unfinished = unfinished & (next_tokens != eos_id)
            generated.append(next_tokens.unsqueeze(1))
            if not bool(unfinished.any()):
                break
            cur_input = next_tokens.unsqueeze(1)

        return torch.cat(generated, dim=1)


def load_tokenizer(checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT):
    """Load the Muse-Glimmer tokenizer strictly read-only."""
    ckpt = resolve_readonly_checkpoint_dir(checkpoint_dir)
    return AutoTokenizer.from_pretrained(str(ckpt))
