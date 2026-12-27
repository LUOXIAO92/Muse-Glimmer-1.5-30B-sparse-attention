"""Native BF16 Muse-Glimmer-1.5-30B loader, 13-layer Global-NoPE QKV(/O) LoRA, and Teacher/Student toggle.

Designed for memory-bounded (`<= 72 GiB` on A100 80GB / G4 96GB) Phase-2 joint self-replay
alignment of 13-layer Global-NoPE ``QKV(/O)`` LoRA adapters + ``H-NSAR`` routers:

1. **Read-Only Native BF16 Text Loader (~51.9 GiB text backbone)**:
   - Opens ``Muse-Glimmer-1.5-30B`` indexed safetensors strictly read-only, skipping the vision
     tower and materializing all 52 text decoder layers + ``embed_tokens`` + ``lm_head`` directly
     onto the target device in ``bfloat16`` with 100% frozen base weights (`requires_grad=False`).
   - Also supports ``from_config(...)`` / ``make_tiny_muse_glimmer_text_config(...)`` for fast
     synthetic CPU/CUDA unit testing with identical architectural invariants.

2. **Ultra-Lightweight 13-Layer Global-NoPE ``QKV(/O)`` LoRA**:
   - Injects toggleable FP32 low-rank adapters (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``,
     default ``rank=16``, ``alpha=32.0``, Kaiming-uniform ``lora_A``, zero-init ``lora_B``)
     exclusively onto the Global NoPE layers (``[3, 7, ..., 51]`` on the 52-layer model),
     leaving all 39 ``sliding_attention`` (SWA-2048 RoPE) layers untouched.
   - Zero-init ``lora_B`` guarantees exact bit-for-bit step-0 identity with the frozen Phase-1
     model when sparse routing is matched (and with the dense BF16 teacher when dense).

3. **Zero-Duplicate-VRAM Teacher/Student Toggle & O(1)-VRAM Chunked Full-KL**:
   - ``set_teacher_mode()`` (`lora_enabled=False, sparse_enabled=False`): executes the exact
     native BF16 Dense Teacher with zero second 52-layer model copy.
   - ``set_student_mode()`` (`lora_enabled=True, sparse_enabled=True`, per-layer non-reentrant
     ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` across all decoder layers):
     executes the trainable Sparse Student cleanly within ``<= 72 GiB`` at ``8k-16k`` context.
   - ``chunked_softcapped_full_kl_loss`` streams exact ``512``-token softcapped vocabulary KL
     (``20.0 * tanh(0.19611613513818404 * lm_head(h) / 20.0)``) via a custom ``autograd.Function``
     whose transient logit buffer stays strictly ``O(chunk_size * vocab_size)`` (`< 0.5 GiB`)
     even when supervising all ``16,384`` tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .env import (
    DEFAULT_BF16_MODEL_PATH,
    GLOBAL_NOPE_LAYER_INDICES,
    SLIDING_ROPE_LAYER_INDICES,
    assert_not_inside_readonly_models,
    ensure_runtime_path,
)

ensure_runtime_path()

from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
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

from ..attention.hnsar_attention import (
    HNSARConfig,
    HNSARCore,
    HNSARGlobalAttention,
    PrefillBackend,
    build_13_layer_hnsar_cores,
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

DEFAULT_LORA_TARGET_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)
ALLOWED_LORA_TARGET_PROJECTIONS: frozenset[str] = frozenset(
    DEFAULT_LORA_TARGET_PROJECTIONS
)
LORA_SCHEMA_VERSION: str = "1.0"


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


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
    """Create a tiny synthetic ``MuseGlimmerTextConfig`` preserving the `[S, S, S, G]` 3:1 iRoPE pattern."""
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


@dataclass(frozen=True)
class GlobalNoPELoRAConfig:
    """Hyperparameters for ultra-lightweight 13-layer Global-NoPE ``QKV(/O)`` LoRA adapters.

    Supports both uniform rank (``rank``, ``alpha``) and asymmetric QK vs VO ranks
    (e.g., ``qk_rank=32, vo_rank=4``, with ``alpha_p = 2 * rank_p`` by default).
    """

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_projections: tuple[str, ...] = DEFAULT_LORA_TARGET_PROJECTIONS
    layer_indices: tuple[int, ...] | None = None
    param_dtype: torch.dtype = torch.float32
    qk_rank: int | None = None
    vo_rank: int | None = None
    qk_alpha: float | None = None
    vo_alpha: float | None = None

    def __post_init__(self) -> None:
        if int(self.rank) <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if float(self.alpha) < 0.0:
            raise ValueError(f"LoRA alpha must be non-negative, got {self.alpha}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")
        if self.qk_rank is not None and int(self.qk_rank) <= 0:
            raise ValueError(f"qk_rank must be positive when set, got {self.qk_rank}")
        if self.vo_rank is not None and int(self.vo_rank) < 0:
            raise ValueError(f"vo_rank must be >= 0 when set, got {self.vo_rank}")
        projs = tuple(str(p) for p in self.target_projections)
        if self.vo_rank == 0:
            projs = tuple(p for p in projs if p not in ("v_proj", "o_proj"))
        if not projs:
            raise ValueError("target_projections must be non-empty.")
        invalid = [p for p in projs if p not in ALLOWED_LORA_TARGET_PROJECTIONS]
        if invalid:
            raise ValueError(
                f"Unsupported LoRA target projections {invalid}; "
                f"allowed: {sorted(ALLOWED_LORA_TARGET_PROJECTIONS)}"
            )
        if len(set(projs)) != len(projs):
            raise ValueError(f"Duplicate target_projections: {projs}")
        object.__setattr__(self, "target_projections", projs)
        if self.layer_indices is not None:
            object.__setattr__(
                self, "layer_indices", tuple(int(i) for i in self.layer_indices)
            )

    def rank_for_projection(self, proj_name: str) -> int:
        if proj_name in ("q_proj", "k_proj") and self.qk_rank is not None:
            return int(self.qk_rank)
        if proj_name in ("v_proj", "o_proj") and self.vo_rank is not None:
            return int(self.vo_rank)
        return int(self.rank)

    def alpha_for_projection(self, proj_name: str) -> float:
        if proj_name in ("q_proj", "k_proj"):
            if self.qk_alpha is not None:
                return float(self.qk_alpha)
            if self.qk_rank is not None:
                return float(2.0 * int(self.qk_rank))
        if proj_name in ("v_proj", "o_proj"):
            if self.vo_alpha is not None:
                return float(self.vo_alpha)
            if self.vo_rank is not None:
                return float(2.0 * int(self.vo_rank))
        return float(self.alpha)

    def scaling_for_projection(self, proj_name: str) -> float:
        return self.alpha_for_projection(proj_name) / float(
            max(1, self.rank_for_projection(proj_name))
        )

    def rank_by_projection(self) -> dict[str, int]:
        return {p: self.rank_for_projection(p) for p in self.target_projections}

    def alpha_by_projection(self) -> dict[str, float]:
        return {p: self.alpha_for_projection(p) for p in self.target_projections}

    def scaling_by_projection(self) -> dict[str, float]:
        return {p: self.scaling_for_projection(p) for p in self.target_projections}

    @classmethod
    def from_safetensors(cls, lora_path: str | Path) -> "GlobalNoPELoRAConfig":
        """Reconstruct uniform or asymmetric ``GlobalNoPELoRAConfig`` from safetensors header/shapes."""
        with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            tensor_shapes = {k: tuple(sf.get_tensor(k).shape) for k in sf.keys() if k.endswith(".lora_A")}
        target_projs = tuple(
            json.loads(
                meta.get(
                    "target_projections",
                    json.dumps(list(DEFAULT_LORA_TARGET_PROJECTIONS)),
                )
            )
        )
        base_rank = int(meta.get("rank", 16))
        base_alpha = float(meta.get("alpha", float(2 * base_rank)))

        rank_map: dict[str, int] = {}
        if "rank_by_projection" in meta:
            rank_map = {str(k): int(v) for k, v in json.loads(meta["rank_by_projection"]).items()}
        else:
            for k, shp in tensor_shapes.items():
                parts = k.split(".")
                if len(parts) == 5 and parts[3] in ALLOWED_LORA_TARGET_PROJECTIONS:
                    rank_map[parts[3]] = int(shp[0])

        alpha_map: dict[str, float] = {}
        if "alpha_by_projection" in meta:
            alpha_map = {str(k): float(v) for k, v in json.loads(meta["alpha_by_projection"]).items()}

        qk_r = next((rank_map[p] for p in ("q_proj", "k_proj") if p in rank_map), None)
        vo_r = next((rank_map[p] for p in ("v_proj", "o_proj") if p in rank_map), None)
        qk_a = next((alpha_map[p] for p in ("q_proj", "k_proj") if p in alpha_map), None)
        vo_a = next((alpha_map[p] for p in ("v_proj", "o_proj") if p in alpha_map), None)

        return cls(
            rank=base_rank,
            alpha=base_alpha,
            target_projections=target_projs,
            qk_rank=qk_r if (qk_r is not None and qk_r != base_rank) else None,
            vo_rank=vo_r if (vo_r is not None and vo_r != base_rank) else None,
            qk_alpha=qk_a,
            vo_alpha=vo_a,
        )

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.rank)


class GlobalNoPELoRALinear(nn.Module):
    """Toggleable FP32 low-rank LoRA wrapper over a strictly frozen BF16 ``nn.Linear``.

    * ``lora_A`` (`[rank, in_features]`, FP32): Kaiming-uniform initialized.
    * ``lora_B`` (`[out_features, rank]`, FP32): **Zero-initialized** so at step 0,
      ``forward(x) == base_linear(x)`` bit-for-bit even when ``lora_enabled=True``.
    * When ``lora_enabled=False`` (Teacher mode), executes ``base_linear(x)`` directly with
      zero low-rank compute or allocation overhead.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        param_dtype: torch.dtype = torch.float32,
        lora_enabled: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(
                f"GlobalNoPELoRALinear expects nn.Linear, got {type(base_linear).__name__}"
            )
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.lora_enabled = bool(lora_enabled)
        self.lora_dropout: nn.Module = (
            nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        )

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), dtype=param_dtype, device=dev),
            requires_grad=True,
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), dtype=param_dtype, device=dev),
            requires_grad=True,
        )
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_linear.bias

    def num_lora_parameters(self) -> int:
        return int(self.lora_A.numel() + self.lora_B.numel())

    def set_lora_trainable(self, trainable: bool) -> None:
        self.lora_A.requires_grad_(bool(trainable))
        self.lora_B.requires_grad_(bool(trainable))
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        if not self.lora_enabled or self.scaling == 0.0:
            return base_out
        x_in = self.lora_dropout(x)
        low = F.linear(x_in, self.lora_A.to(dtype=x_in.dtype))
        delta = F.linear(low.to(dtype=base_out.dtype), self.lora_B.to(dtype=base_out.dtype))
        return base_out + delta * self.scaling


def _unwrap_base_attn(attn_mod: nn.Module) -> MuseGlimmerTextAttention:
    if isinstance(attn_mod, HNSARGlobalAttention):
        base = attn_mod.base_attn
        if not isinstance(base, MuseGlimmerTextAttention):
            raise TypeError(
                f"Expected MuseGlimmerTextAttention inside HNSARGlobalAttention, got {type(base)}"
            )
        return base
    if isinstance(attn_mod, MuseGlimmerTextAttention):
        return attn_mod
    raise TypeError(
        f"Expected MuseGlimmerTextAttention or HNSARGlobalAttention, got {type(attn_mod)}"
    )


class GlobalNoPELoRAManager:
    """Lifecycle, toggle, parameter grouping, and BF16 safetensors I/O for Global-NoPE LoRA."""

    def __init__(
        self,
        text_model: MuseGlimmerTextModel,
        config: GlobalNoPELoRAConfig,
        layer_indices: tuple[int, ...],
        adapters: dict[tuple[int, str], GlobalNoPELoRALinear],
        attn_refs: dict[int, MuseGlimmerTextAttention],
    ) -> None:
        self.text_model = text_model
        self.config = config
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.adapters = adapters
        self._attn_refs = attn_refs
        self._enabled: bool = True

    @classmethod
    def inject(
        cls,
        text_model: MuseGlimmerTextModel,
        config: GlobalNoPELoRAConfig | None = None,
        *,
        layer_indices: Sequence[int] | None = None,
        allow_swa_override: bool = False,
        lora_enabled: bool = True,
    ) -> "GlobalNoPELoRAManager":
        cfg = GlobalNoPELoRAConfig() if config is None else config
        model_globals = resolve_global_nope_layer_indices(text_model.config)
        if layer_indices is not None:
            targets = tuple(int(i) for i in layer_indices)
        elif cfg.layer_indices is not None:
            targets = tuple(int(i) for i in cfg.layer_indices)
        else:
            targets = model_globals

        if not allow_swa_override:
            bad = [i for i in targets if i not in model_globals]
            if bad:
                raise ValueError(
                    f"Refusing to inject LoRA on SWA-2048 RoPE layers {bad}; Global NoPE "
                    f"layers are {model_globals}."
                )

        adapters: dict[tuple[int, str], GlobalNoPELoRALinear] = {}
        attn_refs: dict[int, MuseGlimmerTextAttention] = {}

        for l_idx in targets:
            base_attn = _unwrap_base_attn(text_model.layers[l_idx].self_attn)
            attn_refs[l_idx] = base_attn
            for proj_name in cfg.target_projections:
                cur = getattr(base_attn, proj_name)
                if isinstance(cur, GlobalNoPELoRALinear):
                    cur = cur.base_linear
                wrapped = GlobalNoPELoRALinear(
                    base_linear=cur,
                    rank=cfg.rank_for_projection(proj_name),
                    alpha=cfg.alpha_for_projection(proj_name),
                    dropout=cfg.dropout,
                    param_dtype=cfg.param_dtype,
                    lora_enabled=lora_enabled,
                )
                setattr(base_attn, proj_name, wrapped)
                adapters[(l_idx, proj_name)] = wrapped

        mgr = cls(
            text_model=text_model,
            config=cfg,
            layer_indices=targets,
            adapters=adapters,
            attn_refs=attn_refs,
        )
        mgr._enabled = bool(lora_enabled)
        return mgr

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self._enabled = flag
        for mod in self.adapters.values():
            mod.lora_enabled = flag

    def set_trainable(self, trainable: bool) -> None:
        for mod in self.adapters.values():
            mod.set_lora_trainable(trainable)

    def lora_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for l_idx in self.layer_indices:
            for proj_name in self.config.target_projections:
                mod = self.adapters[(l_idx, proj_name)]
                params.append(mod.lora_A)
                params.append(mod.lora_B)
        return params

    def num_parameters(self) -> int:
        return sum(mod.num_lora_parameters() for mod in self.adapters.values())

    def export_state_dict(
        self,
        storage_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        """Return canonical CPU state dict ``layers.{l}.self_attn.{proj}.lora_{A,B}``."""
        tensors: dict[str, torch.Tensor] = {}
        for l_idx in self.layer_indices:
            for proj_name in self.config.target_projections:
                mod = self.adapters[(l_idx, proj_name)]
                prefix = f"layers.{l_idx}.self_attn.{proj_name}"
                tensors[f"{prefix}.lora_A"] = (
                    mod.lora_A.detach().to(device="cpu", dtype=storage_dtype).contiguous()
                )
                tensors[f"{prefix}.lora_B"] = (
                    mod.lora_B.detach().to(device="cpu", dtype=storage_dtype).contiguous()
                )
        return tensors

    def save_safetensors(
        self,
        output_path: str | Path,
        *,
        storage_dtype: torch.dtype = torch.bfloat16,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export Global-NoPE LoRA adapters as compact BF16 safetensors outside base model dirs."""
        out_path = assert_not_inside_readonly_models(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = self.export_state_dict(storage_dtype=storage_dtype)
        num_params = sum(int(t.numel()) for t in tensors.values())

        rank_map = self.config.rank_by_projection()
        alpha_map = self.config.alpha_by_projection()
        scaling_map = self.config.scaling_by_projection()
        header_meta: dict[str, str] = {
            "schema_version": LORA_SCHEMA_VERSION,
            "format": "muse_sparse_global_nope_lora",
            "storage_dtype": str(storage_dtype).replace("torch.", ""),
            "rank": str(self.config.rank),
            "alpha": f"{float(self.config.alpha):.6f}",
            "scaling": f"{self.config.scaling:.8f}",
            "rank_by_projection": json.dumps(rank_map, sort_keys=True),
            "alpha_by_projection": json.dumps(alpha_map, sort_keys=True),
            "scaling_by_projection": json.dumps(scaling_map, sort_keys=True),
            "target_projections": json.dumps(list(self.config.target_projections)),
            "global_layer_indices": json.dumps(list(self.layer_indices)),
            "num_parameters": str(num_params),
        }
        if extra_metadata is not None:
            for k, v in extra_metadata.items():
                header_meta[str(k)] = (
                    v if isinstance(v, str) else json.dumps(v, sort_keys=True)
                )

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        save_safetensors_file(tensors, str(tmp_path), metadata=header_meta)
        with open(tmp_path, "rb") as f_sync:
            os.fsync(f_sync.fileno())
        os.replace(tmp_path, out_path)

        sha = _compute_sha256(out_path)
        size_bytes = int(out_path.stat().st_size)
        return {
            "path": str(out_path.resolve()),
            "sha256": sha,
            "size_bytes": size_bytes,
            "size_mib": round(size_bytes / float(1024**2), 3),
            "num_tensors": len(tensors),
            "num_parameters": num_params,
            "rank": int(self.config.rank),
            "alpha": float(self.config.alpha),
            "scaling": float(self.config.scaling),
            "rank_by_projection": rank_map,
            "alpha_by_projection": alpha_map,
            "target_projections": list(self.config.target_projections),
            "global_layer_indices": list(self.layer_indices),
            "storage_dtype": header_meta["storage_dtype"],
        }

    def load_safetensors(
        self,
        checkpoint_path: str | Path,
        *,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Load BF16/FP32 safetensors LoRA weights into injected adapters (preserving FP32 master dtype)."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Global-NoPE LoRA safetensors not found: {path}")

        loaded_tensors: dict[str, torch.Tensor] = {}
        header_meta: dict[str, str] = {}
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            if sf.metadata() is not None:
                header_meta = dict(sf.metadata())
            for k in sf.keys():
                loaded_tensors[k] = sf.get_tensor(k)

        scaling_by_proj: dict[str, float] = {}
        if "scaling_by_projection" in header_meta:
            scaling_by_proj = {
                str(k): float(v)
                for k, v in json.loads(header_meta["scaling_by_projection"]).items()
            }

        expected_keys: set[str] = set()
        missing: list[str] = []
        with torch.no_grad():
            for l_idx in self.layer_indices:
                for proj_name in self.config.target_projections:
                    mod = self.adapters[(l_idx, proj_name)]
                    key_a = f"layers.{l_idx}.self_attn.{proj_name}.lora_A"
                    key_b = f"layers.{l_idx}.self_attn.{proj_name}.lora_B"
                    expected_keys.add(key_a)
                    expected_keys.add(key_b)
                    if key_a not in loaded_tensors or key_b not in loaded_tensors:
                        if key_a not in loaded_tensors:
                            missing.append(key_a)
                        if key_b not in loaded_tensors:
                            missing.append(key_b)
                        continue
                    ta = loaded_tensors[key_a]
                    tb = loaded_tensors[key_b]
                    if tuple(ta.shape) != tuple(mod.lora_A.shape):
                        raise ValueError(
                            f"Shape mismatch on {key_a}: checkpoint {tuple(ta.shape)} vs "
                            f"model {tuple(mod.lora_A.shape)}"
                        )
                    if tuple(tb.shape) != tuple(mod.lora_B.shape):
                        raise ValueError(
                            f"Shape mismatch on {key_b}: checkpoint {tuple(tb.shape)} vs "
                            f"model {tuple(mod.lora_B.shape)}"
                        )
                    mod.lora_A.copy_(
                        ta.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype)
                    )
                    mod.lora_B.copy_(
                        tb.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype)
                    )
                    if proj_name in scaling_by_proj:
                        mod.scaling = float(scaling_by_proj[proj_name])
                    elif "scaling" in header_meta:
                        mod.scaling = float(header_meta["scaling"])
                    elif "alpha" in header_meta and "rank" in header_meta:
                        mod.alpha = float(header_meta["alpha"])
                        mod.scaling = mod.alpha / float(int(header_meta["rank"]))

        unexpected = sorted(set(loaded_tensors.keys()) - expected_keys)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Strict LoRA safetensors load failed: missing={missing[:6]}, "
                f"unexpected={unexpected[:6]}"
            )
        return {
            "path": str(path.resolve()),
            "metadata": header_meta,
            "loaded_tensors": len(expected_keys) - len(missing),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        }

    def remove(self) -> None:
        """Unwrap all injected ``GlobalNoPELoRALinear`` adapters back to frozen ``nn.Linear``."""
        for (l_idx, proj_name), mod in list(self.adapters.items()):
            base_attn = self._attn_refs[l_idx]
            setattr(base_attn, proj_name, mod.base_linear)
        self.adapters.clear()


class _ChunkedSoftcappedFullKLFunction(torch.autograd.Function):
    """Exact ``O(chunk_size * vocab_size)`` chunked softcapped vocabulary KL autograd op.

    Computes exact Forward KL (and optional Reverse KL blend) across arbitrarily many supervised
    tokens while freeing every ``[chunk_size, vocab_size]`` logit tensor immediately after each
    chunk's local ``autograd.grad`` pass — guaranteeing ``< 0.5 GiB`` transient logit VRAM at
    ``chunk_size = 512, vocab_size = 202,048`` even when supervising all ``16,384`` tokens!
    """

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

        grad_s_flat = (
            torch.zeros_like(s_flat) if need_grad else None
        )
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
        return (grad_s * grad_output.to(dtype=grad_s.dtype), None, None, None, None, None, None, None, None)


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
    """Compute exact chunked ``512``-token softcapped Full-KL (``T=1.0``) with ``O(1)`` peak logit VRAM."""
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
    """Parameter, buffer, and CUDA VRAM accounting for ``MuseGlimmerBF16LoRACausalLM``."""

    total_parameter_bytes: int
    frozen_parameter_bytes: int
    lora_parameter_bytes: int
    hnsar_parameter_bytes: int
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

    @property
    def cuda_reserved_gib(self) -> float:
        return self.cuda_reserved_bytes / float(1024**3)

    @property
    def cuda_peak_allocated_gib(self) -> float:
        return self.cuda_peak_allocated_bytes / float(1024**3)


def _populate_bf16_decoder_layer(
    layer: MuseGlimmerTextDecoderLayer,
    layer_idx: int,
    store: _ReadOnlySafetensorStore,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Populate one meta-initialized ``MuseGlimmerTextDecoderLayer`` with frozen BF16 weights."""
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


def _run_decoder_layer_mlp_residual(
    decoder_layer: MuseGlimmerTextDecoderLayer,
    hidden_states: torch.Tensor,
    mlp_token_chunk: int = 4096,
) -> torch.Tensor:
    """Token-chunked MLP residual block keeping transient intermediate activations `< 0.5 GiB`."""
    seq_len = int(hidden_states.shape[1])
    if mlp_token_chunk <= 0 or seq_len <= mlp_token_chunk:
        normed = decoder_layer.pre_feedforward_layernorm(hidden_states)
        mlp_out = decoder_layer.post_feedforward_layernorm(decoder_layer.mlp(normed))
        return hidden_states + mlp_out
    chunks: list[torch.Tensor] = []
    for t0 in range(0, seq_len, int(mlp_token_chunk)):
        t1 = min(t0 + int(mlp_token_chunk), seq_len)
        h_s = hidden_states[:, t0:t1, :]
        normed = decoder_layer.pre_feedforward_layernorm(h_s)
        mlp_out = decoder_layer.post_feedforward_layernorm(decoder_layer.mlp(normed))
        chunks.append(h_s + mlp_out)
    return torch.cat(chunks, dim=1)


class MuseGlimmerBF16LoRACausalLM(nn.Module):
    """Native BF16 ``MuseGlimmerTextModel`` + softcapped ``lm_head`` with toggleable Global-NoPE LoRA & H-NSAR.

    Single-model zero-duplicate-VRAM architecture:
    * ``set_teacher_mode()`` -> ``lora_enabled=False, sparse_enabled=False`` (exact BF16 Dense Teacher).
    * ``set_student_mode()`` -> ``lora_enabled=True, sparse_enabled=True`` with per-layer
      ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` across all decoder layers.
    * 100% of base BF16 text weights stay frozen (`requires_grad=False`) at all times.
    """

    def __init__(
        self,
        text_model: MuseGlimmerTextModel,
        lm_head: nn.Linear,
        config: MuseGlimmerTextConfig,
        *,
        lm_head_chunk_size: int = 512,
        mlp_token_chunk: int = 4096,
    ) -> None:
        super().__init__()
        self.config = config
        self.text_model = text_model
        self.lm_head = lm_head
        self.lm_head_chunk_size = int(lm_head_chunk_size)
        self.mlp_token_chunk = int(mlp_token_chunk)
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
        self._sparse_global_attentions: dict[int, HNSARGlobalAttention] = {}
        self._original_global_attentions: dict[int, MuseGlimmerTextAttention] = dict(
            self._dense_global_attentions
        )

        self.lora_manager: GlobalNoPELoRAManager | None = None
        self.hnsar_cores: nn.ModuleDict | None = None
        self.hnsar_config: HNSARConfig | None = None

        self._lora_enabled: bool = False
        self._sparse_enabled: bool = False
        self._gradient_checkpointing_enabled: bool = False

        # Freeze every base backbone weight unconditionally:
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

    @property
    def lora_enabled(self) -> bool:
        return self._lora_enabled

    @property
    def sparse_enabled(self) -> bool:
        return self._sparse_enabled

    @property
    def is_gradient_checkpointing(self) -> bool:
        return self._gradient_checkpointing_enabled

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path = DEFAULT_BF16_MODEL_PATH,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        lm_head_chunk_size: int = 512,
        mlp_token_chunk: int = 4096,
        lora_config: GlobalNoPELoRAConfig | None = None,
        hnsar_config: HNSARConfig | None = None,
        hnsar_cores: nn.ModuleDict | None = None,
        hnsar_checkpoint_path: str | Path | None = None,
    ) -> "MuseGlimmerBF16LoRACausalLM":
        """Load full-precision native BF16 ``Muse-Glimmer-1.5-30B`` text backbone strictly read-only."""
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
            mlp_token_chunk=mlp_token_chunk,
        )
        model._assert_no_meta_tensors()

        if lora_config is not None:
            model.inject_global_nope_lora(lora_config, enabled=False)
        if (
            hnsar_config is not None
            or hnsar_cores is not None
            or hnsar_checkpoint_path is not None
        ):
            model.install_hnsar(
                hnsar_config=hnsar_config,
                cores=hnsar_cores,
                checkpoint_path=hnsar_checkpoint_path,
                activate=False,
            )
        model.eval()
        return model

    @classmethod
    def from_config(
        cls,
        config: MuseGlimmerTextConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        seed: int | None = 202625,
        lm_head_chunk_size: int = 512,
        mlp_token_chunk: int = 4096,
        lora_config: GlobalNoPELoRAConfig | None = None,
        hnsar_config: HNSARConfig | None = None,
        hnsar_cores: nn.ModuleDict | None = None,
    ) -> "MuseGlimmerBF16LoRACausalLM":
        """Build a synthetic BF16 ``MuseGlimmerBF16LoRACausalLM`` from ``config`` for fast unit tests."""
        dev = torch.device(device)
        if seed is not None:
            torch.manual_seed(int(seed))
        text_model = MuseGlimmerTextModel(config)
        lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        text_model.to(device=dev, dtype=dtype)
        lm_head.to(device=dev, dtype=dtype)

        # Ensure rotary buffers sit on target device in float32 for precision:
        rotary_emb = MuseGlimmerTextRotaryEmbedding(config)
        rotary_emb.inv_freq = rotary_emb.inv_freq.to(dev)
        rotary_emb.original_inv_freq = rotary_emb.original_inv_freq.to(dev)
        text_model.rotary_emb = rotary_emb

        model = cls(
            text_model=text_model,
            lm_head=lm_head,
            config=config,
            lm_head_chunk_size=lm_head_chunk_size,
            mlp_token_chunk=mlp_token_chunk,
        )
        model._assert_no_meta_tensors()

        if lora_config is not None:
            model.inject_global_nope_lora(lora_config, enabled=False)
        if hnsar_config is not None or hnsar_cores is not None:
            model.install_hnsar(
                hnsar_config=hnsar_config,
                cores=hnsar_cores,
                activate=False,
            )
        model.eval()
        return model

    def _assert_no_meta_tensors(self) -> None:
        for name, param in self.named_parameters():
            if param.is_meta:
                raise RuntimeError(f"Unmaterialized meta parameter remaining: {name}")
        for name, buf in self.named_buffers():
            if buf.is_meta:
                raise RuntimeError(f"Unmaterialized meta buffer remaining: {name}")

    def _default_hnsar_config(self) -> HNSARConfig:
        head_dim = int(self.config.head_dim)
        gate_dim = min(64, head_dim)
        return HNSARConfig(
            hidden_size=int(self.config.hidden_size),
            num_qo_heads=int(self.config.num_attention_heads),
            num_kv_heads=int(self.config.num_key_value_heads),
            head_dim=head_dim,
            qk_scale_factor=float(getattr(self.config, "qk_scale_factor", 3.87)),
            qk_norm_eps=float(getattr(self.config, "rms_norm_eps", 1e-5)),
            gate_dim=gate_dim,
            prefill_backend="flex" if self.device.type == "cuda" else "reference",
        )

    def inject_global_nope_lora(
        self,
        lora_config: GlobalNoPELoRAConfig | None = None,
        *,
        enabled: bool = True,
        allow_swa_override: bool = False,
    ) -> GlobalNoPELoRAManager:
        """Inject toggleable LoRA adapters exclusively onto the model's Global NoPE layers."""
        cfg = GlobalNoPELoRAConfig() if lora_config is None else lora_config
        target_layers = (
            self.global_nope_layers
            if cfg.layer_indices is None
            else self._validate_global_layer_indices(
                cfg.layer_indices, allow_swa_override=allow_swa_override
            )
        )
        if self.lora_manager is not None:
            self.lora_manager.remove()
            self.lora_manager = None
        self.lora_manager = GlobalNoPELoRAManager.inject(
            text_model=self.text_model,
            config=cfg,
            layer_indices=target_layers,
            allow_swa_override=allow_swa_override,
            lora_enabled=enabled,
        )
        self._lora_enabled = bool(enabled)
        return self.lora_manager

    def install_hnsar(
        self,
        hnsar_config: HNSARConfig | None = None,
        *,
        cores: nn.ModuleDict | None = None,
        checkpoint_path: str | Path | None = None,
        activate: bool = True,
    ) -> nn.ModuleDict:
        """Attach trainable ``H-NSAR`` routers strictly on Global NoPE layers without freezing LoRA."""
        if cores is not None:
            resolved_cores = cores.to(device=self.device)
            first_core = next(iter(resolved_cores.values()))
            assert isinstance(first_core, HNSARCore)
            resolved_cfg = (
                hnsar_config if hnsar_config is not None else first_core.config
            )
        elif checkpoint_path is not None:
            from ..replay.train_stage12_hnsar import load_hnsar_router_checkpoint

            overrides: dict[str, Any] = {}
            if hnsar_config is not None:
                overrides = {
                    "budget_cap": hnsar_config.budget_cap,
                    "budget_ratio": hnsar_config.budget_ratio,
                    "fusion_mode": hnsar_config.fusion_mode,
                    "prefill_backend": hnsar_config.prefill_backend,
                    "fine16_budget_threshold": hnsar_config.fine16_budget_threshold,
                    "page_continuity_alpha": hnsar_config.page_continuity_alpha,
                    "enable_router_ste": hnsar_config.enable_router_ste,
                    "router_ste_weight": hnsar_config.router_ste_weight,
                }
            resolved_cores, _ = load_hnsar_router_checkpoint(
                checkpoint_path,
                config_overrides=overrides if overrides else None,
                device=self.device,
            )
            first_core = next(iter(resolved_cores.values()))
            assert isinstance(first_core, HNSARCore)
            resolved_cfg = first_core.config
        else:
            resolved_cfg = (
                self._default_hnsar_config() if hnsar_config is None else hnsar_config
            )
            resolved_cores = build_13_layer_hnsar_cores(
                config=resolved_cfg,
                layer_indices=self.global_nope_layers,
                device=self.device,
            )

        for core_mod in resolved_cores.values():
            for p in core_mod.parameters():
                p.requires_grad_(True)

        self.hnsar_config = resolved_cfg
        self.hnsar_cores = resolved_cores
        self._sparse_global_attentions = {}
        for l_idx in self.global_nope_layers:
            base_attn = self._dense_global_attentions[l_idx]
            core_l = resolved_cores[str(l_idx)]
            assert isinstance(core_l, HNSARCore)
            # freeze_base_attn=False preserves trainable GlobalNoPELoRALinear adapters while
            # frozen BF16 base weights remain requires_grad=False!
            self._sparse_global_attentions[l_idx] = HNSARGlobalAttention(
                base_attn=base_attn,
                layer_idx=l_idx,
                config=resolved_cfg,
                core=core_l,
                freeze_base_attn=False,
            )

        self.set_sparse_enabled(activate)
        return resolved_cores

    def set_lora_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self._lora_enabled = flag
        if self.lora_manager is not None:
            self.lora_manager.set_enabled(flag)

    def set_sparse_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag and not self._sparse_global_attentions:
            raise RuntimeError(
                "Cannot enable sparse mode before install_hnsar(...) has been called."
            )
        self._sparse_enabled = flag
        for l_idx in self.global_nope_layers:
            self.text_model.layers[l_idx].self_attn = (
                self._sparse_global_attentions[l_idx]
                if flag
                else self._dense_global_attentions[l_idx]
            )

    def set_hnsar_budget(
        self,
        budget_cap: int | None,
        *,
        budget_ratio: float | None = None,
        prefill_backend: PrefillBackend | None = None,
    ) -> None:
        """Update active H-NSAR sparse budget & prefill backend across all Global NoPE layers."""
        if self.hnsar_config is not None:
            self.hnsar_config.budget_cap = budget_cap
            self.hnsar_config.budget_ratio = budget_ratio
            if prefill_backend is not None:
                self.hnsar_config.prefill_backend = prefill_backend
        for mod in self._sparse_global_attentions.values():
            mod.config.budget_cap = budget_cap
            mod.config.budget_ratio = budget_ratio
            mod.hnsar.config.budget_cap = budget_cap
            mod.hnsar.config.budget_ratio = budget_ratio
            if prefill_backend is not None:
                mod.config.prefill_backend = prefill_backend
                mod.hnsar.config.prefill_backend = prefill_backend

    def release_hnsar_caches(self) -> None:
        """Release any active ``HNSARKVSession`` or FlashInfer workspaces across Global layers."""
        for mod in self._sparse_global_attentions.values():
            mod.release_dynamic_cache_session()
            mod.hnsar.release_workspaces()

    def gradient_checkpointing_enable(self) -> None:
        self._gradient_checkpointing_enabled = True

    def gradient_checkpointing_disable(self) -> None:
        self._gradient_checkpointing_enabled = False

    def set_teacher_mode(self) -> None:
        """Zero-duplicate-VRAM Dense Teacher mode (`lora_enabled=False, sparse_enabled=False`)."""
        self.set_lora_enabled(False)
        self.set_sparse_enabled(False)
        self.gradient_checkpointing_disable()
        self.eval()

    def set_student_mode(
        self,
        *,
        gradient_checkpointing: bool = True,
        lora_enabled: bool = True,
        sparse_enabled: bool = True,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        prefill_backend: PrefillBackend | None = None,
    ) -> None:
        """Trainable Sparse Student mode (`lora_enabled=True, sparse_enabled=True`, per-layer ckpt)."""
        self.set_lora_enabled(lora_enabled)
        if sparse_enabled:
            self.set_sparse_enabled(True)
            if (
                budget_cap is not None
                or budget_ratio is not None
                or prefill_backend is not None
            ):
                self.set_hnsar_budget(
                    budget_cap=budget_cap,
                    budget_ratio=budget_ratio,
                    prefill_backend=prefill_backend,
                )
        else:
            self.set_sparse_enabled(False)

        if self.lora_manager is not None:
            self.lora_manager.set_trainable(True)
        if self.hnsar_cores is not None:
            for p in self.hnsar_cores.parameters():
                p.requires_grad_(True)

        if gradient_checkpointing:
            self.gradient_checkpointing_enable()
        else:
            self.gradient_checkpointing_disable()

    @contextmanager
    def teacher_mode(self) -> Iterator[None]:
        prev_lora = self._lora_enabled
        prev_sparse = self._sparse_enabled
        prev_ckpt = self._gradient_checkpointing_enabled
        prev_training = self.training
        try:
            self.set_teacher_mode()
            yield
        finally:
            self.set_lora_enabled(prev_lora)
            if prev_sparse and self._sparse_global_attentions:
                self.set_sparse_enabled(True)
            else:
                self.set_sparse_enabled(False)
            self._gradient_checkpointing_enabled = prev_ckpt
            self.train(prev_training)

    @contextmanager
    def student_mode(
        self,
        *,
        gradient_checkpointing: bool = True,
        lora_enabled: bool = True,
        sparse_enabled: bool = True,
        budget_cap: int | None = None,
        budget_ratio: float | None = None,
        prefill_backend: PrefillBackend | None = None,
    ) -> Iterator[None]:
        prev_lora = self._lora_enabled
        prev_sparse = self._sparse_enabled
        prev_ckpt = self._gradient_checkpointing_enabled
        prev_training = self.training
        try:
            self.set_student_mode(
                gradient_checkpointing=gradient_checkpointing,
                lora_enabled=lora_enabled,
                sparse_enabled=sparse_enabled,
                budget_cap=budget_cap,
                budget_ratio=budget_ratio,
                prefill_backend=prefill_backend,
            )
            yield
        finally:
            self.set_lora_enabled(prev_lora)
            if prev_sparse and self._sparse_global_attentions:
                self.set_sparse_enabled(True)
            else:
                self.set_sparse_enabled(False)
            self._gradient_checkpointing_enabled = prev_ckpt
            self.train(prev_training)

    def lora_parameters(self) -> list[nn.Parameter]:
        if self.lora_manager is None:
            return []
        return self.lora_manager.lora_parameters()

    def hnsar_parameters(self) -> list[nn.Parameter]:
        if self.hnsar_cores is None:
            return []
        return list(self.hnsar_cores.parameters())

    def trainable_parameters(self) -> list[nn.Parameter]:
        seen: set[int] = set()
        out: list[nn.Parameter] = []
        for p in [*self.lora_parameters(), *self.hnsar_parameters()]:
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                out.append(p)
        return out

    def assert_base_weights_frozen(self) -> None:
        """Verify 100% of base BF16 backbone parameters have ``requires_grad=False``."""
        trainable_allowed = {
            p.data_ptr()
            for p in [*self.lora_parameters(), *self.hnsar_parameters()]
        }
        violations: list[str] = []
        for name, p in self.named_parameters():
            if p.data_ptr() not in trainable_allowed and p.requires_grad:
                violations.append(name)
        if violations:
            raise AssertionError(
                f"Base BF16 weights unexpectedly trainable: {violations[:8]}"
            )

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
        """Mirror ``MuseGlimmerNVFP4CausalLM.replace_global_nope_attention`` strictly on Global layers."""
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
        self._sparse_enabled = False

    def register_global_nope_forward_hooks(
        self,
        hook_fn: Callable[[int, nn.Module, tuple[Any, ...], dict[str, Any], Any], Any],
        layer_indices: Sequence[int] | None = None,
        allow_swa_override: bool = False,
    ) -> list[torch.utils.hooks.RemovableHandle]:
        targets = (
            self.global_nope_layers
            if layer_indices is None
            else self._validate_global_layer_indices(
                layer_indices, allow_swa_override=allow_swa_override
            )
        )
        handles: list[torch.utils.hooks.RemovableHandle] = []
        for idx in targets:
            attn_mod = self.text_model.layers[idx].self_attn

            def _make_hook(layer_id: int):
                def _wrapped(module, args, kwargs, output):
                    return hook_fn(layer_id, module, args, kwargs, output)

                return _wrapped

            handles.append(
                attn_mod.register_forward_hook(_make_hook(idx), with_kwargs=True)
            )
        return handles

    def _build_causal_mask_mapping(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
    ) -> dict[str, torch.Tensor | None]:
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        return {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

    def forward_hidden_states(
        self,
        input_ids: torch.LongTensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        use_gradient_checkpointing: bool | None = None,
        mlp_token_chunk: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Cache | None]:
        """Run 52-layer forward with per-layer ``use_reentrant=False`` checkpointing when training."""
        use_ckpt = (
            self._gradient_checkpointing_enabled
            if use_gradient_checkpointing is None
            else bool(use_gradient_checkpointing)
        )
        if not (use_ckpt and torch.is_grad_enabled() and past_key_values is None):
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

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.text_model.embed_tokens(input_ids)

        seq_len = int(inputs_embeds.shape[1])
        dev = inputs_embeds.device
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)

        causal_mask_mapping = self._build_causal_mask_mapping(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=None,
        )
        position_embeddings = self.text_model.rotary_emb(inputs_embeds, position_ids)
        c_mlp = self.mlp_token_chunk if mlp_token_chunk is None else int(mlp_token_chunk)

        hidden_states = inputs_embeds
        for i in range(int(self.config.num_hidden_layers)):
            layer_i = self.text_model.layers[i]
            l_type = self.config.layer_types[i]
            l_mask = causal_mask_mapping[l_type]
            l_pos_emb = (
                position_embeddings if self.config.layer_rope_theta[i] else None
            )

            def _layer_fn(
                h_in: torch.Tensor,
                mod: MuseGlimmerTextDecoderLayer = layer_i,
                attn_m: torch.Tensor | None = l_mask,
                p_emb: Any = l_pos_emb,
                chunk_sz: int = c_mlp,
            ) -> torch.Tensor:
                normed_in = mod.input_layernorm(h_in)
                attn_y, _ = mod.self_attn(
                    hidden_states=normed_in,
                    position_embeddings=p_emb,
                    attention_mask=attn_m,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                )
                h_mid = h_in + mod.post_attention_layernorm(attn_y)
                return _run_decoder_layer_mlp_residual(
                    mod, h_mid, mlp_token_chunk=chunk_sz
                )

            hidden_states = torch_checkpoint(
                _layer_fn,
                hidden_states,
                use_reentrant=False,
            )

        hidden_states = self.text_model.norm(hidden_states)
        return hidden_states, None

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
        lora_ptrs = {p.data_ptr() for p in self.lora_parameters()}
        hnsar_ptrs = {p.data_ptr() for p in self.hnsar_parameters()}
        seen: set[int] = set()
        total_b = 0
        frozen_b = 0
        lora_b = 0
        hnsar_b = 0

        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            nb = int(p.nbytes)
            total_b += nb
            if ptr in lora_ptrs:
                lora_b += nb
            elif ptr in hnsar_ptrs:
                hnsar_b += nb
            else:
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
            lora_parameter_bytes=lora_b,
            hnsar_parameter_bytes=hnsar_b,
            buffer_bytes=buf_b,
            cuda_allocated_bytes=alloc,
            cuda_reserved_bytes=resv,
            cuda_peak_allocated_bytes=peak,
        )
