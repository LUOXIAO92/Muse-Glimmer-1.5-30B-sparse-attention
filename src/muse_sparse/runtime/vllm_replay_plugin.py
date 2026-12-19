"""In-process vLLM 0.28.0 W4A16_NVFP4 embedding plugin + PyTorch NVFP4 fallback engine.

Stock ``vllm 0.28.0`` lacks two small pieces from upstream PR #75696 needed to load
``Muse-Glimmer-1.5-30B-NVFP4`` directly on Blackwell ``sm_120``:
1. ``MuseGlimmerModel.embed_tokens`` instantiates ``VocabParallelEmbedding`` without
   ``quant_config``, and ``ModelOptMixedPrecisionConfig.get_quant_method`` ignores
   ``VocabParallelEmbedding`` for ``W4A16_NVFP4``.
2. ``MuseGlimmerVisionEncoder`` uses unquantized ``nn.Linear`` on mixed-precision vision
   weights, which is bypassed cleanly for text-only self-replay via
   ``hf_overrides={"has_vision": False}`` paired with ``skip_prefixes`` in ``load_weights``.

This module installs that ~35-line in-process patch with zero site-packages or checkpoint
modifications, enforces ``gpu_memory_utilization <= 0.72`` (`<= 23.5 GiB` on RTX 5090 for
concurrent sibling tasks), and provides an automatic fallback to Task 5's standalone
``MuseGlimmerNVFP4CausalLM`` batched nucleus/top-k generator.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from .env import (
    DEFAULT_NVFP4_CHECKPOINT,
    ensure_runtime_path,
    resolve_readonly_checkpoint_dir,
)

ensure_runtime_path()

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .nvfp4_linear import dequantize_nvfp4_weight
from .nvfp4_model import MuseGlimmerNVFP4CausalLM, load_tokenizer

ReplayBackend = Literal["auto", "vllm", "pytorch"]

MAX_SAFE_GPU_MEMORY_UTILIZATION: float = 0.72
DEFAULT_VLLM_GPU_MEMORY_UTILIZATION: float = 0.68

_PLUGIN_INSTALLED: bool = False
_VISION_SKIP_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "vision_adapter.",
    "vision_projection.",
    "perception_emb_norm.",
)


def register_vllm_nvfp4_replay_plugin() -> bool:
    """Install the ~35-line in-process W4A16_NVFP4 VocabParallelEmbedding + text-only patch."""
    global _PLUGIN_INSTALLED
    if _PLUGIN_INSTALLED:
        return True

    # Keep EngineCore inside this Python process so in-process patches stay active.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from vllm.utils.platform_utils import is_uva_available

    if not is_uva_available():
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")

    import vllm.model_executor.models.muse_glimmer as mg_mod
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from vllm.model_executor.parameter import (
        GroupQuantScaleParameter,
        ModelWeightParameter,
        PerTensorScaleParameter,
    )

    class ModelOptNvFp4EmbeddingMethod(QuantizeMethodBase):
        """Row-gather W4A16_NVFP4 VocabParallelEmbedding method (721.4 MiB vs 2.57 GiB BF16)."""

        def __init__(self, quant_config: Any) -> None:
            self.quant_config = quant_config
            self.group_size = int(getattr(quant_config, "group_size", 16))

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            del input_size, output_size
            rows = sum(output_partition_sizes)
            w_loader = extra_weight_attrs.get("weight_loader")
            layer.params_dtype = params_dtype
            layer.register_parameter(
                "weight",
                ModelWeightParameter(
                    data=torch.empty(
                        rows, input_size_per_partition // 2, dtype=torch.uint8
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=w_loader,
                ),
            )
            layer.register_parameter(
                "weight_scale",
                GroupQuantScaleParameter(
                    data=torch.empty(
                        rows,
                        input_size_per_partition // self.group_size,
                        dtype=torch.float8_e4m3fn,
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=w_loader,
                ),
            )
            layer.register_parameter(
                "weight_scale_2",
                PerTensorScaleParameter(
                    data=torch.empty(1, dtype=torch.float32),
                    weight_loader=w_loader,
                ),
            )

        def embedding(
            self, layer: torch.nn.Module, input_: torch.Tensor
        ) -> torch.Tensor:
            flat_ids = input_.reshape(-1).long()
            out_dtype = getattr(layer, "params_dtype", torch.bfloat16)
            deq = dequantize_nvfp4_weight(
                layer.weight.data.index_select(0, flat_ids),
                layer.weight_scale.data.index_select(0, flat_ids),
                layer.weight_scale_2.data,
                out_dtype=out_dtype,
            )
            return deq.view(*input_.shape, layer.embedding_dim)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del layer, x, bias
            raise RuntimeError("ModelOptNvFp4EmbeddingMethod supports embedding() only.")

    orig_get_qm = ModelOptMixedPrecisionConfig.get_quant_method

    def _patched_get_quant_method(
        self: ModelOptMixedPrecisionConfig, layer: torch.nn.Module, prefix: str
    ):
        qm = orig_get_qm(self, layer, prefix)
        if (
            qm is None
            and isinstance(layer, VocabParallelEmbedding)
            and not isinstance(layer, ParallelLMHead)
            and not self.is_layer_excluded(prefix)
        ):
            if self._resolve_quant_algo(prefix) in ("W4A16_NVFP4", "NVFP4"):
                return ModelOptNvFp4EmbeddingMethod(self.w4a16_nvfp4_config)
        return qm

    ModelOptMixedPrecisionConfig.get_quant_method = _patched_get_quant_method  # type: ignore[method-assign]

    orig_mg_init = mg_mod.MuseGlimmerModel.__init__

    def _patched_mg_init(
        self: Any, *, vllm_config: Any, prefix: str = ""
    ) -> None:
        orig_vpe = mg_mod.VocabParallelEmbedding
        emb_prefix = f"{prefix}.embed_tokens" if prefix else "embed_tokens"
        mg_mod.VocabParallelEmbedding = lambda n_emb, dim, **kw: orig_vpe(  # type: ignore[assignment]
            n_emb,
            dim,
            quant_config=vllm_config.quant_config,
            prefix=emb_prefix,
            **kw,
        )
        try:
            orig_mg_init(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            mg_mod.VocabParallelEmbedding = orig_vpe  # type: ignore[assignment]

    mg_mod.MuseGlimmerModel.__init__ = _patched_mg_init  # type: ignore[method-assign]

    def _patched_load_weights(self: Any, weights: Any) -> set[str]:
        skip = None if getattr(self, "has_vision", True) else list(_VISION_SKIP_PREFIXES)
        loader = AutoWeightsLoader(self, skip_prefixes=skip)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    mg_mod.MuseGlimmerForCausalLM.load_weights = _patched_load_weights  # type: ignore[method-assign]

    _PLUGIN_INSTALLED = True
    return True


@dataclass
class ReplayGenerationOutput:
    """Single prompt+completion result returned by ``SelfReplayEngine.generate``."""

    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    full_token_ids: list[int]
    text: str
    finish_reason: str
    backend: str


def sample_top_k_top_p(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample ``[B]`` token IDs from softcapped ``[B, V]`` logits with top-k + nucleus filtering."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)

    scaled = logits.float() / float(temperature)
    vocab_size = scaled.shape[-1]

    if 0 < top_k < vocab_size:
        topk_vals, topk_idx = torch.topk(scaled, k=int(top_k), dim=-1)
    else:
        topk_vals, topk_idx = torch.sort(scaled, descending=True, dim=-1)

    probs = F.softmax(topk_vals, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sort_order = torch.sort(probs, descending=True, dim=-1)
        sorted_idx = torch.gather(topk_idx, -1, sort_order)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        drop_mask = (cum_probs - sorted_probs) > float(top_p)
        drop_mask[..., 0] = False
        filtered_probs = sorted_probs.masked_fill(drop_mask, 0.0)
        filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_local = torch.multinomial(filtered_probs, num_samples=1, generator=generator)
        return torch.gather(sorted_idx, -1, sampled_local).squeeze(-1)

    sampled_local = torch.multinomial(probs, num_samples=1, generator=generator)
    return torch.gather(topk_idx, -1, sampled_local).squeeze(-1)


class PyTorchNVFP4BatchGenerator:
    """Standalone PyTorch NVFP4 fallback generator (`14.59 GiB` base VRAM, `<= 20 GiB` peak).

    Uses Task 5's ``MuseGlimmerNVFP4CausalLM`` with optional ``Marlin`` W4A16 MLP decode fastpath
    for ``M <= 16`` batched sampling (`0.025 ms` vs `0.103 ms` per MLP projection).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
        device: str | torch.device = "cuda",
        use_marlin_mlp_fastpath: bool = True,
        model: MuseGlimmerNVFP4CausalLM | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.checkpoint_dir = resolve_readonly_checkpoint_dir(checkpoint_dir)
        self.device = torch.device(device)
        self.tokenizer = (
            tokenizer if tokenizer is not None else load_tokenizer(self.checkpoint_dir)
        )
        if model is not None:
            self.model = model
            self._owns_model = False
        else:
            self.model = MuseGlimmerNVFP4CausalLM.from_pretrained(
                self.checkpoint_dir,
                device=self.device,
                mlp_mode="w4a4",
            )
            if use_marlin_mlp_fastpath:
                self.model.set_mlp_small_batch_marlin_fastpath_()
            self._owns_model = True

        cfg_eos = getattr(self.model.config, "eos_token_id", None)
        if isinstance(cfg_eos, int):
            self.default_eos_ids: set[int] = {int(cfg_eos)}
        elif cfg_eos is not None:
            self.default_eos_ids = {int(x) for x in cfg_eos}
        else:
            self.default_eos_ids = {200001, 200008}
        self.pad_token_id: int = int(
            getattr(self.model.config, "pad_token_id", None) or 200018
        )

    @torch.no_grad()
    def generate_token_batches(
        self,
        prompt_token_id_list: Sequence[Sequence[int]],
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        seed: int = 42,
        batch_size: int = 4,
        ignore_eos: bool = False,
        stop_token_ids: Sequence[int] | None = None,
    ) -> list[ReplayGenerationOutput]:
        """Generate completions in memory-bounded micro-batches with deterministic seeding."""
        eos_set: set[int] = (
            set()
            if ignore_eos
            else (
                set(int(x) for x in stop_token_ids)
                if stop_token_ids is not None
                else set(self.default_eos_ids)
            )
        )
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        outputs: list[ReplayGenerationOutput] = []
        n_total = len(prompt_token_id_list)

        for b0 in range(0, n_total, max(1, int(batch_size))):
            sub = [list(map(int, p)) for p in prompt_token_id_list[b0 : b0 + batch_size]]
            bsz = len(sub)
            lens = [len(p) for p in sub]

            # Fast path when all prompts in micro-batch share equal length (no padding mask needed).
            equal_len = len(set(lens)) == 1
            max_prompt_len = max(lens)

            if equal_len:
                input_ids = torch.tensor(sub, dtype=torch.long, device=self.device)
                attn_mask = None
                pos_ids = None
            else:
                # Left-pad so causal decode positions align at the right edge.
                input_ids = torch.full(
                    (bsz, max_prompt_len),
                    self.pad_token_id,
                    dtype=torch.long,
                    device=self.device,
                )
                attn_mask = torch.zeros(
                    (bsz, max_prompt_len), dtype=torch.long, device=self.device
                )
                for i, p_ids in enumerate(sub):
                    pad_l = max_prompt_len - len(p_ids)
                    input_ids[i, pad_l:] = torch.tensor(
                        p_ids, dtype=torch.long, device=self.device
                    )
                    attn_mask[i, pad_l:] = 1
                pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)

            cache = DynamicCache(config=self.model.config)
            unfinished = torch.ones(bsz, dtype=torch.bool, device=self.device)
            gen_lists: list[list[int]] = [[] for _ in range(bsz)]
            finish_reasons: list[str] = ["length" for _ in range(bsz)]

            cur_ids = input_ids
            cur_mask = attn_mask
            cur_pos = pos_ids

            for step in range(int(max_new_tokens)):
                out = self.model.forward(
                    input_ids=cur_ids,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                assert out.logits is not None
                next_tok = sample_top_k_top_p(
                    out.logits[:, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generator=gen,
                )

                for i in range(bsz):
                    if bool(unfinished[i].item()):
                        tid = int(next_tok[i].item())
                        gen_lists[i].append(tid)
                        if eos_set and tid in eos_set:
                            unfinished[i] = False
                            finish_reasons[i] = "stop"

                if not bool(unfinished.any().item()):
                    break

                cur_ids = next_tok.unsqueeze(1)
                if cur_mask is not None:
                    cur_mask = torch.cat(
                        [
                            cur_mask,
                            torch.ones((bsz, 1), dtype=torch.long, device=self.device),
                        ],
                        dim=1,
                    )
                    assert cur_pos is not None
                    cur_pos = cur_pos[:, -1:] + 1
                else:
                    cur_pos = None

            del cache
            for i, p_ids in enumerate(sub):
                g_ids = gen_lists[i]
                txt = self.tokenizer.decode(g_ids, skip_special_tokens=False)
                outputs.append(
                    ReplayGenerationOutput(
                        prompt_token_ids=p_ids,
                        generated_token_ids=g_ids,
                        full_token_ids=p_ids + g_ids,
                        text=txt,
                        finish_reason=finish_reasons[i],
                        backend="pytorch_nvfp4",
                    )
                )

        return outputs

    def close(self) -> None:
        if getattr(self, "_owns_model", False) and hasattr(self, "model"):
            del self.model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class SelfReplayEngine:
    """High-throughput NVFP4 self-replay engine using vLLM 0.28.0 with PyTorch NVFP4 fallback.

    Enforces ``gpu_memory_utilization <= 0.72`` (`<= 23.5 GiB` on 32.6 GB RTX 5090) by default
    so concurrent sibling tasks retain `>= 8 GiB` free VRAM.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_NVFP4_CHECKPOINT,
        backend: ReplayBackend = "auto",
        gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
        max_model_len: int = 32768,
        max_num_seqs: int = 32,
        enforce_eager: bool = False,
        allow_high_vram: bool = False,
        pytorch_batch_size: int = 4,
    ) -> None:
        self.checkpoint_dir = resolve_readonly_checkpoint_dir(checkpoint_dir)
        if not allow_high_vram and gpu_memory_utilization > MAX_SAFE_GPU_MEMORY_UTILIZATION:
            raise ValueError(
                f"gpu_memory_utilization={gpu_memory_utilization} exceeds concurrent VRAM cap "
                f"{MAX_SAFE_GPU_MEMORY_UTILIZATION} (~23.5 GiB on RTX 5090). Pass <= 0.72."
            )
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_model_len = int(max_model_len)
        self.max_num_seqs = int(max_num_seqs)
        self.enforce_eager = bool(enforce_eager)
        self.pytorch_batch_size = int(pytorch_batch_size)

        self.tokenizer = load_tokenizer(self.checkpoint_dir)
        self._vllm_llm: Any | None = None
        self._pt_engine: PyTorchNVFP4BatchGenerator | None = None
        self.active_backend: Literal["vllm", "pytorch"] = "pytorch"
        self.fallback_reason: str | None = None

        if backend in ("auto", "vllm"):
            try:
                register_vllm_nvfp4_replay_plugin()
                from vllm import LLM

                self._vllm_llm = LLM(
                    model=str(self.checkpoint_dir),
                    tokenizer=str(self.checkpoint_dir),
                    quantization="modelopt_mixed",
                    dtype="bfloat16",
                    hf_overrides={"has_vision": False},
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    max_model_len=self.max_model_len,
                    max_num_seqs=self.max_num_seqs,
                    enforce_eager=self.enforce_eager,
                    disable_log_stats=True,
                )
                self.active_backend = "vllm"
            except Exception as exc:
                if backend == "vllm":
                    raise
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                self._vllm_llm = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if self._vllm_llm is None:
            self._pt_engine = PyTorchNVFP4BatchGenerator(
                checkpoint_dir=self.checkpoint_dir,
                tokenizer=self.tokenizer,
            )
            self.active_backend = "pytorch"

    def generate(
        self,
        prompts: Sequence[str] | None = None,
        prompt_token_ids: Sequence[Sequence[int]] | None = None,
        max_new_tokens: int = 2048,
        min_new_tokens: int = 0,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        seed: int = 42,
        ignore_eos: bool = False,
        stop_token_ids: Sequence[int] | None = None,
    ) -> list[ReplayGenerationOutput]:
        """Run batched generation with ``temperature=1.0, top_p=0.95, top_k=64`` defaults."""
        if (prompts is None) == (prompt_token_ids is None):
            raise ValueError("Provide exactly one of `prompts` or `prompt_token_ids`.")

        if prompt_token_ids is None:
            assert prompts is not None
            encoded_ids: list[list[int]] = [
                self.tokenizer.encode(p, add_special_tokens=False) for p in prompts
            ]
        else:
            encoded_ids = [list(map(int, ids)) for ids in prompt_token_ids]

        if self.active_backend == "vllm" and self._vllm_llm is not None:
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            sp_kwargs: dict[str, Any] = {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_tokens": int(max_new_tokens),
                "min_tokens": int(min_new_tokens),
                "seed": int(seed),
                "ignore_eos": bool(ignore_eos),
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
            }
            if stop_token_ids is not None:
                sp_kwargs["stop_token_ids"] = [int(x) for x in stop_token_ids]
            sampling_params = SamplingParams(**sp_kwargs)

            vllm_inputs = [TokensPrompt(prompt_token_ids=ids) for ids in encoded_ids]
            req_outputs = self._vllm_llm.generate(
                vllm_inputs, sampling_params=sampling_params, use_tqdm=False
            )
            results: list[ReplayGenerationOutput] = []
            for p_ids, req in zip(encoded_ids, req_outputs):
                comp = req.outputs[0]
                g_ids = [int(t) for t in comp.token_ids]
                results.append(
                    ReplayGenerationOutput(
                        prompt_token_ids=p_ids,
                        generated_token_ids=g_ids,
                        full_token_ids=p_ids + g_ids,
                        text=comp.text,
                        finish_reason=str(comp.finish_reason or "unknown"),
                        backend="vllm_0.28.0_nvfp4_plugin",
                    )
                )
            return results

        assert self._pt_engine is not None
        return self._pt_engine.generate_token_batches(
            prompt_token_id_list=encoded_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            batch_size=self.pytorch_batch_size,
            ignore_eos=ignore_eos,
            stop_token_ids=stop_token_ids,
        )

    def close(self) -> None:
        if self._vllm_llm is not None:
            try:
                del self._vllm_llm
            except Exception:
                pass
            self._vllm_llm = None
        if self._pt_engine is not None:
            self._pt_engine.close()
            self._pt_engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "SelfReplayEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
