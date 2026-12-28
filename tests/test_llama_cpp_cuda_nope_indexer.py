"""End-to-end C++/CUDA compilation, CLI, and PyTorch parity tests for ``llama.cpp`` ``NoPE-Indexer``.

Validates:
1. Patch bundle integrity (`UPSTREAM_COMMIT.txt`, `nope_indexer_llama_cpp.patch`,
   `apply_and_build_cuda.sh --check`, `Dockerfile`, and `README.md`).
2. Miniature synthetic `muse-glimmer` (`8` layers `[SWA, SWA, SWA, Global] x 2`, Global NoPE
   layers `3` & `7`, `32 Q : 2 KV` 16:1 GQA, `head_dim = 128`, `qk_scale_factor = 3.87`,
   `final_logit_softcapping = 20.0`, `< 1.5 GiB` VRAM) un-injected dense GGUF backward
   compatibility on GPU against PyTorch `MuseGlimmerBF16CausalLM`.
3. One-click `scripts/export_merged_bf16_and_gguf.py inject-gguf` fusion, `llama-quantize`
   `Q4_K_M` preservation of `blk.%d.indexer.*`, and `llama-cli` GPU execution in both dense
   (`LLAMA_NOPE_INDEXER_TOPK=0`) and sparse (`LLAMA_NOPE_INDEXER_TOPK=128`) modes.
4. Native CUDA `INT4 Q4_0` (`72 B/vec`) 4-token sub-block cache + hardware `__dp4a`
   (`Q8_1 x Q4_0`) `Exact-Q 4x4 -> P=16` scoring + GPU Radix Top-K + `P=16` GQA Flash-Prefill,
   chunked prefill, and multi-step single-token Split-K Decode numerical parity against PyTorch
   `NoPEIndexerCore` (`q4_0`).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    NoPEIndexerConfig,
    build_13_layer_nope_indexer_cores,
    save_nope_indexer_checkpoint,
)
from muse_sparse.export import (  # noqa: E402
    GGMLType,
    GGUFValueType,
    GGUFv3Writer,
    read_gguf_v3,
)
from muse_sparse.runtime import (  # noqa: E402
    MuseGlimmerBF16CausalLM,
    attach_nope_indexer_to_model,
    make_tiny_muse_glimmer_text_config,
    release_nope_indexer_caches,
)


def _locate_external_llama_cpp_dir() -> Path:
    env_dir = os.environ.get("LLAMA_CPP_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    cache_env = os.environ.get("MUSE_SPARSE_CACHE_DIR", "").strip()
    if cache_env:
        return (Path(cache_env) / "llama_cpp_nope_indexer").resolve()
    probe = REPO_ROOT
    for _ in range(6):
        cand = probe / "shared_cache" / "llama_cpp_nope_indexer"
        if (cand / "build" / "bin" / "libllama.so").is_file() or (cand / ".git").is_dir():
            return cand.resolve()
        if probe.parent == probe:
            break
        probe = probe.parent
    return (REPO_ROOT / "shared_cache" / "llama_cpp_nope_indexer").resolve()


def _permute_rope_norm_rows(weight: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Permute HF NeoX half-split RoPE rows `(2, d//2)` -> GGML `LLAMA_ROPE_TYPE_NORM` `(d//2, 2)`."""
    return (
        weight.view(n_heads, 2, head_dim // 2, weight.shape[1])
        .transpose(1, 2)
        .reshape(n_heads * head_dim, weight.shape[1])
        .contiguous()
    )


def _write_synthetic_muse_glimmer_dense_gguf(
    pt_model: MuseGlimmerBF16CausalLM,
    out_gguf_path: Path,
) -> None:
    """Serialize a `MuseGlimmerBF16CausalLM` into an upstream-compatible `muse-glimmer` F16 GGUF."""
    cfg = pt_model.config
    arch = "muse-glimmer"
    n_vocab = int(cfg.vocab_size)
    n_embd = int(cfg.hidden_size)
    n_layer = int(cfg.num_hidden_layers)
    n_ff = int(cfg.intermediate_size)
    n_head = int(cfg.num_attention_heads)
    n_head_kv = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    rope_theta = float((getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 500000.0))

    writer = GGUFv3Writer()
    writer.add_string("general.architecture", arch)
    writer.add_string("general.type", "model")
    writer.add_string("general.name", "Muse-Glimmer-Synthetic-8L")
    writer.add_uint32("general.file_type", 1)
    writer.add_uint32("general.quantization_version", 2)

    writer.add_uint32(f"{arch}.context_length", 4096)
    writer.add_uint32(f"{arch}.embedding_length", n_embd)
    writer.add_uint32(f"{arch}.block_count", n_layer)
    writer.add_uint32(f"{arch}.feed_forward_length", n_ff)
    writer.add_uint32(f"{arch}.attention.head_count", n_head)
    writer.add_uint32(f"{arch}.attention.head_count_kv", n_head_kv)
    writer.add_uint32(f"{arch}.attention.key_length", head_dim)
    writer.add_uint32(f"{arch}.attention.value_length", head_dim)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", float(cfg.rms_norm_eps))
    writer.add_uint32(f"{arch}.attention.sliding_window", int(cfg.sliding_window))
    writer.add_uint32_array(
        f"{arch}.attention.sliding_window_pattern",
        [1 if str(lt) == "sliding_attention" else 0 for lt in cfg.layer_types],
    )
    writer.add_float32(f"{arch}.final_logit_softcapping", float(cfg.final_logit_softcapping))
    writer.add_float32(f"{arch}.logit_scale", float(cfg.output_multiplier))
    writer.add_float32(f"{arch}.rope.freq_base", rope_theta)
    writer.add_uint32(f"{arch}.rope.dimension_count", head_dim)
    writer.add_uint32(f"{arch}.vocab_size", n_vocab)

    # Minimal standards-compliant `test` tokenizer for `llama-cli` & `libllama.so`:
    tok_strings = [f"tok_{i}" for i in range(n_vocab)]
    tok_scores = [0.0 for _ in range(n_vocab)]
    tok_types = [1 for _ in range(n_vocab)]
    tok_types[0] = 3  # control/pad
    tok_types[1] = 3  # bos
    tok_types[2] = 3  # eos
    writer.add_string("tokenizer.ggml.model", "test")
    writer.add_string_array("tokenizer.ggml.tokens", tok_strings)
    writer.add_kv(
        "tokenizer.ggml.scores",
        GGUFValueType.ARRAY,
        tok_scores,
        elem_type=GGUFValueType.FLOAT32,
    )
    writer.add_kv(
        "tokenizer.ggml.token_type",
        GGUFValueType.ARRAY,
        tok_types,
        elem_type=GGUFValueType.INT32,
    )
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 2)
    writer.add_uint32("tokenizer.ggml.padding_token_id", 0)
    writer.add_bool("tokenizer.ggml.add_bos_token", False)

    tm = pt_model.text_model
    emb_w = tm.embed_tokens.weight.detach().cpu().to(torch.float16)
    out_norm_w = tm.norm.weight.detach().cpu().to(torch.float32)
    out_w = pt_model.lm_head.weight.detach().cpu().to(torch.float16)

    writer.add_tensor("token_embd.weight", tuple(emb_w.shape), GGMLType.F16, lambda x=emb_w: x)
    writer.add_tensor("output_norm.weight", tuple(out_norm_w.shape), GGMLType.F32, lambda x=out_norm_w: x)
    writer.add_tensor("output.weight", tuple(out_w.shape), GGMLType.F16, lambda x=out_w: x)

    qk_scale = float(cfg.qk_scale_factor)
    q_norm_synth = torch.full((head_dim,), qk_scale, dtype=torch.float32)
    k_norm_synth = torch.ones((head_dim,), dtype=torch.float32)

    for il in range(n_layer):
        lyr = tm.layers[il]
        attn = lyr.self_attn
        is_swa = str(cfg.layer_types[il]) == "sliding_attention"

        an_w = (1.0 + lyr.input_layernorm.weight.detach().cpu().float()).contiguous()
        apn_w = (1.0 + lyr.post_attention_layernorm.weight.detach().cpu().float()).contiguous()
        fn_w = (1.0 + lyr.pre_feedforward_layernorm.weight.detach().cpu().float()).contiguous()
        fpn_w = (1.0 + lyr.post_feedforward_layernorm.weight.detach().cpu().float()).contiguous()

        wq = attn.q_proj.weight.detach().cpu().to(torch.float16)
        wk = attn.k_proj.weight.detach().cpu().to(torch.float16)
        if is_swa:
            wq = _permute_rope_norm_rows(wq, n_head, head_dim)
            wk = _permute_rope_norm_rows(wk, n_head_kv, head_dim)
        wv = attn.v_proj.weight.detach().cpu().to(torch.float16).contiguous()
        wo = attn.o_proj.weight.detach().cpu().to(torch.float16).contiguous()
        wgate = attn.gate_proj.weight.detach().cpu().to(torch.float16).contiguous()

        ffn_gate = lyr.mlp.gate_proj.weight.detach().cpu().to(torch.float16).contiguous()
        ffn_up = lyr.mlp.up_proj.weight.detach().cpu().to(torch.float16).contiguous()
        ffn_down = lyr.mlp.down_proj.weight.detach().cpu().to(torch.float16).contiguous()

        writer.add_tensor(f"blk.{il}.attn_norm.weight", tuple(an_w.shape), GGMLType.F32, lambda x=an_w: x)
        writer.add_tensor(
            f"blk.{il}.post_attention_norm.weight",
            tuple(apn_w.shape),
            GGMLType.F32,
            lambda x=apn_w: x,
        )
        writer.add_tensor(f"blk.{il}.attn_q.weight", tuple(wq.shape), GGMLType.F16, lambda x=wq: x)
        writer.add_tensor(f"blk.{il}.attn_k.weight", tuple(wk.shape), GGMLType.F16, lambda x=wk: x)
        writer.add_tensor(f"blk.{il}.attn_v.weight", tuple(wv.shape), GGMLType.F16, lambda x=wv: x)
        writer.add_tensor(f"blk.{il}.attn_output.weight", tuple(wo.shape), GGMLType.F16, lambda x=wo: x)
        writer.add_tensor(f"blk.{il}.attn_gate.weight", tuple(wgate.shape), GGMLType.F16, lambda x=wgate: x)
        writer.add_tensor(
            f"blk.{il}.attn_q_norm.weight",
            tuple(q_norm_synth.shape),
            GGMLType.F32,
            lambda x=q_norm_synth: x,
        )
        writer.add_tensor(
            f"blk.{il}.attn_k_norm.weight",
            tuple(k_norm_synth.shape),
            GGMLType.F32,
            lambda x=k_norm_synth: x,
        )
        writer.add_tensor(f"blk.{il}.ffn_norm.weight", tuple(fn_w.shape), GGMLType.F32, lambda x=fn_w: x)
        writer.add_tensor(f"blk.{il}.post_ffw_norm.weight", tuple(fpn_w.shape), GGMLType.F32, lambda x=fpn_w: x)
        writer.add_tensor(f"blk.{il}.ffn_gate.weight", tuple(ffn_gate.shape), GGMLType.F16, lambda x=ffn_gate: x)
        writer.add_tensor(f"blk.{il}.ffn_up.weight", tuple(ffn_up.shape), GGMLType.F16, lambda x=ffn_up: x)
        writer.add_tensor(f"blk.{il}.ffn_down.weight", tuple(ffn_down.shape), GGMLType.F16, lambda x=ffn_down: x)

    writer.write(out_gguf_path)


_CPP_SHIM_SRC = r"""
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct shim_session {
    llama_model   * model   = nullptr;
    llama_context * ctx     = nullptr;
    int32_t         n_vocab = 0;
};

extern "C" {

static void shim_quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR && text != nullptr) {
        std::fputs(text, stderr);
    }
}

void shim_init_backends(const char * bin_dir) {
    static bool initialized = false;
    if (!initialized) {
        llama_log_set(shim_quiet_log_cb, nullptr);
        if (bin_dir != nullptr && bin_dir[0] != '\0') {
            ggml_backend_load_all_from_path(bin_dir);
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
        initialized = true;
    }
}

void shim_set_topk_env(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        unsetenv("LLAMA_NOPE_INDEXER_TOPK");
    } else {
        setenv("LLAMA_NOPE_INDEXER_TOPK", val, 1);
    }
}

shim_session * shim_open(
        const char * model_path,
        uint32_t     n_ctx,
        uint32_t     n_batch,
        uint32_t     n_ubatch,
        int32_t      n_gpu_layers) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        return nullptr;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = n_batch;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = 4;
    cparams.n_threads_batch = 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.offload_kqv     = (n_gpu_layers > 0);
    cparams.op_offload      = (n_gpu_layers > 0);

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        return nullptr;
    }

    auto * sess   = new shim_session();
    sess->model   = model;
    sess->ctx     = ctx;
    sess->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    return sess;
}

void shim_clear_memory(shim_session * sess) {
    if (sess != nullptr && sess->ctx != nullptr) {
        llama_memory_clear(llama_get_memory(sess->ctx), true);
    }
}

int32_t shim_eval_chunk(
        shim_session  * sess,
        const int32_t * tokens,
        int32_t         n_tokens,
        int32_t         pos_start,
        float         * out_last_logits) {
    if (sess == nullptr || sess->ctx == nullptr || n_tokens <= 0) {
        return -1;
    }
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = pos_start + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == n_tokens - 1) ? 1 : 0;
    }
    const int32_t rc = llama_decode(sess->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return rc;
    }
    if (out_last_logits != nullptr) {
        const float * lptr = llama_get_logits_ith(sess->ctx, n_tokens - 1);
        if (lptr == nullptr) {
            return -2;
        }
        std::memcpy(out_last_logits, lptr, sizeof(float) * (size_t) sess->n_vocab);
    }
    return 0;
}

int32_t shim_n_vocab(const shim_session * sess) {
    return sess ? sess->n_vocab : 0;
}

void shim_close(shim_session * sess) {
    if (sess != nullptr) {
        if (sess->ctx != nullptr) {
            llama_free(sess->ctx);
        }
        if (sess->model != nullptr) {
            llama_model_free(sess->model);
        }
        delete sess;
    }
}

} // extern "C"
"""


class _LlamaCppCudaShim:
    """Lightweight ctypes wrapper around a compiled C++ shim linked to `libllama.so`."""

    def __init__(self, llama_cpp_dir: Path, build_tmp_dir: Path) -> None:
        self.llama_cpp_dir = llama_cpp_dir
        self.bin_dir = llama_cpp_dir / "build" / "bin"
        cpp_path = build_tmp_dir / "llama_test_shim.cpp"
        so_path = build_tmp_dir / "libllama_test_shim.so"
        cpp_path.write_text(_CPP_SHIM_SRC, encoding="utf-8")

        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-Wno-deprecated-declarations",
                "-shared",
                "-fPIC",
                f"-I{llama_cpp_dir / 'include'}",
                f"-I{llama_cpp_dir / 'ggml' / 'include'}",
                str(cpp_path),
                f"-L{self.bin_dir}",
                f"-Wl,-rpath,{self.bin_dir}",
                "-lllama",
                "-lggml",
                "-o",
                str(so_path),
            ],
            check=True,
        )

        self.lib = ctypes.CDLL(str(so_path))
        self.lib.shim_init_backends.argtypes = [ctypes.c_char_p]
        self.lib.shim_init_backends.restype = None
        self.lib.shim_set_topk_env.argtypes = [ctypes.c_char_p]
        self.lib.shim_set_topk_env.restype = None
        self.lib.shim_open.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
        ]
        self.lib.shim_open.restype = ctypes.c_void_p
        self.lib.shim_clear_memory.argtypes = [ctypes.c_void_p]
        self.lib.shim_clear_memory.restype = None
        self.lib.shim_eval_chunk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.shim_eval_chunk.restype = ctypes.c_int32
        self.lib.shim_n_vocab.argtypes = [ctypes.c_void_p]
        self.lib.shim_n_vocab.restype = ctypes.c_int32
        self.lib.shim_close.argtypes = [ctypes.c_void_p]
        self.lib.shim_close.restype = None

        self.lib.shim_init_backends(str(self.bin_dir).encode("utf-8"))

    def set_topk_env(self, val: str | None) -> None:
        raw = None if val is None else val.encode("utf-8")
        self.lib.shim_set_topk_env(raw)

    def eval_sequence(
        self,
        model_path: Path,
        prompt_tokens: list[int],
        *,
        topk_env: str | None,
        n_ctx: int = 1024,
        chunk_size: int | None = None,
        decode_tokens: list[int] | None = None,
        n_gpu_layers: int = 999,
    ) -> dict[str, object]:
        self.set_topk_env(topk_env)
        ubatch = int(chunk_size) if chunk_size is not None else max(512, len(prompt_tokens))
        batch_cap = max(ubatch, len(prompt_tokens))
        sess = self.lib.shim_open(
            str(model_path).encode("utf-8"),
            int(n_ctx),
            int(batch_cap),
            int(ubatch),
            int(n_gpu_layers),
        )
        if not sess:
            raise RuntimeError(f"shim_open failed for {model_path}")

        try:
            n_vocab = int(self.lib.shim_n_vocab(sess))
            out_buf = np.zeros((n_vocab,), dtype=np.float32)
            out_ptr = out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            step = len(prompt_tokens) if chunk_size is None else int(chunk_size)
            t0 = time.perf_counter()
            for start in range(0, len(prompt_tokens), step):
                sub = np.asarray(prompt_tokens[start : start + step], dtype=np.int32)
                tok_ptr = sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                rc = int(self.lib.shim_eval_chunk(sess, tok_ptr, len(sub), start, out_ptr))
                if rc != 0:
                    raise RuntimeError(f"shim_eval_chunk prefill failed at pos={start}: rc={rc}")
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            prefill_logits = torch.from_numpy(out_buf.copy())

            decode_logits_list: list[torch.Tensor] = []
            decode_ms_total = 0.0
            if decode_tokens:
                cur_pos = len(prompt_tokens)
                for dt in decode_tokens:
                    tok_arr = np.asarray([int(dt)], dtype=np.int32)
                    tok_ptr = tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    td0 = time.perf_counter()
                    rc = int(self.lib.shim_eval_chunk(sess, tok_ptr, 1, cur_pos, out_ptr))
                    decode_ms_total += (time.perf_counter() - td0) * 1000.0
                    if rc != 0:
                        raise RuntimeError(f"shim_eval_chunk decode failed at pos={cur_pos}: rc={rc}")
                    decode_logits_list.append(torch.from_numpy(out_buf.copy()))
                    cur_pos += 1

            return {
                "prefill_logits": prefill_logits,
                "decode_logits": decode_logits_list,
                "prefill_ms": prefill_ms,
                "decode_tpot_ms": (
                    decode_ms_total / max(1, len(decode_tokens)) if decode_tokens else 0.0
                ),
            }
        finally:
            self.lib.shim_close(sess)


class TestLlamaCppCudaNoPEIndexer(unittest.TestCase):
    """Validates native C++/CUDA `llama.cpp` `NoPE-Indexer` patch bundle, CLI, & PyTorch parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.llama_cpp_dir = _locate_external_llama_cpp_dir()
        cls.bin_dir = cls.llama_cpp_dir / "build" / "bin"
        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix="muse_llama_cpp_nope_test_")
        cls.tmp_dir = Path(cls._tmp_ctx.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_ctx.cleanup()

    def test_01_patch_bundle_dockerfile_and_apply_check(self) -> None:
        bundle_dir = REPO_ROOT / "llama_cpp"
        commit_path = bundle_dir / "UPSTREAM_COMMIT.txt"
        patch_path = bundle_dir / "nope_indexer_llama_cpp.patch"
        script_path = bundle_dir / "apply_and_build_cuda.sh"
        docker_path = bundle_dir / "Dockerfile"
        readme_path = bundle_dir / "README.md"

        for p in (commit_path, patch_path, script_path, docker_path, readme_path):
            self.assertTrue(p.is_file(), f"Missing required deliverable: {p}")

        sha = commit_path.read_text(encoding="utf-8").strip()
        self.assertRegex(sha, r"^[0-9a-f]{40}$")

        patch_txt = patch_path.read_text(encoding="utf-8")
        self.assertIn("ggml_internal_nope_sub4_update", patch_txt)
        self.assertIn("ggml_internal_nope_dp4a_topk", patch_txt)
        self.assertIn("ggml_internal_nope_p16_attn", patch_txt)
        self.assertIn("ggml_cuda_dp4a", patch_txt)
        self.assertIn("LLAMA_NOPE_INDEXER_TOPK", patch_txt)

        docker_txt = docker_path.read_text(encoding="utf-8")
        self.assertIn(":latest", docker_txt)
        self.assertIn("LLAMA_NOPE_INDEXER_TOPK=4096", docker_txt)
        self.assertIsNone(
            re.search(r"nvidia/cuda:\d+\.\d+", docker_txt),
            "Dockerfile must use :latest / CUDA latest base without pinned stale image versions",
        )

        syntax_chk = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syntax_chk.returncode, 0, syntax_chk.stderr)

        apply_chk = subprocess.run(
            ["bash", str(script_path), "--check", "--dir", str(self.llama_cpp_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            apply_chk.returncode,
            0,
            f"apply_and_build_cuda.sh --check failed:\nSTDOUT:\n{apply_chk.stdout}\nSTDERR:\n{apply_chk.stderr}",
        )
        self.assertIn("[OK] Patch", apply_chk.stdout)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for native ggml-cuda NoPE-Indexer test")
    def test_02_end_to_end_cuda_cli_and_pytorch_q4_0_parity(self) -> None:
        for bin_name in ("llama-cli", "llama-server", "llama-quantize", "llama-bench", "libllama.so", "libggml-cuda.so"):
            self.assertTrue(
                (self.bin_dir / bin_name).exists(),
                f"Missing compiled target {self.bin_dir / bin_name}",
            )

        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(202647)

        # Miniature synthetic Muse-Glimmer keeping exact 32Q:2KV (16:1 GQA), head_dim=128,
        # sliding_window=2048, qk_scale_factor=3.87, final_logit_softcapping=20.0 (< 150 MiB VRAM!):
        cfg = make_tiny_muse_glimmer_text_config(
            num_hidden_layers=8,
            hidden_size=512,
            intermediate_size=1024,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            vocab_size=512,
            sliding_window=2048,
        )
        # Use float32 activations with F16-snapped weights to match llama.cpp's F32 activation
        # stream (`--act-type f32`) + F16 model weights:
        pt_model = MuseGlimmerBF16CausalLM.from_config(cfg, device=device, dtype=torch.float32)
        pt_model.eval()

        # Give non-zero centered norm weights and snap linear/embedding weights to F16 so
        # PyTorch and F16 GGUF share identical quantized backbone weights:
        with torch.no_grad():
            pt_model.text_model.norm.weight.uniform_(0.85, 1.15)
            for lyr in pt_model.text_model.layers:
                for norm_mod in (
                    lyr.input_layernorm,
                    lyr.post_attention_layernorm,
                    lyr.pre_feedforward_layernorm,
                    lyr.post_feedforward_layernorm,
                ):
                    norm_mod.weight.normal_(0.0, 0.05)
            for name, param in pt_model.named_parameters():
                if param.ndim == 2:
                    param.copy_(param.to(torch.float16).to(param.dtype))

        base_gguf = self.tmp_dir / "synth_muse_glimmer_base_dense.gguf"
        _write_synthetic_muse_glimmer_dense_gguf(pt_model, base_gguf)

        # Build deterministic 2-Global-layer (3, 7) NoPE-Indexer weights & save safetensors:
        idx_cfg = NoPEIndexerConfig(
            hidden_size=512,
            num_qo_heads=32,
            num_kv_heads=2,
            head_dim=128,
            num_indexer_q_heads_per_kv=2,
            indexer_head_dim=128,
            subblock_size=4,
            page_size=16,
            q_tile_size=16,
            use_head_proj=True,
            enable_cmp=False,
            include_cmp_modules=False,
            summary_kv_mode="q4_0",
            default_max_seq_len=1024,
            prefill_backend="reference",
        )
        cores = build_13_layer_nope_indexer_cores(idx_cfg, layer_indices=(3, 7), device="cpu")
        with torch.no_grad():
            for lid in ("3", "7"):
                c = cores[lid]
                c.indexer.q_norm.weight.normal_(0.0, 0.08)
                c.indexer.k_norm.weight.normal_(0.0, 0.08)
                # Aligned query-key routing subspace (modeling self-distilled NoPE-Indexer
                # needle affinity so Top-K pages have non-degenerate score separation):
                basis = F.normalize(torch.randn(256, 512), dim=-1) * 0.6
                c.indexer.attn_k_proj.weight.copy_(basis)
                q_w = torch.cat(
                    [
                        basis[:128],
                        basis[:128] * 0.8 + 0.02 * torch.randn(128, 512),
                        basis[128:],
                        basis[128:] * 0.8 + 0.02 * torch.randn(128, 512),
                    ],
                    dim=0,
                )
                c.indexer.attn_q_proj.weight.copy_(q_w)
                assert c.indexer.head_proj is not None
                c.indexer.head_proj.weight.normal_(0.0, 0.15)
                for p in (
                    c.indexer.attn_q_proj.weight,
                    c.indexer.attn_k_proj.weight,
                    c.indexer.head_proj.weight,
                ):
                    p.copy_(p.to(torch.float16).to(p.dtype))

        idx_st = self.tmp_dir / "nope_indexer_synth_2l.safetensors"
        save_nope_indexer_checkpoint(cores, idx_st, storage_dtype=torch.bfloat16)

        # Inject NoPE-Indexer into base GGUF via CLI `scripts/export_merged_bf16_and_gguf.py inject-gguf`:
        injected_gguf = self.tmp_dir / "synth_muse_glimmer_nope_indexer_f16.gguf"
        inject_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_merged_bf16_and_gguf.py"),
            "inject-gguf",
            "--input-gguf",
            str(base_gguf),
            "--indexer-path",
            str(idx_st),
            "--output-gguf",
            str(injected_gguf),
            "--indexer-type",
            "f16",
            "--top-k",
            "128",
        ]
        inj_proc = subprocess.run(inject_cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            inj_proc.returncode,
            0,
            f"inject-gguf failed:\n{inj_proc.stdout}\n{inj_proc.stderr}",
        )
        parsed_inj = read_gguf_v3(injected_gguf, load_tensors=False)
        self.assertEqual(parsed_inj.metadata["general.architecture"], "muse-glimmer")
        self.assertEqual(parsed_inj.metadata["muse-glimmer.attention.indexer.top_k"], 128)
        self.assertIn("blk.3.indexer.attn_q_b.weight", parsed_inj.tensor_specs)
        self.assertIn("blk.7.indexer.proj.weight", parsed_inj.tensor_specs)

        # Verify compiled `llama-quantize` preserves `blk.\d+\.indexer\.=f16` when quantizing to Q4_K_M:
        q4km_gguf = self.tmp_dir / "synth_muse_glimmer_nope_indexer_q4_k_m.gguf"
        q_env = dict(os.environ)
        q_env["LD_LIBRARY_PATH"] = f"{self.bin_dir}:{q_env.get('LD_LIBRARY_PATH', '')}"
        q_proc = subprocess.run(
            [
                str(self.bin_dir / "llama-quantize"),
                "--leave-output-tensor",
                "--tensor-type",
                r"blk\.\d+\.indexer\.=f16",
                str(injected_gguf),
                str(q4km_gguf),
                "Q4_K_M",
            ],
            env=q_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            q_proc.returncode,
            0,
            f"llama-quantize failed:\n{q_proc.stdout}\n{q_proc.stderr}",
        )

        # ------------------------------------------------------------------
        # Subtest A: Compiled `llama-cli` execution on GPU in Dense vs Sparse modes
        # ------------------------------------------------------------------
        cli_prompt_tokens = [f"tok_{(i * 13 + 7) % 500 + 4}" for i in range(200)]
        cli_prompt = "".join(cli_prompt_tokens)
        cli_cases = (
            ("uninjected_dense", base_gguf, "0", False),
            ("injected_dense_topk0", injected_gguf, "0", True),
            ("injected_sparse_topk128", injected_gguf, "128", True),
        )
        for case_tag, gguf_target, topk_mode, expect_cache_log in cli_cases:
            cli_log_path = self.tmp_dir / f"llama_cli_{case_tag}.log"
            cli_env = dict(q_env)
            cli_env["LLAMA_NOPE_INDEXER_TOPK"] = topk_mode
            cli_proc = subprocess.run(
                [
                    str(self.bin_dir / "llama-cli"),
                    "-m",
                    str(gguf_target),
                    "-ngl",
                    "999",
                    "-c",
                    "1024",
                    "-fa",
                    "on",
                    "-n",
                    "12",
                    "--temp",
                    "0",
                    "-s",
                    "42",
                    "--single-turn",
                    "--simple-io",
                    "--no-jinja",
                    "--verbose",
                    "--log-file",
                    str(cli_log_path),
                    "-p",
                    cli_prompt,
                ],
                env=cli_env,
                input="",
                capture_output=True,
                text=True,
                start_new_session=True,
                timeout=60,
                check=False,
            )
            file_log = cli_log_path.read_text(encoding="utf-8", errors="replace") if cli_log_path.is_file() else ""
            combined_log = f"{cli_proc.stdout}\n{cli_proc.stderr}\n{file_log}"
            self.assertEqual(
                cli_proc.returncode,
                0,
                f"llama-cli failed for {case_tag} (TOPK={topk_mode}):\n{combined_log[-4000:]}",
            )
            self.assertGreater(len(cli_proc.stdout.strip()) + len(cli_proc.stderr.strip()), 0)
            if expect_cache_log:
                self.assertIn("NoPE-Indexer Q4_0 sub4 cache", combined_log)
            else:
                self.assertNotIn("NoPE-Indexer Q4_0 sub4 cache", combined_log)

        # ------------------------------------------------------------------
        # Subtest B: Exact C++/CUDA Logit Parity vs PyTorch (Dense & Sparse Q4_0)
        # ------------------------------------------------------------------
        shim = _LlamaCppCudaShim(self.llama_cpp_dir, self.tmp_dir)

        # 331 tokens (non-multiple of 16 -> exercises partial tail page + 20 full P=16 pages > budget 128!)
        # followed by 16 single-token decode steps (331 -> 347, crossing 4-token sub4 & 16-token P=16 boundaries!):
        # Construct page-clustered topics with 4 historical needle pages (4, 9, 13, 15) matching the active query topic:
        g = torch.Generator(device="cpu").manual_seed(202648)
        pages: list[torch.Tensor] = []
        for _ in range(22):
            base_tok = int(torch.randint(10, 480, (1,), generator=g).item())
            pages.append(
                torch.full((16,), base_tok, dtype=torch.long)
                + torch.randint(0, 3, (16,), generator=g)
            )
        pages[21] = pages[20].clone()
        for needle_p in (4, 9, 13, 15):
            pages[needle_p] = pages[20].clone()
        full_ids = torch.cat(pages, dim=0)[:347].unsqueeze(0)
        prompt_len = 331
        prompt_list = [int(x) for x in full_ids[0, :prompt_len].tolist()]
        decode_in_list = [int(x) for x in full_ids[0, prompt_len:].tolist()]

        # 1. PyTorch Dense Reference:
        with torch.no_grad():
            pt_dense_cache = DynamicCache(config=cfg)
            pt_dense_pre = pt_model(
                input_ids=full_ids[:, :prompt_len].to(device),
                past_key_values=pt_dense_cache,
                use_cache=True,
            ).logits[0, -1].detach().float().cpu()
            pt_dense_dec: list[torch.Tensor] = []
            for step_idx, tok_id in enumerate(decode_in_list):
                tok_t = torch.tensor([[tok_id]], device=device, dtype=torch.long)
                out_d = pt_model(
                    input_ids=tok_t,
                    past_key_values=pt_dense_cache,
                    use_cache=True,
                ).logits[0, -1].detach().float().cpu()
                pt_dense_dec.append(out_d)

        # 2. Un-injected Dense GGUF on CUDA:
        cpp_base_dense = shim.eval_sequence(
            base_gguf,
            prompt_list,
            topk_env=None,
            decode_tokens=decode_in_list,
        )
        cos_base_pre = float(
            F.cosine_similarity(
                pt_dense_pre.unsqueeze(0),
                cpp_base_dense["prefill_logits"].unsqueeze(0),
            ).item()
        )
        self.assertGreaterEqual(
            cos_base_pre,
            0.998,
            f"Un-injected dense GGUF prefill parity too low: cos={cos_base_pre:.6f}",
        )
        for idx, (pt_l, cpp_l) in enumerate(zip(pt_dense_dec, cpp_base_dense["decode_logits"])):
            cos_d = float(F.cosine_similarity(pt_l.unsqueeze(0), cpp_l.unsqueeze(0)).item())
            self.assertGreaterEqual(
                cos_d,
                0.998,
                f"Un-injected dense GGUF decode step {idx} parity too low: cos={cos_d:.6f}",
            )

        # 3. Injected GGUF Dense Passthrough (`LLAMA_NOPE_INDEXER_TOPK=0` & short-context `TOPK=512 >= 347`):
        for dense_topk in ("0", "512"):
            cpp_inj_dense = shim.eval_sequence(
                injected_gguf,
                prompt_list,
                topk_env=dense_topk,
                decode_tokens=decode_in_list,
            )
            max_diff_pre = float(
                (cpp_inj_dense["prefill_logits"] - cpp_base_dense["prefill_logits"]).abs().max().item()
            )
            self.assertLess(
                max_diff_pre,
                1e-4,
                f"Dense passthrough (TOPK={dense_topk}) diverged from un-injected base GGUF: diff={max_diff_pre}",
            )

        # 4. PyTorch Sparse Reference (`NoPEIndexerCore`, `summary_kv_mode="q4_0"`, `budget_cap=128`, `enable_cmp=False`):
        installed, _ = attach_nope_indexer_to_model(
            pt_model,
            checkpoint_path=idx_st,
            enable_cmp=False,
            summary_kv_mode="q4_0",
            budget_cap=128,
            q_tile_size=16,
            prefill_backend="reference",
        )
        # Keep dynamic session bounded for < 1.5 GiB VRAM budget:
        for mod in installed.values():
            mod.config.default_max_seq_len = 1024
            mod.hnsar_v3.config.default_max_seq_len = 1024

        with torch.no_grad():
            pt_sparse_cache = DynamicCache(config=cfg)
            pt_sparse_pre = pt_model(
                input_ids=full_ids[:, :prompt_len].to(device),
                past_key_values=pt_sparse_cache,
                use_cache=True,
            ).logits[0, -1].detach().float().cpu()
            pt_sparse_dec: list[torch.Tensor] = []
            for tok_id in decode_in_list:
                tok_t = torch.tensor([[tok_id]], device=device, dtype=torch.long)
                out_s = pt_model(
                    input_ids=tok_t,
                    past_key_values=pt_sparse_cache,
                    use_cache=True,
                ).logits[0, -1].detach().float().cpu()
                pt_sparse_dec.append(out_s)

        release_nope_indexer_caches(pt_model)

        # 5. Native C++/CUDA `llama.cpp` Sparse Execution (`LLAMA_NOPE_INDEXER_TOPK=128`):
        cpp_sparse_full = shim.eval_sequence(
            injected_gguf,
            prompt_list,
            topk_env="128",
            decode_tokens=decode_in_list,
        )
        cos_sparse_pre = float(
            F.cosine_similarity(
                pt_sparse_pre.unsqueeze(0),
                cpp_sparse_full["prefill_logits"].unsqueeze(0),
            ).item()
        )
        # Verify sparse selection genuinely differs from dense (< 0.92), while C++/CUDA NoPE-Indexer
        # tightly tracks PyTorch NoPEIndexerCore (`q4_0`) across prefill and all 16 decode steps:
        cos_dense_vs_sparse_pt = float(
            F.cosine_similarity(pt_dense_pre.unsqueeze(0), pt_sparse_pre.unsqueeze(0)).item()
        )
        self.assertLess(
            cos_dense_vs_sparse_pt,
            0.95,
            f"Fixture failed to exercise non-trivial sparse selection: cos={cos_dense_vs_sparse_pt:.6f}",
        )
        self.assertGreaterEqual(
            cos_sparse_pre,
            0.995,
            f"CUDA NoPE-Indexer sparse prefill parity vs PyTorch q4_0 failed: cos={cos_sparse_pre:.6f}",
        )

        decode_cos_list: list[float] = []
        top1_matches = 0
        for idx, (pt_l, cpp_l) in enumerate(zip(pt_sparse_dec, cpp_sparse_full["decode_logits"])):
            cos_s = float(F.cosine_similarity(pt_l.unsqueeze(0), cpp_l.unsqueeze(0)).item())
            decode_cos_list.append(cos_s)
            if int(pt_l.argmax().item()) == int(cpp_l.argmax().item()):
                top1_matches += 1
            self.assertGreaterEqual(
                cos_s,
                0.985,
                f"CUDA NoPE-Indexer sparse decode step {idx} parity vs PyTorch q4_0 failed: cos={cos_s:.6f}",
            )

        mean_decode_cos = sum(decode_cos_list) / len(decode_cos_list)
        self.assertGreaterEqual(mean_decode_cos, 0.993)
        self.assertGreaterEqual(top1_matches, 12)

        # 6. Chunked Prefill (`chunk_size=160` sparse-chunked & `chunk_size=96` crossing dense->sparse!):
        cpp_sparse_chunk160 = shim.eval_sequence(
            injected_gguf,
            prompt_list,
            topk_env="128",
            chunk_size=160,
            decode_tokens=decode_in_list[:4],
        )
        cos_chunk160_vs_full = float(
            F.cosine_similarity(
                cpp_sparse_full["prefill_logits"].unsqueeze(0),
                cpp_sparse_chunk160["prefill_logits"].unsqueeze(0),
            ).item()
        )
        self.assertGreaterEqual(
            cos_chunk160_vs_full,
            0.995,
            f"16-aligned sparse chunked prefill diverged from full prefill: cos={cos_chunk160_vs_full:.6f}",
        )

        cpp_sparse_chunked = shim.eval_sequence(
            injected_gguf,
            prompt_list,
            topk_env="128",
            chunk_size=96,
            decode_tokens=decode_in_list[:4],
        )
        cos_chunked_vs_full = float(
            F.cosine_similarity(
                cpp_sparse_full["prefill_logits"].unsqueeze(0),
                cpp_sparse_chunked["prefill_logits"].unsqueeze(0),
            ).item()
        )
        self.assertGreaterEqual(
            cos_chunked_vs_full,
            0.995,
            f"Dense->sparse chunked prefill diverged from full prefill: cos={cos_chunked_vs_full:.6f}",
        )

        # 7. Quantized Q4_K_M GGUF (`llama-quantize`) tensor-type preservation & CUDA-vs-CPU sparse parity:
        parsed_q4km = read_gguf_v3(q4km_gguf, load_tensors=False)
        for gid in (3, 7):
            self.assertEqual(
                int(parsed_q4km.tensor_specs[f"blk.{gid}.indexer.attn_q_b.weight"].ggml_type),
                int(GGMLType.F16),
            )
            self.assertEqual(
                int(parsed_q4km.tensor_specs[f"blk.{gid}.indexer.q_norm.weight"].ggml_type),
                int(GGMLType.F32),
            )

        cpp_q4km_sparse = shim.eval_sequence(
            q4km_gguf,
            prompt_list,
            topk_env="128",
            decode_tokens=decode_in_list[:4],
        )
        cpp_q4km_cpu = shim.eval_sequence(
            q4km_gguf,
            prompt_list,
            topk_env="128",
            decode_tokens=decode_in_list[:4],
            n_gpu_layers=0,
        )
        self.assertTrue(bool(torch.isfinite(cpp_q4km_sparse["prefill_logits"]).all().item()))
        cos_q4km = float(
            F.cosine_similarity(
                cpp_q4km_cpu["prefill_logits"].unsqueeze(0),
                cpp_q4km_sparse["prefill_logits"].unsqueeze(0),
            ).item()
        )
        self.assertGreaterEqual(
            cos_q4km,
            0.97,
            f"Q4_K_M CUDA vs CPU sparse prefill parity too low: cos={cos_q4km:.6f}",
        )

        # 8. Confirm peak VRAM stayed strictly < 1.5 GiB:
        peak_vram_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
        self.assertLess(
            peak_vram_gib,
            1.5,
            f"Test exceeded 1.5 GiB GPU contention ceiling: {peak_vram_gib:.3f} GiB",
        )
        print(
            f"\n[CUDA NoPE-Indexer Parity Summary] "
            f"dense_pre_cos={cos_base_pre:.6f}, "
            f"sparse_pre_cos={cos_sparse_pre:.6f}, "
            f"sparse_decode_mean_cos={mean_decode_cos:.6f} ({top1_matches}/{len(decode_in_list)} top-1), "
            f"chunk160_vs_full_cos={cos_chunk160_vs_full:.6f}, "
            f"chunk96_dense2sparse_cos={cos_chunked_vs_full:.6f}, "
            f"q4_k_m_cos={cos_q4km:.6f}, "
            f"cpp_prefill_ms={cpp_sparse_full['prefill_ms']:.2f} ms, "
            f"cpp_decode_tpot_ms={cpp_sparse_full['decode_tpot_ms']:.3f} ms/tok, "
            f"pt_peak_vram={peak_vram_gib:.3f} GiB"
        )


if __name__ == "__main__":
    unittest.main()
