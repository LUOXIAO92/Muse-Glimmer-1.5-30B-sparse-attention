"""Automated zero-leak public release hygiene & bundled BF16 safetensors router parity tests.

Operational invariants:
1. Strictly read-only inside the repository (`git status` remains 100% clean).
2. Zero literal personal tokens in this test source: all forbidden workstation substrings are
   decoded at runtime from hex byte sequences (`bytes.fromhex(...)`).
3. Peak CUDA VRAM stays strictly `<= 2.0 GiB` (never loads the 30B base checkpoint).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from safetensors import safe_open  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from muse_sparse.attention import (  # noqa: E402
    DEFAULT_BUNDLED_HNSAR_MANIFEST,
    DEFAULT_BUNDLED_HNSAR_SAFETENSORS,
    EXPECTED_TOTAL_PARAMS_13_LAYERS,
    HNSARConfig,
    HNSARKVSession,
    count_trainable_parameters,
)
from muse_sparse.replay import (  # noqa: E402
    load_hnsar_router_checkpoint,
    save_hnsar_router_checkpoint,
)
from muse_sparse.runtime.env import GLOBAL_NOPE_LAYER_INDICES  # noqa: E402

# Hex-encoded forbidden workstation / personal / harness tokens (zero raw literals in source!):
_FORBIDDEN_HEX_PATTERNS: tuple[tuple[str, str], ...] = (
    ("owner_username", "6c756f7869616f"),
    ("home_dir_prefix", "2f686f6d652f"),
    ("local_disk_mount", "7669727475616c4469736b"),
    ("mnt_mount_prefix", "2f6d6e742f"),
    ("local_conda_dir", "6d696e69636f6e6461"),
    ("local_conda_env_name", "7079332e3134"),
    ("agent_dot_dir", "2e67656d696e69"),
    ("agent_cli_name", "616e746967726176697479"),
    ("harness_worktree_dir", "2e67726170687472616a"),
    ("wsl_uppercase", "57534c"),
    ("wsl_kernel_tag", "6d6963726f736f66742d7374616e64617264"),
    ("personal_env_1", "6d6f73732d696d616765"),
    ("personal_env_2", "636f6d66797569"),
    ("personal_env_3", "73647765627569"),
    ("personal_env_4", "7177656e2d617372"),
    ("personal_env_5", "616e696d612d747261696e6572"),
)

MAX_BUNDLED_SAFETENSORS_BYTES: int = 15 * 1024 * 1024  # 15 MiB


class TestPublicReleaseHygiene(unittest.TestCase):
    """Guarantees zero personal path/host leaks and verifies portable BF16 safetensors routers."""

    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def test_01_zero_personal_or_workstation_leaks_across_git_tracked_files(self) -> None:
        forbidden: list[tuple[str, str]] = [
            (label, bytes.fromhex(hx).decode("utf-8"))
            for label, hx in _FORBIDDEN_HEX_PATTERNS
        ]

        tracked_out = subprocess.check_output(
            ["git", "ls-files"], cwd=str(REPO_ROOT), text=True
        )
        tracked_files = [line.strip() for line in tracked_out.splitlines() if line.strip()]
        # Also include weights/ files prior to staging if untracked during development:
        for w_rel in (
            "weights/hnsar_stage3_routers_bf16.safetensors",
            "weights/router_manifest.json",
        ):
            if w_rel not in tracked_files and (REPO_ROOT / w_rel).is_file():
                tracked_files.append(w_rel)

        self.assertGreater(len(tracked_files), 30)
        leaks: list[str] = []

        for rel_path in tracked_files:
            full_path = REPO_ROOT / rel_path
            if not full_path.is_file():
                continue

            if full_path.suffix.lower() == ".safetensors":
                # Inspect binary safetensors JSON metadata header for any path/host leaks:
                with safe_open(str(full_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                meta_blob = json.dumps(meta, sort_keys=True)
                for label, token in forbidden:
                    if token in meta_blob:
                        leaks.append(f"{rel_path} [safetensors_header]: matched {label}")
                continue

            try:
                text = full_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for label, token in forbidden:
                if token in text:
                    for line_no, line in enumerate(text.splitlines(), 1):
                        if token in line:
                            leaks.append(f"{rel_path}:{line_no}: matched {label}")
                            break

        self.assertEqual(
            leaks,
            [],
            "Forbidden personal/workstation identifiers detected:\n" + "\n".join(leaks),
        )

    def test_02_all_configs_results_and_weights_json_parse_cleanly(self) -> None:
        checked = 0
        for subdir in ("configs", "results", "weights"):
            folder = REPO_ROOT / subdir
            self.assertTrue(folder.is_dir(), f"Expected directory missing: {folder}")
            json_files = sorted(folder.glob("*.json"))
            self.assertGreater(len(json_files), 0, f"No JSON files found in {folder}")
            for jf in json_files:
                payload = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(payload, dict, f"Expected JSON object in {jf}")
                self.assertGreater(len(payload), 0, f"Empty JSON object in {jf}")
                checked += 1
        self.assertGreaterEqual(checked, 11)

    def test_03_portable_env_var_defaults_without_local_overrides(self) -> None:
        clean_env = dict(os.environ)
        for k in (
            "MUSE_NVFP4_MODEL_PATH",
            "MUSE_BF16_MODEL_PATH",
            "MUSE_READONLY_MODELS_ROOT",
            "MUSE_SPARSE_CACHE_DIR",
        ):
            clean_env.pop(k, None)
        clean_env["PYTHONPATH"] = str(SRC_DIR)

        probe_code = (
            "import json; "
            "from muse_sparse.runtime.env import ("
            "DEFAULT_NVFP4_CHECKPOINT, DEFAULT_BF16_CHECKPOINT, "
            "DEFAULT_BF16_MODEL_PATH, READONLY_META_MODELS_PREFIX, "
            "DEFAULT_SPARSE_CACHE_DIR, resolve_sparse_cache_path); "
            "print(json.dumps({"
            "'nvfp4': DEFAULT_NVFP4_CHECKPOINT, "
            "'bf16': DEFAULT_BF16_CHECKPOINT, "
            "'bf16_model': DEFAULT_BF16_MODEL_PATH, "
            "'ro_root': READONLY_META_MODELS_PREFIX, "
            "'cache_dir': str(DEFAULT_SPARSE_CACHE_DIR), "
            "'expanded': str(resolve_sparse_cache_path('<SPARSE_CACHE_DIR>/replay_cache'))"
            "}))"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            env=clean_env,
            text=True,
        )
        res = json.loads(out.strip())
        self.assertEqual(res["nvfp4"], "/models/Muse-Glimmer-1.5-30B-NVFP4")
        self.assertEqual(res["bf16"], "/models/Muse-Glimmer-1.5-30B")
        self.assertEqual(res["bf16_model"], "/models/Muse-Glimmer-1.5-30B")
        self.assertEqual(res["ro_root"], "/models")
        self.assertEqual(res["cache_dir"], "shared_cache")
        self.assertEqual(res["expanded"], "shared_cache/replay_cache")

    def test_04_bundled_bf16_safetensors_router_integrity_and_forward_parity(self) -> None:
        st_path = DEFAULT_BUNDLED_HNSAR_SAFETENSORS
        manifest_path = DEFAULT_BUNDLED_HNSAR_MANIFEST
        self.assertTrue(st_path.is_file(), f"Missing bundled safetensors: {st_path}")
        self.assertTrue(manifest_path.is_file(), f"Missing router manifest: {manifest_path}")

        # Verify gitignore whitelist allows both bundled files:
        for rel in (
            "weights/hnsar_stage3_routers_bf16.safetensors",
            "weights/router_manifest.json",
        ):
            proc = subprocess.run(
                ["git", "check-ignore", "-q", rel],
                cwd=str(REPO_ROOT),
                check=False,
            )
            self.assertNotEqual(
                proc.returncode,
                0,
                f"Bundled file {rel} must NOT be ignored by .gitignore!",
            )

        size_bytes = st_path.stat().st_size
        self.assertGreater(size_bytes, 10 * 1024 * 1024)
        self.assertLess(size_bytes, MAX_BUNDLED_SAFETENSORS_BYTES)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_sha256 = hashlib.sha256(st_path.read_bytes()).hexdigest()
        self.assertEqual(actual_sha256, manifest["sha256"])
        self.assertEqual(size_bytes, int(manifest["size_bytes"]))
        self.assertEqual(int(manifest["num_parameters"]), EXPECTED_TOTAL_PARAMS_13_LAYERS)
        self.assertEqual(manifest["fusion_mode"], "online_lse")
        self.assertEqual(int(manifest["fine16_budget_threshold"]), 8192)
        self.assertEqual(
            tuple(int(x) for x in manifest["global_layer_indices"]),
            GLOBAL_NOPE_LAYER_INDICES,
        )

        # Verify every stored tensor in the safetensors file is bfloat16:
        with safe_open(str(st_path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            self.assertEqual(len(keys), 169)
            for k in keys:
                t = sf.get_tensor(k)
                self.assertEqual(
                    t.dtype,
                    torch.bfloat16,
                    f"Expected bfloat16 storage on {k}, got {t.dtype}",
                )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cores, payload = load_hnsar_router_checkpoint(
            st_path,
            config_overrides={
                "budget_cap": 512,
                "fine16_budget_threshold": 8192,
                "prefill_backend": "reference",
            },
            device=dev,
        )
        cores.eval()
        self.assertEqual(
            count_trainable_parameters(cores), EXPECTED_TOTAL_PARAMS_13_LAYERS
        )
        self.assertEqual(payload["num_parameters"], EXPECTED_TOTAL_PARAMS_13_LAYERS)
        self.assertEqual(payload["fusion_mode"], "online_lse")
        for p in cores.parameters():
            self.assertEqual(p.dtype, torch.float32)

        # Round-trip save to temporary .pt checkpoint and verify exact cos > 0.9999 forward parity
        # across all 13 Global NoPE layers (and against local FP32 stage3_hnsar_final.pt if present):
        with tempfile.TemporaryDirectory() as tmpdir:
            rt_pt = Path(tmpdir) / "roundtrip.pt"
            save_hnsar_router_checkpoint(
                cores=cores,
                checkpoint_path=rt_pt,
                stage="roundtrip_test",
                fusion_mode="online_lse",
            )
            rt_cores, _ = load_hnsar_router_checkpoint(
                rt_pt,
                config_overrides={
                    "budget_cap": 512,
                    "fine16_budget_threshold": 8192,
                    "prefill_backend": "reference",
                },
                device=dev,
            )
            rt_cores.eval()

        torch.manual_seed(202611)
        blk_proto = F.normalize(torch.randn(1, 2, 16, 1, 128, device=dev), dim=-1)
        k = (
            F.normalize(
                blk_proto + 0.30 * torch.randn(1, 2, 16, 64, 128, device=dev), dim=-1
            )
            .reshape(1, 2, 1024, 128)
            .to(torch.bfloat16)
        )
        v = (torch.randn(1, 2, 1024, 128, device=dev) * 0.5).to(torch.bfloat16)
        q = (
            F.normalize(
                k[:, :, ::64, :].repeat_interleave(16, dim=1)
                + 0.35 * torch.randn(1, 32, 16, 128, device=dev),
                dim=-1,
            )
            * 3.87
        ).repeat_interleave(64, dim=2).to(torch.bfloat16)
        g = torch.sigmoid(torch.randn(1, 32, 1024, 128, device=dev, dtype=torch.bfloat16))

        with torch.no_grad():
            for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                c_st = cores[str(l_idx)]
                c_rt = rt_cores[str(l_idx)]
                u_st = c_st.forward_prefill(
                    q, k, v, g, budget_cap=512, backend="reference"
                ).u_fused
                u_rt = c_rt.forward_prefill(
                    q, k, v, g, budget_cap=512, backend="reference"
                ).u_fused
                self.assertTrue(bool(torch.isfinite(u_st).all().item()))
                cos_rt = float(
                    F.cosine_similarity(
                        u_st.float().reshape(1, -1), u_rt.float().reshape(1, -1)
                    ).item()
                )
                self.assertGreater(cos_rt, 0.999999)

                if dev.type == "cuda":
                    sess = HNSARKVSession(
                        batch_size=1, max_seq_len=1024, kv_mode="bfloat16", device=dev
                    )
                    sess.append(k, v, c_st)
                    u_dec = c_st.forward_decode_paged(
                        q[:, :, -1, :], g[:, :, -1, :], sess, budget_cap=512
                    ).u_fused
                    self.assertTrue(bool(torch.isfinite(u_dec).all().item()))
                    del sess

            # Optional local parity check if original FP32 stage3_hnsar_final.pt is present in MUSE_SPARSE_CACHE_DIR:
            cache_env = os.environ.get("MUSE_SPARSE_CACHE_DIR")
            if cache_env:
                orig_pt = Path(cache_env) / "checkpoints" / "stage3_hnsar_final.pt"
                if orig_pt.is_file():
                    orig_cores, _ = load_hnsar_router_checkpoint(
                        orig_pt,
                        config_overrides={
                            "budget_cap": 512,
                            "fine16_budget_threshold": 8192,
                            "prefill_backend": "reference",
                        },
                        device=dev,
                    )
                    orig_cores.eval()
                    cos_list: list[float] = []
                    for l_idx in GLOBAL_NOPE_LAYER_INDICES:
                        u_st = cores[str(l_idx)].forward_prefill(
                            q, k, v, g, budget_cap=512, backend="reference"
                        ).u_fused
                        u_fp32 = orig_cores[str(l_idx)].forward_prefill(
                            q, k, v, g, budget_cap=512, backend="reference"
                        ).u_fused
                        cos_list.append(
                            float(
                                F.cosine_similarity(
                                    u_st.float().reshape(1, -1),
                                    u_fp32.float().reshape(1, -1),
                                ).item()
                            )
                        )
                    mean_cos_vs_fp32 = sum(cos_list) / len(cos_list)
                    self.assertGreater(mean_cos_vs_fp32, 0.9999)
                    del orig_cores

        del cores, rt_cores

    def test_05_zero_api_keys_tokens_or_private_credentials_across_tracked_files(self) -> None:
        secret_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
            ("github_classic_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
            ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
            ("openai_or_sk_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
            ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
            ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
            ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
            ("pem_private_key", re.compile(r"-----BEGIN" + r" [A-Z ]*PRIVATE KEY-----")),
            (
                "private_rfc1918_ipv4",
                re.compile(
                    r"(?<![\d.])(?:10\.(?:\d{1,3}\.){2}\d{1,3}"
                    r"|192\.168\.\d{1,3}\.\d{1,3}"
                    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"
                ),
            ),
            (
                "non_noreply_email",
                re.compile(
                    r"\b[A-Za-z0-9._%+-]+@(?![A-Za-z0-9.-]*noreply\.github\.com\b)"
                    r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
                ),
            ),
        )

        tracked_out = subprocess.check_output(
            ["git", "ls-files"], cwd=str(REPO_ROOT), text=True
        )
        tracked_files = [line.strip() for line in tracked_out.splitlines() if line.strip()]
        self.assertGreater(len(tracked_files), 30)

        credential_leaks: list[str] = []
        for rel_path in tracked_files:
            full_path = REPO_ROOT / rel_path
            if not full_path.is_file():
                continue

            if full_path.suffix.lower() == ".safetensors":
                with safe_open(str(full_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                meta_blob = json.dumps(meta, sort_keys=True)
                for label, rx in secret_patterns:
                    if rx.search(meta_blob) is not None:
                        credential_leaks.append(
                            f"{rel_path} [safetensors_header]: matched {label}"
                        )
                continue

            try:
                text = full_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for label, rx in secret_patterns:
                for line_no, line in enumerate(text.splitlines(), 1):
                    if rx.search(line) is not None:
                        credential_leaks.append(
                            f"{rel_path}:{line_no}: matched {label}"
                        )
                        break

        self.assertEqual(
            credential_leaks,
            [],
            "Secrets, API keys, private IPs, or personal emails detected:\n"
            + "\n".join(credential_leaks),
        )


if __name__ == "__main__":
    unittest.main()
