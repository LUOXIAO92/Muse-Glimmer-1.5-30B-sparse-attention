"""Automated zero-leak public release hygiene & bundled ``NoPE-Indexer`` integrity tests.

Operational invariants:
1. Strictly read-only inside the repository (`git status` remains 100% clean).
2. Zero literal personal tokens in this test source: all forbidden workstation & internal
   substrings are decoded at runtime from hex byte sequences (`bytes.fromhex(...)`).
3. Scans ALL git-tracked files INCLUDING ``archive/`` for personal/workstation leaks, secrets,
   and forbidden internal tokens, and enforces zero active imports from ``archive/``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from safetensors import safe_open  # noqa: E402

from muse_sparse.runtime.env import (  # noqa: E402
    DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST,
    DEFAULT_NOPE_INDEXER_HF_REPO_ID,
    GLOBAL_NOPE_LAYER_INDICES,
)

# Hex-encoded forbidden workstation / personal / harness / internal tokens (zero raw literals in source!):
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
    ("forbidden_external_handle", "74616d616e656b6f6b6f726f"),
    ("forbidden_internal_indexer_tag", "7173615f696e6465786572"),
)


def _all_tracked_and_staged_files() -> list[str]:
    tracked_out = subprocess.check_output(
        ["git", "ls-files"], cwd=str(REPO_ROOT), text=True
    )
    files = set(line.strip() for line in tracked_out.splitlines() if line.strip())
    # Also scan untracked non-ignored files during pre-commit verification:
    untracked_out = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    files.update(line.strip() for line in untracked_out.splitlines() if line.strip())
    return sorted(files)


class TestPublicReleaseHygiene(unittest.TestCase):
    """Guarantees zero leaks across all tracked files (including archive/) and bundled weight integrity."""

    def test_01_zero_personal_workstation_or_forbidden_tokens_across_all_files(self) -> None:
        forbidden: list[tuple[str, str]] = [
            (label, bytes.fromhex(hx).decode("utf-8"))
            for label, hx in _FORBIDDEN_HEX_PATTERNS
        ]
        all_files = _all_tracked_and_staged_files()
        self.assertGreater(len(all_files), 30)

        leaks: list[str] = []
        for rel_path in all_files:
            full_path = REPO_ROOT / rel_path
            if not full_path.is_file():
                continue

            if full_path.suffix.lower() == ".safetensors":
                with safe_open(str(full_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                meta_blob = json.dumps(meta, sort_keys=True)
                meta_lower = meta_blob.lower()
                for label, token in forbidden:
                    haystack = meta_lower if label.startswith("forbidden_") else meta_blob
                    if token in haystack:
                        leaks.append(f"{rel_path} [safetensors_header]: matched {label}")
                continue

            try:
                text = full_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for label, token in forbidden:
                case_insensitive = label.startswith("forbidden_")
                for line_no, line in enumerate(text.splitlines(), 1):
                    hay = line.lower() if case_insensitive else line
                    if token in hay:
                        leaks.append(f"{rel_path}:{line_no}: matched {label}")
                        break

        self.assertEqual(
            leaks,
            [],
            "Forbidden personal/workstation/internal identifiers detected:\n" + "\n".join(leaks),
        )

    def test_02_zero_api_keys_tokens_or_private_credentials_across_all_files(self) -> None:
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

        credential_leaks: list[str] = []
        for rel_path in _all_tracked_and_staged_files():
            full_path = REPO_ROOT / rel_path
            if not full_path.is_file():
                continue

            if full_path.suffix.lower() == ".safetensors":
                with safe_open(str(full_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                meta_blob = json.dumps(meta, sort_keys=True)
                for label, rx in secret_patterns:
                    if rx.search(meta_blob) is not None:
                        credential_leaks.append(f"{rel_path} [safetensors_header]: matched {label}")
                continue

            try:
                text = full_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for label, rx in secret_patterns:
                for line_no, line in enumerate(text.splitlines(), 1):
                    if rx.search(line) is not None:
                        credential_leaks.append(f"{rel_path}:{line_no}: matched {label}")
                        break

        self.assertEqual(
            credential_leaks,
            [],
            "Secrets, API keys, private IPs, or personal emails detected:\n"
            + "\n".join(credential_leaks),
        )

    def test_03_zero_active_imports_from_archive_and_clean_active_workspace(self) -> None:
        violations: list[str] = []
        for folder in ("src", "scripts", "tests"):
            for py_path in sorted((REPO_ROOT / folder).rglob("*.py")):
                tree = ast.parse(py_path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module and "archive" in node.module:
                        violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno} -> {node.module}")
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if "archive" in alias.name:
                                violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno} -> {alias.name}")
        self.assertEqual(violations, [], f"Active files import from archive/: {violations}")

        # Verify active weights/, results/, and assets/ contain only tracked non-binary deliverables:
        self.assertEqual(
            sorted(p.name for p in (REPO_ROOT / "weights").iterdir()),
            ["nope_indexer_manifest.json"],
        )
        self.assertEqual(
            sorted(
                p.name
                for p in (
                    REPO_ROOT / "archive" / "legacy_explorations" / "weights"
                ).iterdir()
            ),
            ["phase2b_joint_manifest.json", "router_manifest.json"],
        )
        self.assertEqual(
            sorted(p.name for p in (REPO_ROOT / "results").iterdir()),
            [
                "int4_operator_fusion_and_bg_ratio_benchmarks.json",
                "nope_indexer_e2e_speed_and_swa_breakdown.json",
                "nope_indexer_quantized_benchmarks.json",
            ],
        )
        self.assertEqual(
            sorted(p.name for p in (REPO_ROOT / "assets").iterdir()),
            [
                "gemini_collaborator.jpg",
                "nope_indexer_architecture.png",
                "nope_indexer_background_summary.svg",
                "nope_indexer_e2e_speed_and_breakdown.png",
                "nope_indexer_e2e_speed_linear_x_comparison.png",
                "nope_indexer_quantized_hero.png",
            ],
        )
        self.assertTrue((REPO_ROOT / "archive" / "README.md").is_file())
        self.assertTrue((REPO_ROOT / "archive" / "legacy_explorations").is_dir())

    def test_04_all_active_json_files_parse_cleanly(self) -> None:
        for subdir in ("configs", "results", "weights"):
            folder = REPO_ROOT / subdir
            self.assertTrue(folder.is_dir(), f"Missing directory: {folder}")
            json_files = sorted(folder.glob("*.json"))
            self.assertGreater(len(json_files), 0, f"No JSON files in {folder}")
            for jf in json_files:
                payload = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(payload, dict)
                self.assertGreater(len(payload), 0)

    def test_05_portable_env_var_defaults_without_local_overrides(self) -> None:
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

    def test_06_zero_binary_weights_in_git_and_hf_manifest_integrity(self) -> None:
        # 1. Zero binary model weight files tracked anywhere in Git (including weights/ & archive/):
        binary_patterns = ("*.safetensors", "*.gguf", "*.pt", "*.pth", "*.bin", "*.npz")
        tracked_binaries = [
            ln.strip()
            for ln in subprocess.check_output(
                ["git", "ls-files", "--", *binary_patterns],
                cwd=str(REPO_ROOT),
                text=True,
            ).splitlines()
            if ln.strip()
        ]
        self.assertEqual(
            tracked_binaries,
            [],
            f"Binary model weights must NOT be tracked in Git: {tracked_binaries}",
        )

        # Also ensure no untracked non-ignored binary weights sit in the workspace:
        binary_exts = {".safetensors", ".gguf", ".pt", ".pth", ".bin", ".npz"}
        workspace_binaries = [
            rel for rel in _all_tracked_and_staged_files() if Path(rel).suffix.lower() in binary_exts
        ]
        self.assertEqual(workspace_binaries, [], f"Unignored binary weights in repo: {workspace_binaries}")

        # 2. Verify `.gitignore` strictly ignores binary weights everywhere while keeping JSON manifests tracked:
        for ignored_rel in (
            "weights/nope_indexer_fp8.safetensors",
            "weights/nope_indexer_bf16.safetensors",
            "weights/nope_indexer_f16.gguf",
            "archive/legacy_explorations/weights/hnsar_stage3_routers_bf16.safetensors",
        ):
            proc_ig = subprocess.run(
                ["git", "check-ignore", "-q", ignored_rel],
                cwd=str(REPO_ROOT),
                check=False,
            )
            self.assertEqual(
                proc_ig.returncode,
                0,
                f"Binary weight path {ignored_rel} MUST be ignored by .gitignore!",
            )

        for tracked_json_rel in (
            "weights/nope_indexer_manifest.json",
            "archive/legacy_explorations/weights/router_manifest.json",
            "archive/legacy_explorations/weights/phase2b_joint_manifest.json",
        ):
            proc_tr = subprocess.run(
                ["git", "check-ignore", "-q", tracked_json_rel],
                cwd=str(REPO_ROOT),
                check=False,
            )
            self.assertNotEqual(
                proc_tr.returncode,
                0,
                f"Tracked manifest {tracked_json_rel} must NOT be ignored by .gitignore!",
            )

        # 3. Validate `weights/nope_indexer_manifest.json` HuggingFace repo_id and all 4 release artifacts:
        manifest_path = DEFAULT_BUNDLED_NOPE_INDEXER_MANIFEST
        self.assertTrue(manifest_path.is_file(), f"Missing manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("hf_repo_id"), DEFAULT_NOPE_INDEXER_HF_REPO_ID)
        self.assertEqual(
            tuple(int(x) for x in manifest["global_layer_indices"]),
            GLOBAL_NOPE_LAYER_INDICES,
        )

        expected_artifacts = {
            "nope_indexer_bf16": ("nope_indexer_bf16.safetensors", 195),
            "nope_indexer_fp8": ("nope_indexer_fp8.safetensors", 221),
            "nope_indexer_f16_gguf": ("nope_indexer_f16.gguf", 195),
            "nope_indexer_q8_0_gguf": ("nope_indexer_q8_0.gguf", 195),
        }
        artifacts = manifest.get("artifacts")
        self.assertIsInstance(artifacts, dict)
        assert isinstance(artifacts, dict)
        self.assertEqual(set(artifacts.keys()), set(expected_artifacts.keys()))
        sha256_rx = re.compile(r"^[0-9a-f]{64}$")
        for art_key, (expected_filename, expected_tensors) in expected_artifacts.items():
            art = artifacts[art_key]
            self.assertEqual(art.get("file"), expected_filename)
            self.assertGreater(int(art.get("size_bytes", 0)), 0)
            self.assertGreater(float(art.get("size_mib", 0.0)), 0.0)
            self.assertEqual(int(art.get("num_tensors", 0)), expected_tensors)
            self.assertRegex(
                str(art.get("sha256", "")),
                sha256_rx,
                f"Invalid SHA-256 checksum for {art_key}",
            )


if __name__ == "__main__":
    unittest.main()
