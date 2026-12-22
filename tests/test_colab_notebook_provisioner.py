"""Unit tests for the Colab G4/A100-80G 1.5s poller & 100% Jupyter (.ipynb) provisioner.

All tests run hermetically with mocked subprocess/stream hooks (zero network or Colab calls,
zero CUDA VRAM allocation, zero hardcoded workstation paths or literal secret strings).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVISIONER_PATH = REPO_ROOT / "scripts" / "colab_notebook_provisioner.py"


def _load_provisioner_module():
    spec = importlib.util.spec_from_file_location(
        "colab_notebook_provisioner", PROVISIONER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prov = _load_provisioner_module()


class TestColabNotebookProvisioner(unittest.TestCase):
    """Validates alternating G4->A100 polling, notebook schemas, redaction, and handover."""

    def test_01_alternating_g4_and_a100_high_mem_commands(self) -> None:
        targets = [prov.select_poll_target(i) for i in range(1, 7)]
        self.assertEqual(
            [t.name for t in targets],
            ["G4", "A100_HIGH_MEM", "G4", "A100_HIGH_MEM", "G4", "A100_HIGH_MEM"],
        )

        cmd_g4 = prov.build_colab_new_command(
            colab_bin="colab",
            auth="adc",
            session="muse-train",
            target=targets[0],
        )
        self.assertEqual(
            cmd_g4,
            ["colab", "--auth=adc", "new", "-s", "muse-train", "--gpu", "G4"],
        )

        cmd_a100 = prov.build_colab_new_command(
            colab_bin="colab",
            auth="adc",
            session="muse-train",
            target=targets[1],
        )
        self.assertEqual(
            cmd_a100,
            [
                "colab",
                "--auth=adc",
                "new",
                "-s",
                "muse-train",
                "--gpu",
                "A100",
                "--high-mem",
            ],
        )

        with self.assertRaises(ValueError):
            prov.select_poll_target(0)

    def test_02_exec_command_enforces_ipynb_auth_prefix_and_redaction(self) -> None:
        fake_token = "hf" + "_" + "DummyTokenValue0123456789"
        cmd = prov.build_colab_exec_command(
            colab_bin="colab",
            auth="adc",
            session="muse-train",
            notebook_path=Path("/tmp/02_download_weights.ipynb"),
            timeout=0,
            env_vars={
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_TOKEN": fake_token,
            },
        )
        self.assertEqual(cmd[:7], ["colab", "--auth=adc", "exec", "-s", "muse-train", "--timeout", "0"])
        self.assertEqual(cmd[-2:], ["-f", "/tmp/02_download_weights.ipynb"])

        redacted = prov.redact_command_for_log(cmd)
        joined_redacted = " ".join(redacted)
        self.assertIn("HF_HUB_ENABLE_HF_TRANSFER=1", joined_redacted)
        self.assertIn("HF_TOKEN=***REDACTED***", joined_redacted)
        self.assertNotIn(fake_token, joined_redacted)

        sanitized = prov.sanitize_text_for_log(
            f"failed with token={fake_token} while authenticating",
            secrets=[fake_token],
        )
        self.assertNotIn(fake_token, sanitized)
        self.assertIn("***REDACTED***", sanitized)

        with self.assertRaises(ValueError):
            prov.build_colab_exec_command(notebook_path=Path("/tmp/not_a_notebook.py"))

    def test_03_generated_notebooks_valid_nbformat_v45_and_python_ast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = prov.generate_all_notebooks(Path(tmpdir))
            self.assertEqual(
                set(paths.keys()),
                {"verify_setup", "download_weights", "keepalive"},
            )

            expected_cell_counts = {
                "verify_setup": 2,
                "download_weights": 2,
                "keepalive": 1,
            }
            sources_by_name: dict[str, list[str]] = {}
            for key, path in paths.items():
                self.assertTrue(path.is_file())
                self.assertEqual(path.suffix, ".ipynb")
                nb = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(nb["nbformat"], 4)
                self.assertEqual(nb["nbformat_minor"], 5)
                cells = nb["cells"]
                self.assertEqual(len(cells), expected_cell_counts[key])
                cell_sources: list[str] = []
                for cell in cells:
                    self.assertEqual(cell["cell_type"], "code")
                    self.assertTrue(isinstance(cell["id"], str) and len(cell["id"]) > 0)
                    src = "".join(cell["source"])
                    self.assertTrue(src.startswith("# @title "))
                    ast.parse(src)
                    cell_sources.append(src)
                sources_by_name[key] = cell_sources

            verify_cell1, verify_cell2 = sources_by_name["verify_setup"]
            self.assertIn("MIN_VRAM_GIB = 75.0", verify_cell1)
            self.assertIn("sys.exit(2)", verify_cell1)
            self.assertIn("[GPU_CHECK_JSON]", verify_cell1)
            self.assertIn("transformers>=5.16.1", verify_cell2)
            self.assertIn("huggingface_hub[hf_transfer]", verify_cell2)
            self.assertIn("transformers.models.muse_glimmer", verify_cell2)
            self.assertIn("hnsar_stage3_routers_bf16.safetensors", verify_cell2)
            self.assertIn("import muse_sparse", verify_cell2)

            dl_cell1, dl_cell2 = sources_by_name["download_weights"]
            self.assertIn("FULL_DISK_THRESHOLD_GIB = 95.0", dl_cell1)
            self.assertIn("TEXT_DISK_THRESHOLD_GIB = 65.0", dl_cell1)
            self.assertIn("snapshot_download(", dl_cell1)
            self.assertIn("[HF_DL]", dl_cell1)
            self.assertNotIn("print(hf_token", dl_cell1)
            self.assertIn("model.safetensors.index.json", dl_cell2)
            self.assertIn("safe_open(", dl_cell2)

            ka_cell1 = sources_by_name["keepalive"][0]
            self.assertIn("CYCLES = 12", ka_cell1)
            self.assertIn("INTERVAL_SEC = 15.0", ka_cell1)
            self.assertIn("torch.bfloat16", ka_cell1)
            self.assertIn("torch.cuda.synchronize()", ka_cell1)
            self.assertIn("[KEEPALIVE]", ka_cell1)

    def test_04_telemetry_line_parsing(self) -> None:
        gpu_evt = prov.parse_telemetry_line(
            '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", '
            '"vram_gib": 95.5, "free_disk_gib": 180.2, "ok": true}'
        )
        self.assertIsNotNone(gpu_evt)
        assert gpu_evt is not None
        self.assertEqual(gpu_evt[0], "gpu_check")
        self.assertAlmostEqual(gpu_evt[1]["vram_gib"], 95.5)

        dl_evt = prov.parse_telemetry_line(
            "[HF_DL] gib=24.50/55.49 speed_mbs=485.3 eta_s=68 elapsed_s=52"
        )
        self.assertIsNotNone(dl_evt)
        assert dl_evt is not None
        self.assertEqual(dl_evt[0], "hf_dl")
        self.assertAlmostEqual(dl_evt[1]["downloaded_gib"], 24.5)
        self.assertAlmostEqual(dl_evt[1]["total_gib"], 55.49)
        self.assertAlmostEqual(dl_evt[1]["speed_mbs"], 485.3)
        self.assertAlmostEqual(dl_evt[1]["eta_sec"], 68.0)

        ka_evt = prov.parse_telemetry_line(
            "[KEEPALIVE] beat=3/12 gpu=NVIDIA A100-SXM4-80GB free_disk_gib=112.40 ts=2026-12-22T02:30:00Z"
        )
        self.assertIsNotNone(ka_evt)
        assert ka_evt is not None
        self.assertEqual(ka_evt[0], "keepalive")
        self.assertEqual(ka_evt[1]["beat"], 3)
        self.assertEqual(ka_evt[1]["gpu_name"], "NVIDIA A100-SXM4-80GB")
        self.assertAlmostEqual(ka_evt[1]["free_disk_gib"], 112.4)

        self.assertIsNone(prov.parse_telemetry_line("random log line"))

    def test_05_end_to_end_poll_reject_low_vram_download_keepalive_and_handover(self) -> None:
        fake_token = "hf" + "_" + "TestSecretToken9876543210"
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"
            token_file = root / "hf_token"
            token_file.write_text(fake_token + "\n", encoding="utf-8")

            # Seed stale handover flag to verify startup clears it:
            handover_flag.write_text("stale\n", encoding="utf-8")

            recorded_cmds: list[list[str]] = []
            sleeps: list[float] = []
            new_calls = 0
            verify_calls = 0
            keepalive_calls = 0
            stop_calls_after_handover = 0
            handed_over_flag_created = False

            def fake_run_cmd(
                cmd: Sequence[str],
                *,
                timeout: float | None = None,
                env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess[str]:
                nonlocal new_calls, stop_calls_after_handover
                cmd_list = list(cmd)
                recorded_cmds.append(cmd_list)
                subcmd = cmd_list[2]
                if subcmd == "sessions":
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="[colab] No active sessions found on server.\n", stderr=""
                    )
                if subcmd == "new":
                    self.assertIsNotNone(env)
                    assert env is not None
                    self.assertEqual(env.get("COLAB_CLI_ASSIGN_RETRIES"), "0")
                    self.assertEqual(env.get("COLAB_CLI_RETRY_BACKOFF"), "0")
                    new_calls += 1
                    if new_calls == 1:
                        # Attempt 1 (G4) temporarily unavailable
                        return subprocess.CompletedProcess(
                            cmd_list, 1, stdout="", stderr="[colab] Backend returned HTTP 503"
                        )
                    # Attempt 2 (A100 --high-mem) allocates, Attempt 3 (G4) allocates
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="[colab] Session READY.\n", stderr=""
                    )
                if subcmd == "stop":
                    if handed_over_flag_created:
                        stop_calls_after_handover += 1
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="[colab] Session terminated.\n", stderr=""
                    )
                raise AssertionError(f"Unexpected command: {cmd_list}")

            def fake_stream_cmd(
                cmd: Sequence[str], on_line: Callable[[str], None]
            ) -> int:
                nonlocal verify_calls, keepalive_calls, handed_over_flag_created
                cmd_list = list(cmd)
                recorded_cmds.append(cmd_list)
                nb_name = Path(cmd_list[-1]).name
                self.assertEqual(cmd_list[1], "--auth=adc")
                self.assertEqual(cmd_list[2], "exec")
                self.assertIn("--timeout", cmd_list)
                self.assertEqual(cmd_list[cmd_list.index("--timeout") + 1], "0")

                if nb_name == "01_verify_and_setup_env.ipynb":
                    verify_calls += 1
                    if verify_calls == 1:
                        # Simulate a 40 GiB GPU rejection
                        on_line(
                            '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA A100-SXM4-40GB", '
                            '"vram_gib": 39.56, "free_disk_gib": 165.0, "ok": false}\n'
                        )
                        return prov.LOW_VRAM_EXIT_CODE
                    on_line(
                        '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", '
                        '"vram_gib": 95.5, "free_disk_gib": 210.4, "ok": true}\n'
                    )
                    on_line(
                        '[ENV_SETUP_JSON] {"ok": true, "transformers_version": "5.16.1", '
                        '"repo_commit": "817e698", "router_weights_ok": true, '
                        '"free_disk_gib": 208.1}\n'
                    )
                    return 0

                if nb_name == "02_download_weights.ipynb":
                    self.assertIn(f"HF_TOKEN={fake_token}", cmd_list)
                    self.assertIn("HF_HUB_ENABLE_HF_TRANSFER=1", cmd_list)
                    on_line(
                        '[HF_DL_START_JSON] {"download_mode": "full", "total_gib": 55.49, '
                        '"free_disk_gib": 208.1, "has_auth_token": true}\n'
                    )
                    on_line(
                        "[HF_DL] gib=27.75/55.49 speed_mbs=512.0 eta_s=58 elapsed_s=58\n"
                    )
                    on_line(
                        "[HF_DL] gib=55.49/55.49 speed_mbs=520.4 eta_s=0 elapsed_s=114\n"
                    )
                    on_line(
                        '[WEIGHTS_VERIFY_JSON] {"ok": true, "verified_shards": 12, '
                        '"expected_shards": 12, "total_shard_gib": 55.46, '
                        '"free_disk_gib": 152.6}\n'
                    )
                    return 0

                if nb_name == "03_keepalive.ipynb":
                    keepalive_calls += 1
                    on_line(
                        "[KEEPALIVE] beat=12/12 gpu=NVIDIA RTX PRO 6000 Blackwell "
                        "free_disk_gib=152.60 ts=2026-12-22T02:35:00Z\n"
                    )
                    # Main creates handover flag while keepalive round 1 finishes:
                    handover_flag.write_text("ready_for_task_26\n", encoding="utf-8")
                    handed_over_flag_created = True
                    return 0

                raise AssertionError(f"Unexpected notebook: {nb_name}")

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                hf_token_file=token_file,
                poll_interval_sec=1.5,
                min_vram_gib=75.0,
                run_keepalive=True,
                clear_stale_handover_flag=True,
                reuse_existing_session=True,
                concurrent_polling=False,
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=fake_run_cmd,
                stream_cmd=fake_stream_cmd,
                sleep_fn=sleeps.append,
            )
            rc = runner.run()
            self.assertEqual(rc, 0)

            # Verify 1.5s polling cadence and low-VRAM stop + resume:
            self.assertEqual(sleeps, [1.5, 1.5])
            self.assertEqual(new_calls, 3)
            self.assertEqual(verify_calls, 2)
            self.assertEqual(keepalive_calls, 1)
            self.assertEqual(stop_calls_after_handover, 0)

            # Confirm exact stop was called once for low-VRAM rejection and never after handover:
            stop_cmds = [c for c in recorded_cmds if len(c) > 2 and c[2] == "stop"]
            self.assertEqual(
                stop_cmds,
                [["colab", "--auth=adc", "stop", "-s", "muse-train"]],
            )

            # Verify final status JSON contents and zero token leaks:
            raw_status = status_file.read_text(encoding="utf-8")
            self.assertNotIn(fake_token, raw_status)
            status = json.loads(raw_status)
            self.assertEqual(status["phase"], "HANDED_OVER")
            self.assertEqual(status["attempt"], 3)
            self.assertEqual(status["last_target"], "G4")
            self.assertEqual(status["allocated_gpu"], "NVIDIA RTX PRO 6000 Blackwell")
            self.assertAlmostEqual(status["vram_gib"], 95.5)
            self.assertAlmostEqual(status["free_disk_gib"], 152.6)
            self.assertAlmostEqual(status["downloaded_gib"], 55.49)
            self.assertAlmostEqual(status["total_gib"], 55.49)
            self.assertAlmostEqual(status["speed_mbs"], 520.4)
            self.assertEqual(status["verified_shards"], 12)
            self.assertEqual(status["expected_shards"], 12)
            self.assertEqual(status["keepalive_rounds"], 1)
            self.assertTrue(status["router_weights_ok"])

    def test_06_cli_generate_notebooks_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = subprocess.check_output(
                [
                    sys.executable,
                    str(PROVISIONER_PATH),
                    "generate-notebooks",
                    "--notebook-dir",
                    tmpdir,
                ],
                cwd=str(REPO_ROOT),
                text=True,
            )
            payload = json.loads(out)
            for key in ("verify_setup", "download_weights", "keepalive"):
                self.assertTrue(Path(payload[key]).is_file())

    def test_07_verified_gpu_never_stopped_when_cell2_env_setup_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"

            recorded_cmds: list[list[str]] = []
            verify_calls = 0

            def fake_run_cmd(
                cmd: Sequence[str],
                *,
                timeout: float | None = None,
                env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess[str]:
                recorded_cmds.append(list(cmd))
                subcmd = cmd[2]
                if subcmd == "sessions":
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if subcmd == "new":
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="[colab] Session 'muse-train' ready.\n", stderr=""
                    )
                if subcmd == "stop":
                    raise AssertionError(
                        "Provisioner MUST NOT call `colab stop` after Cell 1 verified >=75 GiB GPU!"
                    )
                raise AssertionError(f"Unexpected command: {cmd}")

            def fake_stream_cmd(
                cmd: Sequence[str], on_line: Callable[[str], None]
            ) -> int:
                nonlocal verify_calls
                verify_calls += 1
                on_line(
                    '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                    '"vram_gib": 94.971, "free_disk_gib": 235.5, "ok": true}\n'
                )
                on_line("[ENV_SETUP_PROBE_STDERR] ModuleNotFoundError: No module named 'vllm'\n")
                return 1

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=1.5,
                min_vram_gib=75.0,
                run_keepalive=False,
                reuse_existing_session=True,
                concurrent_polling=False,
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=fake_run_cmd,
                stream_cmd=fake_stream_cmd,
                sleep_fn=lambda _s: None,
            )
            rc = runner.run()
            self.assertEqual(rc, 1)
            # Initial attempt + 2 retries = 3 execs, ZERO `colab stop` calls!
            self.assertEqual(verify_calls, 3)
            stop_cmds = [c for c in recorded_cmds if len(c) > 2 and c[2] == "stop"]
            self.assertEqual(stop_cmds, [])
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "ENV_SETUP_FAILED_GPU_KEPT_ALIVE")
            self.assertEqual(
                status["allocated_gpu"], "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            )
            self.assertAlmostEqual(status["vram_gib"], 94.971)

    def test_08_verify_setup_notebook_guards_optional_vllm_and_flashinfer(self) -> None:
        nb = prov.build_verify_and_setup_notebook()
        cell2_src = "".join(nb["cells"][1]["source"])
        # Confirm valid Python AST and presence of Colab optional-dependency guards
        ast.parse(cell2_src)
        self.assertIn("flashinfer-python", cell2_src)
        self.assertIn("nvfp4_linear.py", cell2_src)
        self.assertIn("except ImportError:", cell2_src)
        self.assertIn("muse_sparse.runtime.bf16_lora_model", cell2_src)
        self.assertIn("ENV_SETUP_PROBE_STDERR", cell2_src)
        self.assertIn("/content/muse-sparse", cell2_src)

        # Verify the exact vllm_block pattern matches the repository's nvfp4_linear.py
        nvfp4_src = (
            REPO_ROOT / "src" / "muse_sparse" / "runtime" / "nvfp4_linear.py"
        ).read_text(encoding="utf-8")
        expected_vllm_block = (
            "from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig\n"
            "from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel\n"
            "from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel\n"
            "from vllm.model_executor.layers.quantization.utils.marlin_utils import (\n"
            "    marlin_make_workspace_new,\n"
            ")"
        )
        self.assertIn(expected_vllm_block, nvfp4_src)

    def test_09_concurrent_3way_slots_strictly_g4_and_a100_no_h100(self) -> None:
        slots = prov.build_concurrent_poll_slots("muse-train")
        self.assertEqual(len(slots), 3)
        self.assertEqual(
            [(s.slot_id, s.session, s.target.gpu, s.target.high_mem, s.stagger_sec) for s in slots],
            [
                (1, "muse-train", "G4", False, 0.0),
                (2, "muse-train-g4b", "G4", False, 15.0),
                (3, "muse-train-a100", "A100", True, 7.5),
            ],
        )
        # Strictly NO H100 anywhere in slots or commands:
        for slot in slots:
            self.assertNotEqual(slot.target.gpu.upper(), "H100")
            cmd = prov.build_colab_new_command(session=slot.session, target=slot.target)
            self.assertNotIn("H100", cmd)

        # Default ProvisionerConfig & CLI `provision` both default to `async_1.5s_pipeline`:
        default_cfg = prov.ProvisionerConfig()
        self.assertEqual(default_cfg.resolved_polling_mode(), "async_1.5s_pipeline")
        self.assertEqual(default_cfg.max_inflight, 26)
        parser = prov.build_arg_parser()
        parsed_default = parser.parse_args(["provision"])
        self.assertEqual(parsed_default.polling_mode, "async_1.5s_pipeline")
        self.assertFalse(parsed_default.sequential)
        self.assertFalse(parsed_default.concurrent_3way)
        parsed_c3 = parser.parse_args(["provision", "--concurrent-3way"])
        self.assertTrue(parsed_c3.concurrent_3way)
        parsed_seq = parser.parse_args(["provision", "--sequential"])
        self.assertTrue(parsed_seq.sequential)

        # Listing parser captures named sessions AND orphaned `[?]` endpoints while ignoring `[colab]`:
        sample_listing = (
            "[colab] Checking sessions...\n"
            "[muse-train-g4b] m-s-win123 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "[muse-train-a100] m-s-extra456 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
            "[?] m-s-orphan789 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(
            prov.parse_sessions_from_listing(sample_listing),
            [
                ("muse-train-g4b", "m-s-win123"),
                ("muse-train-a100", "m-s-extra456"),
                ("?", "m-s-orphan789"),
            ],
        )

    def test_10_concurrent_3way_single_winner_updates_session_and_cleans_up_extras(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"
            handover_flag.write_text("ready\n", encoding="utf-8")
            token_file = root / "hf_token"
            fake_token = "hf" + "_" + "ConcurrentTestSecret987654"
            token_file.write_text(fake_token + "\n", encoding="utf-8")

            lock = threading.Lock()
            recorded_cmds: list[list[str]] = []
            exec_sessions: list[tuple[str, str]] = []
            stopped_targets: list[str] = []
            active_on_server: dict[str, str] = {}
            slot_new_counts: dict[str, int] = {}
            both_hit_barrier = threading.Barrier(2, timeout=5.0)

            def fake_run_cmd(
                cmd: Sequence[str],
                *,
                timeout: float | None = None,
                env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess[str]:
                subcmd = cmd[2]
                with lock:
                    recorded_cmds.append(list(cmd))

                if subcmd == "sessions":
                    with lock:
                        lines = [
                            f"[{name}] {ep} | Hardware: G4 | Shape: Standard | Variant: GPU"
                            for name, ep in active_on_server.items()
                        ]
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="\n".join(lines) + ("\n" if lines else ""), stderr=""
                    )

                if subcmd == "new":
                    sess = cmd[cmd.index("-s") + 1]
                    assert env is not None
                    self.assertEqual(env.get("COLAB_CLI_ASSIGN_RETRIES"), "0")
                    self.assertEqual(env.get("COLAB_CLI_RETRY_BACKOFF"), "0")
                    with lock:
                        slot_new_counts[sess] = slot_new_counts.get(sess, 0) + 1
                        cnt = slot_new_counts[sess]
                    if sess == "muse-train":
                        return subprocess.CompletedProcess(
                            cmd, 1, stdout="", stderr="[colab] Backend returned HTTP 503"
                        )
                    # Simulate worst-case race: BOTH muse-train-g4b AND muse-train-a100
                    # allocate on attempt 1 simultaneously, plus an orphaned [?] VM on server!
                    if sess == "muse-train-g4b" and cnt == 1:
                        with lock:
                            active_on_server["muse-train-g4b"] = "m-s-g4b-win"
                            active_on_server["?"] = "m-s-orphan-999"
                        both_hit_barrier.wait()
                        return subprocess.CompletedProcess(
                            cmd, 0, stdout="[colab] Session READY.\n", stderr=""
                        )
                    if sess == "muse-train-a100" and cnt == 1:
                        with lock:
                            active_on_server["muse-train-a100"] = "m-s-a100-extra"
                        both_hit_barrier.wait()
                        # Small yield so muse-train-g4b wins first deterministically:
                        threading.Event().wait(0.05)
                        return subprocess.CompletedProcess(
                            cmd, 0, stdout="[colab] Session READY.\n", stderr=""
                        )
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="[colab] Backend returned HTTP 503"
                    )

                if subcmd == "stop":
                    target = cmd[cmd.index("-s") + 1]
                    with lock:
                        stopped_targets.append(target)
                        if target in active_on_server:
                            del active_on_server[target]
                        for k, v in list(active_on_server.items()):
                            if v == target:
                                del active_on_server[k]
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="[colab] Session terminated.\n", stderr=""
                    )

                raise AssertionError(f"Unexpected cmd: {cmd}")

            def fake_stream_cmd(
                cmd: Sequence[str], on_line: Callable[[str], None]
            ) -> int:
                sess = cmd[cmd.index("-s") + 1]
                nb_name = Path(cmd[-1]).name
                with lock:
                    exec_sessions.append((sess, nb_name))
                if nb_name == "01_verify_and_setup_env.ipynb":
                    on_line(
                        '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                        '"vram_gib": 94.971, "free_disk_gib": 235.5, "ok": true}\n'
                    )
                    on_line(
                        '[ENV_SETUP_JSON] {"ok": true, "transformers_version": "5.27.1", '
                        '"repo_commit": "04e5c0c", "router_weights_ok": true, "free_disk_gib": 234.1}\n'
                    )
                    return 0
                if nb_name == "02_download_weights.ipynb":
                    on_line(
                        '[HF_DL_START_JSON] {"download_mode": "full", "total_gib": 55.49, '
                        '"free_disk_gib": 234.1, "has_auth_token": true}\n'
                    )
                    on_line("[HF_DL] gib=55.49/55.49 speed_mbs=600.0 eta_s=0 elapsed_s=99\n")
                    on_line(
                        '[WEIGHTS_VERIFY_JSON] {"ok": true, "verified_shards": 12, '
                        '"expected_shards": 12, "total_shard_gib": 55.46, "free_disk_gib": 178.6}\n'
                    )
                    return 0
                raise AssertionError(f"Unexpected notebook exec: {nb_name}")

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                hf_token_file=token_file,
                poll_interval_sec=0.01,
                min_vram_gib=75.0,
                run_keepalive=True,
                clear_stale_handover_flag=False,
                reuse_existing_session=True,
                concurrent_polling=True,
                stagger_scale=0.0,
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=fake_run_cmd,
                stream_cmd=fake_stream_cmd,
                sleep_fn=lambda _s: None,
            )
            rc = runner.run()
            self.assertEqual(rc, 0)

            # Winner must be muse-train-g4b, and ALL subsequent notebook execs ran on muse-train-g4b!
            self.assertEqual(runner.session, "muse-train-g4b")
            self.assertEqual(
                exec_sessions,
                [
                    ("muse-train-g4b", "01_verify_and_setup_env.ipynb"),
                    ("muse-train-g4b", "02_download_weights.ipynb"),
                ],
            )
            # Zero double-billing: winner NEVER stopped; every other candidate + orphan WAS stopped!
            self.assertNotIn("muse-train-g4b", stopped_targets)
            self.assertIn("muse-train", stopped_targets)
            self.assertIn("muse-train-a100", stopped_targets)
            self.assertIn("m-s-orphan-999", stopped_targets)
            self.assertEqual(active_on_server, {"muse-train-g4b": "m-s-g4b-win"})

            raw_status = status_file.read_text(encoding="utf-8")
            self.assertNotIn(fake_token, raw_status)
            status = json.loads(raw_status)
            self.assertEqual(status["phase"], "HANDED_OVER")
            self.assertEqual(status["session"], "muse-train-g4b")
            self.assertEqual(status["polling_mode"], "concurrent_3way")
            self.assertEqual(status["verified_shards"], 12)

    def test_11_concurrent_3way_low_vram_rejected_and_resumes_until_valid_winner(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"
            handover_flag.write_text("ready\n", encoding="utf-8")

            lock = threading.Lock()
            stopped_targets: list[str] = []
            a100_rejected = threading.Event()
            a100_calls = 0

            def fake_run_cmd(
                cmd: Sequence[str],
                *,
                timeout: float | None = None,
                env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess[str]:
                nonlocal a100_calls
                subcmd = cmd[2]
                if subcmd == "sessions":
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if subcmd == "stop":
                    target = cmd[cmd.index("-s") + 1]
                    with lock:
                        stopped_targets.append(target)
                    if target == "muse-train-a100":
                        a100_rejected.set()
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if subcmd == "new":
                    sess = cmd[cmd.index("-s") + 1]
                    if sess == "muse-train-a100":
                        with lock:
                            a100_calls += 1
                            cnt = a100_calls
                        if cnt == 1:
                            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503")
                    if sess == "muse-train":
                        # Only succeed after muse-train-a100's 40GB card is rejected & stopped!
                        if a100_rejected.wait(timeout=2.0):
                            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            def fake_stream_cmd(
                cmd: Sequence[str], on_line: Callable[[str], None]
            ) -> int:
                sess = cmd[cmd.index("-s") + 1]
                nb_name = Path(cmd[-1]).name
                if nb_name == "01_verify_and_setup_env.ipynb":
                    if sess == "muse-train-a100":
                        on_line(
                            '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA A100-SXM4-40GB", '
                            '"vram_gib": 39.56, "free_disk_gib": 165.0, "ok": false}\n'
                        )
                        return prov.LOW_VRAM_EXIT_CODE
                    on_line(
                        '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                        '"vram_gib": 94.971, "free_disk_gib": 235.0, "ok": true}\n'
                    )
                    on_line(
                        '[ENV_SETUP_JSON] {"ok": true, "transformers_version": "5.27.1", '
                        '"repo_commit": "04e5c0c", "router_weights_ok": true, "free_disk_gib": 234.0}\n'
                    )
                    return 0
                if nb_name == "02_download_weights.ipynb":
                    on_line(
                        '[WEIGHTS_VERIFY_JSON] {"ok": true, "verified_shards": 12, '
                        '"expected_shards": 12, "total_shard_gib": 55.46, "free_disk_gib": 178.5}\n'
                    )
                    return 0
                raise AssertionError(f"Unexpected notebook: {nb_name}")

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.01,
                min_vram_gib=75.0,
                run_keepalive=True,
                clear_stale_handover_flag=False,
                reuse_existing_session=True,
                concurrent_polling=True,
                stagger_scale=0.0,
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=fake_run_cmd,
                stream_cmd=fake_stream_cmd,
                sleep_fn=lambda _s: None,
            )
            rc = runner.run()
            self.assertEqual(rc, 0)
            self.assertEqual(runner.session, "muse-train")
            self.assertIn("muse-train-a100", stopped_targets)
            self.assertNotIn("muse-train", stopped_targets)
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "HANDED_OVER")
            self.assertEqual(status["session"], "muse-train")

    def test_12_concurrent_3way_verified_gpu_kept_alive_on_cell2_error_with_cleanup(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"

            lock = threading.Lock()
            stopped_targets: list[str] = []

            def fake_run_cmd(
                cmd: Sequence[str],
                *,
                timeout: float | None = None,
                env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess[str]:
                subcmd = cmd[2]
                if subcmd == "sessions":
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if subcmd == "stop":
                    target = cmd[cmd.index("-s") + 1]
                    with lock:
                        stopped_targets.append(target)
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if subcmd == "new":
                    sess = cmd[cmd.index("-s") + 1]
                    if sess == "muse-train-g4b":
                        return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="503")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            def fake_stream_cmd(
                cmd: Sequence[str], on_line: Callable[[str], None]
            ) -> int:
                on_line(
                    '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                    '"vram_gib": 94.971, "free_disk_gib": 235.5, "ok": true}\n'
                )
                on_line("[ENV_SETUP_PROBE_STDERR] Simulated Cell 2 import error\n")
                return 1

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.01,
                min_vram_gib=75.0,
                run_keepalive=False,
                reuse_existing_session=True,
                concurrent_polling=True,
                stagger_scale=0.0,
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=fake_run_cmd,
                stream_cmd=fake_stream_cmd,
                sleep_fn=lambda _s: None,
            )
            rc = runner.run()
            self.assertEqual(rc, 1)
            self.assertEqual(runner.session, "muse-train-g4b")
            # Winning verified >=75 GiB GPU MUST NOT be stopped; non-winning candidates ARE cleaned up!
            self.assertNotIn("muse-train-g4b", stopped_targets)
            self.assertIn("muse-train", stopped_targets)
            self.assertIn("muse-train-a100", stopped_targets)
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "ENV_SETUP_FAILED_GPU_KEPT_ALIVE")
            self.assertEqual(status["session"], "muse-train-g4b")

    def test_13_async_pipeline_nonblocking_1_5s_overlapping_and_no_h100(self) -> None:
        """Verify true non-blocking pipelining: multiple attempts overlap concurrently before 503s return."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"

            lock = threading.Lock()
            dispatched_targets: list[str] = []
            current_inflight = 0
            peak_inflight = 0
            release_503 = threading.Event()

            class FakeAsyncBackend:
                def attempt_assign(
                    self, target: Any, cancel_event: threading.Event
                ) -> Any:
                    nonlocal current_inflight, peak_inflight
                    with lock:
                        dispatched_targets.append(target.name)
                        current_inflight += 1
                        peak_inflight = max(peak_inflight, current_inflight)
                        if len(dispatched_targets) >= 4:
                            release_503.set()
                    release_503.wait(timeout=2.0)
                    with lock:
                        current_inflight -= 1
                    return prov.PollAttemptOutcome(
                        status="retryable_503",
                        http_status=503,
                        error=f"HTTP 503 while allocating {target.name}",
                    )

                def cancel_all_inflight(self) -> int:
                    release_503.set()
                    return 0

                def list_assignments(self) -> list[Any]:
                    return []

                def unassign(self, endpoint: str) -> None:
                    pass

                def save_session(self, name: str, assignment: Any) -> None:
                    pass

                def remove_session(self, name: str) -> None:
                    pass

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.01,
                max_poll_attempts=6,
                max_inflight=26,
                run_keepalive=False,
                reuse_existing_session=False,
                polling_mode="async_1.5s_pipeline",
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                async_backend=FakeAsyncBackend(),
            )
            rc = runner.run()
            self.assertEqual(rc, 1)
            # Multiple attempts MUST have overlapped concurrently in flight!
            self.assertGreaterEqual(peak_inflight, 3)
            self.assertEqual(len(dispatched_targets), 6)
            # Strictly alternating G4 <-> A100_HIGH_MEM, ZERO H100!
            self.assertEqual(
                set(dispatched_targets), {"G4", "A100_HIGH_MEM"}
            )
            self.assertEqual(dispatched_targets.count("G4"), 3)
            self.assertEqual(dispatched_targets.count("A100_HIGH_MEM"), 3)
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["polling_mode"], "async_1.5s_pipeline")
            self.assertEqual(status["phase"], "POLL_LIMIT_REACHED")
            self.assertIn("inflight_requests", status)
            self.assertEqual(status["attempt"], 6)

    def test_14_async_pipeline_winner_cancels_inflight_unassigns_dups_and_triple_sweeps(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"
            handover_flag.write_text("ready\n", encoding="utf-8")

            lock = threading.Lock()
            attempt_counter = 0
            cancel_calls = 0
            saved_sessions: list[tuple[str, str]] = []
            unassigned_endpoints: list[str] = []
            list_calls = 0
            hold_trailing = threading.Event()
            dup_go = threading.Event()

            winner_a = prov.AllocatedAssignment(
                endpoint="m-s-win-g4",
                token="tok-win",
                url="https://win.example",
                token_expires_at=None,
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )
            dup_a = prov.AllocatedAssignment(
                endpoint="m-s-dup-g4",
                token="tok-dup",
                url="https://dup.example",
                token_expires_at=None,
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )
            late_orphan_a = prov.AllocatedAssignment(
                endpoint="m-s-late-orphan",
                token="tok-orphan",
                url="https://orphan.example",
                token_expires_at=None,
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )

            class FakeAsyncBackend:
                def attempt_assign(
                    self, target: Any, cancel_event: threading.Event
                ) -> Any:
                    nonlocal attempt_counter
                    with lock:
                        attempt_counter += 1
                        idx = attempt_counter
                    if idx == 3:
                        # Attempt #3 wins after attempts 1 & 2 are in flight!
                        time.sleep(0.03)
                        return prov.PollAttemptOutcome(
                            status="allocated", assignment=winner_a, http_status=200
                        )
                    if idx == 2:
                        # Attempt #2 returns a late duplicate 200 OK right after cancel!
                        dup_go.wait(timeout=2.0)
                        return prov.PollAttemptOutcome(
                            status="allocated", assignment=dup_a, http_status=200
                        )
                    # Other attempts stay in flight until cancelled!
                    hold_trailing.wait(timeout=2.0)
                    return prov.PollAttemptOutcome(status="cancelled")

                def cancel_all_inflight(self) -> int:
                    nonlocal cancel_calls
                    with lock:
                        cancel_calls += 1
                    hold_trailing.set()
                    dup_go.set()
                    return 3

                def list_assignments(self) -> list[Any]:
                    nonlocal list_calls
                    with lock:
                        list_calls += 1
                        call_no = list_calls
                    # Simulate a late server orphan appearing on sweep #2 (t=+18s)!
                    if call_no == 2 and "m-s-late-orphan" not in unassigned_endpoints:
                        return [winner_a, late_orphan_a]
                    return [winner_a]

                def unassign(self, endpoint: str) -> None:
                    with lock:
                        unassigned_endpoints.append(endpoint)

                def save_session(self, name: str, assignment: Any) -> None:
                    with lock:
                        saved_sessions.append((name, assignment.endpoint))

                def remove_session(self, name: str) -> None:
                    pass

            def fake_stream_cmd(
                cmd: Sequence[str], on_line: Callable[[str], None]
            ) -> int:
                nb_name = Path(cmd[-1]).name
                # Confirm session was persisted into StateStore BEFORE verify_setup runs!
                self.assertIn(("muse-train", "m-s-win-g4"), saved_sessions)
                if nb_name == "01_verify_and_setup_env.ipynb":
                    on_line(
                        '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                        '"vram_gib": 94.971, "free_disk_gib": 235.5, "ok": true}\n'
                    )
                    on_line(
                        '[ENV_SETUP_JSON] {"ok": true, "transformers_version": "5.27.1", '
                        '"repo_commit": "04e5c0c", "router_weights_ok": true, "free_disk_gib": 234.1}\n'
                    )
                    return 0
                if nb_name == "02_download_weights.ipynb":
                    on_line(
                        '[WEIGHTS_VERIFY_JSON] {"ok": true, "verified_shards": 12, '
                        '"expected_shards": 12, "total_shard_gib": 55.46, "free_disk_gib": 178.6}\n'
                    )
                    return 0
                raise AssertionError(f"Unexpected notebook: {nb_name}")

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.005,
                max_inflight=26,
                run_keepalive=True,
                clear_stale_handover_flag=False,
                reuse_existing_session=False,
                polling_mode="async_1.5s_pipeline",
                orphan_sweep_delays_sec=(0.01, 0.03, 0.05),
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                stream_cmd=fake_stream_cmd,
                async_backend=FakeAsyncBackend(),
            )
            rc = runner.run()
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(cancel_calls, 1)
            self.assertEqual(list_calls, 3)  # All 3 background sweeps executed!
            self.assertIn("m-s-dup-g4", unassigned_endpoints)
            self.assertIn("m-s-late-orphan", unassigned_endpoints)
            self.assertNotIn("m-s-win-g4", unassigned_endpoints)
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "HANDED_OVER")
            self.assertEqual(status["session"], "muse-train")
            self.assertEqual(status["polling_mode"], "async_1.5s_pipeline")

    def test_15_async_pipeline_low_vram_unassigns_and_resumes_metronome(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"
            handover_flag.write_text("ready\n", encoding="utf-8")

            lock = threading.Lock()
            calls = 0
            unassigned: list[str] = []
            removed_sessions: list[str] = []
            saved_endpoints: list[str] = []

            low_a = prov.AllocatedAssignment(
                endpoint="m-s-a100-40g",
                token="t1",
                url="https://low.example",
                token_expires_at=None,
                accelerator="A100",
                machine_shape="HIGH_RAM",
            )
            good_a = prov.AllocatedAssignment(
                endpoint="m-s-g4-96g",
                token="t2",
                url="https://good.example",
                token_expires_at=None,
                accelerator="G4",
                machine_shape="STANDARD",
            )

            class FakeAsyncBackend:
                def attempt_assign(self, target: Any, cancel_event: threading.Event) -> Any:
                    nonlocal calls
                    with lock:
                        calls += 1
                        n = calls
                    if n == 1:
                        return prov.PollAttemptOutcome(status="allocated", assignment=low_a)
                    if "m-s-a100-40g" in unassigned:
                        return prov.PollAttemptOutcome(status="allocated", assignment=good_a)
                    return prov.PollAttemptOutcome(status="retryable_503", http_status=503)

                def cancel_all_inflight(self) -> int:
                    return 0

                def list_assignments(self) -> list[Any]:
                    return [good_a]

                def unassign(self, endpoint: str) -> None:
                    with lock:
                        unassigned.append(endpoint)

                def save_session(self, name: str, assignment: Any) -> None:
                    with lock:
                        saved_endpoints.append(assignment.endpoint)

                def remove_session(self, name: str) -> None:
                    with lock:
                        removed_sessions.append(name)

            def fake_stream_cmd(cmd: Sequence[str], on_line: Callable[[str], None]) -> int:
                nb_name = Path(cmd[-1]).name
                if nb_name == "01_verify_and_setup_env.ipynb":
                    if saved_endpoints[-1] == "m-s-a100-40g":
                        on_line(
                            '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA A100-SXM4-40GB", '
                            '"vram_gib": 39.56, "free_disk_gib": 165.0, "ok": false}\n'
                        )
                        return prov.LOW_VRAM_EXIT_CODE
                    on_line(
                        '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                        '"vram_gib": 94.971, "free_disk_gib": 235.0, "ok": true}\n'
                    )
                    on_line(
                        '[ENV_SETUP_JSON] {"ok": true, "transformers_version": "5.27.1", '
                        '"repo_commit": "04e5c0c", "router_weights_ok": true, "free_disk_gib": 234.0}\n'
                    )
                    return 0
                if nb_name == "02_download_weights.ipynb":
                    on_line(
                        '[WEIGHTS_VERIFY_JSON] {"ok": true, "verified_shards": 12, '
                        '"expected_shards": 12, "total_shard_gib": 55.46, "free_disk_gib": 178.5}\n'
                    )
                    return 0
                raise AssertionError(f"Unexpected notebook: {nb_name}")

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.005,
                max_inflight=6,
                run_keepalive=True,
                clear_stale_handover_flag=False,
                reuse_existing_session=False,
                polling_mode="async_1.5s_pipeline",
                orphan_sweep_delays_sec=(0.005, 0.01, 0.015),
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                stream_cmd=fake_stream_cmd,
                async_backend=FakeAsyncBackend(),
            )
            rc = runner.run()
            self.assertEqual(rc, 0)
            self.assertIn("m-s-a100-40g", unassigned)
            self.assertNotIn("m-s-g4-96g", unassigned)
            self.assertIn("muse-train", removed_sessions)
            self.assertEqual(saved_endpoints[-1], "m-s-g4-96g")
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "HANDED_OVER")

    def test_16_async_pipeline_412_caps_empty_and_claims_existing_gpu(self) -> None:
        # Subtest A: HTTP 412 with empty list_assignments dynamically caps effective_max_inflight.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"

            class Empty412Backend:
                def attempt_assign(self, target: Any, cancel_event: threading.Event) -> Any:
                    return prov.PollAttemptOutcome(
                        status="too_many_412", http_status=412, error="HTTP 412"
                    )

                def cancel_all_inflight(self) -> int:
                    return 0

                def list_assignments(self) -> list[Any]:
                    return []

                def unassign(self, endpoint: str) -> None:
                    pass

                def save_session(self, name: str, assignment: Any) -> None:
                    pass

                def remove_session(self, name: str) -> None:
                    pass

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.005,
                max_poll_attempts=4,
                max_inflight=10,
                run_keepalive=False,
                reuse_existing_session=False,
                polling_mode="async_1.5s_pipeline",
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                async_backend=Empty412Backend(),
            )
            rc = runner.run()
            self.assertEqual(rc, 1)
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertLess(status["effective_max_inflight"], 10)
            self.assertGreaterEqual(status["effective_max_inflight"], 3)

        # Subtest B: HTTP 412 when server already has an active G4 claims it immediately!
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"
            handover_flag.write_text("ready\n", encoding="utf-8")

            claimed_g4 = prov.AllocatedAssignment(
                endpoint="m-s-412-claimed-g4",
                token="tok-412",
                url="https://claimed.example",
                token_expires_at=None,
                accelerator="G4",
                machine_shape="STANDARD",
            )
            saved: list[str] = []

            class Claim412Backend:
                def attempt_assign(self, target: Any, cancel_event: threading.Event) -> Any:
                    return prov.PollAttemptOutcome(
                        status="too_many_412", http_status=412, error="HTTP 412"
                    )

                def cancel_all_inflight(self) -> int:
                    return 0

                def list_assignments(self) -> list[Any]:
                    return [claimed_g4]

                def unassign(self, endpoint: str) -> None:
                    raise AssertionError(f"Should not unassign claimed winner: {endpoint}")

                def save_session(self, name: str, assignment: Any) -> None:
                    saved.append(assignment.endpoint)

                def remove_session(self, name: str) -> None:
                    pass

            def fake_stream_cmd(cmd: Sequence[str], on_line: Callable[[str], None]) -> int:
                nb_name = Path(cmd[-1]).name
                if nb_name == "01_verify_and_setup_env.ipynb":
                    on_line(
                        '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                        '"vram_gib": 94.971, "free_disk_gib": 235.0, "ok": true}\n'
                    )
                    on_line(
                        '[ENV_SETUP_JSON] {"ok": true, "transformers_version": "5.27.1", '
                        '"repo_commit": "04e5c0c", "router_weights_ok": true, "free_disk_gib": 234.0}\n'
                    )
                    return 0
                if nb_name == "02_download_weights.ipynb":
                    on_line(
                        '[WEIGHTS_VERIFY_JSON] {"ok": true, "verified_shards": 12, '
                        '"expected_shards": 12, "total_shard_gib": 55.46, "free_disk_gib": 178.5}\n'
                    )
                    return 0
                raise AssertionError(f"Unexpected notebook: {nb_name}")

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.005,
                max_inflight=6,
                run_keepalive=True,
                clear_stale_handover_flag=False,
                reuse_existing_session=False,
                polling_mode="async_1.5s_pipeline",
                orphan_sweep_delays_sec=(0.005, 0.01, 0.015),
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                stream_cmd=fake_stream_cmd,
                async_backend=Claim412Backend(),
            )
            rc = runner.run()
            self.assertEqual(rc, 0)
            self.assertEqual(saved, ["m-s-412-claimed-g4"])

    def test_17_async_pipeline_429_pauses_and_cell2_error_keeps_verified_gpu_alive(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            status_file = root / "colab_provision_status.json"
            nb_dir = root / "colab_notebooks"
            handover_flag = root / "colab_handover_to_train.flag"

            lock = threading.Lock()
            calls = 0
            unassigned: list[str] = []
            win_g4 = prov.AllocatedAssignment(
                endpoint="m-s-keep-alive-g4",
                token="tok-ka",
                url="https://ka.example",
                token_expires_at=None,
                accelerator="G4",
                machine_shape="STANDARD",
            )
            extra_orphan = prov.AllocatedAssignment(
                endpoint="m-s-extra-to-sweep",
                token="tok-ex",
                url="https://ex.example",
                token_expires_at=None,
                accelerator="G4",
                machine_shape="STANDARD",
            )

            class Rate429ThenWinBackend:
                def attempt_assign(self, target: Any, cancel_event: threading.Event) -> Any:
                    nonlocal calls
                    with lock:
                        calls += 1
                        n = calls
                    if n == 1:
                        return prov.PollAttemptOutcome(
                            status="rate_limited_429", http_status=429, error="HTTP 429"
                        )
                    return prov.PollAttemptOutcome(status="allocated", assignment=win_g4)

                def cancel_all_inflight(self) -> int:
                    return 0

                def list_assignments(self) -> list[Any]:
                    if "m-s-extra-to-sweep" not in unassigned:
                        return [win_g4, extra_orphan]
                    return [win_g4]

                def unassign(self, endpoint: str) -> None:
                    with lock:
                        unassigned.append(endpoint)

                def save_session(self, name: str, assignment: Any) -> None:
                    pass

                def remove_session(self, name: str) -> None:
                    raise AssertionError("MUST NOT remove verified >=75 GiB GPU on Cell 2 error!")

            def fake_stream_cmd(cmd: Sequence[str], on_line: Callable[[str], None]) -> int:
                on_line(
                    '[GPU_CHECK_JSON] {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", '
                    '"vram_gib": 94.971, "free_disk_gib": 235.5, "ok": true}\n'
                )
                on_line("[ENV_SETUP_PROBE_STDERR] Simulated Cell 2 failure\n")
                return 1

            cfg = prov.ProvisionerConfig(
                colab_bin="colab",
                auth="adc",
                session="muse-train",
                status_file=status_file,
                notebook_dir=nb_dir,
                handover_flag=handover_flag,
                poll_interval_sec=0.005,
                rate_limit_pause_sec=0.03,
                max_inflight=4,
                run_keepalive=False,
                reuse_existing_session=False,
                polling_mode="async_1.5s_pipeline",
                orphan_sweep_delays_sec=(0.005, 0.01, 0.015),
            )
            runner = prov.ColabNotebookProvisioner(
                cfg,
                run_cmd=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
                stream_cmd=fake_stream_cmd,
                sleep_fn=lambda _s: None,
                async_backend=Rate429ThenWinBackend(),
            )
            rc = runner.run()
            self.assertEqual(rc, 1)
            # Verified GPU NEVER unassigned; extra orphan WAS unassigned by background sweep!
            self.assertNotIn("m-s-keep-alive-g4", unassigned)
            self.assertIn("m-s-extra-to-sweep", unassigned)
            status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "ENV_SETUP_FAILED_GPU_KEPT_ALIVE")
            self.assertEqual(status["session"], "muse-train")


if __name__ == "__main__":
    unittest.main()
