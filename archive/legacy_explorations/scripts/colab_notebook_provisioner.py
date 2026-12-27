#!/usr/bin/env python3
"""Colab G4 / A100-80G 1.5s alternating poller & 100% Jupyter (.ipynb) provisioner.

Operational invariants:
1. Always passes `--auth=<mode>` (default `adc`) BEFORE the `colab` subcommand.
2. Alternates every 1.5s between `G4` (RTX PRO 6000 Blackwell 96 GB) and
   `A100 --high-mem` (A100-SXM4-80GB).
3. Executes ALL remote GPU/disk verification, package installation, repo sync,
   HuggingFace BF16 weight downloads, shard verification, and GPU TensorCore
   keep-alive heartbeats strictly via Jupyter `.ipynb` notebooks (`--timeout 0`)
   so the Colab IPython kernel stays actively BUSY and is never reclaimed as idle.
4. Immediately rejects and stops any allocated GPU with `< 75 GiB` VRAM and
   resumes the 1.5s polling loop.
5. Never prints, logs, or persists HuggingFace tokens, ADC credentials, or
   workstation-specific paths into tracked repository files or status telemetry.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse_sparse.runtime.env import resolve_sparse_cache_path  # noqa: E402

DEFAULT_COLAB_BIN = "colab"
DEFAULT_AUTH_MODE = "adc"
DEFAULT_SESSION_NAME = "muse-train"
DEFAULT_POLL_INTERVAL_SEC = 1.5
DEFAULT_MIN_VRAM_GIB = 75.0
DEFAULT_FULL_DISK_THRESHOLD_GIB = 95.0
DEFAULT_TEXT_DISK_THRESHOLD_GIB = 65.0
DEFAULT_PROGRESS_INTERVAL_SEC = 10.0
DEFAULT_FALLBACK_TOTAL_GIB = 55.5
DEFAULT_KEEPALIVE_CYCLES = 12
DEFAULT_KEEPALIVE_INTERVAL_SEC = 15.0
DEFAULT_NEW_TIMEOUT_SEC = 90.0
DEFAULT_STOP_TIMEOUT_SEC = 45.0
DEFAULT_MAX_TOTAL_MINUTES = 115.0
DEFAULT_POLLING_MODE = "async_1.5s_pipeline"
DEFAULT_MAX_INFLIGHT = 26
DEFAULT_ASYNC_MAX_WORKERS = 32
DEFAULT_MIN_EFFECTIVE_INFLIGHT = 3
DEFAULT_RATE_LIMIT_PAUSE_SEC = 5.0
DEFAULT_CRED_REFRESH_MARGIN_SEC = 300.0
DEFAULT_ORPHAN_SWEEP_DELAYS_SEC: tuple[float, ...] = (2.0, 18.0, 38.0)

DEFAULT_HF_REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"
DEFAULT_PUBLIC_REPO_URL = (
    "https://github.com/LUOXIAO92/Muse-Glimmer-1.5-30B-sparse-attention.git"
)
DEFAULT_GIT_BRANCH = "main"
DEFAULT_REMOTE_REPO_DIR = "/content/Muse-Glimmer-1.5-30B-sparse-attention"
DEFAULT_REMOTE_MODEL_DIR = "/content/models/Muse-Glimmer-1.5-30B"

DEFAULT_STATUS_TEMPLATE = "<SPARSE_CACHE_DIR>/colab_provision_status.json"
DEFAULT_NOTEBOOK_DIR_TEMPLATE = "<SPARSE_CACHE_DIR>/colab_notebooks"
DEFAULT_HANDOVER_FLAG_TEMPLATE = "<SPARSE_CACHE_DIR>/colab_handover_to_train.flag"

REQUIRED_PIP_PACKAGES: tuple[str, ...] = (
    "transformers>=5.16.1",
    "huggingface_hub[hf_transfer]",
    "hf_transfer",
    "safetensors",
    "accelerate",
    "peft",
)

LOW_VRAM_EXIT_CODE = 2
INSUFFICIENT_DISK_EXIT_CODE = 3
SHARD_VERIFY_EXIT_CODE = 4

_SENSITIVE_ENV_KEY_TOKENS: tuple[str, ...] = (
    "TOKEN",
    "SECRET",
    "KEY",
    "PASS",
    "CRED",
    "AUTH",
)

_HF_DL_LINE_RE = re.compile(
    r"\[HF_DL\]\s+"
    r"gib=(?P<downloaded>[0-9]+(?:\.[0-9]+)?)/(?P<total>[0-9]+(?:\.[0-9]+)?)\s+"
    r"speed_mbs=(?P<speed>[0-9]+(?:\.[0-9]+)?)"
    r"(?:\s+eta_s=(?P<eta>[0-9]+(?:\.[0-9]+)?|nan|inf|-1))?"
    r"(?:\s+elapsed_s=(?P<elapsed>[0-9]+(?:\.[0-9]+)?))?"
)

_KEEPALIVE_LINE_RE = re.compile(
    r"\[KEEPALIVE\]\s+"
    r"beat=(?P<beat>[0-9]+)/(?P<total>[0-9]+)\s+"
    r"gpu=(?P<gpu>.+?)\s+"
    r"free_disk_gib=(?P<free_disk>[0-9]+(?:\.[0-9]+)?)\s+"
    r"ts=(?P<ts>\S+)"
)


@dataclasses.dataclass(frozen=True)
class PollTarget:
    """Single Colab GPU allocation target."""

    name: str
    gpu: str
    high_mem: bool = False


ALTERNATING_POLL_TARGETS: tuple[PollTarget, PollTarget] = (
    PollTarget(name="G4", gpu="G4", high_mem=False),
    PollTarget(name="A100_HIGH_MEM", gpu="A100", high_mem=True),
)


@dataclasses.dataclass(frozen=True)
class ConcurrentPollSlot:
    """Single staggered worker slot in the 3-way concurrent G4 + A100 (--high-mem) poller."""

    slot_id: int
    session: str
    target: PollTarget
    stagger_sec: float


def build_concurrent_poll_slots(
    base_session: str = DEFAULT_SESSION_NAME,
) -> tuple[ConcurrentPollSlot, ...]:
    """Build the 3 concurrent staggered worker slots (strictly G4 and A100 --high-mem; NO H100).

    Stagger schedule (0s, 15s, 7.5s) overlaps two G4 workers across Google's ~31s server-side
    assign hold for continuous zero-gap G4 queue coverage alongside continuous A100 (--high-mem).
    """
    return (
        ConcurrentPollSlot(
            slot_id=1,
            session=base_session,
            target=PollTarget(name="G4", gpu="G4", high_mem=False),
            stagger_sec=0.0,
        ),
        ConcurrentPollSlot(
            slot_id=2,
            session=f"{base_session}-g4b",
            target=PollTarget(name="G4", gpu="G4", high_mem=False),
            stagger_sec=15.0,
        ),
        ConcurrentPollSlot(
            slot_id=3,
            session=f"{base_session}-a100",
            target=PollTarget(name="A100_HIGH_MEM", gpu="A100", high_mem=True),
            stagger_sec=7.5,
        ),
    )


_SESSION_LISTING_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)")


def parse_sessions_from_listing(listing_output: str) -> list[tuple[str, str]]:
    """Parse `(session_name, endpoint)` pairs from `colab --auth=adc sessions` output."""
    parsed: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_line in listing_output.splitlines():
        stripped = raw_line.strip()
        match = _SESSION_LISTING_LINE_RE.match(stripped)
        if not match:
            continue
        name = match.group(1).strip()
        endpoint = match.group(2).strip()
        if not name or name.lower() == "colab":
            continue
        pair = (name, endpoint)
        if pair not in seen:
            seen.add(pair)
            parsed.append(pair)
    return parsed


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_poll_target(attempt: int) -> PollTarget:
    """Select the alternating target for a 1-indexed polling attempt.

    Odd attempts (1, 3, 5, ...) request `G4`; even attempts (2, 4, 6, ...)
    request `A100 --high-mem`.
    """
    if attempt < 1:
        raise ValueError(f"attempt must be >= 1, got {attempt}")
    return ALTERNATING_POLL_TARGETS[(attempt - 1) % len(ALTERNATING_POLL_TARGETS)]


def build_colab_new_command(
    *,
    colab_bin: str = DEFAULT_COLAB_BIN,
    auth: str = DEFAULT_AUTH_MODE,
    session: str = DEFAULT_SESSION_NAME,
    target: PollTarget,
) -> list[str]:
    """Build `colab --auth=<auth> new -s <session> --gpu <gpu> [--high-mem]`."""
    cmd = [colab_bin, f"--auth={auth}", "new", "-s", session, "--gpu", target.gpu]
    if target.high_mem:
        cmd.append("--high-mem")
    return cmd


def build_colab_exec_command(
    *,
    colab_bin: str = DEFAULT_COLAB_BIN,
    auth: str = DEFAULT_AUTH_MODE,
    session: str = DEFAULT_SESSION_NAME,
    notebook_path: str | Path,
    timeout: int | float = 0,
    env_vars: Mapping[str, str] | None = None,
) -> list[str]:
    """Build `colab --auth=<auth> exec -s <session> --timeout <t> [--env K=V ...] -f <nb.ipynb>`."""
    nb_path = Path(notebook_path)
    if nb_path.suffix.lower() != ".ipynb":
        raise ValueError(
            f"Strict Jupyter notebook execution requires a .ipynb file, got: {nb_path}"
        )
    cmd = [
        colab_bin,
        f"--auth={auth}",
        "exec",
        "-s",
        session,
        "--timeout",
        str(timeout),
    ]
    if env_vars:
        for key, value in env_vars.items():
            cmd.extend(["--env", f"{key}={value}"])
    cmd.extend(["-f", str(nb_path)])
    return cmd


def build_colab_stop_command(
    *,
    colab_bin: str = DEFAULT_COLAB_BIN,
    auth: str = DEFAULT_AUTH_MODE,
    session: str = DEFAULT_SESSION_NAME,
) -> list[str]:
    """Build `colab --auth=<auth> stop -s <session>`."""
    return [colab_bin, f"--auth={auth}", "stop", "-s", session]


def build_colab_sessions_command(
    *,
    colab_bin: str = DEFAULT_COLAB_BIN,
    auth: str = DEFAULT_AUTH_MODE,
) -> list[str]:
    """Build `colab --auth=<auth> sessions`."""
    return [colab_bin, f"--auth={auth}", "sessions"]


def redact_command_for_log(cmd: Sequence[str]) -> list[str]:
    """Return a log-safe copy of a CLI argv list with sensitive `--env` values redacted."""
    redacted: list[str] = []
    i = 0
    while i < len(cmd):
        arg = cmd[i]
        if arg == "--env" and i + 1 < len(cmd):
            redacted.append(arg)
            kv = cmd[i + 1]
            if "=" in kv:
                k, _ = kv.split("=", 1)
                upper_k = k.upper()
                if any(tok in upper_k for tok in _SENSITIVE_ENV_KEY_TOKENS):
                    redacted.append(f"{k}=***REDACTED***")
                else:
                    redacted.append(kv)
            else:
                redacted.append(kv)
            i += 2
            continue
        if arg.startswith("--env=") and "=" in arg[6:]:
            k, _ = arg[6:].split("=", 1)
            upper_k = k.upper()
            if any(tok in upper_k for tok in _SENSITIVE_ENV_KEY_TOKENS):
                redacted.append(f"--env={k}=***REDACTED***")
            else:
                redacted.append(arg)
            i += 1
            continue
        redacted.append(arg)
        i += 1
    return redacted


def sanitize_text_for_log(text: str, secrets: Sequence[str] = ()) -> str:
    """Strip any secret token substrings from diagnostic text before logging/saving."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "***REDACTED***")
    cleaned = re.sub(r"\bhf_[A-Za-z0-9]{10,}\b", "***REDACTED_HF_TOKEN***", cleaned)
    cleaned = re.sub(r"\bya29\.[A-Za-z0-9._-]{16,}\b", "***REDACTED_GOOGLE_TOKEN***", cleaned)
    return cleaned


@dataclasses.dataclass(frozen=True)
class AllocatedAssignment:
    """Normalized Colab server-side runtime assignment returned by `/tun/m/assign` or `/assignments`."""

    endpoint: str
    token: str
    url: str
    token_expires_at: datetime | None
    variant: str = "GPU"
    accelerator: str = "G4"
    machine_shape: str = "STANDARD"


@dataclasses.dataclass(frozen=True)
class PollAttemptOutcome:
    """Result of a single non-blocking in-process `/tun/m/assign` HTTP attempt."""

    status: str  # allocated | retryable_503 | too_many_412 | rate_limited_429 | cancelled | error
    assignment: AllocatedAssignment | None = None
    http_status: int | None = None
    error: str | None = None


def resolve_colab_cli_site_packages(colab_bin: str = DEFAULT_COLAB_BIN) -> list[Path]:
    """Locate `colab_cli`'s `site-packages` directory from the resolved `colab` CLI binary."""
    resolved_bin = shutil.which(colab_bin)
    if not resolved_bin:
        return []
    bin_path = Path(resolved_bin).resolve()
    # Typical uv/venv layout: <venv>/bin/colab -> <venv>/lib/python*/site-packages
    venv_root = bin_path.parent.parent
    candidates = sorted(
        p for p in venv_root.glob("lib/python*/site-packages") if p.is_dir()
    )
    return candidates


def ensure_colab_cli_importable(colab_bin: str = DEFAULT_COLAB_BIN) -> list[Path]:
    """Append `colab_cli`'s `site-packages` to `sys.path` idempotently when needed."""
    added: list[Path] = []
    for sp in resolve_colab_cli_site_packages(colab_bin):
        sp_str = str(sp)
        if sp_str not in sys.path:
            sys.path.append(sp_str)
            added.append(sp)
    return added


def _abort_requests_session(req_sess: Any) -> None:
    """Close a `requests.Session` and best-effort abort any active underlying sockets."""
    try:
        adapters = getattr(req_sess, "adapters", None) or {}
        for adapter in list(adapters.values()):
            pm = getattr(adapter, "poolmanager", None)
            pools = getattr(pm, "pools", None)
            if pools is None:
                continue
            try:
                pool_objs = list(pools.values())
            except Exception:
                pool_objs = []
            for pool in pool_objs:
                q = getattr(pool, "pool", None)
                queue_items = getattr(q, "queue", None)
                if queue_items is not None:
                    for conn in list(queue_items):
                        sock = getattr(conn, "sock", None)
                        if sock is not None:
                            try:
                                sock.shutdown(socket.SHUT_RDWR)
                            except Exception:
                                pass
                            try:
                                sock.close()
                            except Exception:
                                pass
    except Exception:
        pass
    try:
        req_sess.close()
    except Exception:
        pass


class LiveColabAsyncBackend:
    """In-process Colab HTTP allocation & control client sharing ONE refreshed ADC token."""

    def __init__(
        self,
        *,
        colab_bin: str = DEFAULT_COLAB_BIN,
        auth: str = DEFAULT_AUTH_MODE,
        cred_refresh_margin_sec: float = DEFAULT_CRED_REFRESH_MARGIN_SEC,
        connect_timeout_sec: float = 10.0,
        read_timeout_sec: float = 45.0,
    ) -> None:
        ensure_colab_cli_importable(colab_bin)
        import requests as _requests
        from google.auth.transport.requests import (
            AuthorizedSession as _AuthorizedSession,
            Request as _GoogleAuthRequest,
        )
        from colab_cli.auth import (
            AuthProvider as _AuthProvider,
            _get_adc_credentials,
            _get_google_auth_credentials,
        )
        from colab_cli.client import (
            ACCEPT_JSON_HEADER,
            COLAB_CLIENT_AGENT_HEADER,
            COLAB_XSRF_TOKEN_HEADER,
            Client as _ColabClient,
            Prod as _Prod,
            TUN_ENDPOINT,
            XSSI_PREFIX,
            uuid_to_web_safe_base64,
        )
        from colab_cli.state import SessionState as _SessionState, StateStore as _StateStore

        self._requests = _requests
        self._GoogleAuthRequest = _GoogleAuthRequest
        self._ColabClient = _ColabClient
        self._Prod = _Prod
        self._SessionState = _SessionState
        self._StateStore = _StateStore
        self._accept_header = ACCEPT_JSON_HEADER
        self._agent_header = COLAB_CLIENT_AGENT_HEADER
        self._xsrf_header = COLAB_XSRF_TOKEN_HEADER
        self._tun_endpoint = TUN_ENDPOINT
        self._xssi_prefix = XSSI_PREFIX
        self._uuid_to_b64 = uuid_to_web_safe_base64

        self._env = _Prod()
        self._auth_mode = auth.lower().strip()
        self._cred_refresh_margin_sec = float(cred_refresh_margin_sec)
        self._timeout = (float(connect_timeout_sec), float(read_timeout_sec))

        self._cred_lock = threading.Lock()
        self._control_lock = threading.Lock()
        self._sessions_lock = threading.Lock()
        self._active_sessions: set[Any] = set()
        self._active_sockets: set[Any] = set()

        if self._auth_mode == _AuthProvider.ADC.value:
            self._creds = _get_adc_credentials()
        else:
            oauth_cfg = os.path.expanduser("~/.colab-cli-oauth-config.json")
            self._creds = _get_google_auth_credentials(oauth_cfg)

        self._control_session = _AuthorizedSession(self._creds)
        self._control_client = _ColabClient(self._env, self._control_session)
        self._store = _StateStore()

    def _seconds_until_expiry(self) -> float:
        expiry = getattr(self._creds, "expiry", None)
        if expiry is None:
            return 0.0
        if expiry.tzinfo is None:
            now = datetime.now(timezone.utc).replace(tzinfo=None)
        else:
            now = datetime.now(timezone.utc)
        return (expiry - now).total_seconds()

    def _get_valid_access_token(self, *, force_refresh: bool = False) -> str:
        with self._cred_lock:
            token = getattr(self._creds, "token", None)
            valid = bool(getattr(self._creds, "valid", False))
            remaining = self._seconds_until_expiry()
            if (
                force_refresh
                or not token
                or not valid
                or remaining < self._cred_refresh_margin_sec
            ):
                self._creds.refresh(self._GoogleAuthRequest())
                token = getattr(self._creds, "token", None)
            if not token:
                raise RuntimeError("ADC credential refresh produced empty access token")
            return str(token)

    def _build_assign_url_and_params(
        self, target: PollTarget
    ) -> tuple[str, dict[str, str]]:
        nbh = self._uuid_to_b64(uuid.uuid4())
        url = f"{self._env.domain.rstrip('/')}{self._tun_endpoint}/assign"
        params: dict[str, str] = {
            "nbh": nbh,
            "variant": "GPU",
            "accelerator": target.gpu,
            "authuser": "0",
        }
        if target.high_mem:
            params["shape"] = "hm"
        return url, params

    def _strip_xssi(self, raw_text: str) -> str:
        if raw_text.startswith(self._xssi_prefix):
            return raw_text[len(self._xssi_prefix) :]
        return raw_text

    def _parse_assignment_dict(
        self, data: Mapping[str, Any], target: PollTarget
    ) -> AllocatedAssignment:
        proxy = data.get("runtimeProxyInfo") or {}
        token = str(proxy.get("token") or "")
        url = str(proxy.get("url") or "")
        expires_in = int(proxy.get("tokenExpiresInSeconds") or 3600)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
        return AllocatedAssignment(
            endpoint=str(data["endpoint"]),
            token=token,
            url=url,
            token_expires_at=expires_at,
            variant="GPU",
            accelerator=str(data.get("accelerator") or target.gpu),
            machine_shape="HIGH_RAM" if target.high_mem else "STANDARD",
        )

    def _new_tracked_session(self, access_token: str) -> tuple[Any, set[Any]]:
        req_sess = self._requests.Session()
        sock_set: set[Any] = set()
        sessions_lock = self._sessions_lock
        active_sockets = self._active_sockets
        base_adapter_cls = self._requests.adapters.HTTPAdapter

        class _AbortableHTTPAdapter(base_adapter_cls):
            def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
                super().init_poolmanager(*args, **kwargs)
                self.poolmanager.pool_classes_by_scheme = dict(
                    self.poolmanager.pool_classes_by_scheme
                )
                orig_http = self.poolmanager.pool_classes_by_scheme["http"]
                orig_https = self.poolmanager.pool_classes_by_scheme["https"]

                class _TrackedHTTPConn(orig_http.ConnectionCls):
                    def connect(self_conn: Any) -> None:
                        super().connect()
                        if self_conn.sock is not None:
                            with sessions_lock:
                                sock_set.add(self_conn.sock)
                                active_sockets.add(self_conn.sock)

                class _TrackedHTTPSConn(orig_https.ConnectionCls):
                    def connect(self_conn: Any) -> None:
                        super().connect()
                        if self_conn.sock is not None:
                            with sessions_lock:
                                sock_set.add(self_conn.sock)
                                active_sockets.add(self_conn.sock)

                class _HTTPPool(orig_http):
                    ConnectionCls = _TrackedHTTPConn

                class _HTTPSPool(orig_https):
                    ConnectionCls = _TrackedHTTPSConn

                self.poolmanager.pool_classes_by_scheme["http"] = _HTTPPool
                self.poolmanager.pool_classes_by_scheme["https"] = _HTTPSPool

        adapter = _AbortableHTTPAdapter(pool_connections=1, pool_maxsize=1)
        req_sess.mount("http://", adapter)
        req_sess.mount("https://", adapter)
        req_sess.headers.update(
            {
                "Authorization": f"Bearer {access_token}",
                self._accept_header["key"]: self._accept_header["value"],
                self._agent_header["key"]: self._agent_header["value"],
            }
        )
        return req_sess, sock_set

    def attempt_assign(
        self,
        target: PollTarget,
        cancel_event: threading.Event,
    ) -> PollAttemptOutcome:
        if cancel_event.is_set():
            return PollAttemptOutcome(status="cancelled")
        try:
            access_token = self._get_valid_access_token()
        except Exception as exc:
            return PollAttemptOutcome(
                status="error",
                error=f"credential refresh failed ({type(exc).__name__})",
            )

        req_sess, sock_set = self._new_tracked_session(access_token)
        with self._sessions_lock:
            if cancel_event.is_set():
                req_sess.close()
                return PollAttemptOutcome(status="cancelled")
            self._active_sessions.add(req_sess)

        try:
            url, params = self._build_assign_url_and_params(target)
            get_resp = req_sess.get(url, params=params, timeout=self._timeout)
            if cancel_event.is_set():
                return PollAttemptOutcome(status="cancelled")
            if get_resp.status_code in (401, 403):
                try:
                    self._get_valid_access_token(force_refresh=True)
                except Exception:
                    pass
                return PollAttemptOutcome(
                    status="error",
                    http_status=get_resp.status_code,
                    error=f"GET /tun/m/assign returned HTTP {get_resp.status_code}",
                )
            if get_resp.status_code == 412:
                return PollAttemptOutcome(
                    status="too_many_412",
                    http_status=412,
                    error=f"GET /tun/m/assign returned HTTP 412 ({target.name})",
                )
            if get_resp.status_code == 429:
                return PollAttemptOutcome(
                    status="rate_limited_429",
                    http_status=429,
                    error=f"GET /tun/m/assign returned HTTP 429 ({target.name})",
                )
            if get_resp.status_code in (502, 503, 504):
                return PollAttemptOutcome(
                    status="retryable_503",
                    http_status=get_resp.status_code,
                    error=f"Backend returned HTTP {get_resp.status_code} on GET assign ({target.name})",
                )
            if not get_resp.ok:
                return PollAttemptOutcome(
                    status="error",
                    http_status=get_resp.status_code,
                    error=f"GET /tun/m/assign failed: HTTP {get_resp.status_code}",
                )

            get_body = json.loads(self._strip_xssi(get_resp.text))
            if "endpoint" in get_body and "runtimeProxyInfo" in get_body:
                return PollAttemptOutcome(
                    status="allocated",
                    assignment=self._parse_assignment_dict(get_body, target),
                    http_status=200,
                )
            xsrf_token = str(get_body.get("token") or "")
            if not xsrf_token:
                return PollAttemptOutcome(
                    status="error",
                    error="Missing XSRF token in GET /tun/m/assign response",
                )

            if cancel_event.is_set():
                return PollAttemptOutcome(status="cancelled")

            post_resp = req_sess.post(
                url,
                params=params,
                headers={self._xsrf_header["key"]: xsrf_token},
                data=b"{}",
                timeout=self._timeout,
            )
            if post_resp.ok:
                post_body = json.loads(self._strip_xssi(post_resp.text))
                return PollAttemptOutcome(
                    status="allocated",
                    assignment=self._parse_assignment_dict(post_body, target),
                    http_status=post_resp.status_code,
                )
            if cancel_event.is_set():
                return PollAttemptOutcome(status="cancelled")
            if post_resp.status_code == 412:
                return PollAttemptOutcome(
                    status="too_many_412",
                    http_status=412,
                    error=f"Backend returned HTTP 412 while allocating {target.name}",
                )
            if post_resp.status_code == 429:
                return PollAttemptOutcome(
                    status="rate_limited_429",
                    http_status=429,
                    error=f"Backend returned HTTP 429 while allocating {target.name}",
                )
            if post_resp.status_code in (502, 503, 504):
                return PollAttemptOutcome(
                    status="retryable_503",
                    http_status=post_resp.status_code,
                    error=f"Backend returned HTTP {post_resp.status_code} while allocating {target.name}",
                )
            if post_resp.status_code in (401, 403):
                try:
                    self._get_valid_access_token(force_refresh=True)
                except Exception:
                    pass
            return PollAttemptOutcome(
                status="error",
                http_status=post_resp.status_code,
                error=f"POST /tun/m/assign failed ({target.name}): HTTP {post_resp.status_code}",
            )
        except Exception as exc:
            if cancel_event.is_set():
                return PollAttemptOutcome(status="cancelled")
            return PollAttemptOutcome(
                status="error",
                error=f"{type(exc).__name__} while allocating {target.name}",
            )
        finally:
            with self._sessions_lock:
                self._active_sessions.discard(req_sess)
                for sk in sock_set:
                    self._active_sockets.discard(sk)
            try:
                req_sess.close()
            except Exception:
                pass

    def cancel_all_inflight(self) -> int:
        with self._sessions_lock:
            sessions_snapshot = list(self._active_sessions)
            sockets_snapshot = list(self._active_sockets)
            self._active_sessions.clear()
            self._active_sockets.clear()
        for sk in sockets_snapshot:
            try:
                sk.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sk.close()
            except Exception:
                pass
        for req_sess in sessions_snapshot:
            _abort_requests_session(req_sess)
        return len(sessions_snapshot)

    def list_assignments(self) -> list[AllocatedAssignment]:
        with self._control_lock:
            self._get_valid_access_token()
            raw_list = self._control_client.list_assignments()
            result: list[AllocatedAssignment] = []
            for item in raw_list:
                proxy = item.runtime_proxy_info
                variant_val = getattr(item.variant, "name", str(item.variant))
                accel_val = getattr(item.accelerator, "value", str(item.accelerator))
                shape_val = getattr(item.machine_shape, "name", str(item.machine_shape))
                result.append(
                    AllocatedAssignment(
                        endpoint=str(item.endpoint),
                        token=str(proxy.token),
                        url=str(proxy.url),
                        token_expires_at=proxy.expires_at(),
                        variant=str(variant_val),
                        accelerator=str(accel_val),
                        machine_shape=str(shape_val),
                    )
                )
            return result

    def unassign(self, endpoint: str) -> None:
        with self._control_lock:
            self._get_valid_access_token()
            self._control_client.unassign(endpoint)

    def save_session(self, name: str, assignment: AllocatedAssignment) -> None:
        with self._control_lock:
            sess_state = self._SessionState(
                name=name,
                token=assignment.token,
                url=assignment.url,
                endpoint=assignment.endpoint,
                token_expires_at=assignment.token_expires_at,
                variant=assignment.variant,
                accelerator=assignment.accelerator,
                machine_shape=assignment.machine_shape,
            )
            self._store.add(sess_state)

    def remove_session(self, name: str) -> None:
        with self._control_lock:
            self._store.remove(name)


def load_hf_token_silently(token_file: str | Path | None = None) -> str | None:
    """Read HF token from `HF_TOKEN` env var or token file without printing it."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    candidate = (
        Path(token_file).expanduser()
        if token_file is not None
        else Path.home() / ".cache" / "huggingface" / "token"
    )
    try:
        if candidate.is_file():
            tok = candidate.read_text(encoding="utf-8").strip()
            return tok or None
    except OSError:
        return None
    return None


def _source_to_lines(source: str) -> list[str]:
    """Convert a Python source string into nbformat v4 cell source lines."""
    normalized = source.strip("\n") + "\n"
    return normalized.splitlines(keepends=True)


def _slugify_cell_id(index: int, title: str) -> str:
    """Create a deterministic nbformat v4.5-valid cell id (`[A-Za-z0-9-_]+`, <=64 chars)."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title.lower()).strip("-")
    slug = slug[:48] or "cell"
    return f"cell-{index:02d}-{slug}"


def make_notebook(cells: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Build a valid nbformat v4.5 Jupyter notebook JSON dict from `(title, code)` pairs."""
    nb_cells: list[dict[str, Any]] = []
    for idx, (title, body) in enumerate(cells, start=1):
        clean_body = body.lstrip("\n")
        if not clean_body.startswith("# @title "):
            full_source = f"# @title {title}\n{clean_body}"
        else:
            full_source = clean_body
        nb_cells.append(
            {
                "id": _slugify_cell_id(idx, title),
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _source_to_lines(full_source),
            }
        )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "cells": nb_cells,
    }


def write_notebook(notebook: Mapping[str, Any], path: str | Path) -> Path:
    """Serialize a notebook dictionary to a `.ipynb` file."""
    out_path = Path(path)
    if out_path.suffix.lower() != ".ipynb":
        raise ValueError(f"Notebook output path must end with .ipynb: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    return out_path


def build_verify_and_setup_notebook(
    *,
    min_vram_gib: float = DEFAULT_MIN_VRAM_GIB,
    repo_url: str = DEFAULT_PUBLIC_REPO_URL,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    git_branch: str = DEFAULT_GIT_BRANCH,
    pip_packages: Sequence[str] = REQUIRED_PIP_PACKAGES,
) -> dict[str, Any]:
    """Build `01_verify_and_setup_env.ipynb` (Cell 1: >=75 GiB GPU & disk; Cell 2: pip & repo)."""
    cell1 = f"""
import json
import os
import shutil
import sys
import torch

MIN_VRAM_GIB = {float(min_vram_gib)!r}

def _system_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 ** 2)
    except OSError:
        pass
    return 0.0

os.makedirs("/content", exist_ok=True)
disk = shutil.disk_usage("/content")
free_disk_gib = disk.free / (1024.0 ** 3)
total_disk_gib = disk.total / (1024.0 ** 3)
ram_gib = _system_ram_gib()

if not torch.cuda.is_available():
    payload = {{
        "ok": False,
        "reason": "cuda_unavailable",
        "gpu_name": "NONE",
        "vram_gib": 0.0,
        "min_vram_gib": MIN_VRAM_GIB,
        "free_disk_gib": round(free_disk_gib, 3),
        "total_disk_gib": round(total_disk_gib, 3),
        "ram_gib": round(ram_gib, 2),
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
    }}
    print("[GPU_CHECK_JSON]", json.dumps(payload, sort_keys=True), flush=True)
    sys.exit({LOW_VRAM_EXIT_CODE})

gpu_name = torch.cuda.get_device_name(0)
props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / (1024.0 ** 3)
ok = vram_gib >= MIN_VRAM_GIB
payload = {{
    "ok": ok,
    "reason": "ok" if ok else "vram_below_minimum",
    "gpu_name": gpu_name,
    "vram_gib": round(vram_gib, 3),
    "min_vram_gib": MIN_VRAM_GIB,
    "free_disk_gib": round(free_disk_gib, 3),
    "total_disk_gib": round(total_disk_gib, 3),
    "ram_gib": round(ram_gib, 2),
    "torch_version": torch.__version__,
    "cuda_version": str(torch.version.cuda),
    "compute_capability": f"{{props.major}}.{{props.minor}}",
}}
print("[GPU_CHECK_JSON]", json.dumps(payload, sort_keys=True), flush=True)
if not ok:
    print(
        f"[GPU_CHECK] Rejecting GPU '{{gpu_name}}' with {{vram_gib:.2f}} GiB VRAM "
        f"(< {{MIN_VRAM_GIB:.1f}} GiB required).",
        flush=True,
    )
    sys.exit({LOW_VRAM_EXIT_CODE})
print(
    f"[GPU_CHECK] Verified GPU '{{gpu_name}}' ({{vram_gib:.2f}} GiB VRAM, "
    f"RAM={{ram_gib:.1f}} GiB, free_disk={{free_disk_gib:.2f}} GiB).",
    flush=True,
)
"""

    cell2 = f"""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PIP_PACKAGES = {list(pip_packages)!r}
REPO_URL = {repo_url!r}
REMOTE_REPO_DIR = Path({remote_repo_dir!r})
GIT_BRANCH = {git_branch!r}

print("[ENV_SETUP] Installing required Python packages...", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", *PIP_PACKAGES],
    check=True,
)
if importlib.util.find_spec("flashinfer") is None:
    print("[ENV_SETUP] Best-effort installing flashinfer-python (without upgrading torch)...", flush=True)
    fi_res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "flashinfer-python"],
        capture_output=True,
        text=True,
        check=False,
    )
    if fi_res.returncode != 0:
        print(
            "[ENV_SETUP] flashinfer-python optional install skipped "
            f"(rc={{fi_res.returncode}}); will guard optional flashinfer imports.",
            flush=True,
        )
importlib.invalidate_caches()

import transformers
import transformers.models.muse_glimmer as muse_glimmer_mod

print(
    f"[ENV_SETUP] transformers={{transformers.__version__}} "
    f"muse_glimmer={{muse_glimmer_mod.__file__}}",
    flush=True,
)

if (REMOTE_REPO_DIR / ".git").is_dir():
    print(f"[ENV_SETUP] Updating existing repo at {{REMOTE_REPO_DIR}}...", flush=True)
    subprocess.run(["git", "-C", str(REMOTE_REPO_DIR), "checkout", "--", "."], check=True)
    subprocess.run(["git", "-C", str(REMOTE_REPO_DIR), "fetch", "origin"], check=True)
    subprocess.run(["git", "-C", str(REMOTE_REPO_DIR), "checkout", GIT_BRANCH], check=True)
    subprocess.run(
        ["git", "-C", str(REMOTE_REPO_DIR), "pull", "--ff-only", "origin", GIT_BRANCH],
        check=True,
    )
else:
    if REMOTE_REPO_DIR.exists():
        shutil.rmtree(REMOTE_REPO_DIR)
    REMOTE_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ENV_SETUP] Cloning {{REPO_URL}} -> {{REMOTE_REPO_DIR}}...", flush=True)
    subprocess.run(
        ["git", "clone", "--branch", GIT_BRANCH, REPO_URL, str(REMOTE_REPO_DIR)],
        check=True,
    )

alias_link = Path("/content/muse-sparse")
if REMOTE_REPO_DIR != alias_link and (not alias_link.exists() or alias_link.is_symlink()):
    try:
        if alias_link.is_symlink():
            alias_link.unlink()
        alias_link.symlink_to(REMOTE_REPO_DIR)
    except OSError:
        pass

repo_commit = subprocess.check_output(
    ["git", "-C", str(REMOTE_REPO_DIR), "rev-parse", "--short", "HEAD"],
    text=True,
).strip()

router_path = REMOTE_REPO_DIR / "weights" / "hnsar_stage3_routers_bf16.safetensors"
manifest_path = REMOTE_REPO_DIR / "weights" / "router_manifest.json"
if not router_path.is_file() or not manifest_path.is_file():
    raise FileNotFoundError(
        f"Expected bundled router files missing under {{REMOTE_REPO_DIR / 'weights'}}"
    )
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
actual_sha = hashlib.sha256(router_path.read_bytes()).hexdigest()
if actual_sha != manifest.get("sha256"):
    raise RuntimeError(
        f"Router safetensors SHA-256 mismatch: expected {{manifest.get('sha256')}}, got {{actual_sha}}"
    )

vllm_available = importlib.util.find_spec("vllm") is not None
flashinfer_available = importlib.util.find_spec("flashinfer") is not None
patched_files: list[str] = []

if not vllm_available:
    nvfp4_linear_path = REMOTE_REPO_DIR / "src" / "muse_sparse" / "runtime" / "nvfp4_linear.py"
    if nvfp4_linear_path.is_file():
        src_txt = nvfp4_linear_path.read_text(encoding="utf-8")
        vllm_block = (
            "from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig\\n"
            "from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel\\n"
            "from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel\\n"
            "from vllm.model_executor.layers.quantization.utils.marlin_utils import (\\n"
            "    marlin_make_workspace_new,\\n"
            ")"
        )
        guarded_vllm_block = (
            "try:\\n"
            "    from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig\\n"
            "    from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel\\n"
            "    from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel\\n"
            "    from vllm.model_executor.layers.quantization.utils.marlin_utils import (\\n"
            "        marlin_make_workspace_new,\\n"
            "    )\\n"
            "except ImportError:\\n"
            "    NvFp4LinearLayerConfig = None  # type: ignore[assignment,misc]\\n"
            "    CutlassNvFp4LinearKernel = None  # type: ignore[assignment,misc]\\n"
            "    MarlinNvFp4LinearKernel = None  # type: ignore[assignment,misc]\\n"
            "    marlin_make_workspace_new = None  # type: ignore[assignment]"
        )
        if vllm_block in src_txt and "except ImportError:" not in src_txt:
            nvfp4_linear_path.write_text(
                src_txt.replace(vllm_block, guarded_vllm_block, 1),
                encoding="utf-8",
            )
            patched_files.append("src/muse_sparse/runtime/nvfp4_linear.py")

if not flashinfer_available:
    for rel_fi in (
        "src/muse_sparse/kv_cache/hierarchical_paged_kv.py",
        "src/muse_sparse/attention/hnsar_attention.py",
        "src/muse_sparse/attention/baseline_quest_xattention.py",
    ):
        fi_path = REMOTE_REPO_DIR / rel_fi
        if fi_path.is_file():
            fi_txt = fi_path.read_text(encoding="utf-8")
            if "\\nimport flashinfer\\n" in fi_txt:
                fi_path.write_text(
                    fi_txt.replace(
                        "\\nimport flashinfer\\n",
                        "\\ntry:\\n    import flashinfer\\nexcept ImportError:\\n    flashinfer = None  # type: ignore[assignment]\\n",
                        1,
                    ),
                    encoding="utf-8",
                )
                patched_files.append(rel_fi)

if patched_files:
    print(f"[ENV_SETUP] Applied Colab optional-dependency import guards: {{patched_files}}", flush=True)

src_dir = str(REMOTE_REPO_DIR / "src")
probe_env = dict(os.environ)
probe_env["PYTHONPATH"] = src_dir + (
    os.pathsep + probe_env["PYTHONPATH"] if probe_env.get("PYTHONPATH") else ""
)
probe_code = (
    "import importlib, importlib.util, json; "
    "import muse_sparse; "
    "out = {{'muse_sparse': muse_sparse.__file__, 'bf16_lora': None, 'joint_train': None}}; "
    "bf16_spec = importlib.util.find_spec('muse_sparse.runtime.bf16_lora_model'); "
    "out['bf16_lora'] = importlib.import_module('muse_sparse.runtime.bf16_lora_model').__file__ if bf16_spec else None; "
    "jt_spec = importlib.util.find_spec('muse_sparse.replay.train_bf16_lora_hnsar_joint'); "
    "out['joint_train'] = importlib.import_module('muse_sparse.replay.train_bf16_lora_hnsar_joint').__file__ if jt_spec else None; "
    "print(json.dumps(out))"
)
probe_res = subprocess.run(
    [sys.executable, "-c", probe_code],
    env=probe_env,
    capture_output=True,
    text=True,
    check=False,
)
if probe_res.returncode != 0:
    print("[ENV_SETUP_PROBE_STDOUT]", probe_res.stdout, flush=True)
    print("[ENV_SETUP_PROBE_STDERR]", probe_res.stderr, flush=True)
    raise RuntimeError(
        f"muse_sparse import probe failed (rc={{probe_res.returncode}}): "
        + probe_res.stderr.strip().splitlines()[-1]
        if probe_res.stderr.strip()
        else f"muse_sparse import probe failed (rc={{probe_res.returncode}})"
    )
probe_info = json.loads(probe_res.stdout.strip().splitlines()[-1])
muse_sparse_file = probe_info["muse_sparse"]

disk = shutil.disk_usage("/content")
payload = {{
    "ok": True,
    "transformers_version": transformers.__version__,
    "muse_glimmer_imported": True,
    "repo_dir": str(REMOTE_REPO_DIR),
    "repo_commit": repo_commit,
    "muse_sparse_file": muse_sparse_file,
    "bf16_lora_imported": bool(probe_info.get("bf16_lora")),
    "joint_train_imported": bool(probe_info.get("joint_train")),
    "vllm_available": vllm_available,
    "flashinfer_available": flashinfer_available,
    "colab_compat_patched_files": patched_files,
    "router_weights_ok": True,
    "router_size_bytes": router_path.stat().st_size,
    "free_disk_gib": round(disk.free / (1024.0 ** 3), 3),
}}
print("[ENV_SETUP_JSON]", json.dumps(payload, sort_keys=True), flush=True)
"""

    return make_notebook(
        [
            (f"Verify >={int(min_vram_gib)} GiB GPU & Disk", cell1),
            ("Install Training Environment & Clone Public Repo", cell2),
        ]
    )


def build_download_weights_notebook(
    *,
    hf_repo_id: str = DEFAULT_HF_REPO_ID,
    remote_model_dir: str = DEFAULT_REMOTE_MODEL_DIR,
    full_disk_threshold_gib: float = DEFAULT_FULL_DISK_THRESHOLD_GIB,
    text_disk_threshold_gib: float = DEFAULT_TEXT_DISK_THRESHOLD_GIB,
    progress_interval_sec: float = DEFAULT_PROGRESS_INTERVAL_SEC,
    fallback_total_gib: float = DEFAULT_FALLBACK_TOTAL_GIB,
) -> dict[str, Any]:
    """Build `02_download_weights.ipynb` (Cell 1: snapshot download + live MB/s; Cell 2: verify shards)."""
    cell1 = f"""
import fnmatch
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

HF_REPO_ID = {hf_repo_id!r}
MODEL_DIR = Path({remote_model_dir!r})
FULL_DISK_THRESHOLD_GIB = {float(full_disk_threshold_gib)!r}
TEXT_DISK_THRESHOLD_GIB = {float(text_disk_threshold_gib)!r}
PROGRESS_INTERVAL_SEC = {float(progress_interval_sec)!r}
FALLBACK_TOTAL_GIB = {float(fallback_total_gib)!r}

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
hf_token = os.environ.get("HF_TOKEN") or None
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _dir_size_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                st = os.lstat(fpath)
                if os.path.isfile(fpath) and not os.path.islink(fpath):
                    total += st.st_size
            except OSError:
                continue
    return total


def _matches_patterns(
    filename: str,
    allow_patterns: list[str] | None,
    ignore_patterns: list[str] | None,
) -> bool:
    if allow_patterns is not None:
        if not any(fnmatch.fnmatch(filename, pat) for pat in allow_patterns):
            return False
    if ignore_patterns is not None:
        if any(fnmatch.fnmatch(filename, pat) for pat in ignore_patterns):
            return False
    return True


existing_bytes = _dir_size_bytes(MODEL_DIR)
disk = shutil.disk_usage("/content")
free_disk_gib = disk.free / (1024.0 ** 3)
effective_free_gib = free_disk_gib + (existing_bytes / (1024.0 ** 3))

ignore_patterns = ["*.gguf", "*.pte"]
allow_patterns: list[str] | None = None

if effective_free_gib >= FULL_DISK_THRESHOLD_GIB:
    download_mode = "full"
elif effective_free_gib >= TEXT_DISK_THRESHOLD_GIB:
    download_mode = "text_backbone"
    index_local = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename="model.safetensors.index.json",
            local_dir=str(MODEL_DIR),
            token=hf_token,
        )
    )
    index_data = json.loads(index_local.read_text(encoding="utf-8"))
    weight_map = index_data.get("weight_map", {{}})
    text_shards = sorted(
        {{
            shard
            for key, shard in weight_map.items()
            if key.startswith("model.language_model.")
            or key.startswith("lm_head.")
            or key.startswith("language_model.")
        }}
    )
    if not text_shards:
        text_shards = sorted(set(weight_map.values()))
    allow_patterns = [
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer*",
        "chat_template*",
        "*.json",
        "*.py",
        "*.txt",
        *text_shards,
    ]
else:
    print(
        f"[HF_DL_ERROR] Insufficient free disk on /content: {{free_disk_gib:.2f}} GiB "
        f"(effective {{effective_free_gib:.2f}} GiB < {{TEXT_DISK_THRESHOLD_GIB:.1f}} GiB).",
        flush=True,
    )
    sys.exit({INSUFFICIENT_DISK_EXIT_CODE})

total_bytes = 0
try:
    info = HfApi(token=hf_token).repo_info(repo_id=HF_REPO_ID, files_metadata=True)
    for sib in getattr(info, "siblings", []) or []:
        rfilename = getattr(sib, "rfilename", "")
        size = getattr(sib, "size", None) or 0
        if rfilename and _matches_patterns(rfilename, allow_patterns, ignore_patterns):
            total_bytes += int(size)
except Exception as exc:
    print(f"[HF_DL] Warning: could not query exact repo size ({{type(exc).__name__}}).", flush=True)

if total_bytes <= 0:
    total_bytes = int(FALLBACK_TOTAL_GIB * (1024.0 ** 3))
total_gib = total_bytes / (1024.0 ** 3)

start_payload = {{
    "download_mode": download_mode,
    "repo_id": HF_REPO_ID,
    "model_dir": str(MODEL_DIR),
    "free_disk_gib": round(free_disk_gib, 3),
    "effective_free_gib": round(effective_free_gib, 3),
    "total_gib": round(total_gib, 3),
    "hf_transfer_enabled": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1",
    "has_auth_token": bool(hf_token),
}}
print("[HF_DL_START_JSON]", json.dumps(start_payload, sort_keys=True), flush=True)

stop_event = threading.Event()
start_ts = time.monotonic()
start_bytes = _dir_size_bytes(MODEL_DIR)


def _monitor_loop() -> None:
    prev_bytes = start_bytes
    prev_ts = start_ts
    ema_bps = 0.0
    while not stop_event.wait(PROGRESS_INTERVAL_SEC):
        now = time.monotonic()
        cur_bytes = _dir_size_bytes(MODEL_DIR)
        dt = max(now - prev_ts, 1e-6)
        elapsed = max(now - start_ts, 1e-6)
        inst_bps = max(0.0, float(cur_bytes - prev_bytes)) / dt
        avg_bps = max(0.0, float(cur_bytes - start_bytes)) / elapsed
        if inst_bps > 0.0:
            ema_bps = inst_bps if ema_bps <= 0.0 else (0.5 * inst_bps + 0.5 * ema_bps)
        effective_bps = inst_bps if inst_bps > 0.0 else (ema_bps if ema_bps > 0.0 else avg_bps)
        speed_mbs = effective_bps / 1e6
        rem_bytes = max(0.0, float(total_bytes - cur_bytes))
        eta_s = (rem_bytes / effective_bps) if effective_bps > 1.0 else -1.0
        cur_gib = cur_bytes / (1024.0 ** 3)
        print(
            f"[HF_DL] gib={{cur_gib:.2f}}/{{total_gib:.2f}} "
            f"speed_mbs={{speed_mbs:.1f}} eta_s={{eta_s:.0f}} elapsed_s={{elapsed:.0f}}",
            flush=True,
        )
        prev_bytes = cur_bytes
        prev_ts = now


monitor = threading.Thread(target=_monitor_loop, daemon=True)
monitor.start()
try:
    try:
        snapshot_download(
            repo_id=HF_REPO_ID,
            local_dir=str(MODEL_DIR),
            token=hf_token,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            max_workers=8,
        )
    except Exception as exc:
        if (
            os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
            and "hf_transfer" in str(exc).lower()
        ):
            print(
                "[HF_DL] hf_transfer error encountered; retrying with standard hub downloader...",
                flush=True,
            )
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            snapshot_download(
                repo_id=HF_REPO_ID,
                local_dir=str(MODEL_DIR),
                token=hf_token,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                max_workers=8,
            )
        else:
            raise
finally:
    stop_event.set()
    monitor.join(timeout=2.0)

elapsed = max(time.monotonic() - start_ts, 1e-6)
final_bytes = _dir_size_bytes(MODEL_DIR)
final_gib = final_bytes / (1024.0 ** 3)
avg_mbs = max(0.0, float(final_bytes - start_bytes)) / (elapsed * 1e6)
print(
    f"[HF_DL] gib={{final_gib:.2f}}/{{total_gib:.2f}} "
    f"speed_mbs={{avg_mbs:.1f}} eta_s=0 elapsed_s={{elapsed:.0f}}",
    flush=True,
)
"""

    cell2 = f"""
import json
from pathlib import Path
import shutil
import sys

from safetensors import safe_open

MODEL_DIR = Path({remote_model_dir!r})
REQUIRED_META = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
]

missing_meta = [name for name in REQUIRED_META if not (MODEL_DIR / name).is_file()]
if missing_meta:
    print(f"[WEIGHTS_VERIFY] Missing required metadata files: {{missing_meta}}", flush=True)
    sys.exit({SHARD_VERIFY_EXIT_CODE})

index_data = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
weight_map = index_data.get("weight_map", {{}})
if not weight_map:
    print("[WEIGHTS_VERIFY] Empty weight_map in model.safetensors.index.json", flush=True)
    sys.exit({SHARD_VERIFY_EXIT_CODE})

expected_shards = sorted(
    {{
        shard
        for key, shard in weight_map.items()
        if key.startswith("model.language_model.")
        or key.startswith("lm_head.")
        or key.startswith("language_model.")
    }}
)
if not expected_shards:
    expected_shards = sorted(set(weight_map.values()))

verified_shards = 0
total_shard_bytes = 0
tensor_count = 0
missing_or_corrupt: list[str] = []

for shard_name in expected_shards:
    shard_path = MODEL_DIR / shard_name
    if not shard_path.is_file() or shard_path.stat().st_size == 0:
        missing_or_corrupt.append(f"{{shard_name}}:missing_or_empty")
        continue
    try:
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            if not keys:
                missing_or_corrupt.append(f"{{shard_name}}:no_tensors")
                continue
            _shape = sf.get_slice(keys[0]).get_shape()
            tensor_count += len(keys)
        total_shard_bytes += shard_path.stat().st_size
        verified_shards += 1
    except Exception as exc:
        missing_or_corrupt.append(f"{{shard_name}}:{{type(exc).__name__}}")

disk = shutil.disk_usage("/content")
ok = (verified_shards == len(expected_shards)) and not missing_or_corrupt
payload = {{
    "ok": ok,
    "model_dir": str(MODEL_DIR),
    "verified_shards": verified_shards,
    "expected_shards": len(expected_shards),
    "total_tensors": tensor_count,
    "total_shard_gib": round(total_shard_bytes / (1024.0 ** 3), 3),
    "free_disk_gib": round(disk.free / (1024.0 ** 3), 3),
    "errors": missing_or_corrupt,
}}
print("[WEIGHTS_VERIFY_JSON]", json.dumps(payload, sort_keys=True), flush=True)
if not ok:
    sys.exit({SHARD_VERIFY_EXIT_CODE})
"""

    return make_notebook(
        [
            ("Download Meta Muse-Glimmer-1.5-30B BF16 Weights with Live MB/s Telemetry", cell1),
            ("Verify BF16 Model Index & Safetensors Shards", cell2),
        ]
    )


def build_keepalive_notebook(
    *,
    cycles: int = DEFAULT_KEEPALIVE_CYCLES,
    interval_sec: float = DEFAULT_KEEPALIVE_INTERVAL_SEC,
    remote_model_dir: str = DEFAULT_REMOTE_MODEL_DIR,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
) -> dict[str, Any]:
    """Build `03_keepalive.ipynb` (3-min GPU TensorCore heartbeat to keep kernel BUSY)."""
    cell1 = f"""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time
import torch

CYCLES = {int(cycles)!r}
INTERVAL_SEC = {float(interval_sec)!r}
MODEL_DIR = Path({remote_model_dir!r})
REPO_DIR = Path({remote_repo_dir!r})

if not torch.cuda.is_available():
    print("[KEEPALIVE] ERROR: CUDA unavailable during keep-alive.", flush=True)
    sys.exit(1)

gpu_name = torch.cuda.get_device_name(0)
a = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
b = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)

for beat in range(1, CYCLES + 1):
    with torch.no_grad():
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        _val = float(c[0, 0].item())
    free_disk_gib = shutil.disk_usage("/content").free / (1024.0 ** 3)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(
        f"[KEEPALIVE] beat={{beat}}/{{CYCLES}} gpu={{gpu_name}} "
        f"free_disk_gib={{free_disk_gib:.2f}} ts={{ts}}",
        flush=True,
    )
    if beat < CYCLES and INTERVAL_SEC > 0:
        time.sleep(INTERVAL_SEC)

del a, b, c
torch.cuda.synchronize()
torch.cuda.empty_cache()
assert MODEL_DIR.is_dir(), f"Model directory missing: {{MODEL_DIR}}"
assert REPO_DIR.is_dir(), f"Repo directory missing: {{REPO_DIR}}"
"""

    return make_notebook([("GPU TensorCore Keep-Alive Heartbeat", cell1)])


def generate_all_notebooks(
    notebook_dir: str | Path,
    *,
    min_vram_gib: float = DEFAULT_MIN_VRAM_GIB,
    repo_url: str = DEFAULT_PUBLIC_REPO_URL,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    git_branch: str = DEFAULT_GIT_BRANCH,
    hf_repo_id: str = DEFAULT_HF_REPO_ID,
    remote_model_dir: str = DEFAULT_REMOTE_MODEL_DIR,
    full_disk_threshold_gib: float = DEFAULT_FULL_DISK_THRESHOLD_GIB,
    text_disk_threshold_gib: float = DEFAULT_TEXT_DISK_THRESHOLD_GIB,
    progress_interval_sec: float = DEFAULT_PROGRESS_INTERVAL_SEC,
    keepalive_cycles: int = DEFAULT_KEEPALIVE_CYCLES,
    keepalive_interval_sec: float = DEFAULT_KEEPALIVE_INTERVAL_SEC,
) -> dict[str, Path]:
    """Write all three provisioning notebooks (`01`, `02`, `03`) to `notebook_dir`."""
    out_dir = Path(notebook_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "verify_setup": write_notebook(
            build_verify_and_setup_notebook(
                min_vram_gib=min_vram_gib,
                repo_url=repo_url,
                remote_repo_dir=remote_repo_dir,
                git_branch=git_branch,
            ),
            out_dir / "01_verify_and_setup_env.ipynb",
        ),
        "download_weights": write_notebook(
            build_download_weights_notebook(
                hf_repo_id=hf_repo_id,
                remote_model_dir=remote_model_dir,
                full_disk_threshold_gib=full_disk_threshold_gib,
                text_disk_threshold_gib=text_disk_threshold_gib,
                progress_interval_sec=progress_interval_sec,
            ),
            out_dir / "02_download_weights.ipynb",
        ),
        "keepalive": write_notebook(
            build_keepalive_notebook(
                cycles=keepalive_cycles,
                interval_sec=keepalive_interval_sec,
                remote_model_dir=remote_model_dir,
                remote_repo_dir=remote_repo_dir,
            ),
            out_dir / "03_keepalive.ipynb",
        ),
    }
    return paths


def parse_telemetry_line(line: str) -> tuple[str, dict[str, Any]] | None:
    """Parse structured telemetry lines emitted by remote `.ipynb` cells."""
    stripped = line.strip()
    if not stripped:
        return None

    json_prefixes: tuple[tuple[str, str], ...] = (
        ("[GPU_CHECK_JSON]", "gpu_check"),
        ("[ENV_SETUP_JSON]", "env_setup"),
        ("[HF_DL_START_JSON]", "hf_dl_start"),
        ("[WEIGHTS_VERIFY_JSON]", "weights_verify"),
    )
    for prefix, event_name in json_prefixes:
        if prefix in stripped:
            raw_json = stripped.split(prefix, 1)[1].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    return event_name, parsed
            except json.JSONDecodeError:
                return None

    dl_match = _HF_DL_LINE_RE.search(stripped)
    if dl_match:
        eta_raw = dl_match.group("eta")
        eta_val: float | None = None
        if eta_raw is not None:
            try:
                parsed_eta = float(eta_raw)
                if parsed_eta >= 0.0 and parsed_eta != float("inf"):
                    eta_val = round(parsed_eta, 1)
            except ValueError:
                eta_val = None
        elapsed_raw = dl_match.group("elapsed")
        return (
            "hf_dl",
            {
                "downloaded_gib": round(float(dl_match.group("downloaded")), 3),
                "total_gib": round(float(dl_match.group("total")), 3),
                "speed_mbs": round(float(dl_match.group("speed")), 2),
                "eta_sec": eta_val,
                "elapsed_s": float(elapsed_raw) if elapsed_raw is not None else None,
            },
        )

    ka_match = _KEEPALIVE_LINE_RE.search(stripped)
    if ka_match:
        return (
            "keepalive",
            {
                "beat": int(ka_match.group("beat")),
                "total_beats": int(ka_match.group("total")),
                "gpu_name": ka_match.group("gpu").strip(),
                "free_disk_gib": round(float(ka_match.group("free_disk")), 3),
                "ts": ka_match.group("ts"),
            },
        )

    return None


def write_status_atomic(status_path: str | Path, payload: Mapping[str, Any]) -> None:
    """Atomically persist provisioning status JSON via tempfile + `os.replace`."""
    path = Path(status_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    data["updated_at"] = utc_now_iso()
    fd, tmp_name = tempfile.mkstemp(
        prefix=".status_", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def session_exists_in_listing(listing_output: str, session_name: str) -> bool:
    """Return True if `[<session_name>]` appears in `colab --auth=adc sessions` output."""
    marker = f"[{session_name}]"
    return any(line.strip().startswith(marker) for line in listing_output.splitlines())


@dataclasses.dataclass
class ProvisionerConfig:
    """Runtime configuration for `ColabNotebookProvisioner`."""

    colab_bin: str = DEFAULT_COLAB_BIN
    auth: str = DEFAULT_AUTH_MODE
    session: str = DEFAULT_SESSION_NAME
    status_file: Path = dataclasses.field(
        default_factory=lambda: resolve_sparse_cache_path(DEFAULT_STATUS_TEMPLATE)
    )
    notebook_dir: Path = dataclasses.field(
        default_factory=lambda: resolve_sparse_cache_path(DEFAULT_NOTEBOOK_DIR_TEMPLATE)
    )
    handover_flag: Path = dataclasses.field(
        default_factory=lambda: resolve_sparse_cache_path(DEFAULT_HANDOVER_FLAG_TEMPLATE)
    )
    hf_token_file: Path | None = None
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC
    min_vram_gib: float = DEFAULT_MIN_VRAM_GIB
    repo_url: str = DEFAULT_PUBLIC_REPO_URL
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR
    git_branch: str = DEFAULT_GIT_BRANCH
    hf_repo_id: str = DEFAULT_HF_REPO_ID
    remote_model_dir: str = DEFAULT_REMOTE_MODEL_DIR
    full_disk_threshold_gib: float = DEFAULT_FULL_DISK_THRESHOLD_GIB
    text_disk_threshold_gib: float = DEFAULT_TEXT_DISK_THRESHOLD_GIB
    progress_interval_sec: float = DEFAULT_PROGRESS_INTERVAL_SEC
    keepalive_cycles: int = DEFAULT_KEEPALIVE_CYCLES
    keepalive_interval_sec: float = DEFAULT_KEEPALIVE_INTERVAL_SEC
    new_timeout_sec: float = DEFAULT_NEW_TIMEOUT_SEC
    stop_timeout_sec: float = DEFAULT_STOP_TIMEOUT_SEC
    max_poll_attempts: int = 0
    max_total_minutes: float = DEFAULT_MAX_TOTAL_MINUTES
    max_keepalive_rounds: int = 0
    run_keepalive: bool = True
    clear_stale_handover_flag: bool = True
    reuse_existing_session: bool = True
    polling_mode: str = DEFAULT_POLLING_MODE
    concurrent_polling: bool | None = None
    stagger_scale: float = 1.0
    max_inflight: int = DEFAULT_MAX_INFLIGHT
    async_max_workers: int = DEFAULT_ASYNC_MAX_WORKERS
    rate_limit_pause_sec: float = DEFAULT_RATE_LIMIT_PAUSE_SEC
    orphan_sweep_delays_sec: tuple[float, ...] = DEFAULT_ORPHAN_SWEEP_DELAYS_SEC

    def resolved_polling_mode(self) -> str:
        """Resolve effective polling mode (`async_1.5s_pipeline`, `concurrent_3way`, `sequential`)."""
        if self.concurrent_polling is False:
            return "sequential"
        if self.concurrent_polling is True and self.polling_mode == DEFAULT_POLLING_MODE:
            return "concurrent_3way"
        return self.polling_mode


class ColabNotebookProvisioner:
    """Polls Colab G4/A100-80G (default async 1.5s pipelined) & runs 100% `.ipynb` setup."""

    def __init__(
        self,
        config: ProvisionerConfig,
        *,
        run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        stream_cmd: Callable[[Sequence[str], Callable[[str], None]], int] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        async_backend: Any | None = None,
    ) -> None:
        self.cfg = config
        self.session: str = self.cfg.session
        self.polling_mode: str = self.cfg.resolved_polling_mode()
        self._has_custom_run_cmd = run_cmd is not None
        self._run_cmd = run_cmd or self._default_run_cmd
        self._stream_cmd = stream_cmd or self._default_stream_cmd
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._async_backend = async_backend
        self._start_monotonic = self._monotonic()
        self._secrets: list[str] = []
        self._state_lock = threading.Lock()
        self._alloc_lock = threading.Lock()
        self._pause_polling_event = threading.Event()
        self._winner_event = threading.Event()
        self._stop_all_event = threading.Event()
        self._inflight_procs: dict[str, subprocess.Popen[str]] = {}
        self._sweep_threads: list[threading.Thread] = []
        slots = build_concurrent_poll_slots(self.cfg.session)
        if self.polling_mode == "concurrent_3way":
            active_slots = [f"{s.session}:{s.target.name}" for s in slots]
        else:
            active_slots = [f"{self.cfg.session}:G4", f"{self.cfg.session}:A100_HIGH_MEM"]
        self.status: dict[str, Any] = {
            "phase": "INITIALIZING",
            "session": self.session,
            "polling_mode": self.polling_mode,
            "active_slots": active_slots,
            "inflight_requests": 0,
            "effective_max_inflight": self.cfg.max_inflight,
            "attempt": 0,
            "last_target": None,
            "last_error": None,
            "allocated_gpu": None,
            "vram_gib": None,
            "free_disk_gib": None,
            "downloaded_gib": 0.0,
            "total_gib": DEFAULT_FALLBACK_TOTAL_GIB,
            "speed_mbs": 0.0,
            "eta_sec": None,
            "download_mode": None,
            "verified_shards": 0,
            "expected_shards": 0,
            "transformers_version": None,
            "repo_commit": None,
            "router_weights_ok": False,
            "keepalive_rounds": 0,
            "started_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }

    def _default_run_cmd(
        self,
        cmd: Sequence[str],
        *,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        merged_env = None
        if env is not None:
            merged_env = dict(os.environ)
            merged_env.update(env)
        return subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=merged_env,
            check=False,
        )

    def _run_cancellable_new_cmd(
        self,
        slot_session: str,
        cmd: Sequence[str],
        *,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Execute `colab new` via a cancellable `Popen` when using the real subprocess runner."""
        if self._has_custom_run_cmd:
            return self._run_cmd(cmd, timeout=timeout, env=env)
        merged_env = None
        if env is not None:
            merged_env = dict(os.environ)
            merged_env.update(env)
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=merged_env,
        )
        with self._state_lock:
            self._inflight_procs[slot_session] = proc
            if self._stop_all_event.is_set():
                try:
                    proc.terminate()
                except OSError:
                    pass
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(
                list(cmd), proc.returncode, stdout=stdout, stderr=stderr
            )
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.communicate(timeout=5.0)
            except Exception:
                pass
            raise
        finally:
            with self._state_lock:
                if self._inflight_procs.get(slot_session) is proc:
                    self._inflight_procs.pop(slot_session, None)

    def _terminate_inflight_new_procs(
        self, *, exclude_session: str | None = None
    ) -> None:
        """Immediately terminate all still-in-flight sibling `colab new` subprocesses."""
        with self._state_lock:
            targets = [
                (sess, proc)
                for sess, proc in self._inflight_procs.items()
                if sess != exclude_session
            ]
        for sess, proc in targets:
            if proc.poll() is None:
                print(
                    f"[provisioner] Terminating in-flight sibling poll subprocess for '{sess}'...",
                    flush=True,
                )
                try:
                    proc.terminate()
                except OSError:
                    pass
        for _sess, proc in targets:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass

    def _wait_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True early if `_stop_all_event` is set."""
        if seconds <= 0.0:
            return self._stop_all_event.is_set()
        if self._sleep is not time.sleep:
            self._sleep(seconds)
            return self._stop_all_event.is_set()
        return self._stop_all_event.wait(timeout=seconds)

    def _default_stream_cmd(
        self, cmd: Sequence[str], on_line: Callable[[str], None]
    ) -> int:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                on_line(line)
        finally:
            proc.stdout.close()
        return proc.wait()

    def _budget_exceeded(self) -> bool:
        if self.cfg.max_total_minutes <= 0:
            return False
        elapsed_min = (self._monotonic() - self._start_monotonic) / 60.0
        return elapsed_min >= self.cfg.max_total_minutes

    def _update_status(self, **updates: Any) -> None:
        with self._state_lock:
            for k, v in updates.items():
                if isinstance(v, str):
                    v = sanitize_text_for_log(v, self._secrets)
                self.status[k] = v
            write_status_atomic(self.cfg.status_file, self.status)

    def _list_active_sessions(self) -> tuple[bool, list[tuple[str, str]], str]:
        cmd = build_colab_sessions_command(
            colab_bin=self.cfg.colab_bin,
            auth=self.cfg.auth,
        )
        try:
            res = self._run_cmd(cmd, timeout=30.0)
        except Exception:
            return False, [], ""
        if res.returncode != 0:
            return False, [], res.stdout or ""
        out = res.stdout or ""
        return True, parse_sessions_from_listing(out), out

    def _check_session_exists(self, session_name: str | None = None) -> bool:
        target_session = session_name or self.session
        ok, _pairs, raw_out = self._list_active_sessions()
        if not ok:
            return False
        return session_exists_in_listing(raw_out, target_session)

    def _stop_session(self, session_name: str | None = None) -> None:
        target_session = session_name or self.session
        cmd = build_colab_stop_command(
            colab_bin=self.cfg.colab_bin,
            auth=self.cfg.auth,
            session=target_session,
        )
        print(f"[provisioner] Running: {' '.join(redact_command_for_log(cmd))}", flush=True)
        try:
            self._run_cmd(cmd, timeout=self.cfg.stop_timeout_sec)
        except Exception as exc:
            print(
                f"[provisioner] Warning: stop session '{target_session}' failed ({type(exc).__name__})",
                flush=True,
            )

    def _cleanup_non_winning_sessions(
        self,
        winning_session: str,
        candidate_sessions: Sequence[str],
    ) -> list[str]:
        """Stop every non-winning candidate session and any extra server session to guarantee <=1 VM."""
        stopped: list[str] = []
        stop_targets: list[str] = []
        for cand in candidate_sessions:
            if cand != winning_session and cand not in stop_targets:
                stop_targets.append(cand)

        ok, listed_pairs, _raw = self._list_active_sessions()
        if ok:
            for listed_name, listed_endpoint in listed_pairs:
                if listed_name == winning_session:
                    continue
                target = listed_name if listed_name != "?" else listed_endpoint
                if target and target != winning_session and target not in stop_targets:
                    stop_targets.append(target)

        for target in stop_targets:
            self._stop_session(target)
            stopped.append(target)

        # Second verification pass against server listing in case a terminated `colab new`
        # landed an assignment milliseconds before SIGTERM.
        ok2, remaining_pairs, _raw2 = self._list_active_sessions()
        if ok2:
            for listed_name, listed_endpoint in remaining_pairs:
                if listed_name == winning_session:
                    continue
                target = listed_name if listed_name != "?" else listed_endpoint
                if target and target != winning_session and target not in stopped:
                    self._stop_session(target)
                    stopped.append(target)
        return stopped

    def _exec_notebook(
        self,
        notebook_path: Path,
        *,
        env_vars: Mapping[str, str] | None = None,
        session_name: str | None = None,
        on_gpu_verified: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[int, dict[str, dict[str, Any]], list[str]]:
        active_session = session_name or self.session
        cmd = build_colab_exec_command(
            colab_bin=self.cfg.colab_bin,
            auth=self.cfg.auth,
            session=active_session,
            notebook_path=notebook_path,
            timeout=0,
            env_vars=env_vars,
        )
        print(f"[provisioner] Running: {' '.join(redact_command_for_log(cmd))}", flush=True)
        events: dict[str, dict[str, Any]] = {}
        tail_lines: list[str] = []
        gpu_verified_fired = False

        def _on_line(raw_line: str) -> None:
            nonlocal gpu_verified_fired
            safe_line = sanitize_text_for_log(raw_line.rstrip("\r\n"), self._secrets)
            if safe_line:
                print(safe_line, flush=True)
                tail_lines.append(safe_line)
                if len(tail_lines) > 30:
                    tail_lines.pop(0)
            parsed = parse_telemetry_line(safe_line)
            if parsed is None:
                return
            event_name, data = parsed
            events[event_name] = data
            if event_name == "gpu_check":
                updates: dict[str, Any] = {
                    "session": active_session,
                    "allocated_gpu": data.get("gpu_name"),
                    "vram_gib": data.get("vram_gib"),
                    "free_disk_gib": data.get("free_disk_gib"),
                }
                if data.get("ok"):
                    updates["phase"] = "SETTING_UP_ENV"
                    updates["last_error"] = None
                self._update_status(**updates)
                if data.get("ok") and on_gpu_verified is not None and not gpu_verified_fired:
                    gpu_verified_fired = True
                    on_gpu_verified(data)
            elif event_name == "env_setup":
                self._update_status(
                    session=active_session,
                    transformers_version=data.get("transformers_version"),
                    repo_commit=data.get("repo_commit"),
                    router_weights_ok=bool(data.get("router_weights_ok")),
                    free_disk_gib=data.get("free_disk_gib"),
                    last_error=None,
                )
            elif event_name == "hf_dl_start":
                self._update_status(
                    download_mode=data.get("download_mode"),
                    total_gib=data.get("total_gib"),
                    free_disk_gib=data.get("free_disk_gib"),
                    last_error=None,
                )
            elif event_name == "hf_dl":
                self._update_status(
                    downloaded_gib=data.get("downloaded_gib"),
                    total_gib=data.get("total_gib"),
                    speed_mbs=data.get("speed_mbs"),
                    eta_sec=data.get("eta_sec"),
                )
            elif event_name == "weights_verify":
                self._update_status(
                    verified_shards=data.get("verified_shards"),
                    expected_shards=data.get("expected_shards"),
                    free_disk_gib=data.get("free_disk_gib"),
                    last_error=None if data.get("ok") else str(data.get("errors")),
                )
            elif event_name == "keepalive":
                self._update_status(
                    free_disk_gib=data.get("free_disk_gib"),
                    allocated_gpu=data.get("gpu_name") or self.status.get("allocated_gpu"),
                )

        rc = self._stream_cmd(cmd, _on_line)
        return rc, events, tail_lines

    def _try_reuse_existing_sessions(
        self,
        notebooks: Mapping[str, Path],
        candidate_sessions: Sequence[str],
    ) -> tuple[bool, bool]:
        """Inspect active sessions for a reusable >=75 GiB GPU.

        Returns `(done, ok)`:
        - `(True, True)`: Verified & set up an existing >=75 GiB GPU (extras stopped).
        - `(True, False)`: Verified >=75 GiB GPU exists, Cell 2 failed (kept alive, do not poll).
        - `(False, False)`: No usable existing session found; proceed to polling.
        """
        if not self.cfg.reuse_existing_session:
            return False, False

        ok_list, listed_pairs, raw_out = self._list_active_sessions()
        if not ok_list:
            return False, False

        existing_to_check: list[str] = []
        for cand in candidate_sessions:
            if session_exists_in_listing(raw_out, cand) and cand not in existing_to_check:
                existing_to_check.append(cand)
        for listed_name, _endpoint in listed_pairs:
            if listed_name != "?" and listed_name not in existing_to_check:
                existing_to_check.append(listed_name)

        for sess_name in existing_to_check:
            print(
                f"[provisioner] Found existing session '{sess_name}'; verifying via notebook...",
                flush=True,
            )
            self.session = sess_name
            self._update_status(phase="VERIFYING_GPU", session=sess_name, last_error=None)
            rc, events, tail = self._exec_notebook(
                notebooks["verify_setup"], session_name=sess_name
            )
            if rc == 0 and events.get("gpu_check", {}).get("ok"):
                if self.polling_mode == "concurrent_3way":
                    self._cleanup_non_winning_sessions(sess_name, candidate_sessions)
                return True, True
            if rc == LOW_VRAM_EXIT_CODE or (
                "gpu_check" in events and not events["gpu_check"].get("ok")
            ):
                vram = events.get("gpu_check", {}).get("vram_gib")
                self._update_status(
                    phase="REJECTED_LOW_VRAM",
                    session=sess_name,
                    last_error=f"Existing session '{sess_name}' VRAM {vram} GiB < {self.cfg.min_vram_gib} GiB",
                )
                self._stop_session(sess_name)
                continue
            if events.get("gpu_check", {}).get("ok"):
                # GPU passed >=75 GiB; retry Cell 2 once — NEVER stop a verified >=75 GiB GPU!
                rc2, _, tail2 = self._exec_notebook(
                    notebooks["verify_setup"], session_name=sess_name
                )
                if rc2 == 0:
                    if self.polling_mode == "concurrent_3way":
                        self._cleanup_non_winning_sessions(sess_name, candidate_sessions)
                    return True, True
                err_msg = (
                    f"Cell 2 env setup failed on verified >=75 GiB existing session '{sess_name}' "
                    "(session intentionally kept alive, NOT stopped): "
                    + " | ".join(tail2[-5:])
                )
                print(f"[provisioner] ERROR: {err_msg}", flush=True)
                if self.polling_mode == "concurrent_3way":
                    self._cleanup_non_winning_sessions(sess_name, candidate_sessions)
                self._update_status(
                    phase="ENV_SETUP_FAILED_GPU_KEPT_ALIVE",
                    session=sess_name,
                    last_error=err_msg,
                )
                return True, False
            self._update_status(
                phase="POLLING",
                last_error=f"Existing session '{sess_name}' unusable: "
                + " | ".join(tail[-3:]),
            )
            self._stop_session(sess_name)
        return False, False

    def _get_async_backend(self) -> Any:
        if self._async_backend is None:
            self._async_backend = LiveColabAsyncBackend(
                colab_bin=self.cfg.colab_bin,
                auth=self.cfg.auth,
            )
        return self._async_backend

    def _spawn_triple_orphan_sweep(
        self,
        backend: Any,
        winner_endpoint: str,
    ) -> threading.Thread:
        """Spawn background server-side orphan sweep at t=+2s, +18s, +38s while Cell 2 runs."""
        delays = tuple(float(d) for d in self.cfg.orphan_sweep_delays_sec)

        def _sweep_worker() -> None:
            elapsed = 0.0
            for idx, target_t in enumerate(delays, start=1):
                wait_sec = max(0.0, target_t - elapsed)
                if wait_sec > 0.0:
                    time.sleep(wait_sec)
                elapsed = target_t
                try:
                    assignments = backend.list_assignments()
                except Exception as exc:
                    print(
                        f"[provisioner] [orphan-sweep {idx}/{len(delays)} t=+{target_t:g}s] "
                        f"list_assignments failed ({type(exc).__name__})",
                        flush=True,
                    )
                    continue
                extras = [
                    a for a in assignments if str(a.endpoint) != str(winner_endpoint)
                ]
                if not extras:
                    print(
                        f"[provisioner] [orphan-sweep {idx}/{len(delays)} t=+{target_t:g}s] "
                        f"Clean: only winning endpoint '{winner_endpoint}' active.",
                        flush=True,
                    )
                    continue
                for extra in extras:
                    print(
                        f"[provisioner] [orphan-sweep {idx}/{len(delays)} t=+{target_t:g}s] "
                        f"Unassigning non-winning endpoint '{extra.endpoint}' "
                        f"({extra.accelerator}) for zero double-billing...",
                        flush=True,
                    )
                    try:
                        backend.unassign(extra.endpoint)
                    except Exception as exc:
                        print(
                            f"[provisioner] [orphan-sweep] Warning: unassign '{extra.endpoint}' "
                            f"failed ({type(exc).__name__})",
                            flush=True,
                        )

        th = threading.Thread(
            target=_sweep_worker,
            name="colab-triple-orphan-sweep",
            daemon=True,
        )
        th.start()
        self._sweep_threads.append(th)
        return th

    def _poll_and_setup(self, notebooks: Mapping[str, Path]) -> bool:
        """Step A: Poll Colab G4 / A100 (--high-mem), verify >=75 GiB VRAM, and set up env."""
        if self.polling_mode == "async_1.5s_pipeline":
            return self._poll_and_setup_async_pipeline(notebooks)
        if self.polling_mode == "concurrent_3way":
            return self._poll_and_setup_concurrent(notebooks)
        return self._poll_and_setup_sequential(notebooks)

    def _poll_and_setup_async_pipeline(self, notebooks: Mapping[str, Path]) -> bool:
        """True asynchronous 1.5s non-blocking metronome pipeline with instant cancellation."""
        reused_done, reused_ok = self._try_reuse_existing_sessions(
            notebooks, [self.session]
        )
        if reused_done:
            return reused_ok

        backend = self._get_async_backend()

        # Also check if a server-side G4/A100 assignment exists outside local StateStore:
        if self.cfg.reuse_existing_session:
            try:
                existing_server = backend.list_assignments()
            except Exception:
                existing_server = []
            for item in existing_server:
                if item.accelerator.upper() in ("G4", "A100"):
                    print(
                        f"[provisioner] Found unclaimed server assignment '{item.endpoint}' "
                        f"({item.accelerator}); saving as '{self.session}' and verifying...",
                        flush=True,
                    )
                    backend.save_session(self.session, item)
                    self._update_status(
                        phase="VERIFYING_GPU",
                        session=self.session,
                        inflight_requests=0,
                        last_error=None,
                    )
                    sweep_started = [False]

                    def _on_reuse_gpu_ok(_gpu_data: dict[str, Any]) -> None:
                        if not sweep_started[0]:
                            sweep_started[0] = True
                            self._spawn_triple_orphan_sweep(backend, item.endpoint)

                    rc, events, tail = self._exec_notebook(
                        notebooks["verify_setup"],
                        session_name=self.session,
                        on_gpu_verified=_on_reuse_gpu_ok,
                    )
                    gpu_info = events.get("gpu_check", {})
                    if rc == 0 and gpu_info.get("ok"):
                        _on_reuse_gpu_ok(gpu_info)
                        return True
                    if rc == LOW_VRAM_EXIT_CODE or (gpu_info and not gpu_info.get("ok")):
                        try:
                            backend.unassign(item.endpoint)
                        except Exception:
                            pass
                        backend.remove_session(self.session)
                        continue
                    if gpu_info.get("ok"):
                        _on_reuse_gpu_ok(gpu_info)
                        rc2, events2, tail2 = self._exec_notebook(
                            notebooks["verify_setup"], session_name=self.session
                        )
                        if rc2 == 0 and events2.get("gpu_check", {}).get("ok"):
                            return True
                        self._update_status(
                            phase="ENV_SETUP_FAILED_GPU_KEPT_ALIVE",
                            session=self.session,
                            last_error="Cell 2 failed on verified server GPU: "
                            + " | ".join(tail2[-5:]),
                        )
                        return False
                    try:
                        backend.unassign(item.endpoint)
                    except Exception:
                        pass
                    backend.remove_session(self.session)

        effective_max_inflight = max(
            DEFAULT_MIN_EFFECTIVE_INFLIGHT, int(self.cfg.max_inflight)
        )
        max_workers = max(
            int(self.cfg.async_max_workers), effective_max_inflight + 6
        )
        executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="colab-async-poll"
        )

        winner_lock = threading.Lock()
        check_412_lock = threading.Lock()
        candidate_ready_event = threading.Event()
        verifying_event = threading.Event()
        stop_dispatch_event = threading.Event()
        wave_cancel_event = threading.Event()

        dispatched = int(self.status.get("attempt") or 0)
        inflight_box = [0]
        winner_box: list[AllocatedAssignment | None] = [None]
        winner_target_box: list[str | None] = [None]
        winner_attempt_box = [0]
        pause_until_box = [0.0]
        last_412_cap_ts = [0.0]

        def _claim_candidate(
            assignment: AllocatedAssignment,
            attempt_num: int,
            target_label: str,
        ) -> bool:
            """Claim single candidate winner under mutex; unassign duplicates immediately."""
            with winner_lock:
                if (
                    winner_box[0] is not None
                    or verifying_event.is_set()
                    or stop_dispatch_event.is_set()
                ):
                    if (
                        winner_box[0] is None
                        or assignment.endpoint != winner_box[0].endpoint
                    ):
                        print(
                            f"[provisioner] [async #{attempt_num}] Duplicate/late allocation "
                            f"'{assignment.endpoint}' ({assignment.accelerator}); "
                            "unassigning immediately for zero double-billing...",
                            flush=True,
                        )
                        try:
                            backend.unassign(assignment.endpoint)
                        except Exception as exc:
                            print(
                                f"[provisioner] Warning: duplicate unassign failed "
                                f"({type(exc).__name__})",
                                flush=True,
                            )
                    return False

                winner_box[0] = assignment
                winner_target_box[0] = target_label
                winner_attempt_box[0] = attempt_num
                verifying_event.set()
                stop_dispatch_event.set()
                wave_cancel_event.set()
                aborted = backend.cancel_all_inflight()
                print(
                    f"[provisioner] [async #{attempt_num}] ALLOCATED {assignment.accelerator} "
                    f"endpoint='{assignment.endpoint}'! Aborted {aborted} trailing in-flight "
                    "requests immediately.",
                    flush=True,
                )
                candidate_ready_event.set()
                return True

        def _run_one_attempt(
            my_attempt: int,
            target: PollTarget,
            my_wave_cancel: threading.Event,
        ) -> None:
            nonlocal effective_max_inflight
            try:
                outcome: PollAttemptOutcome = backend.attempt_assign(
                    target, my_wave_cancel
                )
            except Exception as exc:
                outcome = PollAttemptOutcome(
                    status="error",
                    error=f"unexpected {type(exc).__name__} on {target.name}",
                )
            finally:
                with self._state_lock:
                    inflight_box[0] = max(0, inflight_box[0] - 1)
                    cur_inflight = inflight_box[0]
                    if not verifying_event.is_set() and not stop_dispatch_event.is_set():
                        self.status["inflight_requests"] = cur_inflight

            if outcome.status == "allocated" and outcome.assignment is not None:
                _claim_candidate(outcome.assignment, my_attempt, target.name)
                return

            if outcome.status == "cancelled" or my_wave_cancel.is_set():
                return

            if outcome.status == "too_many_412":
                with check_412_lock:
                    if my_wave_cancel.is_set() or verifying_event.is_set():
                        return
                    try:
                        server_assignments = backend.list_assignments()
                    except Exception as exc:
                        print(
                            f"[provisioner] [async #{my_attempt}] HTTP 412 check "
                            f"list_assignments failed ({type(exc).__name__})",
                            flush=True,
                        )
                        return

                    gpu_hit = next(
                        (
                            a
                            for a in server_assignments
                            if a.accelerator.upper() in ("G4", "A100")
                        ),
                        None,
                    )
                    if gpu_hit is not None:
                        print(
                            f"[provisioner] [async #{my_attempt}] HTTP 412 revealed active "
                            f"{gpu_hit.accelerator} assignment '{gpu_hit.endpoint}'; claiming!",
                            flush=True,
                        )
                        _claim_candidate(gpu_hit, my_attempt, gpu_hit.accelerator)
                        return

                    # Empty assignments => server caps concurrent pending /assign calls per user.
                    now = self._monotonic()
                    with self._state_lock:
                        if now - last_412_cap_ts[0] >= 2.0 or effective_max_inflight > cur_inflight + 1:
                            observed = max(cur_inflight + 1, DEFAULT_MIN_EFFECTIVE_INFLIGHT)
                            new_cap = max(
                                DEFAULT_MIN_EFFECTIVE_INFLIGHT,
                                min(effective_max_inflight, observed) - 1,
                            )
                            if new_cap < effective_max_inflight:
                                effective_max_inflight = new_cap
                                last_412_cap_ts[0] = now
                                print(
                                    f"[provisioner] [async #{my_attempt}] HTTP 412 with empty "
                                    f"assignments -> dynamically capping effective_max_inflight="
                                    f"{effective_max_inflight}",
                                    flush=True,
                                )
                                self.status["effective_max_inflight"] = effective_max_inflight
                                self.status["last_error"] = (
                                    f"HTTP 412 concurrent limit -> effective_max_inflight={effective_max_inflight}"
                                )
                                write_status_atomic(self.cfg.status_file, self.status)
                return

            if outcome.status == "rate_limited_429":
                with self._state_lock:
                    pause_until_box[0] = max(
                        pause_until_box[0],
                        self._monotonic() + self.cfg.rate_limit_pause_sec,
                    )
                    if not verifying_event.is_set() and not stop_dispatch_event.is_set():
                        self.status["last_error"] = (
                            f"HTTP 429 rate-limited ({target.name}); pausing "
                            f"{self.cfg.rate_limit_pause_sec:g}s"
                        )
                        write_status_atomic(self.cfg.status_file, self.status)
                print(
                    f"[provisioner] [async #{my_attempt}] HTTP 429 ({target.name}); "
                    f"pausing new dispatches for {self.cfg.rate_limit_pause_sec:g}s...",
                    flush=True,
                )
                return

            err_msg = sanitize_text_for_log(
                outcome.error or f"status={outcome.status}", self._secrets
            )
            with self._state_lock:
                prev_err = self.status.get("last_error")
                if not verifying_event.is_set() and not stop_dispatch_event.is_set():
                    self.status["phase"] = "POLLING"
                    self.status["inflight_requests"] = inflight_box[0]
                    self.status["effective_max_inflight"] = effective_max_inflight
                    self.status["last_error"] = err_msg
                    write_status_atomic(self.cfg.status_file, self.status)
            if my_attempt <= 6 or my_attempt % 20 == 0 or err_msg != prev_err:
                print(
                    f"[provisioner] [async #{my_attempt}] ({target.name}, "
                    f"inflight={inflight_box[0]}/{effective_max_inflight}) {err_msg}",
                    flush=True,
                )

        print(
            f"[provisioner] Starting async_1.5s_pipeline metronome "
            f"(tick={self.cfg.poll_interval_sec}s, max_inflight={effective_max_inflight}, "
            f"workers={max_workers}, strictly G4 <-> A100 --high-mem)...",
            flush=True,
        )

        try:
            next_tick = self._monotonic()
            while True:
                # 1. If a candidate GPU arrived, verify it on the main thread!
                if candidate_ready_event.is_set():
                    candidate = winner_box[0]
                    assert candidate is not None
                    backend.save_session(self.session, candidate)
                    self._update_status(
                        phase="VERIFYING_GPU",
                        session=self.session,
                        attempt=winner_attempt_box[0],
                        last_target=winner_target_box[0] or candidate.accelerator,
                        inflight_requests=0,
                        effective_max_inflight=effective_max_inflight,
                        last_error=None,
                    )

                    sweep_started = [False]

                    def _on_verified_gpu(_gpu_data: dict[str, Any]) -> None:
                        if not sweep_started[0]:
                            sweep_started[0] = True
                            self._spawn_triple_orphan_sweep(backend, candidate.endpoint)

                    rc, events, tail = self._exec_notebook(
                        notebooks["verify_setup"],
                        session_name=self.session,
                        on_gpu_verified=_on_verified_gpu,
                    )
                    gpu_info = events.get("gpu_check", {})

                    if rc == 0 and gpu_info.get("ok"):
                        _on_verified_gpu(gpu_info)
                        return True

                    if rc == LOW_VRAM_EXIT_CODE or (
                        gpu_info and not gpu_info.get("ok")
                    ):
                        vram_val = gpu_info.get("vram_gib")
                        gpu_name = gpu_info.get("gpu_name")
                        print(
                            f"[provisioner] Rejected {gpu_name} ({vram_val} GiB < "
                            f"{self.cfg.min_vram_gib} GiB) on '{candidate.endpoint}'. "
                            "Unassigning and resuming 1.5s async metronome...",
                            flush=True,
                        )
                        self._update_status(
                            phase="REJECTED_LOW_VRAM",
                            session=self.session,
                            last_error=(
                                f"Rejected {gpu_name}: {vram_val} GiB < {self.cfg.min_vram_gib} GiB"
                            ),
                        )
                        try:
                            backend.unassign(candidate.endpoint)
                        except Exception:
                            pass
                        backend.remove_session(self.session)
                        with winner_lock:
                            winner_box[0] = None
                            winner_target_box[0] = None
                            winner_attempt_box[0] = 0
                            candidate_ready_event.clear()
                            verifying_event.clear()
                            stop_dispatch_event.clear()
                            wave_cancel_event = threading.Event()
                        next_tick = self._monotonic()
                        continue

                    if gpu_info.get("ok"):
                        # GPU passed >=75 GiB — NEVER unassign or stop on Cell 2 software error!
                        _on_verified_gpu(gpu_info)
                        recovered = False
                        for retry in range(1, 3):
                            print(
                                f"[provisioner] Retrying Cell 2 env setup (attempt {retry}/2) "
                                "without releasing verified >=75 GiB GPU...",
                                flush=True,
                            )
                            rc_retry, events_retry, tail = self._exec_notebook(
                                notebooks["verify_setup"],
                                session_name=self.session,
                            )
                            if rc_retry == 0 and events_retry.get("gpu_check", {}).get("ok"):
                                recovered = True
                                break
                            self._sleep(2.0)
                        if recovered:
                            return True
                        err_msg = (
                            f"Cell 2 env setup failed on verified >=75 GiB GPU "
                            f"('{self.session}', {gpu_info.get('gpu_name')}, "
                            f"{gpu_info.get('vram_gib')} GiB); "
                            "session intentionally KEPT ALIVE (no colab stop): "
                            + " | ".join(tail[-5:])
                        )
                        print(f"[provisioner] ERROR: {err_msg}", flush=True)
                        self._update_status(
                            phase="ENV_SETUP_FAILED_GPU_KEPT_ALIVE",
                            session=self.session,
                            last_error=err_msg,
                        )
                        return False

                    # Broken VM before Cell 1 GPU check: unassign & resume metronome
                    self._update_status(
                        phase="POLLING",
                        last_error="verify_setup failed before GPU verification: "
                        + " | ".join(tail[-3:]),
                    )
                    try:
                        backend.unassign(candidate.endpoint)
                    except Exception:
                        pass
                    backend.remove_session(self.session)
                    with winner_lock:
                        winner_box[0] = None
                        winner_target_box[0] = None
                        winner_attempt_box[0] = 0
                        candidate_ready_event.clear()
                        verifying_event.clear()
                        stop_dispatch_event.clear()
                        wave_cancel_event = threading.Event()
                    next_tick = self._monotonic()
                    continue

                # 2. Check execution time budget
                if self._budget_exceeded():
                    stop_dispatch_event.set()
                    wave_cancel_event.set()
                    backend.cancel_all_inflight()
                    self._update_status(
                        phase="BUDGET_EXCEEDED",
                        inflight_requests=0,
                        effective_max_inflight=effective_max_inflight,
                        last_error="Execution time budget reached during polling",
                    )
                    return False

                # 3. Check max_poll_attempts
                if self.cfg.max_poll_attempts > 0 and dispatched >= self.cfg.max_poll_attempts:
                    # Wait for remaining in-flight attempts to settle before declaring limit reached.
                    while inflight_box[0] > 0 and not candidate_ready_event.is_set():
                        if candidate_ready_event.wait(timeout=0.05):
                            break
                    if candidate_ready_event.is_set():
                        continue
                    self._update_status(
                        phase="POLL_LIMIT_REACHED",
                        inflight_requests=0,
                        effective_max_inflight=effective_max_inflight,
                        last_error=f"Reached max_poll_attempts={self.cfg.max_poll_attempts}",
                    )
                    return False

                # 4. Respect HTTP 429 pause window
                now = self._monotonic()
                if now < pause_until_box[0]:
                    wait_429 = min(0.25, pause_until_box[0] - now)
                    candidate_ready_event.wait(timeout=wait_429)
                    next_tick = self._monotonic()
                    continue

                # 5. Respect effective_max_inflight concurrency cap
                if inflight_box[0] >= effective_max_inflight:
                    candidate_ready_event.wait(timeout=0.05)
                    continue

                # 6. Exact 1.5s monotonic metronome tick wait
                delay = next_tick - self._monotonic()
                if delay > 0.0:
                    if self._sleep is not time.sleep:
                        self._sleep(delay)
                    else:
                        if candidate_ready_event.wait(timeout=delay):
                            continue
                if candidate_ready_event.is_set() or stop_dispatch_event.is_set():
                    continue

                # 7. Dispatch next asynchronous attempt without waiting for prior ~31s holds!
                next_tick = max(
                    self._monotonic(), next_tick + self.cfg.poll_interval_sec
                )
                dispatched += 1
                target = select_poll_target(dispatched)
                with self._state_lock:
                    inflight_box[0] += 1
                    cur_inflight = inflight_box[0]
                    if not verifying_event.is_set() and not stop_dispatch_event.is_set():
                        self.status["phase"] = "POLLING"
                        self.status["attempt"] = dispatched
                        self.status["last_target"] = target.name
                        self.status["inflight_requests"] = cur_inflight
                        self.status["effective_max_inflight"] = effective_max_inflight
                        write_status_atomic(self.cfg.status_file, self.status)
                executor.submit(_run_one_attempt, dispatched, target, wave_cancel_event)
        finally:
            stop_dispatch_event.set()
            wave_cancel_event.set()
            executor.shutdown(wait=False, cancel_futures=True)

    def _poll_and_setup_concurrent(self, notebooks: Mapping[str, Path]) -> bool:
        """3-way staggered concurrent G4 + A100 (--high-mem) poller with single-winner mutex."""
        slots = build_concurrent_poll_slots(self.cfg.session)
        candidate_sessions = [slot.session for slot in slots]

        reused_done, reused_ok = self._try_reuse_existing_sessions(
            notebooks, candidate_sessions
        )
        if reused_done:
            return reused_ok

        self._pause_polling_event.clear()
        self._winner_event.clear()
        self._stop_all_event.clear()

        attempt_box = [int(self.status.get("attempt") or 0)]
        winner_session_box: list[str | None] = [None]
        setup_ok_box = [False]

        def _worker(slot: ConcurrentPollSlot) -> None:
            stagger = max(0.0, slot.stagger_sec * self.cfg.stagger_scale)
            if stagger > 0.0:
                print(
                    f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                    f"Starting {slot.target.name} worker after {stagger:.1f}s stagger...",
                    flush=True,
                )
                if self._wait_interruptible(stagger):
                    return
            else:
                print(
                    f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                    f"Starting {slot.target.name} worker immediately (0.0s stagger)...",
                    flush=True,
                )

            while not self._stop_all_event.is_set():
                while (
                    self._pause_polling_event.is_set()
                    and not self._stop_all_event.is_set()
                ):
                    if self._wait_interruptible(0.1):
                        return
                if self._stop_all_event.is_set():
                    return

                with self._state_lock:
                    if self._stop_all_event.is_set():
                        return
                    if self._budget_exceeded():
                        self._stop_all_event.set()
                        self.status["phase"] = "BUDGET_EXCEEDED"
                        self.status["last_error"] = (
                            "Execution time budget reached during polling"
                        )
                        write_status_atomic(self.cfg.status_file, self.status)
                        return
                    if (
                        self.cfg.max_poll_attempts > 0
                        and attempt_box[0] >= self.cfg.max_poll_attempts
                    ):
                        self._stop_all_event.set()
                        self.status["phase"] = "POLL_LIMIT_REACHED"
                        self.status["last_error"] = (
                            f"Reached max_poll_attempts={self.cfg.max_poll_attempts}"
                        )
                        write_status_atomic(self.cfg.status_file, self.status)
                        return
                    attempt_box[0] += 1
                    my_attempt = attempt_box[0]
                    if not self._pause_polling_event.is_set() and not self._winner_event.is_set():
                        self.status["phase"] = "POLLING"
                        self.status["attempt"] = my_attempt
                        self.status["last_target"] = f"{slot.target.name}({slot.session})"
                        write_status_atomic(self.cfg.status_file, self.status)

                new_cmd = build_colab_new_command(
                    colab_bin=self.cfg.colab_bin,
                    auth=self.cfg.auth,
                    session=slot.session,
                    target=slot.target,
                )
                new_env = {
                    "COLAB_CLI_ASSIGN_RETRIES": "0",
                    "COLAB_CLI_RETRY_BACKOFF": "0",
                }
                try:
                    res = self._run_cancellable_new_cmd(
                        slot.session,
                        new_cmd,
                        timeout=self.cfg.new_timeout_sec,
                        env=new_env,
                    )
                    new_rc = res.returncode
                    err_text = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()
                except subprocess.TimeoutExpired:
                    new_rc = -1
                    err_text = f"colab new timed out after {self.cfg.new_timeout_sec}s"
                    if self._check_session_exists(slot.session):
                        new_rc = 0
                        err_text = ""

                if self._stop_all_event.is_set():
                    if new_rc == 0 and winner_session_box[0] != slot.session:
                        print(
                            f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                            "Allocated after winner already verified; stopping immediately "
                            "to guarantee zero double-billing...",
                            flush=True,
                        )
                        self._stop_session(slot.session)
                    return

                if new_rc != 0:
                    short_err = " | ".join(
                        line.strip() for line in err_text.splitlines() if line.strip()
                    )[-400:]
                    with self._state_lock:
                        prev_err = self.status.get("last_error")
                        if (
                            not self._pause_polling_event.is_set()
                            and not self._winner_event.is_set()
                            and not self._stop_all_event.is_set()
                        ):
                            self.status["phase"] = "POLLING"
                            self.status["attempt"] = max(
                                int(self.status.get("attempt") or 0), my_attempt
                            )
                            self.status["last_target"] = (
                                f"{slot.target.name}({slot.session})"
                            )
                            self.status["last_error"] = sanitize_text_for_log(
                                short_err or f"exit_code={new_rc}", self._secrets
                            )
                            write_status_atomic(self.cfg.status_file, self.status)
                    if my_attempt <= 6 or my_attempt % 10 == 0 or short_err != prev_err:
                        print(
                            f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                            f"Poll #{my_attempt} ({slot.target.name}) failed: {short_err}",
                            flush=True,
                        )
                    if self._wait_interruptible(self.cfg.poll_interval_sec):
                        return
                    continue

                # Allocation succeeded! Pause sibling polling and enter single-winner verification mutex.
                self._pause_polling_event.set()
                need_post_reject_sleep = False
                with self._alloc_lock:
                    if self._winner_event.is_set() or self._stop_all_event.is_set():
                        if winner_session_box[0] != slot.session:
                            print(
                                f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                                "Sibling already won verification mutex; stopping redundant session...",
                                flush=True,
                            )
                            self._stop_session(slot.session)
                        return

                    self._pause_polling_event.set()
                    print(
                        f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                        f"Poll #{my_attempt} ({slot.target.name}) ALLOCATED! "
                        "Running 01_verify_and_setup_env.ipynb...",
                        flush=True,
                    )
                    self.session = slot.session
                    self._update_status(
                        phase="VERIFYING_GPU",
                        session=slot.session,
                        attempt=my_attempt,
                        last_target=slot.target.name,
                        last_error=None,
                    )

                    def _on_gpu_ok(_gpu_data: dict[str, Any]) -> None:
                        winner_session_box[0] = slot.session
                        self.session = slot.session
                        self._winner_event.set()
                        self._stop_all_event.set()
                        self._terminate_inflight_new_procs(exclude_session=slot.session)

                    rc, events, tail = self._exec_notebook(
                        notebooks["verify_setup"],
                        session_name=slot.session,
                        on_gpu_verified=_on_gpu_ok,
                    )
                    gpu_info = events.get("gpu_check", {})

                    if rc == 0 and gpu_info.get("ok"):
                        _on_gpu_ok(gpu_info)
                        setup_ok_box[0] = True
                        return

                    if rc == LOW_VRAM_EXIT_CODE or (gpu_info and not gpu_info.get("ok")):
                        vram_val = gpu_info.get("vram_gib")
                        gpu_name = gpu_info.get("gpu_name")
                        print(
                            f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                            f"Rejected {gpu_name} ({vram_val} GiB < {self.cfg.min_vram_gib} GiB). "
                            "Stopping session and resuming concurrent polling...",
                            flush=True,
                        )
                        self._update_status(
                            phase="REJECTED_LOW_VRAM",
                            session=slot.session,
                            last_error=(
                                f"Rejected {gpu_name} on '{slot.session}': "
                                f"{vram_val} GiB < {self.cfg.min_vram_gib} GiB"
                            ),
                        )
                        self._stop_session(slot.session)
                        self._pause_polling_event.clear()
                        need_post_reject_sleep = True
                    elif gpu_info.get("ok"):
                        # GPU passed >=75 GiB check — NEVER release it on Cell 2 software errors!
                        _on_gpu_ok(gpu_info)
                        recovered = False
                        for retry in range(1, 3):
                            print(
                                f"[provisioner] [slot-{slot.slot_id}:{slot.session}] "
                                f"Retrying Cell 2 env setup (attempt {retry}/2) "
                                "without releasing verified >=75 GiB GPU...",
                                flush=True,
                            )
                            rc_retry, events_retry, tail = self._exec_notebook(
                                notebooks["verify_setup"],
                                session_name=slot.session,
                            )
                            if rc_retry == 0 and events_retry.get("gpu_check", {}).get("ok"):
                                recovered = True
                                break
                            self._sleep(2.0)
                        if recovered:
                            setup_ok_box[0] = True
                            return
                        err_msg = (
                            f"Cell 2 env setup failed on verified >=75 GiB GPU "
                            f"('{slot.session}', {gpu_info.get('gpu_name')}, "
                            f"{gpu_info.get('vram_gib')} GiB); "
                            "session intentionally KEPT ALIVE (no colab stop): "
                            + " | ".join(tail[-5:])
                        )
                        print(f"[provisioner] ERROR: {err_msg}", flush=True)
                        self._update_status(
                            phase="ENV_SETUP_FAILED_GPU_KEPT_ALIVE",
                            session=slot.session,
                            last_error=err_msg,
                        )
                        return
                    else:
                        self._update_status(
                            phase="POLLING",
                            last_error=(
                                f"verify_setup failed on '{slot.session}' before GPU verification: "
                                + " | ".join(tail[-3:])
                            ),
                        )
                        self._stop_session(slot.session)
                        self._pause_polling_event.clear()
                        need_post_reject_sleep = True

                if need_post_reject_sleep:
                    if self._wait_interruptible(self.cfg.poll_interval_sec):
                        return

        threads = [
            threading.Thread(
                target=_worker,
                args=(slot,),
                name=f"colab-poll-{slot.slot_id}-{slot.session}",
                daemon=True,
            )
            for slot in slots
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        winning_session = winner_session_box[0]
        if winning_session is not None:
            self._terminate_inflight_new_procs(exclude_session=winning_session)
            cleaned = self._cleanup_non_winning_sessions(
                winning_session, candidate_sessions
            )
            if cleaned:
                print(
                    f"[provisioner] Post-win single-VM cleanup stopped non-winning targets: {cleaned}",
                    flush=True,
                )
            self.session = winning_session
            self._update_status(session=winning_session)
        return setup_ok_box[0]

    def _poll_and_setup_sequential(self, notebooks: Mapping[str, Path]) -> bool:
        """Sequential alternating G4 -> A100 (--high-mem) poller fallback."""
        reused_done, reused_ok = self._try_reuse_existing_sessions(
            notebooks, [self.session]
        )
        if reused_done:
            return reused_ok

        attempt = int(self.status.get("attempt") or 0)
        while True:
            if self._budget_exceeded():
                self._update_status(
                    phase="BUDGET_EXCEEDED",
                    last_error="Execution time budget reached during polling",
                )
                return False
            if self.cfg.max_poll_attempts > 0 and attempt >= self.cfg.max_poll_attempts:
                self._update_status(
                    phase="POLL_LIMIT_REACHED",
                    last_error=f"Reached max_poll_attempts={self.cfg.max_poll_attempts}",
                )
                return False

            attempt += 1
            target = select_poll_target(attempt)
            self._update_status(
                phase="POLLING",
                attempt=attempt,
                last_target=target.name,
            )

            new_cmd = build_colab_new_command(
                colab_bin=self.cfg.colab_bin,
                auth=self.cfg.auth,
                session=self.session,
                target=target,
            )
            # Disable colab-cli's internal 10s+20s+40s exponential retry sleep so the
            # outer loop genuinely alternates G4 -> A100 (--high-mem) every 1.5s.
            new_env = {
                "COLAB_CLI_ASSIGN_RETRIES": "0",
                "COLAB_CLI_RETRY_BACKOFF": "0",
            }
            try:
                res = self._run_cmd(
                    new_cmd, timeout=self.cfg.new_timeout_sec, env=new_env
                )
                new_rc = res.returncode
                err_text = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()
            except subprocess.TimeoutExpired:
                new_rc = -1
                err_text = f"colab new timed out after {self.cfg.new_timeout_sec}s"
                if self._check_session_exists(self.session):
                    new_rc = 0
                    err_text = ""

            if new_rc != 0:
                short_err = " | ".join(
                    line.strip() for line in err_text.splitlines() if line.strip()
                )[-400:]
                prev_err = self.status.get("last_error")
                self._update_status(
                    phase="POLLING",
                    attempt=attempt,
                    last_target=target.name,
                    last_error=short_err or f"exit_code={new_rc}",
                )
                if attempt <= 4 or attempt % 10 == 0 or short_err != prev_err:
                    print(
                        f"[provisioner] Poll #{attempt} ({target.name}) failed: {short_err}",
                        flush=True,
                    )
                self._sleep(self.cfg.poll_interval_sec)
                continue

            print(
                f"[provisioner] Poll #{attempt} ({target.name}) ALLOCATED! "
                "Running 01_verify_and_setup_env.ipynb...",
                flush=True,
            )
            self._update_status(
                phase="VERIFYING_GPU",
                session=self.session,
                attempt=attempt,
                last_target=target.name,
                last_error=None,
            )
            rc, events, tail = self._exec_notebook(notebooks["verify_setup"])
            gpu_info = events.get("gpu_check", {})

            if rc == 0 and gpu_info.get("ok"):
                return True

            if rc == LOW_VRAM_EXIT_CODE or (gpu_info and not gpu_info.get("ok")):
                vram_val = gpu_info.get("vram_gib")
                gpu_name = gpu_info.get("gpu_name")
                print(
                    f"[provisioner] Rejected {gpu_name} ({vram_val} GiB < {self.cfg.min_vram_gib} GiB). "
                    "Stopping session and resuming 1.5s polling...",
                    flush=True,
                )
                self._update_status(
                    phase="REJECTED_LOW_VRAM",
                    last_error=(
                        f"Rejected {gpu_name}: {vram_val} GiB < {self.cfg.min_vram_gib} GiB"
                    ),
                )
                self._stop_session(self.session)
                self._sleep(self.cfg.poll_interval_sec)
                continue

            if gpu_info.get("ok"):
                # GPU passed >=75 GiB check, but Cell 2 (pip/git/import) failed; retry up to 2x
                # and NEVER release a verified >=75 GiB GPU on software setup errors!
                recovered = False
                for retry in range(1, 3):
                    print(
                        f"[provisioner] Retrying Cell 2 env setup (attempt {retry}/2) "
                        "without releasing verified >=75 GiB GPU...",
                        flush=True,
                    )
                    rc_retry, events_retry, tail = self._exec_notebook(
                        notebooks["verify_setup"]
                    )
                    if rc_retry == 0 and events_retry.get("gpu_check", {}).get("ok"):
                        recovered = True
                        break
                    self._sleep(2.0)
                if recovered:
                    return True
                err_msg = (
                    f"Cell 2 env setup failed on verified >=75 GiB GPU "
                    f"({gpu_info.get('gpu_name')}, {gpu_info.get('vram_gib')} GiB); "
                    "session intentionally KEPT ALIVE (no colab stop): "
                    + " | ".join(tail[-5:])
                )
                print(f"[provisioner] ERROR: {err_msg}", flush=True)
                self._update_status(
                    phase="ENV_SETUP_FAILED_GPU_KEPT_ALIVE",
                    last_error=err_msg,
                )
                return False

            self._update_status(
                phase="POLLING",
                last_error="verify_setup failed before GPU verification: "
                + " | ".join(tail[-3:]),
            )
            self._stop_session(self.session)
            self._sleep(self.cfg.poll_interval_sec)

    def _download_weights(self, notebooks: Mapping[str, Path]) -> bool:
        """Step B: Download Meta BF16 weights into /content/models via .ipynb with live telemetry."""
        self._update_status(phase="DOWNLOADING_WEIGHTS", last_error=None)
        hf_token = load_hf_token_silently(self.cfg.hf_token_file)
        if hf_token and hf_token not in self._secrets:
            self._secrets.append(hf_token)

        env_vars: dict[str, str] = {"HF_HUB_ENABLE_HF_TRANSFER": "1"}
        if hf_token:
            env_vars["HF_TOKEN"] = hf_token

        for dl_attempt in range(1, 4):
            rc, events, tail = self._exec_notebook(
                notebooks["download_weights"],
                env_vars=env_vars,
            )
            verify_info = events.get("weights_verify", {})
            if rc == 0 and verify_info.get("ok"):
                return True
            err_msg = (
                f"download attempt {dl_attempt}/3 failed (rc={rc}): "
                + " | ".join(tail[-3:])
            )
            self._update_status(last_error=err_msg)
            if rc == INSUFFICIENT_DISK_EXIT_CODE:
                return False
            if not self._check_session_exists():
                return False
            if dl_attempt < 3:
                print(f"[provisioner] {err_msg}; retrying snapshot_download...", flush=True)
                self._sleep(3.0)
        return False

    def _keepalive_loop(self, notebooks: Mapping[str, Path]) -> int:
        """Step C: Execute 3-min `.ipynb` GPU heartbeats until handover flag appears."""
        self._update_status(phase="READY_KEEPALIVE", last_error=None)
        rounds = int(self.status.get("keepalive_rounds") or 0)
        while True:
            if self.cfg.handover_flag.exists():
                print(
                    f"[provisioner] Detected handover flag '{self.cfg.handover_flag}'. "
                    "Leaving session warm & active for training handover (NO colab stop).",
                    flush=True,
                )
                self._update_status(phase="HANDED_OVER", last_error=None)
                return 0
            if self._budget_exceeded():
                print(
                    "[provisioner] Budget reached while in READY_KEEPALIVE; "
                    "exiting cleanly without stopping session.",
                    flush=True,
                )
                self._update_status(
                    phase="READY_KEEPALIVE",
                    last_error="budget_limit_reached_session_kept_alive",
                )
                return 0
            if (
                self.cfg.max_keepalive_rounds > 0
                and rounds >= self.cfg.max_keepalive_rounds
            ):
                return 0

            rc, _events, tail = self._exec_notebook(notebooks["keepalive"])
            if rc == 0:
                rounds += 1
                self._update_status(
                    phase="READY_KEEPALIVE",
                    keepalive_rounds=rounds,
                    last_error=None,
                )
                continue

            err_msg = f"keepalive failed (rc={rc}): " + " | ".join(tail[-3:])
            print(f"[provisioner] WARNING: {err_msg}", flush=True)
            self._update_status(last_error=err_msg)
            if self.cfg.handover_flag.exists():
                self._update_status(phase="HANDED_OVER", last_error=None)
                return 0
            if not self._check_session_exists():
                print(
                    "[provisioner] Session lost during keep-alive; re-entering provisioning loop...",
                    flush=True,
                )
                self._update_status(
                    phase="SESSION_LOST_REPOLLING",
                    allocated_gpu=None,
                    vram_gib=None,
                )
                return 2
            self._sleep(5.0)

    def run(self) -> int:
        """Run the full provisioning pipeline (and keep-alive loop if enabled)."""
        if self.cfg.clear_stale_handover_flag and self.cfg.handover_flag.exists():
            try:
                self.cfg.handover_flag.unlink()
                print(
                    f"[provisioner] Removed stale handover flag: {self.cfg.handover_flag}",
                    flush=True,
                )
            except OSError:
                pass

        notebooks = generate_all_notebooks(
            self.cfg.notebook_dir,
            min_vram_gib=self.cfg.min_vram_gib,
            repo_url=self.cfg.repo_url,
            remote_repo_dir=self.cfg.remote_repo_dir,
            git_branch=self.cfg.git_branch,
            hf_repo_id=self.cfg.hf_repo_id,
            remote_model_dir=self.cfg.remote_model_dir,
            full_disk_threshold_gib=self.cfg.full_disk_threshold_gib,
            text_disk_threshold_gib=self.cfg.text_disk_threshold_gib,
            progress_interval_sec=self.cfg.progress_interval_sec,
            keepalive_cycles=self.cfg.keepalive_cycles,
            keepalive_interval_sec=self.cfg.keepalive_interval_sec,
        )

        try:
            while True:
                if not self._poll_and_setup(notebooks):
                    return 1
                if not self._download_weights(notebooks):
                    if self._budget_exceeded():
                        return 1
                    if not self._check_session_exists():
                        continue
                    self._update_status(phase="DOWNLOAD_FAILED")
                    return 1
                if not self.cfg.run_keepalive:
                    self._update_status(phase="READY_KEEPALIVE", last_error=None)
                    return 0
                ka_rc = self._keepalive_loop(notebooks)
                if ka_rc == 2:
                    # Session was lost mid-keepalive; re-poll automatically while budget allows.
                    continue
                return ka_rc
        finally:
            for th in list(self._sweep_threads):
                if th.is_alive():
                    th.join(timeout=45.0)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Poll Colab G4 / A100-80G at 1.5s cadence and provision environment + "
            "HF BF16 weights strictly via Jupyter .ipynb notebooks."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_notebook_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--notebook-dir",
            type=Path,
            default=resolve_sparse_cache_path(DEFAULT_NOTEBOOK_DIR_TEMPLATE),
            help="Directory to write generated .ipynb files (default: <SPARSE_CACHE_DIR>/colab_notebooks).",
        )
        p.add_argument("--min-vram-gib", type=float, default=DEFAULT_MIN_VRAM_GIB)
        p.add_argument("--repo-url", type=str, default=DEFAULT_PUBLIC_REPO_URL)
        p.add_argument("--remote-repo-dir", type=str, default=DEFAULT_REMOTE_REPO_DIR)
        p.add_argument("--git-branch", type=str, default=DEFAULT_GIT_BRANCH)
        p.add_argument("--hf-repo-id", type=str, default=DEFAULT_HF_REPO_ID)
        p.add_argument("--remote-model-dir", type=str, default=DEFAULT_REMOTE_MODEL_DIR)
        p.add_argument(
            "--full-disk-threshold-gib",
            type=float,
            default=DEFAULT_FULL_DISK_THRESHOLD_GIB,
        )
        p.add_argument(
            "--text-disk-threshold-gib",
            type=float,
            default=DEFAULT_TEXT_DISK_THRESHOLD_GIB,
        )
        p.add_argument(
            "--progress-interval-sec",
            type=float,
            default=DEFAULT_PROGRESS_INTERVAL_SEC,
        )
        p.add_argument("--keepalive-cycles", type=int, default=DEFAULT_KEEPALIVE_CYCLES)
        p.add_argument(
            "--keepalive-interval-sec",
            type=float,
            default=DEFAULT_KEEPALIVE_INTERVAL_SEC,
        )

    p_gen = sub.add_parser(
        "generate-notebooks",
        help="Generate the three provisioning .ipynb notebooks without calling colab CLI.",
    )
    _add_common_notebook_args(p_gen)

    p_prov = sub.add_parser(
        "provision",
        help="Poll G4 -> A100 (--high-mem), verify/setup env, download BF16 weights, and keep alive.",
    )
    _add_common_notebook_args(p_prov)
    p_prov.add_argument(
        "--colab-bin",
        type=str,
        default=os.environ.get("COLAB_CLI_BIN", DEFAULT_COLAB_BIN),
    )
    p_prov.add_argument("--auth", type=str, default=DEFAULT_AUTH_MODE)
    p_prov.add_argument("--session", type=str, default=DEFAULT_SESSION_NAME)
    p_prov.add_argument(
        "--status-file",
        type=Path,
        default=resolve_sparse_cache_path(DEFAULT_STATUS_TEMPLATE),
    )
    p_prov.add_argument(
        "--handover-flag",
        type=Path,
        default=resolve_sparse_cache_path(DEFAULT_HANDOVER_FLAG_TEMPLATE),
    )
    p_prov.add_argument("--hf-token-file", type=Path, default=None)
    p_prov.add_argument("--poll-interval-sec", type=float, default=DEFAULT_POLL_INTERVAL_SEC)
    p_prov.add_argument("--new-timeout-sec", type=float, default=DEFAULT_NEW_TIMEOUT_SEC)
    p_prov.add_argument("--max-poll-attempts", type=int, default=0)
    p_prov.add_argument(
        "--max-total-minutes", type=float, default=DEFAULT_MAX_TOTAL_MINUTES
    )
    p_prov.add_argument("--max-keepalive-rounds", type=int, default=0)
    p_prov.add_argument(
        "--no-keepalive",
        action="store_true",
        help="Exit immediately after weights verification without entering keep-alive loop.",
    )
    p_prov.add_argument(
        "--keep-existing-handover-flag",
        action="store_true",
        help="Do not delete a pre-existing handover flag on startup.",
    )
    p_prov.add_argument(
        "--no-reuse-existing-session",
        action="store_true",
        help="Skip checking for an existing session before polling.",
    )
    p_prov.add_argument(
        "--max-inflight",
        type=int,
        default=DEFAULT_MAX_INFLIGHT,
        help="Max concurrent in-flight HTTP assign requests in async_1.5s_pipeline mode (default: 26).",
    )
    p_prov.add_argument(
        "--polling-mode",
        type=str,
        choices=("async_1.5s_pipeline", "concurrent_3way", "sequential"),
        default=DEFAULT_POLLING_MODE,
        help="Polling strategy (default: async_1.5s_pipeline).",
    )
    p_prov.add_argument(
        "--concurrent-3way",
        action="store_true",
        help="Shortcut for --polling-mode concurrent_3way (3 staggered CLI workers).",
    )
    p_prov.add_argument(
        "--sequential",
        action="store_true",
        help="Shortcut for --polling-mode sequential (legacy single-threaded alternating poller).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-notebooks":
        paths = generate_all_notebooks(
            args.notebook_dir,
            min_vram_gib=args.min_vram_gib,
            repo_url=args.repo_url,
            remote_repo_dir=args.remote_repo_dir,
            git_branch=args.git_branch,
            hf_repo_id=args.hf_repo_id,
            remote_model_dir=args.remote_model_dir,
            full_disk_threshold_gib=args.full_disk_threshold_gib,
            text_disk_threshold_gib=args.text_disk_threshold_gib,
            progress_interval_sec=args.progress_interval_sec,
            keepalive_cycles=args.keepalive_cycles,
            keepalive_interval_sec=args.keepalive_interval_sec,
        )
        print(
            json.dumps({k: str(v) for k, v in paths.items()}, indent=2, sort_keys=True),
            flush=True,
        )
        return 0

    polling_mode = args.polling_mode
    if args.sequential:
        polling_mode = "sequential"
    elif args.concurrent_3way:
        polling_mode = "concurrent_3way"

    cfg = ProvisionerConfig(
        colab_bin=args.colab_bin,
        auth=args.auth,
        session=args.session,
        status_file=args.status_file,
        notebook_dir=args.notebook_dir,
        handover_flag=args.handover_flag,
        hf_token_file=args.hf_token_file,
        poll_interval_sec=args.poll_interval_sec,
        min_vram_gib=args.min_vram_gib,
        repo_url=args.repo_url,
        remote_repo_dir=args.remote_repo_dir,
        git_branch=args.git_branch,
        hf_repo_id=args.hf_repo_id,
        remote_model_dir=args.remote_model_dir,
        full_disk_threshold_gib=args.full_disk_threshold_gib,
        text_disk_threshold_gib=args.text_disk_threshold_gib,
        progress_interval_sec=args.progress_interval_sec,
        keepalive_cycles=args.keepalive_cycles,
        keepalive_interval_sec=args.keepalive_interval_sec,
        new_timeout_sec=args.new_timeout_sec,
        max_poll_attempts=args.max_poll_attempts,
        max_total_minutes=args.max_total_minutes,
        max_keepalive_rounds=args.max_keepalive_rounds,
        run_keepalive=not args.no_keepalive,
        clear_stale_handover_flag=not args.keep_existing_handover_flag,
        reuse_existing_session=not args.no_reuse_existing_session,
        polling_mode=polling_mode,
        max_inflight=args.max_inflight,
    )
    return ColabNotebookProvisioner(cfg).run()


if __name__ == "__main__":
    raise SystemExit(main())
