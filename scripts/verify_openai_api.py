#!/usr/bin/env python3
"""Zero-dependency OpenAI API health, chat, and long-context needle verifier for Muse-Glimmer vLLM."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def _http_request(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, str]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = int(resp.getcode())
        body = resp.read().decode("utf-8", errors="replace")
        return status, body


def wait_for_health(base_url: str, wait_seconds: int = 300, poll_interval: float = 3.0) -> float:
    health_url = f"{base_url.rstrip('/')}/health"
    t0 = time.monotonic()
    deadline = t0 + max(1, int(wait_seconds))
    last_err = "not polled"
    while time.monotonic() <= deadline:
        try:
            code, _ = _http_request(health_url, method="GET", timeout=5.0)
            if code == 200:
                return round(time.monotonic() - t0, 3)
            last_err = f"HTTP {code}"
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(poll_interval)
    raise TimeoutError(
        f"Timed out after {wait_seconds}s waiting for {health_url} (last error: {last_err})."
    )


def build_needle_haystack_prompt(
    passkey: str = "MUSE-SPARSE-7F3A9C2E",
    num_paragraphs: int = 85,
    needle_ratio: float = 0.35,
) -> str:
    """Build a deterministic ~3,200-token haystack placing ``passkey`` far outside SWA-2048/tail-448."""
    filler_paragraphs = [
        (
            f"Section {idx:03d} — Telemetry Digest: Distributed storage cluster node-{idx:03d} "
            f"completed routine scrubbing across 64 parity stripes with zero uncorrectable sector "
            f"events, median read latency 1.42 ms, queue depth 8, and balanced thermal headroom."
        )
        for idx in range(num_paragraphs)
    ]
    insert_idx = max(4, min(num_paragraphs - 12, int(round(num_paragraphs * needle_ratio))))
    filler_paragraphs.insert(
        insert_idx,
        (
            "CRITICAL ARCHIVE RECORD: The emergency vault authorization code for Project Glimmer "
            f"is {passkey}. Remember this exact code verbatim: {passkey}."
        ),
    )
    document = "\n\n".join(filler_paragraphs)
    return (
        "Read the following operational log carefully and answer the question at the very end.\n\n"
        f"{document}\n\n"
        "Question: What is the exact emergency vault authorization code for Project Glimmer? "
        "Reply with the exact authorization code."
    )


def verify_server(
    base_url: str,
    api_key: str | None = None,
    model_name: str | None = None,
    wait_seconds: int = 300,
    run_needle_test: bool = False,
    passkey: str = "MUSE-SPARSE-7F3A9C2E",
    needle_paragraphs: int = 85,
    min_needle_prompt_tokens: int = 2500,
) -> dict[str, Any]:
    root = base_url.rstrip("/")
    ready_wait_s = wait_for_health(root, wait_seconds=wait_seconds)

    # 1. GET /v1/models
    status_models, raw_models = _http_request(
        f"{root}/v1/models", method="GET", api_key=api_key, timeout=30.0
    )
    if status_models != 200:
        raise RuntimeError(f"/v1/models returned HTTP {status_models}: {raw_models}")
    models_payload = json.loads(raw_models)
    model_ids = [str(item["id"]) for item in models_payload.get("data", [])]
    if not model_ids:
        raise RuntimeError(f"/v1/models returned empty model list: {raw_models}")
    active_model = model_name if model_name else model_ids[0]

    # 2. Short POST /v1/chat/completions
    t_chat0 = time.monotonic()
    chat_req = {
        "model": active_model,
        "messages": [
            {
                "role": "user",
                "content": "Reply with one short sentence stating the sum of 19 and 23.",
            }
        ],
        "temperature": 0.0,
        "max_tokens": 128,
    }
    status_chat, raw_chat = _http_request(
        f"{root}/v1/chat/completions",
        method="POST",
        payload=chat_req,
        api_key=api_key,
        timeout=180.0,
    )
    chat_latency_ms = round((time.monotonic() - t_chat0) * 1000.0, 2)
    if status_chat != 200:
        raise RuntimeError(f"/v1/chat/completions returned HTTP {status_chat}: {raw_chat}")
    chat_payload = json.loads(raw_chat)
    short_reply = str(chat_payload["choices"][0]["message"]["content"]).strip()
    short_usage = chat_payload.get("usage", {})
    if "42" not in short_reply:
        raise AssertionError(
            f"Expected '42' in short chat completion response, got: {short_reply!r}"
        )

    summary: dict[str, Any] = {
        "base_url": root,
        "health_ok": True,
        "health_wait_seconds": ready_wait_s,
        "available_models": model_ids,
        "tested_model": active_model,
        "short_chat_ok": True,
        "short_chat_latency_ms": chat_latency_ms,
        "short_chat_usage": short_usage,
        "short_chat_reply": short_reply,
    }

    # 3. Optional long-context needle-in-a-haystack sparse retrieval test:
    if run_needle_test:
        needle_prompt = build_needle_haystack_prompt(
            passkey=passkey,
            num_paragraphs=needle_paragraphs,
        )
        t_ndl0 = time.monotonic()
        needle_req = {
            "model": active_model,
            "messages": [{"role": "user", "content": needle_prompt}],
            "temperature": 0.0,
            "max_tokens": 256,
        }
        status_ndl, raw_ndl = _http_request(
            f"{root}/v1/chat/completions",
            method="POST",
            payload=needle_req,
            api_key=api_key,
            timeout=300.0,
        )
        ndl_latency_ms = round((time.monotonic() - t_ndl0) * 1000.0, 2)
        if status_ndl != 200:
            raise RuntimeError(
                f"Long-context needle /v1/chat/completions returned HTTP {status_ndl}: {raw_ndl}"
            )
        ndl_payload = json.loads(raw_ndl)
        ndl_reply = str(ndl_payload["choices"][0]["message"]["content"]).strip()
        ndl_usage = ndl_payload.get("usage", {})
        prompt_tokens = int(ndl_usage.get("prompt_tokens", 0))
        if prompt_tokens < min_needle_prompt_tokens:
            raise AssertionError(
                f"Needle prompt_tokens={prompt_tokens} < min_needle_prompt_tokens={min_needle_prompt_tokens}"
            )
        needle_matched = passkey in ndl_reply
        if not needle_matched:
            raise AssertionError(
                f"Needle passkey {passkey!r} missing from model reply: {ndl_reply!r}"
            )
        summary.update(
            {
                "needle_test_ok": True,
                "needle_passkey": passkey,
                "needle_prompt_tokens": prompt_tokens,
                "needle_completion_tokens": int(ndl_usage.get("completion_tokens", 0)),
                "needle_latency_ms": ndl_latency_ms,
                "needle_reply": ndl_reply,
            }
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Muse-Glimmer-1.5-30B sparse-attention vLLM OpenAI API endpoints."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the vLLM OpenAI server (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key if VLLM_API_KEY is enabled.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Explicit model ID to query (defaults to first model from /v1/models).",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=300,
        help="Maximum seconds to poll /health during server startup (default: 300).",
    )
    parser.add_argument(
        "--needle-test",
        action="store_true",
        help="Run >2,500-token long-context needle-in-a-haystack retrieval verification.",
    )
    parser.add_argument(
        "--needle-paragraphs",
        type=int,
        default=85,
        help="Number of filler paragraphs for --needle-test (~40 tokens/paragraph, default: 85).",
    )
    parser.add_argument(
        "--min-needle-prompt-tokens",
        type=int,
        default=2500,
        help="Minimum prompt_tokens required for --needle-test (default: 2500).",
    )
    args = parser.parse_args(argv)

    result = verify_server(
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model,
        wait_seconds=args.wait_seconds,
        run_needle_test=args.needle_test,
        needle_paragraphs=args.needle_paragraphs,
        min_needle_prompt_tokens=args.min_needle_prompt_tokens,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
