#!/usr/bin/env python3
"""Benchmark streaming TTFT and decode TPS across model providers.

The runner supports OpenAI-compatible Chat Completions endpoints and Anthropic's
Messages API. It records every attempt, uses provider-reported token counts for
throughput, and never writes credentials to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

PROFILES: dict[str, list[dict[str, str]]] = {
    "fixed_decode": [
        {"role": "system", "content": "Follow the formatting instruction exactly. Do not explain."},
        {
            "role": "user",
            "content": "Repeat the word latency, separated by single spaces, until the response limit. Output nothing else.",
        },
    ],
    "long_fixed_decode": [
        {"role": "system", "content": "Use the supplied context and follow the formatting instruction exactly."},
        {
            "role": "user",
            "content": ("A stable benchmark context sentence states that the verification color is amber. " * 1024)
            + "\n\nRepeat the word amber, separated by single spaces, until the response limit. Output nothing else.",
        },
    ],
}


def percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot summarize an empty sample")
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1))
    return ordered[index]


def summary(values: Iterable[float]) -> dict[str, float | int] | None:
    sample = list(values)
    if not sample:
        return None
    return {
        "count": len(sample),
        "min": min(sample),
        "p50": statistics.median(sample),
        "p90": percentile(sample, 0.90),
        "p95": percentile(sample, 0.95),
        "p99": percentile(sample, 0.99),
        "mean": statistics.fmean(sample),
        "max": max(sample),
    }


def _messages(profile: str, nonce: str | None) -> list[dict[str, str]]:
    messages = [dict(message) for message in PROFILES[profile]]
    if nonce:
        for message in messages:
            if message["role"] == "user":
                message["content"] = f"Benchmark nonce: {nonce}.\n" + message["content"]
                break
    return messages


def _valid_fixed_output(text: str, expected_word: str, completion_tokens: Any) -> bool:
    words = [word.strip(".,;:!?").lower() for word in text.strip().split()]
    if not words or not isinstance(completion_tokens, int) or completion_tokens < 64:
        return False
    if all(word == expected_word for word in words):
        return True
    return (
        all(word == expected_word for word in words[:-1])
        and bool(words[-1])
        and expected_word.startswith(words[-1])
    )


def _connection(endpoint: str, timeout_seconds: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("endpoint must be an absolute http(s) URL")
    connection_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_cls(parsed.hostname, parsed.port, timeout=timeout_seconds)
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    return connection, path


def _openai_payload(
    model: str,
    messages: list[dict[str, str]],
    output_cap: int,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": output_cap,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def _anthropic_payload(model: str, messages: list[dict[str, str]], output_cap: int) -> dict[str, Any]:
    system = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
    chat_messages = [message for message in messages if message["role"] != "system"]
    payload: dict[str, Any] = {
        "model": model,
        "messages": chat_messages,
        "max_tokens": output_cap,
        "stream": True,
    }
    if system:
        payload["system"] = system
    return payload


def _openai_metrics(chunks: list[dict[str, Any]]) -> tuple[str, str, dict[str, int] | None, int]:
    parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, int] | None = None
    token_events = 0
    for chunk in chunks:
        raw_usage = chunk.get("usage")
        if isinstance(raw_usage, dict):
            prompt = raw_usage.get("prompt_tokens")
            completion = raw_usage.get("completion_tokens")
            if isinstance(prompt, int) and isinstance(completion, int):
                usage = {"prompt_tokens": prompt, "completion_tokens": completion}
        choices = chunk.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        delta = choices[0].get("delta") or {}
        text = delta.get("content")
        if isinstance(text, str) and text:
            parts.append(text)
            token_events += 1
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            reasoning_parts.append(reasoning)
            token_events += 1
    return "".join(parts), "".join(reasoning_parts), usage, token_events


def _anthropic_metrics(chunks: list[dict[str, Any]]) -> tuple[str, str, dict[str, int] | None, int]:
    parts: list[str] = []
    input_tokens: int | None = None
    output_tokens: int | None = None
    token_events = 0
    for chunk in chunks:
        if chunk.get("type") == "message_start":
            raw = (chunk.get("message") or {}).get("usage") or {}
            if isinstance(raw.get("input_tokens"), int):
                input_tokens = raw["input_tokens"]
        elif chunk.get("type") == "content_block_delta":
            delta = chunk.get("delta") or {}
            text = delta.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
                token_events += 1
        elif chunk.get("type") == "message_delta":
            raw = chunk.get("usage") or {}
            if isinstance(raw.get("output_tokens"), int):
                output_tokens = raw["output_tokens"]
    usage = None
    if input_tokens is not None and output_tokens is not None:
        usage = {"prompt_tokens": input_tokens, "completion_tokens": output_tokens}
    return "".join(parts), "", usage, token_events


def stream_request(
    *,
    provider: str,
    endpoint: str,
    model: str,
    api_key: str | None,
    messages: list[dict[str, str]],
    output_cap: int,
    timeout_seconds: float,
    reasoning_effort: str | None = None,
    clock: Any = time.perf_counter,
) -> dict[str, Any]:
    connection, path = _connection(endpoint, timeout_seconds)
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if provider == "anthropic":
        if api_key:
            headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
        payload = _anthropic_payload(model, messages, output_cap)
    else:
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = _openai_payload(model, messages, output_cap, reasoning_effort)

    started = clock()
    first_output_at: float | None = None
    first_text_at: float | None = None
    last_output_at: float | None = None
    chunks: list[dict[str, Any]] = []
    try:
        connection.request("POST", path, body=json.dumps(payload).encode(), headers=headers)
        response = connection.getresponse()
        if response.status < 200 or response.status >= 300:
            body = response.read().decode("utf-8", errors="replace")[:4096]
            raise RuntimeError(f"HTTP {response.status}: {body}")
        while True:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid SSE JSON: {exc.msg}") from exc
            if chunk.get("type") == "error":
                error = chunk.get("error") or chunk
                raise RuntimeError(f"provider stream error: {json.dumps(error, sort_keys=True)}")
            chunks.append(chunk)
            if provider == "anthropic":
                delta = chunk.get("delta") or {}
                has_text = chunk.get("type") == "content_block_delta" and bool(delta.get("text"))
                has_output = has_text
            else:
                choices = chunk.get("choices") or []
                delta = choices[0].get("delta") if choices and isinstance(choices[0], dict) else {}
                has_text = bool((delta or {}).get("content"))
                has_output = bool(has_text or (delta or {}).get("reasoning_content") or (delta or {}).get("reasoning"))
            if has_output:
                now = clock()
                if first_output_at is None:
                    first_output_at = now
                if has_text and first_text_at is None:
                    first_text_at = now
                last_output_at = now
        finished = clock()
    finally:
        connection.close()

    if first_output_at is None or first_text_at is None or last_output_at is None:
        raise RuntimeError("stream ended before a text or reasoning token arrived")
    if provider == "anthropic":
        text, reasoning, usage, token_events = _anthropic_metrics(chunks)
    else:
        text, reasoning, usage, token_events = _openai_metrics(chunks)
    completion_tokens = usage.get("completion_tokens") if usage else None
    decode_seconds = max(0.0, last_output_at - first_output_at)
    decode_tps = None
    if isinstance(completion_tokens, int) and completion_tokens > 1 and decode_seconds > 0 and token_events >= 4:
        decode_tps = (completion_tokens - 1) / decode_seconds
    wall_seconds = max(0.0, finished - started)
    effective_tps = None
    if isinstance(completion_tokens, int) and completion_tokens > 0 and wall_seconds > 0:
        effective_tps = completion_tokens / wall_seconds
    return {
        "ttfo_ms": (first_output_at - started) * 1000.0,
        "ttft_ms": (first_text_at - started) * 1000.0,
        "wall_ms": (finished - started) * 1000.0,
        "decode_tokens_per_second_after_first": decode_tps,
        "effective_output_tokens_per_second": effective_tps,
        "usage": usage,
        "response_text": text,
        "reasoning_text": reasoning,
        "response_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "sse_chunks": len(chunks),
        "token_events": token_events,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.require_api_key and not api_key:
        raise RuntimeError(f"missing credential environment variable: {args.api_key_env}")
    rows: list[dict[str, Any]] = []
    run_id = uuid.uuid4().hex
    total = args.warmup + args.repetitions
    for index in range(total):
        measured = index >= args.warmup
        nonce = f"{run_id}-{index}" if args.cache_behavior == "bust" else None
        row: dict[str, Any] = {"request_index": index, "measured": measured, "ok": False}
        try:
            row.update(
                stream_request(
                    provider=args.provider,
                    endpoint=args.endpoint,
                    model=args.model,
                    api_key=api_key,
                    messages=_messages(args.profile, nonce),
                    output_cap=args.output_cap,
                    timeout_seconds=args.timeout_seconds,
                    reasoning_effort=args.reasoning_effort,
                )
            )
            expected_word = "latency" if args.profile == "fixed_decode" else "amber"
            completion_tokens = (row.get("usage") or {}).get("completion_tokens")
            row["valid_output"] = _valid_fixed_output(row["response_text"], expected_word, completion_tokens)
            row["ok"] = True
            row["error"] = None
        except Exception as exc:
            row["error"] = {"type": type(exc).__name__, "message": str(exc)}
        rows.append(row)
        if index + 1 < total and args.inter_request_delay_seconds:
            time.sleep(args.inter_request_delay_seconds)

    measured_rows = [row for row in rows if row["measured"]]
    good = [row for row in measured_rows if row["ok"]]
    valid = [row for row in good if row["valid_output"]]

    def metric(name: str) -> dict[str, float | int] | None:
        return summary(float(row[name]) for row in valid if row.get(name) is not None)

    def usage_metric(name: str) -> dict[str, float | int] | None:
        return summary(float(row["usage"][name]) for row in valid if row.get("usage") and row["usage"].get(name) is not None)

    return {
        "schema_version": 1,
        "configuration": {
            "provider": args.provider,
            "endpoint": args.endpoint,
            "model": args.model,
            "profile": args.profile,
            "repetitions": args.repetitions,
            "warmup": args.warmup,
            "output_cap": args.output_cap,
            "cache_behavior": args.cache_behavior,
            "reasoning_effort": args.reasoning_effort,
            "inter_request_delay_seconds": args.inter_request_delay_seconds,
            "timeout_seconds": args.timeout_seconds,
            "api_key_env": args.api_key_env,
            "api_key_configured": bool(api_key),
        },
        "request_count": len(measured_rows),
        "success_count": len(good),
        "error_count": len(measured_rows) - len(good),
        "valid_output_count": len(valid),
        "summaries": {
            "ttfo_ms": metric("ttfo_ms"),
            "ttft_ms": metric("ttft_ms"),
            "wall_ms": metric("wall_ms"),
            "decode_tokens_per_second_after_first": metric("decode_tokens_per_second_after_first"),
            "effective_output_tokens_per_second": metric("effective_output_tokens_per_second"),
            "prompt_tokens": usage_metric("prompt_tokens"),
            "completion_tokens": usage_metric("completion_tokens"),
        },
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openai", "deepseek", "anthropic", "openai-compatible"), required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env")
    parser.add_argument("--require-api-key", action="store_true")
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output-cap", type=int, default=160)
    parser.add_argument("--cache-behavior", choices=("reuse", "bust"), default="bust")
    parser.add_argument("--reasoning-effort", help="Optional OpenAI-compatible reasoning_effort value")
    parser.add_argument("--inter-request-delay-seconds", type=float, default=0.0)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (
        args.repetitions < 1
        or args.warmup < 0
        or args.output_cap < 1
        or args.timeout_seconds <= 0
        or args.inter_request_delay_seconds < 0
    ):
        raise ValueError("counts, caps, and timeout must be positive; warmup and inter-request delay must be non-negative")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result["summaries"], sort_keys=True))
    return 0 if result["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
