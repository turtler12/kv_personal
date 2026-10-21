#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible streaming chat endpoint.

The tool has no GPU dependencies. It measures requests at the client boundary and
keeps every attempt as a raw JSON row, including failures. Cache experiments use
an identical prompt (``reuse``), or append a per-request nonce (``bust``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import statistics
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

PROFILES: dict[str, list[dict[str, str]]] = {
    "chat": [
        {"role": "system", "content": "You are a concise production assistant."},
        {"role": "user", "content": "Name one benefit of prefix caching in one sentence."},
    ],
    "reasoning": [
        {"role": "system", "content": "Solve carefully, then give a concise final answer."},
        {"role": "user", "content": "If a service handles 12 requests per second for 15 seconds, how many requests does it handle?"},
    ],
    "classification": [
        {"role": "system", "content": "Classify the request as READ or WRITE. Return only the label."},
        {"role": "user", "content": "Fetch the current account preferences."},
    ],
    "fixed_decode": [
        {"role": "system", "content": "Follow the formatting instruction exactly. Do not explain."},
        {"role": "user", "content": "Write the word latency exactly 64 times, separated by single spaces, and output nothing else."},
    ],
    "long_prefix": [
        {"role": "system", "content": "Answer using only the supplied context, then stop."},
        {
            "role": "user",
            "content": ("A stable benchmark context sentence states that the verification color is amber. " * 1024)
            + "\n\nWhat is the verification color? Return only the color.",
        },
    ],
    "long_fixed_decode": [
        {"role": "system", "content": "Use the supplied context and follow the formatting instruction exactly."},
        {
            "role": "user",
            "content": ("A stable benchmark context sentence states that the verification color is amber. " * 1024)
            + "\n\nWrite the word amber exactly 64 times, separated by single spaces, and output nothing else.",
        },
    ],
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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


def _delta_strings(chunk: dict[str, Any]) -> tuple[str, str]:
    choices = chunk.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    answer: str = content if isinstance(content, str) else ""
    reasoning = ""
    for key in ("reasoning_content", "reasoning"):
        if isinstance(delta.get(key), str):
            reasoning += delta[key]
    return answer, reasoning


def _token_count(usage: dict[str, Any] | None, key: str) -> int | None:
    value = usage.get(key) if usage else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_phase_completion_lines(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Extract structured request-completion JSON, including from timestamp-prefixed logs."""

    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    for line in lines:
        for offset, character in enumerate(line):
            if character != "{":
                continue
            try:
                value, _ = decoder.raw_decode(line[offset:])
            except json.JSONDecodeError:
                continue
            if (isinstance(value, dict) and value.get("event") == "kvt_request_complete"
                    and isinstance(value.get("request_id"), str)):
                records.append(value)
                break
    return records


def read_phase_completions(path: Path) -> list[dict[str, Any]]:
    return parse_phase_completion_lines(path.read_text(encoding="utf-8", errors="replace").splitlines())


def poll_phase_completions(
    path: Path,
    requested_ids: Iterable[str],
    *,
    timeout_seconds: float = 1.0,
    poll_interval_seconds: float = 0.05,
    clock: Any = time.monotonic,
    sleeper: Any = time.sleep,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Boundedly wait for completion records produced just after the responses finish."""

    requested = set(requested_ids)
    deadline = clock() + timeout_seconds
    records: list[dict[str, Any]] = []
    matched: set[str] = set()
    while True:
        if path.exists():
            records = read_phase_completions(path)
            matched = {record["request_id"] for record in records if record["request_id"] in requested}
        now = clock()
        if matched == requested or now >= deadline:
            break
        sleeper(min(poll_interval_seconds, deadline - now))
    return records, {
        "requested_requests": len(requested),
        "matched_requests": len(matched),
        "missing_requests": len(requested - matched),
    }


def attach_profile_metrics(rows: list[dict[str, Any]], records: Iterable[dict[str, Any]]) -> None:
    """Join server records onto successful rows using the OpenAI response/request ID."""

    by_id = {record["request_id"]: record for record in records}
    for row in rows:
        response_id = row.get("response_id")
        if isinstance(response_id, str) and response_id in by_id:
            row["profile"] = by_id[response_id]


def profile_summaries(rows: Iterable[dict[str, Any]], match_counts: dict[str, int] | None = None) -> dict[str, Any]:
    profiles = [row["profile"] for row in rows if isinstance(row.get("profile"), dict)]
    phases: dict[str, dict[str, Any]] = {}
    for profile in profiles:
        request_phases: dict[str, dict[str, Any]] = {}
        for phase in profile.get("phases") or []:
            if not isinstance(phase, dict) or not isinstance(phase.get("name"), str):
                continue
            metrics = request_phases.setdefault(phase["name"], {"sample_count": 0})
            metrics["sample_count"] += 1
            for key in ("cpu_ms", "cuda_ms"):
                value = phase.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics[key] = metrics.get(key, 0.0) + float(value)
        for name, request_metrics in request_phases.items():
            metrics = phases.setdefault(name, {"request_count": 0, "sample_count": 0})
            metrics["request_count"] += 1
            metrics["sample_count"] += request_metrics["sample_count"]
            for key in ("cpu_ms", "cuda_ms"):
                if key in request_metrics:
                    metrics.setdefault(key, []).append(request_metrics[key])
    counts = match_counts or {"matched_requests": len(profiles)}
    return {
        **counts,
        "total_cpu_ms": summary(float(p["total_cpu_ms"]) for p in profiles
                                if isinstance(p.get("total_cpu_ms"), (int, float))),
        "phases": {name: {key: summary(values) if isinstance(values, list) else values
                           for key, values in metrics.items()}
                   for name, metrics in sorted(phases.items())},
    }


def stream_request(
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout_seconds: float,
    bearer_token: str | None = None,
    data_parallel_rank: int | None = None,
    clock: Any = time.perf_counter,
) -> dict[str, Any]:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("endpoint must be an absolute http(s) URL")
    connection_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_cls(parsed.hostname, parsed.port, timeout=timeout_seconds)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path += "?" + parsed.query
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    if data_parallel_rank is not None:
        headers["X-data-parallel-rank"] = str(data_parallel_rank)

    started = clock()
    first_token_at: float | None = None
    first_answer_at: float | None = None
    answer_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    chunks = 0
    response_id: str | None = None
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
            chunks += 1
            chunk_id = chunk.get("id")
            if isinstance(chunk_id, str):
                response_id = chunk_id
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            answer, reasoning = _delta_strings(chunk)
            if answer or reasoning:
                now = clock()
                if first_token_at is None:
                    first_token_at = now
                if answer and first_answer_at is None:
                    first_answer_at = now
                answer_parts.append(answer)
                reasoning_parts.append(reasoning)
        finished = clock()
    finally:
        connection.close()

    if first_token_at is None:
        raise RuntimeError("stream ended before an answer or reasoning token arrived")
    answer = "".join(answer_parts)
    reasoning = "".join(reasoning_parts)
    completion_tokens = _token_count(usage, "completion_tokens")
    decode_seconds = max(0.0, finished - first_token_at)
    decode_tps = None
    if completion_tokens is not None and completion_tokens > 1 and decode_seconds > 0:
        decode_tps = (completion_tokens - 1) / decode_seconds
    return {
        "ttft_ms": (first_token_at - started) * 1000.0,
        "first_answer_ms": None if first_answer_at is None else (first_answer_at - started) * 1000.0,
        "wall_ms": (finished - started) * 1000.0,
        "decode_tokens_per_second_after_first": decode_tps,
        "usage": usage,
        "response_text": answer,
        "reasoning_text": reasoning,
        "response_sha256": sha256_text(answer),
        "reasoning_sha256": sha256_text(reasoning),
        "sse_chunks": chunks,
        "response_id": response_id,
    }


def build_payload(args: argparse.Namespace, request_index: int) -> dict[str, Any]:
    messages = [dict(message) for message in PROFILES[args.profile]]
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.output_cap,
        "seed": args.seed,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.cache_behavior == "reuse":
        payload["cache_salt"] = f"benchmark-openai-sse:{args.profile}:{args.seed}"
    elif args.cache_behavior == "bust":
        run_id = getattr(args, "cache_run_id", None) or "direct"
        payload["cache_salt"] = f"benchmark-openai-sse:{args.profile}:{args.seed}:{run_id}:{request_index}"
    return payload


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.cache_behavior == "bust" and not getattr(args, "cache_run_id", None):
        args.cache_run_id = uuid.uuid4().hex
    token = args.bearer_token or (os.environ.get(args.bearer_token_env) if args.bearer_token_env else None)
    total = args.concurrency * args.repetitions
    warmup_count = int(getattr(args, "warmups", 0))
    lock = threading.Lock()
    next_index = 0

    def issue(index: int) -> dict[str, Any]:
        row: dict[str, Any] = {"request_index": index, "ok": False}
        try:
            row.update(
                stream_request(
                    args.endpoint,
                    build_payload(args, index),
                    timeout_seconds=args.timeout_seconds,
                    bearer_token=token,
                    data_parallel_rank=getattr(args, "data_parallel_rank", None),
                )
            )
            row["ok"] = True
            row["error"] = None
        except Exception as exc:  # Every request must remain represented in raw rows.
            row["error"] = {"type": type(exc).__name__, "message": str(exc)}
        return row

    def attempt(_: int) -> dict[str, Any]:
        nonlocal next_index
        with lock:
            index = next_index
            next_index += 1
        return issue(index)

    warmup_rows = [issue(-(index + 1)) for index in range(warmup_count)]
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(attempt, range(total)))
    elapsed = time.perf_counter() - started
    rows.sort(key=lambda row: row["request_index"])
    server_log = getattr(args, "server_log", None)
    profile_match_counts = None
    if server_log is not None:
        requested_ids = [row["response_id"] for row in rows if isinstance(row.get("response_id"), str)]
        records, profile_match_counts = poll_phase_completions(Path(server_log), requested_ids)
        attach_profile_metrics(rows, records)
    good = [row for row in rows if row["ok"]]

    def metric(name: str) -> dict[str, float | int] | None:
        return summary(float(row[name]) for row in good if row.get(name) is not None)

    exact_pairs: dict[str, int] = {}
    for row in good:
        pair = f'{row["response_sha256"]}:{row["reasoning_sha256"]}'
        exact_pairs[pair] = exact_pairs.get(pair, 0) + 1
    return {
        "schema_version": 1,
        "configuration": {
            "endpoint": args.endpoint,
            "model": args.model,
            "profile": args.profile,
            "concurrency": args.concurrency,
            "repetitions_per_worker": args.repetitions,
            "warmups": warmup_count,
            "output_cap": args.output_cap,
            "seed": args.seed,
            "cache_behavior": args.cache_behavior,
            "cache_run_id": getattr(args, "cache_run_id", None),
            "data_parallel_rank": getattr(args, "data_parallel_rank", None),
            "timeout_seconds": args.timeout_seconds,
            "bearer_auth_configured": bool(token),
            **({"server_log": str(server_log)} if server_log is not None else {}),
        },
        "request_count": total,
        "success_count": len(good),
        "error_count": total - len(good),
        "warmup": {
            "request_count": warmup_count,
            "success_count": sum(1 for row in warmup_rows if row["ok"]),
            "error_count": sum(1 for row in warmup_rows if not row["ok"]),
            "rows": warmup_rows,
        },
        "benchmark_wall_seconds": elapsed,
        "achieved_requests_per_second": total / elapsed if elapsed else None,
        "summaries": {
            "ttft_ms": metric("ttft_ms"),
            "first_answer_ms": metric("first_answer_ms"),
            "wall_ms": metric("wall_ms"),
            "decode_tokens_per_second_after_first": metric("decode_tokens_per_second_after_first"),
            "prompt_tokens": summary(float(value) for row in good if (value := _token_count(row.get("usage"), "prompt_tokens")) is not None),
            "completion_tokens": summary(float(value) for row in good if (value := _token_count(row.get("usage"), "completion_tokens")) is not None),
        },
        "exact_match_groups": [
            {"response_reasoning_hash_pair": pair, "count": count}
            for pair, count in sorted(exact_pairs.items())
        ],
        **({"profile_summaries": profile_summaries(rows, profile_match_counts)} if server_log is not None else {}),
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="default")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="chat")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3, help="Requests per concurrent worker")
    parser.add_argument("--warmups", type=int, default=0, help="Sequential requests excluded from measurements")
    parser.add_argument("--output-cap", type=int, default=64, help="Maximum completion tokens")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cache-behavior", choices=("default", "reuse", "bust"), default="default")
    parser.add_argument("--cache-run-id", help="Optional explicit scope for otherwise unique cache-bust salts")
    parser.add_argument(
        "--data-parallel-rank",
        type=int,
        help="Optional vLLM X-data-parallel-rank request header, useful for warming each DP cache",
    )
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--bearer-token", help="Bearer token (prefer --bearer-token-env to avoid shell history)")
    parser.add_argument("--bearer-token-env", default="OPENAI_API_KEY")
    parser.add_argument("--server-log", type=Path,
                        help="optional service log containing kvt_request_complete JSON lines")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.concurrency < 1 or args.repetitions < 1 or args.warmups < 0
            or args.output_cap < 1 or args.timeout_seconds <= 0):
        raise ValueError("concurrency, repetitions, output-cap, and timeout-seconds must be positive; warmups non-negative")
    if args.data_parallel_rank is not None and args.data_parallel_rank < 0:
        raise ValueError("data-parallel-rank must be non-negative")
    result = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
