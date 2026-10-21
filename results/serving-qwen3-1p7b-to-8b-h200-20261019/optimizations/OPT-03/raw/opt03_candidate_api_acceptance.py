#!/usr/bin/env python3
"""Exercise OPT-03 candidate API behavior, concurrency, and disconnect cleanup."""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import time
from typing import Any

MODEL = "kvt-qwen3-1.7b-to-8b"


def request(
    host: str,
    port: int,
    path: str,
    payload: Any = None,
    method: str = "POST",
    timeout: float = 180.0,
) -> dict[str, Any]:
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    body = None
    headers: dict[str, str] = {}
    if payload is not None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    started = time.perf_counter()
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        return {
            "status": response.status,
            "wall_ms": (time.perf_counter() - started) * 1000.0,
            "body": raw.decode("utf-8", errors="replace"),
        }
    finally:
        connection.close()


def chat(content: str = "Reply with exactly OK", max_tokens: int = 4, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    payload.update(extra)
    return payload


def health(host: str, port: int) -> dict[str, Any]:
    result = request(host, port, "/health", method="GET")
    return {"status": result["status"], "body": json.loads(result["body"])}


def disconnect_after_first_event(host: str, port: int) -> dict[str, Any]:
    connection = http.client.HTTPConnection(host, port, timeout=180)
    payload = chat(
        "Count upward one integer per line without commentary.",
        max_tokens=1024,
        stream=True,
        stream_options={"include_usage": True},
    )
    started = time.perf_counter()
    connection.request(
        "POST",
        "/v1/chat/completions",
        body=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    first_data = None
    while True:
        line = response.readline()
        if not line:
            break
        if line.startswith(b"data: "):
            first_data = line.decode("utf-8", errors="replace").strip()
            break
    connection.close()
    return {
        "status": response.status,
        "received_first_event": first_data is not None,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--output")
    args = parser.parse_args()

    before = health(args.host, args.port)
    cases = {
        "health": before["status"],
        "valid_nonstream": request(args.host, args.port, "/v1/chat/completions", chat())["status"],
        "valid_stream": request(
            args.host,
            args.port,
            "/v1/chat/completions",
            chat(stream=True, stream_options={"include_usage": True}),
        )["status"],
        "malformed_json": request(args.host, args.port, "/v1/chat/completions", b"{bad")["status"],
        "missing_messages": request(
            args.host, args.port, "/v1/chat/completions", {"model": MODEL, "max_tokens": 4}
        )["status"],
        "over_limit": request(
            args.host, args.port, "/v1/chat/completions", chat(max_tokens=1025)
        )["status"],
        "wrong_model": request(
            args.host,
            args.port,
            "/v1/chat/completions",
            chat(model="not-the-model"),
        )["status"],
        "wrong_method": request(
            args.host, args.port, "/v1/chat/completions", method="GET"
        )["status"],
    }

    def concurrent_call(index: int) -> int:
        return int(
            request(
                args.host,
                args.port,
                "/v1/chat/completions",
                chat(f"Reply with exactly {index}", stream=True),
            )["status"]
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        concurrency = list(pool.map(concurrent_call, range(4)))

    cancellation = disconnect_after_first_event(args.host, args.port)
    cancelled_before = int(before["body"].get("cancelled_requests", 0))
    after_cancel = None
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        after_cancel = health(args.host, args.port)
        if (
            int(after_cancel["body"].get("cancelled_requests", 0)) > cancelled_before
            and not after_cancel["body"].get("busy", True)
        ):
            break
        time.sleep(0.1)

    recovery = request(
        args.host,
        args.port,
        "/v1/chat/completions",
        chat("Reply with exactly RECOVERED", stream=True),
    )
    final_health = health(args.host, args.port)
    expected = {
        "health": 200,
        "valid_nonstream": 200,
        "valid_stream": 200,
        "malformed_json": 400,
        "missing_messages": 400,
        "over_limit": 400,
        "wrong_model": 400,
        "wrong_method": 404,
    }
    checks = {
        "statuses": cases == expected,
        "concurrency": concurrency == [200, 200, 200, 200],
        "disconnect_observed": cancellation["received_first_event"],
        "cancel_counter_incremented": int(final_health["body"].get("cancelled_requests", 0))
        > cancelled_before,
        "not_busy_after_cancel": not final_health["body"].get("busy", True),
        "recovery_request": recovery["status"] == 200,
        "no_failed_requests": int(final_health["body"].get("failed_requests", 0)) == 0,
    }
    output = {
        "schema_version": 1,
        "cases": cases,
        "expected_cases": expected,
        "concurrency_statuses": concurrency,
        "cancellation": cancellation,
        "before_counters": {
            key: before["body"].get(key)
            for key in ("completed_requests", "cancelled_requests", "failed_requests", "busy")
        },
        "after_cancel_counters": {
            key: (after_cancel or final_health)["body"].get(key)
            for key in ("completed_requests", "cancelled_requests", "failed_requests", "busy")
        },
        "final_counters": {
            key: final_health["body"].get(key)
            for key in ("completed_requests", "cancelled_requests", "failed_requests", "busy")
        },
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    rendered = json.dumps(output, indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
