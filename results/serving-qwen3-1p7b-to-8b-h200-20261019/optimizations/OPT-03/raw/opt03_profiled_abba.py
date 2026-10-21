#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import http.client
import json
import time
from typing import Any

ENDPOINTS = {"baseline": ("127.0.0.1", 8002), "candidate": ("127.0.0.1", 8001)}
MODEL = "kvt-qwen3-1.7b-to-8b"
WORKLOADS = [
    ("multilingual-128", "请用中文、العربية और हिन्दी各写一句关于缓存的话，并加入😀🚀。", 128),
    ("code-512", "Write a single Python module implementing an LRU cache with type hints, docstrings, tests, and a usage example. Output only code.", 512),
    ("count-1024", "Count from 1 upward, one integer per line, with no commentary. Continue until the response limit.", 1024),
]


def request(endpoint: tuple[str, int], content: str, cap: int) -> dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": cap,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    connection = http.client.HTTPConnection(*endpoint, timeout=300)
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    started = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    raw = response.read()
    wall_ms = (time.perf_counter() - started) * 1000.0
    connection.close()
    content_parts = []
    normalized = []
    usage = None
    finish = None
    first_event_at = None
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        if first_event_at is None:
            first_event_at = time.perf_counter()
        event = json.loads(line[6:])
        choice = event.get("choices", [{}])[0] if event.get("choices") else {}
        delta = choice.get("delta") or {}
        normalized.append({
            "delta": delta,
            "finish_reason": choice.get("finish_reason"),
            "usage": event.get("usage"),
            "model": event.get("model"),
            "fingerprint": event.get("system_fingerprint"),
        })
        if delta.get("content"):
            content_parts.append(delta["content"])
        if choice.get("finish_reason") is not None:
            finish = choice["finish_reason"]
        if event.get("usage") is not None:
            usage = event["usage"]
    return {
        "status": response.status,
        "wall_ms": wall_ms,
        "content_sha256": hashlib.sha256("".join(content_parts).encode()).hexdigest(),
        "event_sha256": hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "event_count": len(normalized),
        "usage": usage,
        "finish_reason": finish,
    }


rows = []
for workload, content, cap in WORKLOADS:
    for arm in ("baseline", "candidate"):
        warm = request(ENDPOINTS[arm], content + "\nWarmup marker.", cap)
        rows.append({"workload": workload, "arm": arm, "kind": "warmup", "rep": -1, **warm})
        print(workload, arm, "warmup", warm["usage"], flush=True)
    for rep in range(3):
        order = ("baseline", "candidate") if rep % 2 == 0 else ("candidate", "baseline")
        paired = {}
        for arm in order:
            result = request(ENDPOINTS[arm], content + f"\nDeterministic run {rep}.", cap)
            rows.append({"workload": workload, "arm": arm, "kind": "measure", "rep": rep, **result})
            paired[arm] = result
            print(workload, arm, rep, result["usage"], flush=True)
        assert paired["baseline"]["content_sha256"] == paired["candidate"]["content_sha256"]
        assert paired["baseline"]["event_sha256"] == paired["candidate"]["event_sha256"]
        assert paired["baseline"]["usage"] == paired["candidate"]["usage"]
        assert paired["baseline"]["finish_reason"] == paired["candidate"]["finish_reason"]

print(json.dumps({"schema_version": 1, "candidate_commit": "7fd68a14", "rows": rows}, indent=2))
