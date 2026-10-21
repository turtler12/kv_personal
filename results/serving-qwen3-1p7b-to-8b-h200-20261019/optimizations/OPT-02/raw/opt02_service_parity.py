#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import http.client
import json
import time
from typing import Any

BASELINE = ("127.0.0.1", 8000)
CANDIDATE = ("127.0.0.1", 8001)
MODEL = "kvt-qwen3-1.7b-to-8b"


def request(endpoint: tuple[str, int], payload: dict[str, Any]) -> tuple[int, bytes, float]:
    connection = http.client.HTTPConnection(*endpoint, timeout=180)
    body = json.dumps(payload, separators=(",", ":")).encode()
    started = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    raw = response.read()
    elapsed = (time.perf_counter() - started) * 1000.0
    connection.close()
    return response.status, raw, elapsed


def health(endpoint: tuple[str, int]) -> dict[str, Any]:
    connection = http.client.HTTPConnection(*endpoint, timeout=30)
    connection.request("GET", "/health")
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    assert response.status == 200, (response.status, raw)
    return json.loads(raw)


def normalize_json(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw)
    choice = data["choices"][0]
    message = choice["message"]
    return {
        "model": data.get("model"),
        "fingerprint": data.get("system_fingerprint"),
        "content": message.get("content"),
        "reasoning_content": message.get("reasoning_content"),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage"),
    }


def normalize_sse(raw: bytes) -> dict[str, Any]:
    events = []
    content = []
    reasoning = []
    finish = None
    usage = None
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: "):
            continue
        text = line[6:]
        if text == "[DONE]":
            continue
        event = json.loads(text)
        choice = event.get("choices", [{}])[0] if event.get("choices") else {}
        delta = choice.get("delta") or {}
        normalized = {
            "delta": delta,
            "finish_reason": choice.get("finish_reason"),
            "usage": event.get("usage"),
            "model": event.get("model"),
            "fingerprint": event.get("system_fingerprint"),
        }
        events.append(normalized)
        if delta.get("content"):
            content.append(delta["content"])
        if delta.get("reasoning_content"):
            reasoning.append(delta["reasoning_content"])
        if choice.get("finish_reason") is not None:
            finish = choice["finish_reason"]
        if event.get("usage") is not None:
            usage = event["usage"]
    digest = hashlib.sha256(json.dumps(events, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
        "finish_reason": finish,
        "usage": usage,
        "event_digest": digest,
        "event_count": len(events),
    }


def payload(content: str, cap: int, stream: bool) -> dict[str, Any]:
    value: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": cap,
        "stream": stream,
    }
    if stream:
        value["stream_options"] = {"include_usage": True}
    return value


cases = [
    ("short-1", "Name one benefit of prefix caching in one sentence.", 1, False),
    ("short-8", "Name one benefit of prefix caching in one sentence.", 8, False),
    ("short-128", "Name one benefit of prefix caching in one sentence.", 128, False),
    ("short-stream-32", "Name one benefit of prefix caching in one sentence.", 32, True),
    ("bucket256-a", "alpha " * 80, 16, False),
    ("bucket256-b", "beta " * 160, 16, False),
    ("bucket512-a", "gamma " * 260, 16, False),
    ("bucket512-b", "delta " * 340, 16, False),
    ("bucket1024-a", "epsilon " * 700, 16, False),
    ("bucket1024-b", "zeta " * 850, 16, False),
    ("bucket2048-a", "eta " * 1400, 16, False),
    ("bucket2048-b", "theta " * 1800, 16, False),
    ("bucket4096-a", "iota " * 3000, 16, False),
    ("bucket4096-b", "kappa " * 3800, 16, False),
    ("fallback-long", "lambda " * 5000, 8, False),
]

before = health(CANDIDATE)
rows = []
for name, content, cap, stream in cases:
    body = payload(content, cap, stream)
    baseline_status, baseline_raw, baseline_ms = request(BASELINE, body)
    candidate_status, candidate_raw, candidate_ms = request(CANDIDATE, body)
    baseline_value = normalize_sse(baseline_raw) if stream else normalize_json(baseline_raw)
    candidate_value = normalize_sse(candidate_raw) if stream else normalize_json(candidate_raw)
    row = {
        "name": name,
        "stream": stream,
        "cap": cap,
        "baseline_status": baseline_status,
        "candidate_status": candidate_status,
        "equal": baseline_value == candidate_value,
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "baseline": baseline_value,
        "candidate": candidate_value,
    }
    rows.append(row)
    print(json.dumps({k: row[k] for k in ("name", "equal", "baseline_status", "candidate_status", "baseline_ms", "candidate_ms")}, sort_keys=True), flush=True)

after = health(CANDIDATE)
result = {
    "schema_version": 1,
    "before_graph_health": before.get("decode_cuda_graphs"),
    "after_graph_health": after.get("decode_cuda_graphs"),
    "all_equal": all(row["equal"] and row["baseline_status"] == 200 and row["candidate_status"] == 200 for row in rows),
    "rows": rows,
}
path = "/opt/opt02-service-parity.json"
with open(path, "w") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps({"output": path, "all_equal": result["all_equal"], "after_graph_health": result["after_graph_health"]}, indent=2, sort_keys=True))
raise SystemExit(0 if result["all_equal"] else 1)
