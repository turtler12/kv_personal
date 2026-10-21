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
    connection = http.client.HTTPConnection(*endpoint, timeout=300)
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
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
    ("short-stream-64", "Explain prefix caching with one concrete example.", 64, True),
    ("multilingual-stream-128", "请用中文、العربية और हिन्दी各写一句关于缓存的话，并加入😀🚀。", 128, True),
    ("emoji-256", "Output exactly 200 emoji characters, alternating 😀 and 🚀, with no explanation.", 256, False),
    ("code-stream-512", "Write a single Python module implementing an LRU cache with type hints, docstrings, tests, and a usage example. Output only code.", 512, True),
    ("count-stream-1024", "Count from 1 upward, one integer per line, with no commentary. Continue until the response limit.", 1024, True),
]

rows = []
for name, content, cap, stream in cases:
    data = payload(content, cap, stream)
    baseline_status, baseline_raw, baseline_ms = request(BASELINE, data)
    candidate_status, candidate_raw, candidate_ms = request(CANDIDATE, data)
    baseline = normalize_sse(baseline_raw) if stream else normalize_json(baseline_raw)
    candidate = normalize_sse(candidate_raw) if stream else normalize_json(candidate_raw)
    rows.append({
        "name": name,
        "cap": cap,
        "stream": stream,
        "baseline_status": baseline_status,
        "candidate_status": candidate_status,
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "baseline": baseline,
        "candidate": candidate,
        "equal": baseline_status == candidate_status and baseline == candidate,
    })
    print(name, rows[-1]["equal"], baseline.get("usage"), flush=True)

result = {
    "schema_version": 1,
    "candidate_commit": "7fd68a14",
    "before": {"baseline": health(BASELINE), "candidate": health(CANDIDATE)},
    "rows": rows,
    "all_equal": all(row["equal"] for row in rows),
    "after": {"baseline": health(BASELINE), "candidate": health(CANDIDATE)},
}
print(json.dumps(result, ensure_ascii=False, indent=2))
