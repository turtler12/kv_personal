#!/usr/bin/env python3
"""Small stdlib-only server for comparing full and BM25-selected DeepSeek prompts."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MAX_REQUEST_BYTES = int(os.environ.get("MAX_REQUEST_BYTES", 2 * 1024 * 1024))
TOKEN_THRESHOLD = int(os.environ.get("COMPRESSION_TOKEN_THRESHOLD", 4000))
BUDGET_FRACTION = float(os.environ.get("COMPRESSION_BUDGET_FRACTION", 0.25))
CHUNK_CHARS = int(os.environ.get("COMPRESSION_CHUNK_CHARS", 1600))
UPSTREAM_TIMEOUT = float(os.environ.get("DEEPSEEK_TIMEOUT_SECONDS", 180))
OUTPUT_CAP = int(os.environ.get("DEEPSEEK_MAX_TOKENS", 128))


def _load_selector():
    path = HERE.parents[1] / "research/kv-transfer/prepare_deepseek_longbench_compression.py"
    spec = importlib.util.spec_from_file_location("deepseek_bm25_selector", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load BM25 selector from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SELECTOR = _load_selector()


def approximate_tokens(text: str) -> int:
    """Conservative dependency-free estimate: ceil(UTF-8 byte count / 4)."""
    return math.ceil(len(text.encode("utf-8")) / 4)


def select_context(context: str, question: str) -> tuple[str, dict[str, Any]]:
    estimated = approximate_tokens(context)
    applied = estimated > TOKEN_THRESHOLD
    if not applied:
        selected, selected_chunks, total_chunks = context, 1, 1
    else:
        chunks = SELECTOR.chunk_text(context, CHUNK_CHARS)
        indices, _ = SELECTOR.select_chunks(
            chunks, question, budget_fraction=BUDGET_FRACTION, keep_head=0, keep_tail=0
        )
        selected = "\n\n".join(chunks[index] for index in indices)
        selected_chunks, total_chunks = len(indices), len(chunks)
    retained = (100.0 * len(selected) / len(context)) if context else 100.0
    return selected, {
        "applied": applied,
        "threshold_approx_tokens": TOKEN_THRESHOLD,
        "estimated_context_tokens": estimated,
        "budget_fraction": BUDGET_FRACTION,
        "original_characters": len(context),
        "selected_characters": len(selected),
        "retained_percentage": round(retained, 2),
        "selected_chunks": selected_chunks,
        "total_chunks": total_chunks,
    }


def prompt(context: str, question: str) -> str:
    return SELECTOR.prompt(context, question)


def stream_completion(context: str, question: str) -> dict[str, Any]:
    started = time.perf_counter()
    first_token_at = None
    pieces: list[str] = []
    error = None
    try:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured")
        base = os.environ.get("DEEPSEEK_BASE_URL", "https://onetriangle.ai/v1").rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise RuntimeError("DEEPSEEK_BASE_URL must use http or https")
        body = json.dumps({
            "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash-0731"),
            "messages": [{"role": "user", "content": prompt(context, question)}],
            "temperature": 0,
            "max_tokens": OUTPUT_CAP,
            "stream": True,
        }).encode()
        request = urllib.request.Request(
            base + "/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                    content = event.get("choices", [{}])[0].get("delta", {}).get("content")
                except (json.JSONDecodeError, IndexError, AttributeError):
                    continue
                if content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    pieces.append(content)
    except urllib.error.HTTPError as exc:
        error = f"Upstream HTTP {exc.code}"
    except urllib.error.URLError as exc:
        error = f"Upstream connection failed: {exc.reason}"
    except Exception as exc:
        error = str(exc)
    ended = time.perf_counter()
    return {
        "answer": "".join(pieces),
        "ttft_ms": round(1000 * (first_token_at - started), 2) if first_token_at else None,
        "total_latency_ms": round(1000 * (ended - started), 2),
        "input_characters": len(context),
        "error": error,
    }


def compare(context: str, question: str) -> dict[str, Any]:
    selection_started = time.perf_counter()
    optimized_context, metadata = select_context(context, question)
    selector_latency_ms = 1000.0 * (time.perf_counter() - selection_started)
    metadata["selector_latency_ms"] = round(selector_latency_ms, 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        normal_future = pool.submit(stream_completion, context, question)
        optimized_future = pool.submit(stream_completion, optimized_context, question)
        normal, optimized = normal_future.result(), optimized_future.result()
    normal["retained_percentage"] = 100.0
    optimized["retained_percentage"] = metadata["retained_percentage"]
    if optimized["ttft_ms"] is not None:
        optimized["ttft_ms"] = round(optimized["ttft_ms"] + selector_latency_ms, 2)
    optimized["total_latency_ms"] = round(
        optimized["total_latency_ms"] + selector_latency_ms, 2
    )
    return {"normal": normal, "optimized": optimized, "compression": metadata}


class Handler(BaseHTTPRequestHandler):
    server_version = "DeepSeekCompare/1.0"

    def _json(self, status: int, value: Any) -> None:
        encoded = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"ok": True})
        elif self.path in ("/", "/index.html"):
            data = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/api/compare":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("request body is required")
            if length > MAX_REQUEST_BYTES:
                self._json(413, {"error": "request body too large"})
                return
            body = json.loads(self.rfile.read(length))
            context, question = body.get("context"), body.get("question")
            if not isinstance(context, str) or not context.strip():
                raise ValueError("context must be a non-empty string")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("question must be a non-empty string")
            self._json(200, compare(context, question))
        except (ValueError, json.JSONDecodeError, AttributeError) as exc:
            self._json(400, {"error": str(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"DeepSeek compare listening at http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
