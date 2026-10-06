#!/usr/bin/env python3
"""Loopback-only Cache Studio UI / JSON proxy and serialized GPU worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parents[1] / "results" / "onetriangle-qwen-studio-20261003"
ACTIONS = {"prefill", "transfer", "decode", "delete"}


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, *, backend=None, engine=None, results=DEFAULT_RESULTS):
        super().__init__(address, Handler)
        self.backend = backend
        self.engine = engine
        self.results = Path(results)
        self.operation_lock = threading.Lock()
        self.log_lock = threading.Lock()

    def execute(self, action, payload=None):
        if self.backend:
            raw = None if payload is None else json.dumps(payload).encode()
            request = Request(
                self.backend + "/api/" + action,
                data=raw,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urlopen(request, timeout=600) as response:
                    return json.load(response)
            except HTTPError as exc:
                body = json.loads(exc.read())
                raise APIError(exc.code, body.get("error", str(exc))) from exc
            except (URLError, TimeoutError) as exc:
                raise APIError(
                    503, "GPU worker unavailable. Start the worker and SSH tunnel."
                ) from exc
        if self.engine is None:
            raise APIError(503, "GPU worker is not configured.")
        if action == "health":
            return self.engine.health()
        if action == "models":
            return self.engine.models()
        # A single inference operation at a time: preserves cache state and timings.
        if not self.operation_lock.acquire(blocking=False):
            raise APIError(
                409, "GPU worker is busy. Retry after the current operation completes."
            )
        try:
            result = getattr(self.engine, action)(**(payload or {}))
            self.results.mkdir(parents=True, exist_ok=True)
            with self.log_lock, (self.results / "events.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {"time": time.time(), "action": action, "result": result}
                    )
                    + "\n"
                )
            return result
        finally:
            self.operation_lock.release()


class APIError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class Handler(BaseHTTPRequestHandler):
    server_version = "OneTriangleLocal/1"

    def log_message(self, format, *args):
        # Never print prompt bodies or generation text into access logs.
        super().log_message(format, *args)

    def send(self, status, body, content_type="application/json"):
        if content_type == "application/json" and not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def validate_origin(self):
        host = urlparse("http://" + self.headers.get("Host", "")).hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise APIError(403, "This service only accepts loopback hosts.")
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme != "http" or parsed.netloc != self.headers.get("Host"):
                raise APIError(403, "Cross-origin requests are disabled.")

    def handle_error(self, exc):
        if isinstance(exc, APIError):
            self.send(exc.status, {"error": str(exc)})
        elif isinstance(exc, KeyError):
            self.send(404, {"error": str(exc)})
        elif isinstance(exc, (ValueError, TypeError, json.JSONDecodeError)):
            self.send(400, {"error": str(exc)})
        else:
            self.send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self):
        try:
            self.validate_origin()
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                return self.send(
                    200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
                )
            if path in {"/api/health", "/api/models"}:
                return self.send(200, self.server.execute(path.rsplit("/", 1)[1]))
            if path == "/api/results":
                file = self.server.results / "benchmark.json"
                benchmark_bytes = file.read_bytes() if file.exists() else None
                result = (
                    json.loads(benchmark_bytes)
                    if benchmark_bytes is not None
                    else {"status": "pending", "rows": [], "summary": {}}
                )
                verification = self.server.results / "independent-verification.json"
                if verification.is_file() and benchmark_bytes is not None:
                    audit = json.loads(verification.read_text())
                    expected = audit.get("input_hashes", {}).get(
                        "benchmark_json_sha256"
                    )
                    if expected == hashlib.sha256(benchmark_bytes).hexdigest():
                        result["verification"] = audit
                research = self.server.results / "research.json"
                if research.is_file():
                    result["research"] = json.loads(research.read_text())
                extension = self.server.results / "compositional.json"
                if extension.is_file():
                    document = json.loads(extension.read_text())
                    result["compositional"] = {
                        key: document[key]
                        for key in ("status", "provenance", "summary")
                    }
                thinking = self.server.results / "thinking-v4.json"
                if thinking.is_file():
                    document = json.loads(thinking.read_text())
                    digest = document.get("provenance", {}).get("mapper_sha256")
                    if digest and digest == result.get("provenance", {}).get(
                        "mapper_sha256"
                    ):
                        result["thinking"] = {
                            key: document[key]
                            for key in ("status", "provenance", "summary")
                        }
                return self.send(200, result)
            if path.startswith("/artifacts/"):
                name = path.removeprefix("/artifacts/")
                if name not in {
                    "latency.png",
                    "quality.png",
                    "category-quality.png",
                    "fanout.png",
                    "benchmark.json",
                    "RESULTS.md",
                    "research.json",
                    "development.png",
                    "precision.png",
                    "hybrid.png",
                    "compositional.png",
                    "independent-verification.json",
                    "thinking-comparison.png",
                    "thinking-v4.json",
                }:
                    raise APIError(404, "Artifact not found.")
                file = self.server.results / name
                if not file.is_file():
                    raise APIError(404, "Artifact not generated yet.")
                return self.send(
                    200,
                    file.read_bytes(),
                    mimetypes.guess_type(name)[0] or "application/octet-stream",
                )
            raise APIError(404, "Route not found.")
        except Exception as exc:
            self.handle_error(exc)

    def do_POST(self):
        try:
            self.validate_origin()
            path = urlparse(self.path).path
            action = path.removeprefix("/api/")
            if path != "/api/" + action or action not in ACTIONS:
                raise APIError(404, "Route not found.")
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise APIError(415, "Content-Type must be application/json.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_000_000:
                raise APIError(413, "JSON body must be between 1 and 1,000,000 bytes.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object.")
            return self.send(200, self.server.execute(action, payload))
        except Exception as exc:
            self.handle_error(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", help="Loopback URL of SSH-forwarded GPU worker")
    parser.add_argument(
        "--engine",
        action="store_true",
        help="Load actual Qwen checkpoints on this machine",
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    if bool(args.backend) == bool(args.engine):
        parser.error("choose exactly one of --backend or --engine")
    engine = None
    if args.backend:
        parsed = urlparse(args.backend)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
            parser.error("--backend must be an HTTP loopback URL (use SSH forwarding)")
    if args.engine:
        from engine import TransferEngine

        engine = TransferEngine()
    server = StudioServer(
        ("127.0.0.1", args.port),
        backend=args.backend,
        engine=engine,
        results=args.results,
    )
    print(f"OneTriangle Cache Studio: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
