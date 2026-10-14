"""Standard-library HTTP server for the sparse-context custom runtime."""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import uuid

from .policy import parse_request
from .runtime import RuntimeConfig, SparseContextRuntime


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost")


def _validate_listener_auth(
    host: str, api_key: str | None, trust_provider_ingress: bool
) -> None:
    if not _is_loopback(host) and not api_key and not trust_provider_ingress:
        raise ValueError(
            "ONETRIANGLE_API_KEY is required for a non-loopback listener unless "
            "--trust-provider-ingress is set behind a private authenticated provider ingress"
        )


class SparseContextService:
    def __init__(self, runtime: SparseContextRuntime) -> None:
        self.runtime = runtime
        self.lock = threading.Lock()

    def complete(self, payload: object) -> dict[str, object]:
        result = self.runtime.complete(parse_request(payload))
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "llama-3.3-70b-sparse-context",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["answer"]},
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": result["usage"],
            "onetriangle": result["onetriangle"],
        }


def make_handler(service: SparseContextService, api_key: str | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            return

        def send_json(self, status: int, payload: object) -> None:
            data = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_json(404, {"error": "not found"})
                return
            self.send_json(200, {"ready": True, **service.runtime.identity()})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": "not found"})
                return
            if api_key and not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + api_key
            ):
                self.send_json(401, {"error": "invalid API key"})
                return
            if not service.lock.acquire(blocking=False):
                self.send_json(429, {"error": "one request is already running"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("request body must be between 1 byte and 8 MiB")
                payload = json.loads(self.rfile.read(length))
                self.send_json(200, service.complete(payload))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})
            except Exception as error:  # surfaced without a misleading fallback
                self.send_json(500, {"error": f"inference failed: {error}"})
            finally:
                service.lock.release()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    defaults = RuntimeConfig()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8782)
    parser.add_argument("--source-model", default=defaults.source_model)
    parser.add_argument("--source-revision", default=defaults.source_revision)
    parser.add_argument("--target-model", default=defaults.target_model)
    parser.add_argument("--target-revision", default=defaults.target_revision)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument(
        "--trust-provider-ingress",
        action="store_true",
        help=(
            "allow a non-loopback listener without an application API key only "
            "behind a private provider-authenticated ingress"
        ),
    )
    args = parser.parse_args()
    api_key = os.environ.get("ONETRIANGLE_API_KEY")
    try:
        _validate_listener_auth(args.host, api_key, args.trust_provider_ingress)
    except ValueError as error:
        parser.error(str(error))
    runtime = SparseContextRuntime(
        RuntimeConfig(
            source_model=args.source_model,
            source_revision=args.source_revision,
            target_model=args.target_model,
            target_revision=args.target_revision,
            source_device=args.source_device,
            target_device=args.target_device,
        )
    )
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(SparseContextService(runtime), api_key)
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
