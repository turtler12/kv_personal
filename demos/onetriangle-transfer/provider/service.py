"""Mapped-prefill API that delegates all answer generation to an external vLLM.

The exchange must be mounted at the same private path in producer and decoder.
No model weights or caches travel through the customer's HTTP response.
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import uuid

DEMO = Path(__file__).resolve().parents[1]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from cache_exchange import ipc_released, remove_cache  # noqa: E402
from chat import validate_chat_request  # noqa: E402
from profiles import DEFAULT_PROFILE, PROFILES, get_profile  # noqa: E402


class PrefillService:
    def __init__(
        self, worker, exchange: Path, decoder_url: str, decoder_key: str | None = None
    ):
        parsed = urlparse(decoder_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
        ):
            raise ValueError(
                "decoder_url must be an HTTP(S) server URL without embedded credentials"
            )
        self.worker = worker
        self.profile = getattr(worker, "profile", get_profile())
        self.exchange = exchange
        self.decoder_url = decoder_url.rstrip("/")
        self.decoder_key = decoder_key
        self.lock = threading.Lock()

    def _decoder(self, path, payload=None, timeout=300):
        headers = {"Content-Type": "application/json"}
        if self.decoder_key:
            headers["Authorization"] = "Bearer " + self.decoder_key
        body = json.dumps(payload).encode() if payload is not None else None
        request = Request(self.decoder_url + path, data=body, headers=headers)
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(8 * 1024 * 1024)
            return json.loads(raw) if raw else {}

    def cleanup_expired(self):
        if not self.exchange.exists():
            return
        owners = getattr(self.worker, "ipc_owners", {})
        for cache_id in list(owners):
            if ipc_released(self.exchange, cache_id):
                del owners[cache_id]
        for path in self.exchange.iterdir():
            if (
                re.fullmatch(r"[0-9a-f]{32}", path.name)
                and not path.is_symlink()
                and path.is_dir()
                and path.name not in owners
                and time.time() - path.stat().st_mtime > 3600
            ):
                remove_cache(self.exchange, path.name)

    def complete(self, payload):
        request = validate_chat_request(payload)
        if request["model"] != self.profile.served_model or "context" not in request:
            raise ValueError(
                f"this integration requires {self.profile.served_model}, context and one user query"
            )
        self.cleanup_expired()
        if len(getattr(self.worker, "ipc_owners", {})) >= 2:
            raise RuntimeError(
                "two CUDA IPC readers are unresolved; restart the decoder before releasing their allocations"
            )
        if (
            self.exchange.exists()
            and sum(1 for p in self.exchange.iterdir() if p.is_dir()) >= 32
        ):
            raise RuntimeError(
                "cache exchange is full; resolve stalled decoder requests"
            )
        start = time.perf_counter()
        context, query = request["context"], request["messages"][0]["content"]
        if request["mode"] == "onetriangle":
            prepared = self.worker.export(
                context, query, self.exchange, max_tokens=request["max_tokens"]
            )
        else:
            context_ids, prompt = self.worker.encode(
                context, query, request["max_tokens"]
            )
            prepared = {
                "prompt_token_ids": prompt,
                "context_tokens": len(context_ids),
                "imported_prefix_tokens": 0,
                "target_prompt_tokens": len(prompt),
            }
        decoder_payload = {
            key: request[key]
            for key in ("model", "max_tokens", "temperature", "top_p", "top_k", "seed")
        }
        decoder_payload["prompt"] = prepared["prompt_token_ids"]
        if "cache_id" in prepared:
            decoder_payload["kv_transfer_params"] = {
                "onetriangle_cache_id": prepared["cache_id"]
            }
        decoder_started = time.perf_counter()
        try:
            result = self._decoder("/v1/completions", decoder_payload)
        finally:
            # A copy-complete acknowledgement permits freeing GPU memory even if
            # HTTP failed later. Missing acknowledgements never expire by TTL.
            self.cleanup_expired()
        # Only delete after the decoder's successful completion. A failed or
        # timed-out request may still be reading; those entries expire later.
        if "cache_id" in prepared:
            if prepared["cache_id"] in getattr(self.worker, "ipc_owners", {}):
                raise RuntimeError(
                    "decoder completed without releasing its CUDA IPC allocation"
                )
            remove_cache(self.exchange, prepared["cache_id"])
        choice = result["choices"][0]
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.profile.served_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": choice["text"]},
                    "finish_reason": choice["finish_reason"],
                }
            ],
            "usage": result["usage"],
            "onetriangle": {
                **{
                    key: value
                    for key, value in prepared.items()
                    if key not in {"prompt_token_ids", "cache_id"}
                },
                "mode": request["mode"],
                "decoder_engine": "vllm-0.31.0",
                "transport": "cuda-ipc"
                if getattr(self.worker, "transport", "filesystem") == "cuda-ipc"
                else "private-shared-filesystem-reference",
                "decoder_request_ms": (time.perf_counter() - decoder_started) * 1000,
                "request_ms": (time.perf_counter() - start) * 1000,
            },
        }


def make_handler(service: PrefillService, api_key: str | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def send_json(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                self.send_json(404, {"error": "not found"})
                return
            try:
                service._decoder("/health", timeout=2)
                self.send_json(
                    200,
                    {
                        "ready": True,
                        "source_only": True,
                        "decoder": "external-vllm-0.31.0",
                    },
                )
            except (URLError, TimeoutError):
                self.send_json(503, {"ready": False, "decoder": "unavailable"})

        def do_POST(self):
            if api_key and not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + api_key
            ):
                self.send_json(401, {"error": "invalid API key"})
                return
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": "not found"})
                return
            if not service.lock.acquire(blocking=False):
                self.send_json(429, {"error": "one request is already running"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2 * 1024 * 1024:
                    raise ValueError("request body must be between 1 byte and 2 MiB")
                self.connection.settimeout(30)
                payload = json.loads(self.rfile.read(length))
                result = service.complete(payload)
                self.send_json(200, result)
            except (ValueError, UnicodeError) as error:
                self.send_json(400, {"error": str(error)})
            except (HTTPError, URLError, TimeoutError):
                self.send_json(502, {"error": "decoder unavailable or request failed"})
            except Exception:
                self.send_json(
                    500, {"error": "prefill integration failed; inspect service logs"}
                )
                import traceback

                traceback.print_exc()
            finally:
                service.lock.release()

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--decoder-url", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument(
        "--transport", choices=("filesystem", "cuda-ipc"), default="filesystem"
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default=os.environ.get("ONETRIANGLE_MODEL_PROFILE", DEFAULT_PROFILE),
    )
    parser.add_argument("--decoder-tp", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--source-path", type=Path)
    parser.add_argument("--target-path", type=Path)
    args = parser.parse_args()
    key = os.getenv("ONETRIANGLE_PD_API_KEY")
    if args.host not in {"127.0.0.1", "::1", "localhost"} and not key:
        parser.error("set ONETRIANGLE_PD_API_KEY before binding beyond loopback")
    if args.profile == DEFAULT_PROFILE:
        if args.source_path or args.target_path or args.decoder_tp != 1:
            parser.error("default V4 profile uses its pinned cache and one decoder GPU")
        from prefill_worker import PrefillWorker

        worker = PrefillWorker(args.checkpoint, transport=args.transport)
    else:
        from cross_family_worker import CrossFamilyPrefillWorker

        worker = CrossFamilyPrefillWorker(
            args.checkpoint,
            profile=get_profile(args.profile),
            transport=args.transport,
            decoder_tp=args.decoder_tp,
            source_path=args.source_path,
            target_path=args.target_path,
        )
    service = PrefillService(
        worker,
        args.exchange,
        args.decoder_url,
        os.getenv("ONETRIANGLE_DECODER_API_KEY"),
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service, key))
    server.serve_forever()


if __name__ == "__main__":
    main()
