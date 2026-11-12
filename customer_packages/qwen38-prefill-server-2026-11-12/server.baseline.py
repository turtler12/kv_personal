#!/usr/bin/env python3
"""Authenticated OpenAI-compatible API for Qwen3.8-27B with Qwen3.5-4B mapped prefill."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODEL_ID = "qwen3.8-27b-prefill"
MAX_BODY = 2 * 1024 * 1024
LOG = logging.getLogger("qwen38_api")


class Runtime:
    def __init__(self, map_path: Path, max_context: int, tail_tokens: int) -> None:
        os.environ.setdefault("KVT_MAP_FUSED", "1")
        import torch
        from kvt.config.load import load_globals, load_model
        from kvt.config.schema import SpeedConfig
        from kvt.evals.arms import MappedPrefix
        from kvt.maps.artifact import SlotMap
        from kvt.models import registry
        from kvt.models.base import Placement
        from kvt.models.chat import encode, for_spec, stop_ids
        from kvt.models.gemma4 import enable_type_bands_for
        from kvt.maps import tokfeat
        from kvt.gen.local import LocalGenerator

        self.torch = torch
        self.MappedPrefix = MappedPrefix
        self.encode = encode
        self.max_context = max_context
        self.tail_tokens = tail_tokens
        self.lock = threading.Lock()
        self.loaded_at = time.time()
        self.requests = 0
        self.failures = 0

        source_spec = load_model("qwen3.5-4b")
        receiver_spec = load_model("qwen3.8-27b")
        speed = SpeedConfig(prefill_chunk=2048, ring_slots=1, cuda_graphs=True)
        LOG.info("loading source %s on cuda:0", source_spec.hf_id)
        source = registry.load(source_spec, Placement(("cuda:0",)), speed=speed)
        LOG.info("loading receiver %s on cuda:1", receiver_spec.hf_id)
        receiver = registry.load(receiver_spec, Placement(("cuda:1",)), speed=speed)
        tok = receiver.tok

        LOG.info("loading map %s", map_path)
        slot_map = SlotMap.load(map_path)
        if slot_map.digest() != "3b5ecb09a147fd9b":
            raise RuntimeError(f"unexpected map digest {slot_map.digest()}")
        tokfeat.enable(source, tokfeat.map_kind(slot_map))
        enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})
        slot_map = slot_map.shard(getattr(receiver, "tp", None))
        slot_map = slot_map.to(lambda m: source.layer_devices[m.inputs[0][0]], torch.bfloat16)
        if hasattr(receiver, "record_inputs"):
            receiver.record_inputs = False

        rules = load_globals()
        self.generator = LocalGenerator.from_adapter(receiver, speed=speed, loop=rules.loop)
        self.source = source
        self.receiver = receiver
        self.slot_map = slot_map
        self.tok = tok
        self.fmt = for_spec(receiver_spec, tok)
        self.stop_ids = stop_ids(self.fmt, tok)
        self.head_ids = tuple(encode(tok, self.fmt.head_for(False)))
        self.source_spec = source_spec
        self.receiver_spec = receiver_spec
        LOG.info("runtime ready map=%s", slot_map.digest())

    def health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model": MODEL_ID,
            "source": self.source_spec.hf_id,
            "receiver": self.receiver_spec.hf_id,
            "prefill": {
                "enabled": True,
                "method": "Qwen3.5-4B mapped KV/state prefill into Qwen3.8-27B",
                "map": "task_quality",
                "map_digest": "3b5ecb09a147fd9b",
                "native_tail_tokens": self.tail_tokens,
            },
            "limits": {"max_context_tokens": self.max_context, "max_completion_tokens": 1024},
            "gpu_layout": {"source_and_map": "cuda:0", "receiver": "cuda:1"},
            "busy": self.lock.locked(),
            "requests": self.requests,
            "failures": self.failures,
            "loaded_at": self.loaded_at,
        }

    @staticmethod
    def _normalize_messages(raw: Any) -> tuple[list[dict[str, str]], str | None]:
        if not isinstance(raw, list) or not raw:
            raise ValueError("messages must be a non-empty array")
        messages: list[dict[str, str]] = []
        system: list[str] = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
                raise ValueError(f"messages[{i}] has an unsupported role")
            content = item.get("content")
            if not isinstance(content, str):
                raise ValueError(f"messages[{i}].content must be a string")
            if item["role"] == "system":
                system.append(content)
            else:
                messages.append({"role": item["role"], "content": content})
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("the final non-system message must have role user")
        system_text = "\n\n".join(system) or None
        if system_text:
            first_user = next((i for i, m in enumerate(messages) if m["role"] == "user"), None)
            if first_user is None:
                raise ValueError("a user message is required")
            messages[first_user]["content"] = f"System instructions:\n{system_text}\n\n{messages[first_user]['content']}"
        return messages, system_text

    def _prompt(self, payload: dict[str, Any]) -> tuple[tuple[int, ...], int]:
        from kvt.models.chat import Message, conversation_ids, prompt_ids

        messages, _ = self._normalize_messages(payload.get("messages"))
        thinking = False
        explicit = payload.get("prefill_context")
        if explicit is not None and not isinstance(explicit, str):
            raise ValueError("prefill_context must be a string")

        if explicit:
            final = messages[-1]["content"]
            ids, split = prompt_ids(self.fmt, self.tok, first=explicit, rest=final, thinking=thinking)
        elif len(messages) > 1:
            history = tuple(Message.of(m) for m in messages[:-1])
            ids, split = conversation_ids(self.fmt, self.tok, history, messages[-1]["content"], thinking=thinking)
        else:
            ids, natural = prompt_ids(self.fmt, self.tok, first="", rest=messages[0]["content"], thinking=thinking)
            minimum = max(len(self.head_ids), natural)
            split = max(minimum, len(ids) - self.tail_tokens)

        if split >= len(ids):
            split = len(ids) - 1
        if split <= 0:
            raise ValueError("prompt is too short for mapped prefill")
        return tuple(ids), split

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        from kvt.gen.base import GenRequest

        model = payload.get("model")
        if model != MODEL_ID:
            raise ValueError(f"model must be {MODEL_ID!r}")
        if payload.get("stream", False):
            raise ValueError("streaming is not enabled on this endpoint")
        max_new = payload.get("max_completion_tokens", payload.get("max_tokens", 256))
        if isinstance(max_new, bool) or not isinstance(max_new, int) or not 1 <= max_new <= 1024:
            raise ValueError("max_tokens must be an integer from 1 to 1024")
        for key, expected in (("temperature", 0), ("n", 1)):
            if key in payload and payload[key] != expected:
                raise ValueError(f"{key} must be {expected}")

        ids, split = self._prompt(payload)
        if len(ids) + max_new > self.max_context:
            raise ValueError(f"prompt plus completion exceeds {self.max_context} tokens")
        key = hashlib.sha256(bytes(str(ids[:split]), "utf-8")).hexdigest()[:24]
        prefix = self.MappedPrefix(
            key=key,
            ids=ids[:split],
            source=self.source,
            slot_map=self.slot_map,
            map_dtype="bf16",
            head=self.head_ids,
        )
        request_id = "chatcmpl-" + uuid.uuid4().hex
        req = GenRequest(
            row_id=request_id,
            prompt_ids=ids,
            messages=None,
            thinking=False,
            max_new=max_new,
            sampling=None,
            seed=int(payload.get("seed", 0)),
            stop_ids=self.stop_ids,
            prefix=prefix,
            stop_loops=True,
        )
        out = []
        started = time.perf_counter()
        with self.lock:
            self.generator.run([req], lambda result: out.append(result), done=frozenset())
        if len(out) != 1:
            raise RuntimeError(f"generation returned {len(out)} results")
        result = out[0]
        if result.error:
            raise RuntimeError(result.error)
        clean_text = self.fmt.strip_stops(result.text)
        self.requests += 1
        return {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_ID,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": clean_text},
                "finish_reason": result.finish,
            }],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.gen_tokens,
                "total_tokens": result.prompt_tokens + result.gen_tokens,
                "prefill_tokens": split,
                "native_prompt_tokens": len(ids) - split,
            },
            "prefill": {"mapped": True, "map_digest": "3b5ecb09a147fd9b", "latency_seconds": round(time.perf_counter() - started, 3)},
        }


class Handler(BaseHTTPRequestHandler):
    runtime: Runtime
    api_keys: tuple[str, ...]

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s %s", self.address_string(), fmt % args)

    def _json(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        supplied_key = auth[7:]
        return any(hmac.compare_digest(supplied_key, key) for key in self.api_keys)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, self.runtime.health())
        elif self.path == "/v1/models":
            if not self._authorized():
                self._json(401, {"error": {"message": "invalid API key", "type": "authentication_error"}})
            else:
                self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "customer"}]})
        else:
            self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        if not self._authorized():
            self._json(401, {"error": {"message": "invalid API key", "type": "authentication_error"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("invalid request body size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            self._json(200, self.runtime.complete(payload))
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        except Exception as exc:
            self.runtime.failures += 1
            LOG.exception("request failed")
            self._json(500, {"error": {"message": "generation failed", "type": "server_error"}})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--api-key-file", required=True, type=Path)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--tail-tokens", type=int, default=256)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    keys = tuple(
        line.strip()
        for line in args.api_key_file.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    if not keys or any(len(key) < 32 for key in keys):
        raise SystemExit("API key file has no valid keys or contains a key that is too short")
    runtime = Runtime(args.map, args.max_context, args.tail_tokens)
    Handler.runtime = runtime
    Handler.api_keys = keys
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    LOG.info("listening on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
