#!/usr/bin/env python3
"""Authenticated OpenAI-compatible Qwen3.8 mapped-prefill server with microbatching.

Derived from server.baseline.py. Requests remain blocking at the HTTP boundary, while
one worker combines queued generation requests into LocalGenerator.run batches.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODEL_ID = "qwen3.8-27b-prefill"
MAP_DIGEST = "3b5ecb09a147fd9b"
MAX_BODY = 2 * 1024 * 1024
LOG = logging.getLogger("qwen38_api")


@dataclass
class PendingGeneration:
    request: Any
    submitted_at: float = field(default_factory=time.monotonic)
    event: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None


class MicroBatcher:
    """Thread-safe blocking request facade over one generator worker."""

    def __init__(self, generator: Any, max_batch: int = 8, batch_wait_ms: float = 2.0) -> None:
        if isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")
        if isinstance(batch_wait_ms, bool) or not isinstance(batch_wait_ms, (int, float)) or batch_wait_ms < 0:
            raise ValueError("batch_wait_ms must be a non-negative number")
        self.generator = generator
        self.max_batch = max_batch
        self.batch_wait_ms = float(batch_wait_ms)
        self._queue: queue.Queue[PendingGeneration | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._active = 0
        self._batches = 0
        self._items = 0
        self._failures = 0
        self._stopped = False
        self._worker = threading.Thread(target=self._run, name="generation-worker", daemon=True)
        self._worker.start()

    def submit(self, request: Any) -> Any:
        pending = PendingGeneration(request=request)
        with self._state_lock:
            if self._stopped:
                raise RuntimeError("generation worker is stopped")
            self._queue.put(pending)
        pending.event.wait()
        if pending.error is not None:
            raise pending.error
        return pending.result

    def _collect(self, first: PendingGeneration) -> list[PendingGeneration]:
        batch = [first]
        deadline = time.monotonic() + self.batch_wait_ms / 1000.0
        while len(batch) < self.max_batch:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = self._queue.get(timeout=remaining)
            except queue.Empty:
                break
            if item is None:
                self._queue.put(None)
                break
            batch.append(item)
        return batch

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            batch = self._collect(first)
            by_id = {item.request.row_id: item for item in batch}
            results: dict[str, Any] = {}
            with self._state_lock:
                self._active = len(batch)
                self._batches += 1
                self._items += len(batch)
            try:
                def receive(result: Any) -> None:
                    row_id = getattr(result, "row_id", None)
                    if row_id not in by_id:
                        raise RuntimeError(f"generation returned unknown row_id {row_id!r}")
                    if row_id in results:
                        raise RuntimeError(f"generation returned duplicate row_id {row_id!r}")
                    results[row_id] = result

                self.generator.run([item.request for item in batch], receive, done=frozenset())
                for row_id, item in by_id.items():
                    result = results.get(row_id)
                    if result is None:
                        item.error = RuntimeError(f"generation returned no result for {row_id}")
                    elif getattr(result, "error", None):
                        item.error = RuntimeError(result.error)
                    else:
                        item.result = result
            except BaseException as exc:
                for item in batch:
                    item.error = exc
            finally:
                failed = sum(item.error is not None for item in batch)
                with self._state_lock:
                    self._active = 0
                    self._failures += failed
                for item in batch:
                    item.event.set()

    def health(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "worker_alive": self._worker.is_alive(),
                "queue_depth": self._queue.qsize(),
                "active_requests": self._active,
                "max_batch": self.max_batch,
                "batch_wait_ms": self.batch_wait_ms,
                "batches": self._batches,
                "batched_requests": self._items,
                "generation_failures": self._failures,
            }

    def close(self, timeout: float = 5.0) -> None:
        with self._state_lock:
            if self._stopped:
                return
            self._stopped = True
        self._queue.put(None)
        self._worker.join(timeout)


class Runtime:
    def __init__(self, map_path: Path, max_context: int, tail_tokens: int, *, prefill_chunk: int = 2048,
                 ring_slots: int = 1, cuda_graphs: bool = False, max_batch: int = 8,
                 batch_wait_ms: float = 2.0) -> None:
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
        self.loaded_at = time.time()
        self._stats_lock = threading.Lock()
        self.requests = 0
        self.failures = 0
        self.speed_config = {"prefill_chunk": prefill_chunk, "ring_slots": ring_slots, "cuda_graphs": cuda_graphs}

        source_spec = load_model("qwen3.5-4b")
        receiver_spec = load_model("qwen3.8-27b")
        speed = SpeedConfig(prefill_chunk=prefill_chunk, ring_slots=ring_slots, cuda_graphs=cuda_graphs)
        LOG.info("loading source %s on cuda:0", source_spec.hf_id)
        source = registry.load(source_spec, Placement(("cuda:0",)), speed=speed)
        LOG.info("loading receiver %s on cuda:1", receiver_spec.hf_id)
        receiver = registry.load(receiver_spec, Placement(("cuda:1",)), speed=speed)
        tok = receiver.tok
        LOG.info("loading map %s", map_path)
        slot_map = SlotMap.load(map_path)
        if slot_map.digest() != MAP_DIGEST:
            raise RuntimeError(f"unexpected map digest {slot_map.digest()}")
        tokfeat.enable(source, tokfeat.map_kind(slot_map))
        enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})
        slot_map = slot_map.shard(getattr(receiver, "tp", None))
        slot_map = slot_map.to(lambda m: source.layer_devices[m.inputs[0][0]], torch.bfloat16)
        if hasattr(receiver, "record_inputs"):
            receiver.record_inputs = False
        rules = load_globals()
        self.generator = LocalGenerator.from_adapter(receiver, speed=speed, loop=rules.loop)
        self.batcher = MicroBatcher(self.generator, max_batch=max_batch, batch_wait_ms=batch_wait_ms)
        self.source, self.receiver, self.slot_map, self.tok = source, receiver, slot_map, tok
        self.fmt = for_spec(receiver_spec, tok)
        self.stop_ids = stop_ids(self.fmt, tok)
        self.head_ids = tuple(encode(tok, self.fmt.head_for(False)))
        self.source_spec, self.receiver_spec = source_spec, receiver_spec
        LOG.info("runtime ready map=%s", slot_map.digest())

    def record_failure(self) -> None:
        with self._stats_lock:
            self.failures += 1

    def health(self) -> dict[str, Any]:
        with self._stats_lock:
            requests, failures = self.requests, self.failures
        batching = self.batcher.health()
        return {
            "status": "ready" if batching["worker_alive"] else "degraded",
            "model": MODEL_ID,
            "source": self.source_spec.hf_id,
            "receiver": self.receiver_spec.hf_id,
            "prefill": {"enabled": True, "method": "Qwen3.5-4B mapped KV/state prefill into Qwen3.8-27B",
                        "map": "task_quality", "map_digest": MAP_DIGEST, "native_tail_tokens": self.tail_tokens},
            "limits": {"max_context_tokens": self.max_context, "max_completion_tokens": 1024},
            "gpu_layout": {"source_and_map": "cuda:0", "receiver": "cuda:1"},
            "runtime_config": self.speed_config,
            "batching": batching,
            "busy": batching["active_requests"] > 0,
            "requests": requests, "failures": failures, "loaded_at": self.loaded_at,
        }

    @staticmethod
    def _normalize_messages(raw: Any) -> tuple[list[dict[str, str]], str | None]:
        if not isinstance(raw, list) or not raw:
            raise ValueError("messages must be a non-empty array")
        messages, system = [], []
        for i, item in enumerate(raw):
            if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
                raise ValueError(f"messages[{i}] has an unsupported role")
            content = item.get("content")
            if not isinstance(content, str):
                raise ValueError(f"messages[{i}].content must be a string")
            (system if item["role"] == "system" else messages).append(content if item["role"] == "system" else {"role": item["role"], "content": content})
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("the final non-system message must have role user")
        system_text = "\n\n".join(system) or None
        if system_text:
            first_user = next((i for i, m in enumerate(messages) if m["role"] == "user"), None)
            if first_user is None:
                raise ValueError("a user message is required")
            messages[first_user]["content"] = f"System instructions:\n{system_text}\n\n{messages[first_user]['content']}"
        return messages, system_text

    @staticmethod
    def _validate_payload(payload: dict[str, Any]) -> int:
        if payload.get("model") != MODEL_ID:
            raise ValueError(f"model must be {MODEL_ID!r}")
        if payload.get("stream", False):
            raise ValueError("streaming is not enabled on this endpoint")
        max_new = payload.get("max_completion_tokens", payload.get("max_tokens", 256))
        if isinstance(max_new, bool) or not isinstance(max_new, int) or not 1 <= max_new <= 1024:
            raise ValueError("max_tokens must be an integer from 1 to 1024")
        for key, expected in (("temperature", 0), ("n", 1)):
            if key in payload and payload[key] != expected:
                raise ValueError(f"{key} must be {expected}")
        return max_new

    def _prompt(self, payload: dict[str, Any]) -> tuple[tuple[int, ...], int]:
        from kvt.models.chat import Message, conversation_ids, prompt_ids
        messages, _ = self._normalize_messages(payload.get("messages"))
        explicit = payload.get("prefill_context")
        if explicit is not None and not isinstance(explicit, str):
            raise ValueError("prefill_context must be a string")
        if explicit:
            ids, split = prompt_ids(self.fmt, self.tok, first=explicit, rest=messages[-1]["content"], thinking=False)
        elif len(messages) > 1:
            history = tuple(Message.of(m) for m in messages[:-1])
            ids, split = conversation_ids(self.fmt, self.tok, history, messages[-1]["content"], thinking=False)
        else:
            ids, natural = prompt_ids(self.fmt, self.tok, first="", rest=messages[0]["content"], thinking=False)
            split = max(max(len(self.head_ids), natural), len(ids) - self.tail_tokens)
        if split >= len(ids): split = len(ids) - 1
        if split <= 0: raise ValueError("prompt is too short for mapped prefill")
        return tuple(ids), split

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        from kvt.gen.base import GenRequest
        max_new = self._validate_payload(payload)
        ids, split = self._prompt(payload)
        if len(ids) + max_new > self.max_context:
            raise ValueError(f"prompt plus completion exceeds {self.max_context} tokens")
        key = hashlib.sha256(bytes(str(ids[:split]), "utf-8")).hexdigest()[:24]
        prefix = self.MappedPrefix(key=key, ids=ids[:split], source=self.source, slot_map=self.slot_map,
                                   map_dtype="bf16", head=self.head_ids)
        request_id = "chatcmpl-" + uuid.uuid4().hex
        req = GenRequest(row_id=request_id, prompt_ids=ids, messages=None, thinking=False, max_new=max_new,
                         sampling=None, seed=int(payload.get("seed", 0)), stop_ids=self.stop_ids, prefix=prefix,
                         stop_loops=True)
        started = time.perf_counter()
        result = self.batcher.submit(req)
        clean_text = self.fmt.strip_stops(result.text)
        with self._stats_lock: self.requests += 1
        return {"id": request_id, "object": "chat.completion", "created": int(time.time()), "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": clean_text}, "finish_reason": result.finish}],
                "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.gen_tokens,
                          "total_tokens": result.prompt_tokens + result.gen_tokens, "prefill_tokens": split,
                          "native_prompt_tokens": len(ids) - split},
                "prefill": {"mapped": True, "map_digest": MAP_DIGEST,
                            "latency_seconds": round(time.perf_counter() - started, 3)}}


class Handler(BaseHTTPRequestHandler):
    runtime: Runtime
    api_keys: tuple[str, ...]
    def log_message(self, fmt: str, *args: Any) -> None: LOG.info("%s %s", self.address_string(), fmt % args)
    def _json(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode(); self.send_response(status); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers(); self.wfile.write(data)
    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        return auth.startswith("Bearer ") and any(hmac.compare_digest(auth[7:], key) for key in self.api_keys)
    def do_GET(self) -> None:
        if self.path == "/health": self._json(200, self.runtime.health())
        elif self.path == "/v1/models":
            if not self._authorized(): self._json(401, {"error": {"message": "invalid API key", "type": "authentication_error"}})
            else: self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "customer"}]})
        else: self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions": self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}}); return
        if not self._authorized(): self._json(401, {"error": {"message": "invalid API key", "type": "authentication_error"}}); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY: raise ValueError("invalid request body size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict): raise ValueError("request body must be a JSON object")
            self._json(200, self.runtime.complete(payload))
        except (ValueError, json.JSONDecodeError) as exc: self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        except Exception:
            self.runtime.record_failure(); LOG.exception("request failed")
            self._json(500, {"error": {"message": "generation failed", "type": "server_error"}})


def env(name: str, default: str) -> str: return os.environ.get(name, default)
def env_bool(name: str, default: bool) -> bool:
    value = env(name, "1" if default else "0").strip().lower()
    if value in {"1", "true", "yes", "on"}: return True
    if value in {"0", "false", "no", "off"}: return False
    raise ValueError(f"{name} must be a boolean")

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=env("QWEN38_HOST", "0.0.0.0")); parser.add_argument("--port", type=int, default=int(env("QWEN38_PORT", "8000")))
    parser.add_argument("--map", required=True, type=Path); parser.add_argument("--api-key-file", required=True, type=Path)
    parser.add_argument("--max-context", type=int, default=int(env("QWEN38_MAX_CONTEXT", "32768")))
    parser.add_argument("--tail-tokens", type=int, default=int(env("QWEN38_TAIL_TOKENS", "256")))
    parser.add_argument("--batch-wait-ms", type=float, default=float(env("QWEN38_BATCH_WAIT_MS", "2")))
    parser.add_argument("--max-batch", type=int, default=int(env("QWEN38_MAX_BATCH", "8")))
    parser.add_argument("--ring-slots", type=int, default=int(env("QWEN38_RING_SLOTS", "1")))
    parser.add_argument("--prefill-chunk", type=int, default=int(env("QWEN38_PREFILL_CHUNK", "2048")))
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=env_bool("QWEN38_CUDA_GRAPHS", False))
    args = parser.parse_args(argv)
    if args.max_batch < 1 or args.ring_slots < 1 or args.prefill_chunk < 1 or args.batch_wait_ms < 0: parser.error("batch/config numeric values are out of range")
    return args

def main() -> None:
    args = parse_args(); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    keys = tuple(line.strip() for line in args.api_key_file.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#"))
    if not keys or any(len(key) < 32 for key in keys): raise SystemExit("API key file has no valid keys or contains a key that is too short")
    runtime = Runtime(args.map, args.max_context, args.tail_tokens, prefill_chunk=args.prefill_chunk, ring_slots=args.ring_slots,
                      cuda_graphs=args.cuda_graphs, max_batch=args.max_batch, batch_wait_ms=args.batch_wait_ms)
    Handler.runtime, Handler.api_keys = runtime, keys
    server = ThreadingHTTPServer((args.host, args.port), Handler); LOG.info("listening on %s:%d", args.host, args.port)
    try: server.serve_forever()
    finally: runtime.batcher.close()

if __name__ == "__main__": main()
