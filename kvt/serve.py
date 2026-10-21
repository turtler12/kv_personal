"""Persistent OpenAI-compatible serving for the validated Qwen3 1.7B to 8B KV path.

The transport uses only the Python standard library. PyTorch and Transformers stay
lazy and are imported only when :class:`KVTChatRuntime` is constructed, which keeps
request validation and HTTP contract tests dependency-light.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import select
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

from . import serving_metrics

SOURCE_NAME = "1.7B"
TARGET_NAME = "8B"
DEFAULT_MODEL_ID = "kvt-qwen3-1.7b-to-8b"
MAX_BODY_BYTES = 1 * 1024 * 1024

_LOG = logging.getLogger("kvt.serve")


class APIError(Exception):
    """An error that can be returned using the OpenAI error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status: HTTPStatus = HTTPStatus.BAD_REQUEST,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.error_type = error_type
        self.param = param
        self.code = code

    def payload(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


class ClientDisconnected(Exception):
    """Raised when a streaming client disconnects or cancels the request."""


@dataclass(frozen=True, slots=True)
class ServiceLimits:
    max_context_tokens: int = 32_768
    max_new_tokens: int = 1_024
    max_body_bytes: int = MAX_BODY_BYTES

    def __post_init__(self) -> None:
        if self.max_context_tokens < 2:
            raise ValueError("max_context_tokens must be at least 2")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.max_body_bytes < 1:
            raise ValueError("max_body_bytes must be positive")


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[dict[str, str], ...]
    max_tokens: int
    stream: bool
    include_usage: bool


@dataclass(frozen=True, slots=True)
class PreparedChat:
    request: ChatRequest
    token_ids: tuple[int, ...]
    prepare_ms: float


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


class StreamDecoder:
    """Incrementally turn token IDs into stable text deltas."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.decoded = ""

    def push(self, token: int) -> str:
        self.ids.append(int(token))
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        stable = text[:-1] if text.endswith("\ufffd") else text
        delta = stable[len(self.decoded):]
        self.decoded = stable
        return delta

    def finish(self) -> str:
        """Flush text held back for a possibly incomplete final byte sequence."""

        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        delta = text[len(self.decoded):]
        self.decoded = text
        return delta


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_request(payload: Any, *, model_id: str, limits: ServiceLimits) -> ChatRequest:
    """Validate the supported OpenAI chat-completions request subset."""

    if not isinstance(payload, dict):
        raise APIError("request body must be a JSON object")
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise APIError("model is required and must be a string", param="model")
    if model != model_id:
        raise APIError(
            f"model must be {model_id!r}",
            param="model",
            code="model_not_found",
        )

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise APIError("messages must be a non-empty array", param="messages")
    messages: list[dict[str, str]] = []
    for index, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            raise APIError(f"messages[{index}] must be an object", param="messages")
        role = item.get("role")
        content = item.get("content")
        if role not in {"system", "user", "assistant"}:
            raise APIError(
                f"messages[{index}].role must be system, user, or assistant",
                param="messages",
            )
        if not isinstance(content, str):
            raise APIError(
                f"messages[{index}].content must be a string",
                param="messages",
            )
        messages.append({"role": role, "content": content})
    if messages[-1]["role"] != "user":
        raise APIError("the final message must have role 'user'", param="messages")

    if "max_tokens" in payload and "max_completion_tokens" in payload:
        if payload["max_tokens"] != payload["max_completion_tokens"]:
            raise APIError(
                "max_tokens and max_completion_tokens disagree",
                param="max_tokens",
            )
    max_tokens = payload.get("max_completion_tokens", payload.get("max_tokens", min(256, limits.max_new_tokens)))
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise APIError("max_tokens must be an integer", param="max_tokens")
    if not 1 <= max_tokens <= limits.max_new_tokens:
        raise APIError(
            f"max_tokens must be from 1 to {limits.max_new_tokens}",
            param="max_tokens",
        )

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise APIError("stream must be a boolean", param="stream")
    stream_options = payload.get("stream_options", {})
    if stream_options is None:
        stream_options = {}
    if not isinstance(stream_options, dict):
        raise APIError("stream_options must be an object", param="stream_options")
    include_usage = stream_options.get("include_usage", False)
    if not isinstance(include_usage, bool):
        raise APIError("stream_options.include_usage must be a boolean", param="stream_options")

    constrained_defaults = {
        "temperature": 0,
        "top_p": 1,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
    }
    for name, required in constrained_defaults.items():
        value = payload.get(name, required)
        if not _number(value) or value != required:
            raise APIError(
                f"{name} must be {required} for greedy generation",
                param=name,
            )
    if payload.get("logprobs", False) not in (False, None):
        raise APIError("logprobs are not supported", param="logprobs")
    for unsupported in ("tools", "tool_choice", "functions", "function_call", "response_format", "stop"):
        if unsupported in payload and payload[unsupported] is not None:
            raise APIError(f"{unsupported} is not supported", param=unsupported)

    return ChatRequest(
        model=model,
        messages=tuple(messages),
        max_tokens=max_tokens,
        stream=stream,
        include_usage=include_usage,
    )


def validate_mapper_digest(value: str) -> str:
    digest = value.lower().strip()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("mapper digest must be a 64-character SHA-256 hex digest")
    return digest


class KVTChatRuntime:
    """Persistent Qwen3 1.7B source, mapper, and Qwen3 8B decoder runtime."""

    def __init__(
        self,
        *,
        mapper_path: str | Path,
        mapper_digest: str,
        device: str,
        dtype: str,
        model_id: str,
        limits: ServiceLimits,
        local_files_only: bool = False,
        decode_cuda_graphs: bool = False,
    ) -> None:
        mapper = Path(mapper_path).expanduser().resolve()
        if not mapper.is_file():
            raise FileNotFoundError(f"mapper artifact does not exist: {mapper}")
        expected_digest = validate_mapper_digest(mapper_digest)
        os.environ["KVT_MAP_FUSED"] = "1"

        import torch

        from .chat import for_name
        from .mapper import load_mapper_artifact
        from .modeling import QwenRotaryAdapter
        from .registry import load_model, resolve
        from .tokcache import tokenizer_id

        source_pin = resolve(SOURCE_NAME)
        target_pin = resolve(TARGET_NAME)
        max_positions = target_pin.expected_max_position_embeddings
        if max_positions is not None and limits.max_context_tokens > max_positions:
            raise ValueError(
                f"max_context_tokens {limits.max_context_tokens} exceeds the pinned target limit {max_positions}"
            )

        loaded_at = time.time()
        source = load_model(
            SOURCE_NAME,
            device=device,
            dtype=dtype,
            local_files_only=local_files_only,
        )
        target = load_model(
            TARGET_NAME,
            device=device,
            dtype=dtype,
            local_files_only=local_files_only,
        )
        source.model.eval().requires_grad_(False)
        target.model.eval().requires_grad_(False)
        configured_max_positions = int(getattr(target.config, "max_position_embeddings", 0) or 0)
        if configured_max_positions and limits.max_context_tokens > configured_max_positions:
            raise ValueError(
                f"max_context_tokens {limits.max_context_tokens} exceeds the loaded target limit "
                f"{configured_max_positions}"
            )
        artifact = load_mapper_artifact(mapper, device=device)

        compatibility = {
            "source_model_id": source_pin.model_id,
            "source_revision": source_pin.revision,
            "target_model_id": target_pin.model_id,
            "target_revision": target_pin.revision,
        }
        for field_name, expected in compatibility.items():
            actual = getattr(artifact, field_name)
            if actual != expected:
                raise ValueError(
                    f"mapper {field_name} mismatch: expected {expected!r}, got {actual!r}"
                )
        actual_digest = artifact.digest()
        if actual_digest != expected_digest:
            raise ValueError(
                f"mapper digest mismatch for {mapper}: expected {expected_digest}, got {actual_digest}"
            )

        source_tokenizer_digest = tokenizer_id(source.tokenizer)
        target_tokenizer_digest = tokenizer_id(target.tokenizer)
        if not source_tokenizer_digest or not target_tokenizer_digest:
            raise ValueError("could not compute a content digest for the pinned tokenizers")
        if source_tokenizer_digest != target_tokenizer_digest:
            raise ValueError("pinned source and target tokenizer contents differ")
        source_template = getattr(source.tokenizer, "chat_template", None)
        target_template = getattr(target.tokenizer, "chat_template", None)
        if not isinstance(target_template, str) or not target_template:
            raise ValueError("pinned target tokenizer has no chat template")
        if source_template != target_template:
            raise ValueError("pinned source and target chat templates differ")

        self.torch = torch
        self.source = source
        self.target = target
        self.artifact = artifact
        self.source_rope = QwenRotaryAdapter(source.model)
        self.target_rope = QwenRotaryAdapter(target.model)
        self.stop_ids = for_name(TARGET_NAME).stop_ids(target.tokenizer)
        self.mapper_path = mapper
        self.mapper_digest = actual_digest
        self.model_id = model_id
        self.limits = limits
        self.device = device
        self.dtype = dtype
        self.loaded_at = loaded_at
        self.tokenizer_digest = target_tokenizer_digest
        self.chat_template_digest = hashlib.sha256(target_template.encode("utf-8")).hexdigest()
        self.lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._completed = 0
        self._cancelled = 0
        self._failed = 0

        from .decode import model_device
        from .decode_graph import DecodeGraphManager

        self.decode_graphs = DecodeGraphManager(
            model=target.model,
            torch=torch,
            device=model_device(target.model),
            enabled=decode_cuda_graphs,
        )

    def health(self) -> dict[str, Any]:
        with self._stats_lock:
            counters = {
                "completed_requests": self._completed,
                "cancelled_requests": self._cancelled,
                "failed_requests": self._failed,
            }
        return {
            "status": "ready",
            "model": self.model_id,
            "source": {
                "name": SOURCE_NAME,
                "model_id": self.source.spec.model_id,
                "revision": self.source.spec.revision,
            },
            "target": {
                "name": TARGET_NAME,
                "model_id": self.target.spec.model_id,
                "revision": self.target.spec.revision,
            },
            "mapper": {
                "path": str(self.mapper_path),
                "digest": self.mapper_digest,
                "fused": os.environ.get("KVT_MAP_FUSED") == "1",
            },
            "tokenizer_digest": self.tokenizer_digest,
            "chat_template_digest": self.chat_template_digest,
            "limits": {
                "max_context_tokens": self.limits.max_context_tokens,
                "max_new_tokens": self.limits.max_new_tokens,
            },
            "device": self.device,
            "dtype": self.dtype,
            "gpu_serialized": True,
            "decode_cuda_graphs": self.decode_graphs.health(),
            "loaded_at": self.loaded_at,
            "busy": self.lock.locked(),
            **counters,
        }

    def prepare(self, request: ChatRequest) -> PreparedChat:
        started = time.perf_counter()
        try:
            token_ids = self.target.tokenizer.apply_chat_template(
                list(request.messages),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception as exc:
            raise APIError(
                f"messages could not be rendered by the pinned chat template: {exc}",
                param="messages",
            ) from exc
        if not isinstance(token_ids, list) or not all(isinstance(token, int) for token in token_ids):
            raise RuntimeError("pinned tokenizer returned invalid token IDs")
        if len(token_ids) < 2:
            raise APIError("rendered chat prompt must contain at least two tokens", param="messages")
        total = len(token_ids) + request.max_tokens
        if total > self.limits.max_context_tokens:
            raise APIError(
                f"prompt has {len(token_ids)} tokens and requests {request.max_tokens} new tokens, "
                f"exceeding the {self.limits.max_context_tokens}-token service limit",
                status=HTTPStatus.BAD_REQUEST,
                param="messages",
                code="context_length_exceeded",
            )
        return PreparedChat(
            request=request,
            token_ids=tuple(token_ids),
            prepare_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _acquire(self, cancelled: Callable[[], bool]) -> float:
        started = time.perf_counter()
        while not self.lock.acquire(timeout=0.1):
            if cancelled():
                raise ClientDisconnected
        if cancelled():
            self.lock.release()
            raise ClientDisconnected
        return (time.perf_counter() - started) * 1000.0

    def generate(
        self,
        prepared: PreparedChat,
        emit_delta: Callable[[str], None],
        cancelled: Callable[[], bool],
    ) -> GenerationResult:
        """Run the mapped prefix and greedy target decode, releasing request caches in all cases."""

        from .arm import bridged_prefix_cache, run_on_prefix
        from .cache_adapter import create_dynamic_cache
        from .decode import empty_cuda, model_device

        torch = self.torch
        with serving_metrics.phase("queue_delay"):
            queue_ms = self._acquire(cancelled)
        serving_metrics.attach_torch(torch, model_device(self.target.model))
        request_started = time.perf_counter()
        failed = False
        was_cancelled = False
        prompt = boundary = dynamic = output = next_logits = next_token = graph_session = None
        try:
            prompt = torch.tensor(
                [prepared.token_ids],
                dtype=torch.long,
                device=model_device(self.source.model),
            )
            phase_started = time.perf_counter()
            prefix_cache = bridged_prefix_cache(
                self.source.model,
                self.target.model,
                self.artifact,
                prompt[:, :-1],
                bridge="mapped",
                source_rope=self.source_rope,
                target_rope=self.target_rope,
            )
            boundary = run_on_prefix(self.target.model, prompt[:, -1:], prefix_cache)
            del prefix_cache
            if torch.cuda.is_available():
                torch.cuda.synchronize(model_device(self.target.model))
            transfer_ms = (time.perf_counter() - phase_started) * 1000.0

            next_logits = boundary.logits
            graph_setup_ms = 0.0
            if not self.decode_graphs.enabled:
                dynamic = create_dynamic_cache(boundary.cache)
                boundary = None
            decoder = StreamDecoder(self.target.tokenizer)
            generated: list[int] = []
            finish_reason = "length"
            first_token_at: float | None = None
            decode_started = time.perf_counter()

            with serving_metrics.phase("decode_total"):
                for _ in range(prepared.request.max_tokens):
                    if cancelled():
                        raise ClientDisconnected
                    selection_phase = "first_token_selection" if first_token_at is None else "token_selection"
                    with serving_metrics.phase(selection_phase):
                        if next_token is None:
                            if next_logits is None:
                                raise RuntimeError("decode backend produced neither logits nor a selected token")
                            token = int(torch.argmax(next_logits, dim=-1).item())
                        else:
                            token = int(next_token.item())
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    if token in self.stop_ids:
                        finish_reason = "stop"
                        break
                    generated.append(token)
                    with serving_metrics.phase("text_sse"):
                        delta = decoder.push(token)
                        if delta:
                            emit_delta(delta)
                    if len(generated) >= prepared.request.max_tokens:
                        break
                    position = len(prepared.token_ids) + len(generated) - 1
                    if graph_session is None and dynamic is None:
                        if boundary is None:
                            raise RuntimeError("decode boundary cache was released before backend selection")
                        graph_setup_started = time.perf_counter()
                        graph_session = self.decode_graphs.begin_request(
                            boundary.cache,
                            prompt_tokens=len(prepared.token_ids),
                            max_tokens=prepared.request.max_tokens,
                            profiling=serving_metrics.enabled(),
                        )
                        graph_setup_ms = (time.perf_counter() - graph_setup_started) * 1000.0
                        if graph_session is None:
                            dynamic = create_dynamic_cache(boundary.cache)
                        boundary = None
                    if graph_session is None:
                        token_tensor = torch.tensor(
                            [[token]],
                            dtype=torch.long,
                            device=model_device(self.target.model),
                        )
                        positions = torch.tensor(
                            [position],
                            dtype=torch.long,
                            device=token_tensor.device,
                        )
                        with serving_metrics.phase("decode_forward"), torch.inference_mode():
                            output = self.target.model(
                                input_ids=token_tensor,
                                past_key_values=dynamic,
                                cache_position=positions,
                                position_ids=positions.unsqueeze(0),
                                use_cache=True,
                                logits_to_keep=1,
                            )
                        dynamic = output.past_key_values
                        next_logits = output.logits[:, -1, :]
                        next_token = None
                    else:
                        with serving_metrics.phase("decode_forward"):
                            next_token = graph_session.replay(token, position)
                        next_logits = None

                with serving_metrics.phase("text_sse"):
                    final_delta = decoder.finish()
                    if final_delta:
                        emit_delta(final_delta)
            decode_ms = (time.perf_counter() - decode_started) * 1000.0
            total_ms = (time.perf_counter() - request_started) * 1000.0
            ttft_ms = transfer_ms
            if first_token_at is not None:
                ttft_ms += (first_token_at - decode_started) * 1000.0
            result = GenerationResult(
                text=decoder.decoded,
                prompt_tokens=len(prepared.token_ids),
                completion_tokens=len(generated),
                finish_reason=finish_reason,
                timings_ms={
                    "prepare": prepared.prepare_ms,
                    "queue": queue_ms,
                    "mapped_prefill_boundary": transfer_ms,
                    "decode_graph_setup": graph_setup_ms,
                    "ttft_after_queue": ttft_ms,
                    "decode": decode_ms,
                    "gpu_section_total": total_ms,
                    "decode_graph_allocation": (
                        graph_session.preparation.allocation_ms if graph_session is not None else 0.0
                    ),
                    "decode_graph_warmup": (
                        graph_session.preparation.warmup_ms if graph_session is not None else 0.0
                    ),
                    "decode_graph_capture": (
                        graph_session.preparation.capture_ms if graph_session is not None else 0.0
                    ),
                    "decode_graph_validation": (
                        graph_session.preparation.validation_ms if graph_session is not None else 0.0
                    ),
                },
            )
            with self._stats_lock:
                self._completed += 1
            _LOG.info(
                json.dumps(
                    {
                        "event": "completion_timing",
                        "model": self.model_id,
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "finish_reason": result.finish_reason,
                        "timings_ms": result.timings_ms,
                    },
                    sort_keys=True,
                )
            )
            return result
        except ClientDisconnected:
            was_cancelled = True
            with self._stats_lock:
                self._cancelled += 1
            raise
        except Exception:
            failed = True
            with self._stats_lock:
                self._failed += 1
            raise
        finally:
            try:
                with serving_metrics.phase("cleanup"):
                    if graph_session is not None and (was_cancelled or failed):
                        try:
                            graph_session.synchronize()
                        except Exception:
                            _LOG.exception("decode graph cleanup synchronization failed")
                    output = next_logits = next_token = graph_session = dynamic = boundary = prompt = None
                    if was_cancelled or failed:
                        empty_cuda()
            finally:
                self.lock.release()


class KVTHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], runtime: Any) -> None:
        super().__init__(address, OpenAIHandler)
        self.runtime = runtime


class OpenAIHandler(BaseHTTPRequestHandler):
    server_version = "KVTQwen3OpenAI/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def runtime(self) -> Any:
        return self.server.runtime  # type: ignore[attr-defined]

    def _base_headers(self, content_type: str) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        with serving_metrics.phase("json_write"):
            body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._base_headers("application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    def _read_json(self) -> Any:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise APIError("Content-Type must be application/json")
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length or "0")
        except ValueError as exc:
            raise APIError("Content-Length must be an integer") from exc
        limit = self.runtime.limits.max_body_bytes
        if length <= 0:
            raise APIError("request body must be non-empty")
        if length > limit:
            raise APIError(
                f"request body exceeds {limit} bytes",
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                code="request_too_large",
            )
        body = self.rfile.read(length)
        try:
            return json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise APIError("request body must be valid UTF-8 JSON") from exc

    def _client_disconnected(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _write_sse(self, payload: dict[str, Any] | str) -> None:
        with serving_metrics.phase("sse_write"):
            if isinstance(payload, str):
                encoded = payload
            else:
                encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
            try:
                self.wfile.write(f"data: {encoded}\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
                raise ClientDisconnected from exc

    @staticmethod
    def _chunk(
        *,
        request_id: str,
        created: int,
        model: str,
        delta: dict[str, str],
        finish_reason: str | None,
        fingerprint: str,
    ) -> dict[str, Any]:
        return {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": fingerprint,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
        }

    def _health(self) -> None:
        self._send_json(HTTPStatus.OK, self.runtime.health())

    def do_GET(self) -> None:
        if self.path == "/health":
            self._health()
            return
        self._send_json(HTTPStatus.NOT_FOUND, APIError("not found", status=HTTPStatus.NOT_FOUND).payload())

    def do_POST(self) -> None:
        if self.path == "/health":
            self._health()
            return
        if self.path != "/v1/chat/completions":
            self._send_json(HTTPStatus.NOT_FOUND, APIError("not found", status=HTTPStatus.NOT_FOUND).payload())
            return

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        collector, token = serving_metrics.start(request_id)
        request: ChatRequest | None = None
        prepared: PreparedChat | None = None
        try:
            try:
                with serving_metrics.phase("request_validation"):
                    request = validate_request(
                        self._read_json(),
                        model_id=self.runtime.model_id,
                        limits=self.runtime.limits,
                    )
                with serving_metrics.phase("tokenization_chat_rendering"):
                    prepared = self.runtime.prepare(request)
            except APIError as exc:
                self._send_json(exc.status, exc.payload())
                return
            except Exception:
                _LOG.exception("request preparation failed")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    APIError(
                        "internal server error",
                        status=HTTPStatus.INTERNAL_SERVER_ERROR,
                        error_type="server_error",
                    ).payload(),
                )
                return

            created = int(time.time())
            fingerprint = f"kvt-{self.runtime.mapper_digest[:12]}"
            if request.stream:
                self._stream_completion(prepared, request_id, created, fingerprint)
            else:
                self._json_completion(prepared, request_id, created, fingerprint)
        finally:
            try:
                if collector is not None:
                    fields: dict[str, Any] = {}
                    if request is not None:
                        fields.update(model=request.model, stream=request.stream)
                    if prepared is not None:
                        fields["prompt_tokens"] = len(prepared.token_ids)
                    _LOG.info(
                        json.dumps(
                            collector.finish(**fields),
                            sort_keys=True,
                        )
                    )
            finally:
                serving_metrics.stop(token)

    def _json_completion(
        self,
        prepared: PreparedChat,
        request_id: str,
        created: int,
        fingerprint: str,
    ) -> None:
        try:
            result = self.runtime.generate(prepared, lambda _delta: None, self._client_disconnected)
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": prepared.request.model,
                    "system_fingerprint": fingerprint,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result.text, "refusal": None},
                            "logprobs": None,
                            "finish_reason": result.finish_reason,
                        }
                    ],
                    "usage": result.usage,
                },
            )
        except ClientDisconnected:
            return
        except Exception:
            _LOG.exception("non-stream completion failed")
            try:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    APIError(
                        "internal server error",
                        status=HTTPStatus.INTERNAL_SERVER_ERROR,
                        error_type="server_error",
                    ).payload(),
                )
            except OSError:
                pass

    def _stream_completion(
        self,
        prepared: PreparedChat,
        request_id: str,
        created: int,
        fingerprint: str,
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self._base_headers("text/event-stream")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        try:
            self._write_sse(
                self._chunk(
                    request_id=request_id,
                    created=created,
                    model=prepared.request.model,
                    delta={"role": "assistant", "content": ""},
                    finish_reason=None,
                    fingerprint=fingerprint,
                )
            )

            def emit(delta: str) -> None:
                self._write_sse(
                    self._chunk(
                        request_id=request_id,
                        created=created,
                        model=prepared.request.model,
                        delta={"content": delta},
                        finish_reason=None,
                        fingerprint=fingerprint,
                    )
                )

            result = self.runtime.generate(prepared, emit, self._client_disconnected)
            self._write_sse(
                self._chunk(
                    request_id=request_id,
                    created=created,
                    model=prepared.request.model,
                    delta={},
                    finish_reason=result.finish_reason,
                    fingerprint=fingerprint,
                )
            )
            if prepared.request.include_usage:
                self._write_sse(
                    {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": prepared.request.model,
                        "system_fingerprint": fingerprint,
                        "choices": [],
                        "usage": result.usage,
                    }
                )
            self._write_sse("[DONE]")
        except ClientDisconnected:
            return
        except Exception:
            _LOG.exception("stream completion failed")
            try:
                self._write_sse(
                    APIError(
                        "internal server error",
                        status=HTTPStatus.INTERNAL_SERVER_ERROR,
                        error_type="server_error",
                    ).payload()
                )
                self._write_sse("[DONE]")
            except ClientDisconnected:
                pass

    def log_message(self, fmt: str, *args: Any) -> None:
        _LOG.info("%s - %s", self.client_address[0], fmt % args)


def serve(
    *,
    mapper_path: str | Path,
    mapper_digest: str,
    bind: str = "127.0.0.1",
    port: int = 8000,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    model_id: str = DEFAULT_MODEL_ID,
    max_context_tokens: int = 32_768,
    max_new_tokens: int = 1_024,
    local_files_only: bool = False,
    decode_cuda_graphs: bool = False,
) -> None:
    if not 1 <= port <= 65_535:
        raise ValueError("port must be from 1 to 65535")
    limits = ServiceLimits(
        max_context_tokens=max_context_tokens,
        max_new_tokens=max_new_tokens,
    )
    runtime = KVTChatRuntime(
        mapper_path=mapper_path,
        mapper_digest=mapper_digest,
        device=device,
        dtype=dtype,
        model_id=model_id,
        limits=limits,
        local_files_only=local_files_only,
        decode_cuda_graphs=decode_cuda_graphs,
    )
    server = KVTHTTPServer((bind, port), runtime)
    _LOG.info(
        "ready on http://%s:%d model=%s mapper=%s digest=%s",
        bind,
        port,
        model_id,
        runtime.mapper_path,
        runtime.mapper_digest,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def serve_from_args(args: argparse.Namespace) -> int:
    serve(
        mapper_path=args.mapper,
        mapper_digest=args.mapper_digest,
        bind=args.bind,
        port=args.port,
        device=args.device,
        dtype=args.dtype,
        model_id=args.model_id,
        max_context_tokens=args.max_context_tokens,
        max_new_tokens=args.max_new_tokens,
        local_files_only=args.local_files_only,
        decode_cuda_graphs=getattr(args, "decode_cuda_graphs", False),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapper", type=Path, required=True, help="explicit mapper safetensors path")
    parser.add_argument("--mapper-digest", required=True, help="expected semantic SHA-256 from artifact.digest()")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-context-tokens", type=int, default=32_768)
    parser.add_argument("--max-new-tokens", type=int, default=1_024)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--decode-cuda-graphs",
        action="store_true",
        help="enable lazy CUDA Graph target decode for measured-safe buckets up to 4096 tokens",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = build_parser().parse_args(argv)
    try:
        validate_mapper_digest(args.mapper_digest)
        if not 1 <= args.port <= 65_535:
            raise ValueError("port must be from 1 to 65535")
        return serve_from_args(args)
    except ValueError as exc:
        print(f"kvt.serve: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
