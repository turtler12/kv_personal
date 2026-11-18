"""OpenAI-compatible gateway from coding-agent harnesses to OneTriangle runtimes.

The gateway is intentionally dependency-free. It accepts the broader request shape
used by OpenHands, records cache-session metadata, sanitizes the request for either
an OpenAI-compatible upstream or the repository's strict ``kvt.serve`` endpoint,
and relays JSON or server-sent-event responses without interpreting model output.

This first integration transports cache namespaces and exact prompt fingerprints.
The upstream inference runtime remains responsible for storing and reusing tensor
caches. The gateway never treats its diagnostic byte-prefix measurement as proof
that two tokenized model prefixes are compatible.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import socket
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib import error, request


LOG = logging.getLogger("onetriangle.openhands_gateway")
DEFAULT_PUBLIC_MODEL = "onetriangle-coder"
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
_INTEGRATION_FIELDS = {
    "one_triangle",
    "prompt_cache_key",
    "repo_snapshot",
}
_STRICT_DROP_FIELDS = {
    "include",
    "metadata",
    "parallel_tool_calls",
    "reasoning",
    "reasoning_effort",
    "safety_identifier",
    "seed",
    "service_tier",
    "store",
    "user",
    "verbosity",
}
_STRICT_ALLOWED_FIELDS = {
    "frequency_penalty",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "messages",
    "model",
    "n",
    "presence_penalty",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
}


class GatewayError(Exception):
    """A client-visible OpenAI-style API error."""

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


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    upstream_url: str
    upstream_model: str
    public_model: str = DEFAULT_PUBLIC_MODEL
    upstream_api_key: str | None = None
    gateway_api_key: str | None = None
    upstream_mode: str = "kvt_strict"
    timeout_seconds: float = 600.0
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    max_sessions: int = 4096
    forward_prompt_cache_key: bool = False

    def __post_init__(self) -> None:
        if not self.upstream_url.startswith(("http://", "https://")):
            raise ValueError("upstream_url must use http or https")
        if not self.upstream_model:
            raise ValueError("upstream_model must be non-empty")
        if not self.public_model:
            raise ValueError("public_model must be non-empty")
        if self.upstream_mode not in {"kvt_strict", "openai"}:
            raise ValueError("upstream_mode must be 'kvt_strict' or 'openai'")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_body_bytes < 1:
            raise ValueError("max_body_bytes must be positive")
        if self.max_sessions < 1:
            raise ValueError("max_sessions must be positive")


@dataclass(frozen=True, slots=True)
class RequestMetadata:
    namespace: str | None
    project: str | None
    role: str | None
    repo_snapshot: str | None
    prompt_sha256: str
    prompt_bytes: int
    common_prefix_bytes: int
    common_prefix_ratio: float
    cache_status: str

    def response_headers(self) -> dict[str, str]:
        headers = {
            "X-OneTriangle-Prompt-SHA256": self.prompt_sha256,
            "X-OneTriangle-Prompt-Bytes": str(self.prompt_bytes),
            "X-OneTriangle-Common-Prefix-Bytes": str(self.common_prefix_bytes),
            "X-OneTriangle-Common-Prefix-Ratio": f"{self.common_prefix_ratio:.6f}",
            "X-OneTriangle-Cache-Status": self.cache_status,
        }
        optional = {
            "X-OneTriangle-Cache-Namespace": self.namespace,
            "X-OneTriangle-Project": self.project,
            "X-OneTriangle-Role": self.role,
            "X-OneTriangle-Repo-Snapshot": self.repo_snapshot,
        }
        headers.update({key: value for key, value in optional.items() if value})
        return headers

    def upstream_headers(self) -> dict[str, str]:
        headers = self.response_headers()
        headers["X-OneTriangle-Prefix-Metric"] = "canonical-json-bytes"
        return headers


@dataclass(slots=True)
class _TrackedPrompt:
    prompt: bytes
    touched_at: float


def _common_prefix_length(left: bytes, right: bytes) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


class PrefixTracker:
    """Thread-safe diagnostic prefix tracking keyed by the harness cache shard."""

    def __init__(self, max_sessions: int = 4096) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self.max_sessions = max_sessions
        self._entries: dict[str, _TrackedPrompt] = {}
        self._lock = threading.Lock()

    def observe(self, namespace: str | None, prompt: bytes) -> tuple[str, int, float]:
        if not namespace:
            return "disabled", 0, 0.0
        now = time.monotonic()
        with self._lock:
            previous = self._entries.get(namespace)
            if previous is None:
                status = "cold"
                common = 0
            else:
                common = _common_prefix_length(previous.prompt, prompt)
                if previous.prompt == prompt:
                    status = "exact"
                elif prompt.startswith(previous.prompt):
                    status = "extend"
                elif previous.prompt.startswith(prompt):
                    status = "rewind"
                else:
                    status = "diverged"
            self._entries[namespace] = _TrackedPrompt(prompt=prompt, touched_at=now)
            self._evict_if_needed()
        denominator = max(1, len(prompt))
        return status, common, common / denominator

    def _evict_if_needed(self) -> None:
        overflow = len(self._entries) - self.max_sessions
        if overflow <= 0:
            return
        oldest = sorted(self._entries.items(), key=lambda item: item[1].touched_at)
        for namespace, _entry in oldest[:overflow]:
            self._entries.pop(namespace, None)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "tracked_sessions": len(self._entries),
                "max_sessions": self.max_sessions,
            }


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _frame(label: str, value: Any) -> bytes:
    body = _json_bytes(value)
    return (
        label.encode("ascii")
        + b":"
        + str(len(body)).encode("ascii")
        + b":"
        + body
        + b"\n"
    )


def canonical_prompt(payload: Mapping[str, Any]) -> bytes:
    """Build an append-stable diagnostic serialization of prompt-affecting fields."""

    output = bytearray(b"onetriangle-openhands-prefix-v1\n")
    output.extend(_frame("model", payload.get("model")))
    output.extend(_frame("tools", payload.get("tools") or []))
    output.extend(_frame("tool_choice", payload.get("tool_choice")))
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            output.extend(_frame("message", message))
    else:
        output.extend(_frame("messages", messages))
    return bytes(output)


def _optional_text(value: Any, *, field: str, max_length: int = 512) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise GatewayError(f"{field} must be a string", param=field)
    if len(value) > max_length:
        raise GatewayError(f"{field} exceeds {max_length} characters", param=field)
    if "\r" in value or "\n" in value:
        raise GatewayError(f"{field} must not contain line breaks", param=field)
    return value


def _body_metadata(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = payload.get("one_triangle", {})
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise GatewayError("one_triangle must be an object", param="one_triangle")
    return raw


def extract_metadata(
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    tracker: PrefixTracker,
) -> RequestMetadata:
    body = _body_metadata(payload)
    namespace = _optional_text(
        payload.get("prompt_cache_key")
        or body.get("cache_namespace")
        or headers.get("X-OneTriangle-Cache-Namespace")
        or headers.get("X-Litellm-Session-Id"),
        field="prompt_cache_key",
    )
    project = _optional_text(
        body.get("project") or headers.get("X-OneTriangle-Project"),
        field="one_triangle.project",
    )
    role = _optional_text(
        body.get("role") or headers.get("X-OneTriangle-Role"),
        field="one_triangle.role",
    )
    repo_snapshot = _optional_text(
        payload.get("repo_snapshot")
        or body.get("repo_snapshot")
        or headers.get("X-OneTriangle-Repo-Snapshot"),
        field="repo_snapshot",
    )
    prompt = canonical_prompt(payload)
    status, common, ratio = tracker.observe(namespace, prompt)
    return RequestMetadata(
        namespace=namespace,
        project=project,
        role=role,
        repo_snapshot=repo_snapshot,
        prompt_sha256=hashlib.sha256(prompt).hexdigest(),
        prompt_bytes=len(prompt),
        common_prefix_bytes=common,
        common_prefix_ratio=ratio,
        cache_status=status,
    )


def _text_content(content: Any, *, index: int) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise GatewayError(
            f"messages[{index}].content must be text for the strict KVT upstream",
            param="messages",
        )
    pieces: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in {"text", "input_text"}:
            raise GatewayError(
                f"messages[{index}] contains non-text content unsupported by the strict KVT upstream",
                param="messages",
            )
        text = part.get("text")
        if not isinstance(text, str):
            raise GatewayError(
                f"messages[{index}] has an invalid text content part",
                param="messages",
            )
        pieces.append(text)
    return "".join(pieces)


def _strict_messages(payload: Mapping[str, Any]) -> list[dict[str, str]]:
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise GatewayError("messages must be a non-empty array", param="messages")
    messages: list[dict[str, str]] = []
    for index, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise GatewayError(f"messages[{index}] must be an object", param="messages")
        role = message.get("role")
        if role not in {"system", "user", "assistant"}:
            raise GatewayError(
                "the strict KVT upstream supports only system, user, and assistant roles; "
                "configure OpenHands with native_tool_calling=False",
                param="messages",
                code="strict_upstream_requires_text_tools",
            )
        if message.get("tool_calls"):
            raise GatewayError(
                "the strict KVT upstream does not support native tool calls; "
                "configure OpenHands with native_tool_calling=False",
                param="messages",
                code="strict_upstream_requires_text_tools",
            )
        messages.append(
            {
                "role": role,
                "content": _text_content(message.get("content"), index=index),
            }
        )
    if messages[-1]["role"] != "user":
        raise GatewayError(
            "the strict KVT upstream requires the final message to be a user observation",
            param="messages",
        )
    return messages


def prepare_upstream_payload(payload: Any, config: GatewayConfig) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise GatewayError("request body must be a JSON object")
    model = payload.get("model")
    if model != config.public_model:
        raise GatewayError(
            f"model must be {config.public_model!r}",
            param="model",
            code="model_not_found",
        )
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise GatewayError("stream must be a boolean", param="stream")

    if config.upstream_mode == "openai":
        forwarded = dict(payload)
        forwarded["model"] = config.upstream_model
        forwarded.pop("one_triangle", None)
        forwarded.pop("repo_snapshot", None)
        if not config.forward_prompt_cache_key:
            forwarded.pop("prompt_cache_key", None)
        return forwarded

    tools = payload.get("tools")
    if tools:
        raise GatewayError(
            "the configured strict KVT upstream does not support native tools; "
            "set native_tool_calling=False in the OpenHands LLM config",
            param="tools",
            code="strict_upstream_requires_text_tools",
        )
    if payload.get("tool_choice") not in (None, "none"):
        raise GatewayError(
            "the configured strict KVT upstream does not support tool_choice",
            param="tool_choice",
            code="strict_upstream_requires_text_tools",
        )

    forwarded: dict[str, Any] = {
        key: value
        for key, value in payload.items()
        if key in _STRICT_ALLOWED_FIELDS and key not in _INTEGRATION_FIELDS
    }
    forwarded["model"] = config.upstream_model
    forwarded["messages"] = _strict_messages(payload)

    constrained_defaults = {
        "temperature": 0,
        "top_p": 1,
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
    }
    for name, required in constrained_defaults.items():
        value = forwarded.get(name, required)
        if value is None:
            forwarded.pop(name, None)
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value != required
        ):
            raise GatewayError(
                f"{name} must be {required} for the strict KVT upstream",
                param=name,
            )
    forwarded.setdefault("temperature", 0)

    max_tokens = forwarded.get("max_tokens")
    max_completion_tokens = forwarded.get("max_completion_tokens")
    if (
        max_tokens is not None
        and max_completion_tokens is not None
        and max_tokens != max_completion_tokens
    ):
        raise GatewayError(
            "max_tokens and max_completion_tokens must agree",
            param="max_tokens",
        )
    if not stream:
        forwarded.pop("stream_options", None)

    unknown = (
        set(payload)
        - _STRICT_ALLOWED_FIELDS
        - _STRICT_DROP_FIELDS
        - _INTEGRATION_FIELDS
    )
    unknown -= {"tool_choice", "tools"}
    if unknown:
        LOG.debug("dropping unsupported strict-upstream fields: %s", sorted(unknown))
    return forwarded


class OpenHandsGatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        config: GatewayConfig,
        tracker: PrefixTracker | None = None,
    ) -> None:
        self.config = config
        self.tracker = tracker or PrefixTracker(config.max_sessions)
        super().__init__(address, OpenHandsGatewayHandler)


class OpenHandsGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "OneTriangleOpenHandsGateway/0.1"

    @property
    def gateway(self) -> OpenHandsGatewayServer:
        return self.server  # type: ignore[return-value]

    def _authorized(self) -> bool:
        expected = self.gateway.config.gateway_api_key
        if not expected:
            return True
        supplied = self.headers.get("Authorization", "")
        prefix = "Bearer "
        return supplied.startswith(prefix) and hmac.compare_digest(
            supplied[len(prefix) :],
            expected,
        )

    def _base_headers(self, content_type: str) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")

    def _send_json(
        self,
        status: int | HTTPStatus,
        payload: Any,
        *,
        metadata: RequestMetadata | None = None,
    ) -> None:
        body = _json_bytes(payload)
        self.send_response(int(status))
        self._base_headers("application/json")
        if metadata:
            for name, value in metadata.response_headers().items():
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Any:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise GatewayError("Content-Length is required")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise GatewayError("invalid Content-Length") from exc
        if length < 1:
            raise GatewayError("request body must not be empty")
        if length > self.gateway.config.max_body_bytes:
            raise GatewayError(
                "request body is too large",
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        body = self.rfile.read(length)
        try:
            return json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GatewayError("request body must be valid UTF-8 JSON") from exc

    def _upstream_request(
        self,
        payload: dict[str, Any],
        metadata: RequestMetadata,
    ) -> request.Request:
        headers = {
            "Accept": "text/event-stream"
            if payload.get("stream")
            else "application/json",
            "Content-Type": "application/json",
            "User-Agent": self.server_version,
            **metadata.upstream_headers(),
        }
        if self.gateway.config.upstream_api_key:
            headers["Authorization"] = f"Bearer {self.gateway.config.upstream_api_key}"
        return request.Request(
            self.gateway.config.upstream_url,
            data=_json_bytes(payload),
            method="POST",
            headers=headers,
        )

    def _relay_json(
        self,
        upstream: Any,
        metadata: RequestMetadata,
        *,
        status: int | None = None,
    ) -> None:
        body = upstream.read()
        response_status = status if status is not None else upstream.status
        self.send_response(response_status)
        content_type = upstream.headers.get("Content-Type", "application/json")
        self._base_headers(content_type)
        for name, value in metadata.response_headers().items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _relay_stream(self, upstream: Any, metadata: RequestMetadata) -> None:
        self.send_response(upstream.status)
        self._base_headers(upstream.headers.get("Content-Type", "text/event-stream"))
        for name, value in metadata.response_headers().items():
            self.send_header(name, value)
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        read_chunk = getattr(upstream, "read1", upstream.read)
        try:
            while True:
                chunk = read_chunk(64 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            LOG.info("OpenHands client disconnected during streamed completion")

    def _models(self) -> None:
        now = int(time.time())
        self._send_json(
            HTTPStatus.OK,
            {
                "object": "list",
                "data": [
                    {
                        "id": self.gateway.config.public_model,
                        "object": "model",
                        "created": now,
                        "owned_by": "one-triangle",
                    }
                ],
            },
        )

    def _health(self) -> None:
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "public_model": self.gateway.config.public_model,
                "upstream_model": self.gateway.config.upstream_model,
                "upstream_mode": self.gateway.config.upstream_mode,
                "upstream_url": self.gateway.config.upstream_url,
                **self.gateway.tracker.stats(),
            },
        )

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Headers",
            "authorization,content-type,x-onetriangle-cache-namespace,"
            "x-onetriangle-project,x-onetriangle-role,x-onetriangle-repo-snapshot",
        )
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._health()
            return
        if self.path == "/v1/models":
            if not self._authorized():
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    GatewayError(
                        "unauthorized", status=HTTPStatus.UNAUTHORIZED
                    ).payload(),
                )
                return
            self._models()
            return
        self._send_json(
            HTTPStatus.NOT_FOUND,
            GatewayError("not found", status=HTTPStatus.NOT_FOUND).payload(),
        )

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                GatewayError("not found", status=HTTPStatus.NOT_FOUND).payload(),
            )
            return
        if not self._authorized():
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                GatewayError("unauthorized", status=HTTPStatus.UNAUTHORIZED).payload(),
            )
            return

        metadata: RequestMetadata | None = None
        try:
            payload = self._read_json()
            if not isinstance(payload, dict):
                raise GatewayError("request body must be a JSON object")
            metadata = extract_metadata(payload, self.headers, self.gateway.tracker)
            upstream_payload = prepare_upstream_payload(payload, self.gateway.config)
            upstream_request = self._upstream_request(upstream_payload, metadata)
            try:
                upstream = request.urlopen(
                    upstream_request,
                    timeout=self.gateway.config.timeout_seconds,
                )
            except error.HTTPError as exc:
                self._relay_json(exc, metadata, status=exc.code)
                return
            except (error.URLError, socket.timeout, TimeoutError) as exc:
                raise GatewayError(
                    f"upstream unavailable: {exc}",
                    status=HTTPStatus.BAD_GATEWAY,
                    error_type="server_error",
                    code="upstream_unavailable",
                ) from exc

            with upstream:
                if upstream_payload.get("stream"):
                    self._relay_stream(upstream, metadata)
                else:
                    self._relay_json(upstream, metadata)
        except GatewayError as exc:
            self._send_json(exc.status, exc.payload(), metadata=metadata)
        except Exception:
            LOG.exception("OpenHands gateway request failed")
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                GatewayError(
                    "internal server error",
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                    error_type="server_error",
                ).payload(),
                metadata=metadata,
            )

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s - %s", self.client_address[0], fmt % args)


def make_server(
    bind: str,
    port: int,
    config: GatewayConfig,
    *,
    tracker: PrefixTracker | None = None,
) -> OpenHandsGatewayServer:
    if not 0 <= port <= 65_535:
        raise ValueError("port must be from 0 to 65535")
    return OpenHandsGatewayServer((bind, port), config, tracker)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expose a OneTriangle runtime as an OpenHands-compatible OpenAI endpoint."
    )
    parser.add_argument(
        "--bind", default=os.getenv("ONE_TRIANGLE_OPENHANDS_BIND", "127.0.0.1")
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("ONE_TRIANGLE_OPENHANDS_PORT", "8010")),
    )
    parser.add_argument(
        "--upstream-url",
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_URL"),
        required=os.getenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_URL") is None,
    )
    parser.add_argument(
        "--upstream-model",
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_MODEL"),
        required=os.getenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_MODEL") is None,
    )
    parser.add_argument(
        "--public-model",
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_MODEL", DEFAULT_PUBLIC_MODEL),
    )
    parser.add_argument(
        "--upstream-api-key",
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_API_KEY"),
    )
    parser.add_argument(
        "--gateway-api-key",
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_API_KEY")
        or os.getenv("ONE_TRIANGLE_API_KEY"),
    )
    parser.add_argument(
        "--upstream-mode",
        choices=("kvt_strict", "openai"),
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_UPSTREAM_MODE", "kvt_strict"),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=float(os.getenv("ONE_TRIANGLE_OPENHANDS_TIMEOUT", "600")),
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=int(os.getenv("ONE_TRIANGLE_OPENHANDS_MAX_SESSIONS", "4096")),
    )
    parser.add_argument(
        "--forward-prompt-cache-key",
        action="store_true",
        default=os.getenv("ONE_TRIANGLE_OPENHANDS_FORWARD_PROMPT_CACHE_KEY", "").lower()
        in {"1", "true", "yes", "on"},
    )
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    config = GatewayConfig(
        upstream_url=args.upstream_url,
        upstream_model=args.upstream_model,
        public_model=args.public_model,
        upstream_api_key=args.upstream_api_key,
        gateway_api_key=args.gateway_api_key,
        upstream_mode=args.upstream_mode,
        timeout_seconds=args.timeout_seconds,
        max_sessions=args.max_sessions,
        forward_prompt_cache_key=args.forward_prompt_cache_key,
    )
    server = make_server(args.bind, args.port, config)
    LOG.info(
        "OpenHands gateway ready on http://%s:%d/v1 model=%s upstream=%s mode=%s",
        args.bind,
        args.port,
        config.public_model,
        config.upstream_url,
        config.upstream_mode,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOG.info("shutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
