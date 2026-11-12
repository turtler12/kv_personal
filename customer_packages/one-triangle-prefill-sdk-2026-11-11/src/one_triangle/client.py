"""Dependency-free synchronous HTTP client."""

from dataclasses import dataclass, field
import json
import os
import socket
from typing import Any, Dict, Iterator, Mapping, Optional
from urllib import error, request

from .models import resolve_model

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 120.0


class PrefillError(RuntimeError):
    """An SDK request failed before a usable prefill result was returned."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass(frozen=True)
class PrefillResult:
    """Decoded output plus accounting and mapped-prefill metadata."""

    text: str
    usage: Mapping[str, Any] = field(default_factory=dict)
    prefill: Mapping[str, Any] = field(default_factory=dict)
    model: Optional[str] = None
    request_id: Optional[str] = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def decode(self) -> str:
        return self.text


def _response_text(payload: Mapping[str, Any]) -> str:
    text = payload.get("text")
    if isinstance(text, str):
        return text
    output = payload.get("output")
    if isinstance(output, str):
        return output
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        if isinstance(first.get("text"), str):
            return first["text"]
        message = first.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
    raise PrefillError("gateway response did not contain decoded text", body=payload)


def _mapping(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key, {})
    return value if isinstance(value, dict) else {}


def _settings(
    model: str,
    context: str,
    max_tokens: int,
    api_key: Optional[str],
    base_url: Optional[str],
    timeout: float,
) -> tuple[str, str, str, float]:
    resolved = resolve_model(model)
    if not isinstance(context, str) or not context:
        raise ValueError("context must be a non-empty string")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 65536:
        raise ValueError("max_tokens must be an integer between 1 and 65536")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be a positive number")
    key = api_key if api_key is not None else os.getenv("ONE_TRIANGLE_API_KEY")
    if not key:
        raise PrefillError("missing API key; pass api_key or set ONE_TRIANGLE_API_KEY")
    root = (base_url if base_url is not None else os.getenv("ONE_TRIANGLE_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
    return resolved, key, root, float(timeout)


def _http_error(exc: error.HTTPError) -> PrefillError:
    raw = exc.read().decode("utf-8", errors="replace")
    try:
        detail = json.loads(raw)
    except json.JSONDecodeError:
        detail = raw
    message = detail.get("error", "request failed") if isinstance(detail, dict) else "request failed"
    return PrefillError(message, status_code=exc.code, body=detail)


def prefill(
    model: str,
    context: str,
    *,
    max_tokens: int = 256,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> PrefillResult:
    """Run mapped prefill and target decode in one gateway request."""
    resolved, key, root, timeout_value = _settings(model, context, max_tokens, api_key, base_url, timeout)
    body = json.dumps({"model": resolved, "context": context, "max_tokens": max_tokens}).encode("utf-8")
    req = request.Request(
        root + "/v1/prefill",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "one-triangle-python/0.1",
        },
    )
    try:
        with request.urlopen(req, timeout=timeout_value) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        raise _http_error(exc) from exc
    except (error.URLError, socket.timeout, TimeoutError) as exc:
        raise PrefillError(f"gateway request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PrefillError("gateway returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise PrefillError("gateway returned a non-object JSON response", body=payload)
    return PrefillResult(
        text=_response_text(payload),
        usage=_mapping(payload, "usage"),
        prefill=_mapping(payload, "prefill"),
        model=payload.get("model") if isinstance(payload.get("model"), str) else resolved,
        request_id=payload.get("request_id") if isinstance(payload.get("request_id"), str) else None,
        raw=payload,
    )


def _stream_text(payload: Mapping[str, Any]) -> str:
    text = payload.get("text")
    if isinstance(text, str):
        return text
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        delta = choice.get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            return delta["content"]
        if isinstance(choice.get("text"), str):
            return choice["text"]
    return ""


def prefill_stream(
    model: str,
    context: str,
    *,
    max_tokens: int = 256,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Iterator[str]:
    """Run mapped prefill and yield decoded text deltas from gateway SSE."""
    resolved, key, root, timeout_value = _settings(model, context, max_tokens, api_key, base_url, timeout)
    body = json.dumps({"model": resolved, "context": context, "max_tokens": max_tokens, "stream": True}).encode("utf-8")
    req = request.Request(
        root + "/v1/prefill",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": "one-triangle-python/0.1",
        },
    )
    try:
        response = request.urlopen(req, timeout=timeout_value)
    except error.HTTPError as exc:
        raise _http_error(exc) from exc
    except (error.URLError, socket.timeout, TimeoutError) as exc:
        raise PrefillError(f"gateway request failed: {exc}") from exc

    try:
        with response:
            for raw_line in response:
                try:
                    line = raw_line.decode("utf-8").strip()
                except UnicodeDecodeError as exc:
                    raise PrefillError("gateway returned invalid SSE encoding") from exc
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    if data == "[DONE]":
                        return
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise PrefillError("gateway returned invalid SSE data") from exc
                if not isinstance(payload, dict):
                    raise PrefillError("gateway returned non-object SSE data", body=payload)
                if isinstance(payload.get("error"), str):
                    raise PrefillError(payload["error"], body=payload)
                delta = _stream_text(payload)
                if delta:
                    yield delta
    except (error.URLError, socket.timeout, TimeoutError) as exc:
        raise PrefillError(f"gateway stream failed: {exc}") from exc
