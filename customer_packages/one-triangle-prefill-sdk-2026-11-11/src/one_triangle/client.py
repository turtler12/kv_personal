"""Dependency-free synchronous HTTP client."""

from dataclasses import dataclass, field
import json
import os
import socket
from typing import Any, Dict, Mapping, Optional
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
        with request.urlopen(req, timeout=float(timeout)) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw)
        except json.JSONDecodeError:
            detail = raw
        message = detail.get("error", "request failed") if isinstance(detail, dict) else "request failed"
        raise PrefillError(message, status_code=exc.code, body=detail) from exc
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
