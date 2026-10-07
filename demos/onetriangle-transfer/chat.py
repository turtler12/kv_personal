"""Validation and OpenAI-compatible response helpers for chat inference."""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Mapping
from typing import Any


SUPPORTED_FIELDS = {
    "model",
    "messages",
    "mode",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stream",
    "context",
}
SUPPORTED_ROLES = {"system", "user", "assistant"}
SUPPORTED_MODES = {"normal", "onetriangle"}


class ChatValidationError(ValueError):
    """A request error with an OpenAI-compatible parameter annotation."""

    def __init__(self, message: str, *, param: str | None = None) -> None:
        self.param = param
        super().__init__(message)


def _registry(engine: Any = None, specs: Any = None) -> tuple[set[str], set[str]]:
    if engine is not None:
        document = engine.models()
        models = document.get("models", [])
        aliases = {
            item["id"] if isinstance(item, Mapping) else item
            for item in models
            if (isinstance(item, str) and item)
            or (isinstance(item, Mapping) and isinstance(item.get("id"), str))
        }
        mapped_targets = {
            item["target"]
            for item in document.get("mapped_edges", [])
            if isinstance(item, Mapping) and isinstance(item.get("target"), str)
        }
        return aliases, mapped_targets
    if specs is None:
        return set(), set()
    if isinstance(specs, Mapping):
        return {str(alias) for alias in specs}, set()
    return {str(alias) for alias in specs}, set()


def _number(payload: Mapping[str, Any], name: str, default: float) -> float:
    value = payload.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChatValidationError(f"{name} must be a finite number", param=name)
    try:
        converted = float(value)
    except OverflowError:
        raise ChatValidationError(
            f"{name} must be a finite number", param=name
        ) from None
    if not math.isfinite(converted):
        raise ChatValidationError(f"{name} must be a finite number", param=name)
    return converted


def validate_chat_request(
    payload: Mapping[str, Any], *, engine: Any = None, specs: Any = None
) -> dict[str, Any]:
    """Validate and normalize one text-only, non-streaming chat request."""

    if not isinstance(payload, Mapping):
        raise ChatValidationError("JSON body must be an object")
    unknown = sorted(set(payload) - SUPPORTED_FIELDS)
    if unknown:
        name = unknown[0]
        raise ChatValidationError(f"unsupported option: {name}", param=name)

    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise ChatValidationError("model must be a non-empty string", param="model")
    aliases, mapped_targets = _registry(engine=engine, specs=specs)
    if aliases and model not in aliases:
        raise ChatValidationError(
            f"unknown model {model!r}; choose one of {sorted(aliases)}", param="model"
        )

    mode = payload.get("mode", "normal")
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
        raise ChatValidationError(
            "mode must be 'normal' or 'onetriangle'", param="mode"
        )
    if mode == "onetriangle" and engine is not None and model not in mapped_targets:
        raise ChatValidationError(
            f"model {model!r} has no configured OneTriangle mapper", param="model"
        )

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ChatValidationError(
            "messages must be a non-empty array", param="messages"
        )
    normalized_messages = []
    for index, message in enumerate(messages):
        param = f"messages.{index}"
        if not isinstance(message, Mapping):
            raise ChatValidationError(f"{param} must be an object", param=param)
        extra = sorted(set(message) - {"role", "content"})
        if extra:
            raise ChatValidationError(
                f"unsupported message option: {extra[0]}",
                param=f"{param}.{extra[0]}",
            )
        role = message.get("role")
        if not isinstance(role, str) or role not in SUPPORTED_ROLES:
            raise ChatValidationError(
                f"{param}.role must be system, user, or assistant",
                param=f"{param}.role",
            )
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ChatValidationError(
                f"{param}.content must be a non-empty string; multimodal content is unsupported",
                param=f"{param}.content",
            )
        normalized_messages.append({"role": role, "content": content})
    if normalized_messages[-1]["role"] != "user":
        raise ChatValidationError(
            "the final message must have role 'user'", param="messages"
        )

    context = payload.get("context")
    if "context" in payload and (not isinstance(context, str) or not context.strip()):
        raise ChatValidationError("context must be a non-empty string", param="context")
    if context is not None and (
        len(normalized_messages) != 1 or normalized_messages[0]["role"] != "user"
    ):
        raise ChatValidationError(
            "context requires exactly one user message containing the query", param="messages"
        )
    if mode == "onetriangle" and context is None:
        raise ChatValidationError(
            "the V4 mapper requires context plus one user query; complete-chat mapping is unsupported",
            param="context",
        )

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise ChatValidationError("stream must be a boolean", param="stream")
    if stream:
        raise ChatValidationError(
            "streaming is not supported; set stream to false", param="stream"
        )

    max_tokens = payload.get("max_tokens", 128)
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or not 1 <= max_tokens <= 4096
    ):
        raise ChatValidationError(
            "max_tokens must be an integer between 1 and 4096",
            param="max_tokens",
        )
    temperature = _number(payload, "temperature", 0.0)
    if not 0.0 <= temperature <= 2.0:
        raise ChatValidationError(
            "temperature must be between 0 and 2", param="temperature"
        )
    top_p = _number(payload, "top_p", 1.0)
    if not 0.0 < top_p <= 1.0:
        raise ChatValidationError(
            "top_p must be greater than 0 and at most 1", param="top_p"
        )
    top_k = payload.get("top_k", 0)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ChatValidationError("top_k must be a non-negative integer", param="top_k")
    seed = payload.get("seed", 0)
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= 2**63 - 1
    ):
        raise ChatValidationError(
            "seed must be an integer between 0 and 2^63 - 1", param="seed"
        )

    return {
        "model": model,
        "messages": normalized_messages,
        "mode": mode,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        **({"context": context} if context is not None else {}),
    }


def format_chat_completion(result: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a completed engine generation into an OpenAI chat response."""

    text = result.get("text")
    model = result.get("model")
    if not isinstance(text, str) or not isinstance(model, str):
        raise TypeError("chat generation must return string text and model")
    prompt_tokens = int(result.get("prompt_tokens", 0))
    completion_tokens = int(result.get("completion_tokens", 0))
    finish_reason = result.get("finish_reason", "stop")
    if finish_reason not in {"stop", "length"}:
        finish_reason = "stop"
    response = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    diagnostics = {
        key: result[key]
        for key in (
            "mode",
            "token_ids",
            "target_forward_lengths",
            "forward_audit",
            "sampling_policy",
            "timing_ms",
            "mapper",
            "prompt_profile",
            "prefill_boundary",
            "mapped_prefix_tokens",
            "source_prefill_tokens",
            "target_prompt_tokens",
            "saved_target_prefill_tokens",
        )
        if key in result
    }
    if diagnostics:
        response["onetriangle"] = diagnostics
    return response
