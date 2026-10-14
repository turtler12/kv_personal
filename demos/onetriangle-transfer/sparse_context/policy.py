"""Request and selection policy for the pinned Llama sparse-context method."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

BLOCK_SIZE = 64
RAW_HEAD = 128
RAW_TAIL = 128
BLOCK_HALO = 8
MIN_SELECTED_TOKENS = 1536
MAX_SELECTED_TOKENS = 39680
DEFAULT_FRACTION = 0.25
SINGLE_DOCUMENT_QA_FRACTION = 0.395
SUPPORTED_CATEGORIES = ("Single-Document QA", "Multi-Document QA")
CHOICE_SOURCE_WEIGHTS = {
    "Single-Document QA": 0.4,
    "Multi-Document QA": 0.15,
}


@dataclass(frozen=True, slots=True)
class ChatRequest:
    context: str
    query: str
    mode: str
    max_tokens: int
    category: str | None
    choices: dict[str, str] | None


def selected_fraction(category: str | None) -> float:
    if category == "Single-Document QA":
        return SINGLE_DOCUMENT_QA_FRACTION
    return DEFAULT_FRACTION


def selected_budget(document_tokens: int, category: str | None) -> int:
    if document_tokens <= 0:
        raise ValueError("context must contain at least one token")
    fraction = selected_fraction(category)
    fractional = math.floor(document_tokens * fraction / BLOCK_SIZE) * BLOCK_SIZE
    return min(
        MAX_SELECTED_TOKENS,
        document_tokens,
        max(MIN_SELECTED_TOKENS, fractional),
    )


def parse_request(payload: object) -> ChatRequest:
    if not isinstance(payload, Mapping):
        raise ValueError("request body must be a JSON object")
    context = payload.get("context")
    messages = payload.get("messages")
    if not isinstance(context, str) or not context.strip():
        raise ValueError("context must be a non-empty string")
    if (
        not isinstance(messages, list)
        or len(messages) != 1
        or not isinstance(messages[0], Mapping)
        or messages[0].get("role") != "user"
        or not isinstance(messages[0].get("content"), str)
        or not str(messages[0]["content"]).strip()
    ):
        raise ValueError("messages must contain exactly one non-empty user query")
    mode = payload.get("mode", "optimized")
    if mode not in ("native", "optimized"):
        raise ValueError("mode must be 'native' or 'optimized'")
    max_tokens = payload.get("max_tokens", 32)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise ValueError("max_tokens must be an integer")
    if not 1 <= max_tokens <= 256:
        raise ValueError("max_tokens must be between 1 and 256")
    category = payload.get("category")
    if category is not None and category not in SUPPORTED_CATEGORIES:
        raise ValueError(f"category must be one of {SUPPORTED_CATEGORIES}")
    raw_choices = payload.get("choices")
    choices: dict[str, str] | None = None
    if raw_choices is not None:
        if category is None:
            raise ValueError("choices require an explicit category")
        if not isinstance(raw_choices, Mapping) or set(raw_choices) != set("ABCD"):
            raise ValueError("choices must contain exactly A, B, C and D")
        choices = {}
        for label in "ABCD":
            value = raw_choices[label]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"choice {label} must be a non-empty string")
            choices[label] = value
    if payload.get("source_logit_weight") is not None:
        raise ValueError(
            "source_logit_weight is fixed by the validated category policy; do not supply it"
        )
    return ChatRequest(
        context=context,
        query=str(messages[0]["content"]),
        mode=str(mode),
        max_tokens=max_tokens,
        category=str(category) if category is not None else None,
        choices=choices,
    )


def render_query(request: ChatRequest) -> str:
    if request.choices is None:
        return f"\n\nQuestion: {request.query}\nAnswer:"
    options = "\n".join(
        f"{label}. {request.choices[label]}" for label in "ABCD"
    )
    return (
        f"\n\nQuestion: {request.query}\n{options}"
        "\nAnswer with only A, B, C, or D: "
    )


def positions_sha256(positions: Sequence[int]) -> str:
    payload = json.dumps([int(value) for value in positions], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
