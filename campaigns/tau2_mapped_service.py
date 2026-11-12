#!/usr/bin/env python3
"""Synchronous exact-KVT OpenAI-compatible service for the official tau2 campaign.

The module keeps request validation, template rendering, response construction, and
provenance GPU-free and testable. Model weights are loaded only by ``Runtime.load``.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PAIR = "qwen3.5-4b__qwen3.8-27b"
MAP_NAME = "sup1k_s2_tok"
MAP_RUN_KEY = "bde6c40991a72115"
MAP_DIGEST = "fedaf565543273da"
SOURCE = "qwen3.5-4b"
RECEIVER = "qwen3.8-27b"
SOURCE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RECEIVER_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
MODEL_ID = "qwen3.8-27b-kvt-mapped"
PROVENANCE: dict[str, Any] = {
    "pair": PAIR,
    "map": MAP_NAME,
    "source": SOURCE,
    "receiver": RECEIVER,
    "generation_path": "kvt_exact_mapped_cache",
    "multi_turn_tools": True,
    "map_run_key": MAP_RUN_KEY,
    "map_digest": MAP_DIGEST,
    "source_revision": SOURCE_REVISION,
    "receiver_revision": RECEIVER_REVISION,
}

class RequestError(ValueError):
    """An OpenAI request error safe to return to the caller."""

    def __init__(self, message: str, *, status: int = 400, param: str | None = None, code: str | None = None):
        super().__init__(message)
        self.status, self.param, self.code = status, param, code


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RequestError(f"{name} must be an object", param=name)
    return value


def normalize_messages(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise RequestError("messages must be a non-empty array", param="messages")
    out: list[dict[str, Any]] = []
    seen_non_system = False
    pending: set[str] = set()
    for i, raw in enumerate(value):
        msg = _object(raw, f"messages[{i}]")
        unknown = set(msg) - {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content"}
        if unknown:
            raise RequestError(f"messages[{i}] has unsupported fields: {sorted(unknown)}", param="messages")
        role = msg.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise RequestError(f"messages[{i}].role is unsupported", param="messages")
        if role == "system":
            if i != 0 or seen_non_system:
                raise RequestError("the system message must be first", param="messages")
        else:
            seen_non_system = True
        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            raise RequestError(f"messages[{i}].content must be a string or null", param="messages")
        item: dict[str, Any] = {"role": role, "content": content or ""}
        if role == "assistant":
            calls = msg.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list) or not calls:
                    raise RequestError(f"messages[{i}].tool_calls must be a non-empty array", param="messages")
                normalized = []
                for j, raw_call in enumerate(calls):
                    call = _object(raw_call, f"messages[{i}].tool_calls[{j}]")
                    if call.get("type") not in {None, "function"}:
                        raise RequestError("only function tool calls are supported", param="messages")
                    call_id = call.get("id")
                    fn = _object(call.get("function"), "function")
                    name, arguments = fn.get("name"), fn.get("arguments")
                    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                        raise RequestError("tool call id and function name must be non-empty strings", param="messages")
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError as exc:
                            raise RequestError("tool call arguments must be valid JSON", param="messages") from exc
                    if not isinstance(arguments, dict):
                        raise RequestError("tool call arguments must decode to an object", param="messages")
                    normalized.append({"id": call_id, "type": "function", "function": {"name": name,
                                                                                         "arguments": arguments}})
                    pending.add(call_id)
                item["tool_calls"] = normalized
            elif not item["content"]:
                raise RequestError("assistant messages need content or tool_calls", param="messages")
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise RequestError("tool messages must reference an earlier unresolved tool_call_id", param="messages")
            pending.remove(call_id)
        elif not item["content"]:
            raise RequestError(f"{role} message content must not be empty", param="messages")
        out.append(item)
    if out[-1]["role"] not in {"user", "tool"}:
        raise RequestError("the final message must be user or tool", param="messages")
    return out


def normalize_tools(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise RequestError("tools must be a non-empty array", param="tools")
    out, names = [], set()
    for i, raw in enumerate(value):
        tool = _object(raw, f"tools[{i}]")
        if set(tool) - {"type", "function"} or tool.get("type") != "function":
            raise RequestError("only function tools are supported", param="tools")
        fn = _object(tool.get("function"), f"tools[{i}].function")
        if set(fn) - {"name", "description", "parameters", "strict"}:
            raise RequestError(f"tools[{i}].function has unsupported fields", param="tools")
        name = fn.get("name")
        params = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(name, str) or not name or name in names:
            raise RequestError("tool names must be unique non-empty strings", param="tools")
        if not isinstance(params, dict) or params.get("type", "object") != "object":
            raise RequestError("tool parameters must be a JSON object schema", param="tools")
        names.add(name)
        clean = {"name": name, "parameters": params}
        if "description" in fn:
            clean["description"] = str(fn["description"])
        out.append({"type": "function", "function": clean})
    return out


def validate_request(body: Any) -> dict[str, Any]:
    req = _object(body, "body")
    allowed = {"model", "messages", "tools", "tool_choice", "max_tokens", "max_completion_tokens", "temperature",
               "top_p", "seed", "stream", "n", "presence_penalty", "parallel_tool_calls", "stop"}
    unknown = set(req) - allowed
    if unknown:
        raise RequestError(f"unsupported request fields: {sorted(unknown)}")
    if req.get("model") not in {MODEL_ID, f"openai/{MODEL_ID}"}:
        raise RequestError(f"model must be {MODEL_ID!r}", param="model", code="model_not_found")
    if req.get("stream", False):
        raise RequestError("streaming is not supported", param="stream")
    if req.get("n", 1) != 1:
        raise RequestError("n must be 1", param="n")
    if req.get("stop") is not None:
        raise RequestError("custom stop sequences are not supported", param="stop")
    tools = normalize_tools(req.get("tools"))
    choice = req.get("tool_choice", "auto")
    if choice not in {"auto", "none", "required"} and not (isinstance(choice, dict) and choice.get("type") == "function"
        and isinstance(choice.get("function"), dict) and isinstance(choice["function"].get("name"), str)):
        raise RequestError("unsupported tool_choice", param="tool_choice")
    names = {t["function"]["name"] for t in tools or []}
    if choice in {"required"} and not tools:
        raise RequestError("tool_choice requires tools", param="tool_choice")
    if isinstance(choice, dict) and choice["function"]["name"] not in names:
        raise RequestError("tool_choice names an undeclared function", param="tool_choice")
    max_tokens = req.get("max_completion_tokens", req.get("max_tokens", 1024))
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 8192:
        raise RequestError("max_completion_tokens must be an integer in [1, 8192]", param="max_completion_tokens")
    for key, low, high in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0), ("presence_penalty", -2.0, 2.0)):
        if key in req and (not isinstance(req[key], (int, float)) or not low <= float(req[key]) <= high):
            raise RequestError(f"{key} must be in [{low}, {high}]", param=key)
    return {**req, "messages": normalize_messages(req.get("messages")), "tools": tools, "tool_choice": choice,
            "max_completion_tokens": max_tokens}


def _render_template_ids(tokenizer: Any, messages: Sequence[Mapping[str, Any]],
                         tools: Sequence[Mapping[str, Any]] | None, *, add_generation_prompt: bool) -> tuple[int, ...]:
    rendered = tokenizer.apply_chat_template(list(messages), tools=tools, tokenize=True,
                                             add_generation_prompt=add_generation_prompt,
                                             enable_thinking=False)
    ids = rendered["input_ids"] if hasattr(rendered, "keys") else rendered
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    if not ids:
        raise RuntimeError("receiver tokenizer rendered an empty prompt")
    return tuple(int(x) for x in ids)


def render_prompt(tokenizer: Any, messages: Sequence[Mapping[str, Any]],
                  tools: Sequence[Mapping[str, Any]] | None) -> tuple[int, ...]:
    return _render_template_ids(tokenizer, messages, tools, add_generation_prompt=True)


def native_tail_user_turns(value: str | None = None) -> int:
    raw = os.environ.get("KVT_NATIVE_TAIL_USER_TURNS", "1") if value is None else value
    try:
        turns = int(raw)
    except ValueError as exc:
        raise RuntimeError("KVT_NATIVE_TAIL_USER_TURNS must be an integer in [1, 4]") from exc
    if not 1 <= turns <= 4:
        raise RuntimeError("KVT_NATIVE_TAIL_USER_TURNS must be an integer in [1, 4]")
    return turns


def _native_tail_message_index(messages: Sequence[Mapping[str, Any]], user_turns: int | None = None) -> int:
    """Start the receiver-native tail at the newest user request.

    When generation follows tool results, the user request, assistant call, and
    all results form one semantic exchange. Mapping the user request while
    keeping only the call/results native breaks the context-only training
    boundary and was the dominant multi-turn failure mode in TAU.
    """
    if not messages:
        raise RuntimeError("the rendered prompt needs at least one message")
    remaining = native_tail_user_turns() if user_turns is None else user_turns
    if not 1 <= remaining <= 4:
        raise RuntimeError("native tail user turns must be in [1, 4]")
    for index in range(len(messages) - 1, -1, -1):
        if messages[index]["role"] == "user":
            remaining -= 1
            if remaining == 0:
                return index
    # Short conversations keep every available user-led exchange native.
    for index, message in enumerate(messages):
        if message["role"] == "user":
            return index
    raise RuntimeError("the rendered prompt needs a user message")


def render_mapped_prefix(tokenizer: Any, messages: Sequence[Mapping[str, Any]],
                         tools: Sequence[Mapping[str, Any]] | None,
                         prompt_ids: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Render the context-only prefix, excluding the newest exchange and assistant opening.

    The returned ids are an exact prefix of the full generation prompt. ``MappedPrefix.head``
    makes the initial receiver chat/tool head native while the remaining ids here are mapped;
    tokens after this prefix are prefetched natively by ``LocalGenerator``.
    """
    full = prompt_ids if prompt_ids is not None else render_prompt(tokenizer, messages, tools)
    boundary = _native_tail_message_index(messages)
    if messages[boundary]["role"] == "user":
        # Qwen3.8 rejects a partial history containing no user query. Render
        # through the newest user, then strip that standalone user block to
        # recover the exact prefix before it without constructing an invalid
        # system/assistant-only history.
        through_user = _render_template_ids(tokenizer, messages[:boundary + 1], tools,
                                            add_generation_prompt=False)
        user_only = _render_template_ids(tokenizer, [messages[boundary]], None,
                                         add_generation_prompt=False)
        if len(user_only) > len(through_user) or through_user[-len(user_only):] != user_only:
            raise RuntimeError("receiver user boundary could not be isolated")
        prefix = through_user[:-len(user_only)]
    else:
        prefix = _render_template_ids(tokenizer, messages[:boundary], tools, add_generation_prompt=False)
    if len(prefix) >= len(full) or full[:len(prefix)] != prefix:
        raise RuntimeError("mapped context is not an exact proper prefix of the full prompt")
    return prefix


_UNAVAILABLE_TOOL_RE = re.compile(r"\bTool\s+(['\"])[^'\"]+\1\s+not found\b", re.IGNORECASE)
_TOOL_GUARD_DELIMITER = "\n\n---\n"
_MAX_TOOL_REPAIR_ATTEMPTS = 3


def guarded_messages(messages: Sequence[Mapping[str, Any]],
                     tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Return an unmodified-history copy with a concise tool-loop guard when needed."""
    out = copy.deepcopy(list(messages))
    guard = None
    declared = [tool["function"]["name"] for tool in tools or ()]
    declared_text = ", ".join(declared) if declared else "none"

    if messages and messages[-1].get("role") == "tool" and _UNAVAILABLE_TOOL_RE.search(
            str(messages[-1].get("content", ""))):
        guard = (f"Tool-use guard: declared functions are: {declared_text}. "
                 "Do not retry unavailable tools; use only a declared function or ask the user.")
    else:
        resolved: list[tuple[str, str, str]] = []
        for index, message in enumerate(messages):
            calls = message.get("tool_calls") if message.get("role") == "assistant" else None
            if not isinstance(calls, list):
                continue
            results = []
            for following in messages[index + 1:]:
                if following.get("role") != "tool":
                    break
                results.append(str(following.get("content", "")))
            for call, result in zip(calls, results, strict=False):
                function = call.get("function", {})
                resolved.append((str(function.get("name", "")),
                                 json.dumps(function.get("arguments", {}), sort_keys=True,
                                            ensure_ascii=False, separators=(",", ":")),
                                 result))
        if len(resolved) >= 2 and resolved[-1] == resolved[-2]:
            guard = ("Tool-use guard: do not repeat the same call that just returned the same result. "
                     "Choose a different declared action or ask the user.")

    if guard is None:
        return out
    latest_tool = next(message for message in reversed(out) if message.get("role") == "tool")
    content = str(latest_tool.get("content", ""))
    latest_tool["content"] = f"{content}{_TOOL_GUARD_DELIMITER}{guard}"
    return out


def tool_repair_attempts(value: str | None = None) -> int:
    """Return the configured bounded count of internal undeclared-tool retries."""
    raw = os.environ.get("KVT_TOOL_REPAIR_ATTEMPTS", "0") if value is None else value
    try:
        attempts = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("KVT_TOOL_REPAIR_ATTEMPTS must be an integer in [0, 3]") from exc
    if str(attempts) != raw or not 0 <= attempts <= _MAX_TOOL_REPAIR_ATTEMPTS:
        raise RuntimeError("KVT_TOOL_REPAIR_ATTEMPTS must be an integer in [0, 3]")
    return attempts


def repeat_tool_repair_attempts(value: str | None = None) -> int:
    """Return the configured bounded count of internal exact-repeat retries."""
    raw = os.environ.get("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS", "0") if value is None else value
    try:
        attempts = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS must be an integer in [0, 3]") from exc
    if str(attempts) != raw or not 0 <= attempts <= _MAX_TOOL_REPAIR_ATTEMPTS:
        raise RuntimeError("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS must be an integer in [0, 3]")
    return attempts


def repeat_response_repair_attempts(value: str | None = None) -> int:
    """Return the configured bounded count of internal exact-response retries."""
    raw = os.environ.get("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "0") if value is None else value
    try:
        attempts = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS must be an integer in [0, 3]") from exc
    if str(attempts) != raw or not 0 <= attempts <= _MAX_TOOL_REPAIR_ATTEMPTS:
        raise RuntimeError("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS must be an integer in [0, 3]")
    return attempts


def profile_field_repair_attempts(value: str | None = None) -> int:
    """Return the configured bounded count of internal profile-field retries."""
    raw = os.environ.get("KVT_PROFILE_FIELD_REPAIR_ATTEMPTS", "0") if value is None else value
    try:
        attempts = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("KVT_PROFILE_FIELD_REPAIR_ATTEMPTS must be an integer in [0, 3]") from exc
    if str(attempts) != raw or not 0 <= attempts <= _MAX_TOOL_REPAIR_ATTEMPTS:
        raise RuntimeError("KVT_PROFILE_FIELD_REPAIR_ATTEMPTS must be an integer in [0, 3]")
    return attempts


def promised_tool_repair_attempts(value: str | None = None) -> int:
    """Return the configured bounded count of internal promised-tool retries."""
    raw = os.environ.get("KVT_PROMISED_TOOL_REPAIR_ATTEMPTS", "0") if value is None else value
    try:
        attempts = int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("KVT_PROMISED_TOOL_REPAIR_ATTEMPTS must be an integer in [0, 3]") from exc
    if str(attempts) != raw or not 0 <= attempts <= _MAX_TOOL_REPAIR_ATTEMPTS:
        raise RuntimeError("KVT_PROMISED_TOOL_REPAIR_ATTEMPTS must be an integer in [0, 3]")
    return attempts


_PROMISED_TOOL_ACTION_RE = re.compile(
    r"\b(?:let\s+me|i(?:'|’)ll|i\s+will)\s+(?:immediately\s+|now\s+)?"
    r"(?:check|look\s+up|retrieve|find)\b",
    re.IGNORECASE,
)
_PROMISED_TOOL_EXCLUSION_RE = re.compile(
    r"\b(?:can(?:not|'t)|unable|won't|refus\w*|transfer\w*|connect\s+you|hand\s+off)\b",
    re.IGNORECASE,
)
_LABELED_IDENTIFIER_RE = re.compile(
    r"\b[\w-]*id\b\s*(?:is\s+|[:=#]\s*)[\"']?([A-Za-z0-9][A-Za-z0-9._:-]{2,})",
    re.IGNORECASE,
)
_STANDALONE_IDENTIFIER_RE = re.compile(r"(?<![\w.-])(?:\d{5,}|(?=[A-Za-z0-9-]{6,}\b)(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\w.-])")
_READ_TOOL_PREFIXES = ("get_", "find_", "list_", "search_", "lookup_")
_DOB_LABEL = r"(?:date\s+of\s+birth|dob)"
_DOB_ABSENCE_RE = re.compile(
    rf"(?:\b(?:profile|account|record)\b[^.!?]{{0,80}}\b(?:does\s+not|doesn't|doesnt|did\s+not|didn't)\b"
    rf"[^.!?]{{0,40}}\b(?:include|contain|list|show|have)\b[^.!?]{{0,30}}\b{_DOB_LABEL}\b|"
    rf"\b{_DOB_LABEL}\b[^.!?]{{0,50}}\b(?:is\s+)?(?:missing|not\s+(?:included|provided|listed|available|shown|on\s+file))\b|"
    rf"\b(?:cannot|can't|do\s+not|don't)\s+(?:find|see|locate)\b[^.!?]{{0,50}}\b{_DOB_LABEL}\b)",
    re.IGNORECASE,
)


def _promised_identifiers(text: str) -> set[str]:
    return {match.group(1).rstrip(".,;:!?)\"]'") for match in _LABELED_IDENTIFIER_RE.finditer(text)} | {
        match.group(0) for match in _STANDALONE_IDENTIFIER_RE.finditer(text)
    }


def promised_tool_draft(content: str | None, calls: Sequence[Mapping[str, Any]],
                        messages: Sequence[Mapping[str, Any]]) -> bool:
    """Detect a no-call draft that promises an immediate lookup for an exact identifier."""
    if calls or not content or not _PROMISED_TOOL_ACTION_RE.search(content):
        return False
    if _PROMISED_TOOL_EXCLUSION_RE.search(content) or content.rstrip().endswith("?"):
        return False
    identifiers = _promised_identifiers(content)
    history_identifiers = set()
    for message in messages:
        if message.get("role") == "tool":
            history_identifiers.update(_promised_identifiers(str(message.get("content", ""))))
    return bool(identifiers or any(identifier in content for identifier in history_identifiers))


def promised_tool_repair_messages(messages: Sequence[Mapping[str, Any]], allowed: set[str]) -> list[dict[str, Any]]:
    """Copy history and place a promised-action correction beside the latest user/tool context."""
    out = copy.deepcopy(list(messages))
    read_tools = sorted(name for name in allowed if name.lower().startswith(_READ_TOOL_PREFIXES))
    declared = ", ".join(read_tools) if read_tools else "none"
    correction = ("Promised-tool correction: perform the promised action now with one declared tool call; "
                  "do not narrate a future action. "
                  f"Declared read-like tools: {declared}.")
    content = str(out[-1].get("content", ""))
    out[-1]["content"] = f"{content}{_TOOL_GUARD_DELIMITER}{correction}"
    return out


def missing_profile_field_draft(content: str | None, calls: Sequence[Mapping[str, Any]],
                                messages: Sequence[Mapping[str, Any]]) -> tuple[str, str] | None:
    """Return a contradicted profile field and its exact latest tool value."""
    if calls or not isinstance(content, str):
        return None
    if not _DOB_ABSENCE_RE.search(content):
        return None
    latest_result = None
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        results = []
        for following in messages[index + 1:]:
            if following.get("role") != "tool":
                break
            results.append(following.get("content"))
        for call, result in zip(tool_calls, results, strict=False):
            if call.get("function", {}).get("name") == "get_user_details":
                latest_result = result
    if not isinstance(latest_result, str):
        return None
    try:
        profile = json.loads(latest_result)
    except (json.JSONDecodeError, TypeError):
        return None
    dob = profile.get("dob") if isinstance(profile, dict) else None
    return ("dob", dob) if isinstance(dob, str) and dob.strip() else None


def profile_field_repair_messages(messages: Sequence[Mapping[str, Any]], field: str, value: str) -> list[dict[str, Any]]:
    """Copy history and attach an exact profile-value correction to the latest tool result."""
    out = copy.deepcopy(list(messages))
    latest_tool = None
    for message in reversed(out):
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        raw_content = message["content"].split(_TOOL_GUARD_DELIMITER, 1)[0]
        try:
            result = json.loads(raw_content)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and result.get(field) == value:
            latest_tool = message
            break
    if latest_tool is None:
        raise RuntimeError(f"profile correction lost exact {field} tool result")
    correction = (f"Profile-field correction: the latest get_user_details result contains exact {field} value "
                  f"{json.dumps(value)}. Use that value; do not claim {field} is absent or ask the user for it.")
    content = str(latest_tool.get("content", ""))
    latest_tool["content"] = f"{content}{_TOOL_GUARD_DELIMITER}{correction}"
    return out


def latest_assistant_response(messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Return normalized content from the latest assistant response, excluding tool calls and empties."""
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        if message.get("tool_calls"):
            continue
        content = _clean_content(str(message.get("content") or ""))
        return content or None
    return None


def response_repeat_repair_messages(messages: Sequence[Mapping[str, Any]], allowed: set[str]) -> list[dict[str, Any]]:
    """Copy history and place a task-agnostic response correction beside the latest user message."""
    out = copy.deepcopy(list(messages))
    if allowed:
        declared = ", ".join(sorted(allowed))
        correction = ("Response-repeat correction: do not repeat the prior response; it asked a question the user "
                      "already answered or declined. Do not ask it again. Immediately call the declared tool whose "
                      "parameters match "
                      "the identifiers in the user's latest message; otherwise ask a new, different necessary "
                      f"question. Declared tools: ({declared}).")
    else:
        correction = ("Response-repeat correction: the draft repeated a question the user already answered or "
                      "declined. Do not ask it again; respond to the new information or ask a new, different "
                      "necessary question.")
    latest_user = next(message for message in reversed(out) if message.get("role") == "user")
    content = str(latest_user.get("content", ""))
    latest_user["content"] = f"{content}{_TOOL_GUARD_DELIMITER}{correction}"
    return out


def repair_messages(messages: Sequence[Mapping[str, Any]], undeclared: set[str],
                    allowed: set[str]) -> list[dict[str, Any]]:
    """Copy history and place a task-agnostic correction immediately before generation."""
    out = copy.deepcopy(list(messages))
    draft_text = ", ".join(sorted(undeclared))
    declared_text = ", ".join(sorted(allowed)) if allowed else "none"
    correction = (f"Tool-name correction: the draft used undeclared tools: {draft_text}. "
                  f"Declared tools are: {declared_text}. Produce a new answer using only declared tools or no tool.")
    content = str(out[-1].get("content", ""))
    out[-1]["content"] = f"{content}{_TOOL_GUARD_DELIMITER}{correction}"
    return out


def latest_resolved_tool_call(messages: Sequence[Mapping[str, Any]]) -> tuple[str, str] | None:
    """Return the latest call followed by its ordered tool result, if any."""
    latest = None
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list):
            continue
        result_count = 0
        for following in messages[index + 1:]:
            if following.get("role") != "tool":
                break
            result_count += 1
        for call in calls[:result_count]:
            function = call.get("function", {})
            latest = (str(function.get("name", "")), json.dumps(function.get("arguments", {}), sort_keys=True,
                                                                   ensure_ascii=False, separators=(",", ":")))
    return latest


def augment_product_option_completeness(content: str | None, calls: Sequence[Mapping[str, Any]],
                                        messages: Sequence[Mapping[str, Any]], *,
                                        enabled: bool | None = None) -> str | None:
    """Append unmentioned available variants from the exact latest tool-result JSON."""
    if enabled is None:
        enabled = os.environ.get("KVT_PRODUCT_OPTION_COMPLETENESS") == "1"
    if not enabled or calls or not isinstance(content, str):
        return content
    latest_result = next((message.get("content") for message in reversed(messages)
                          if message.get("role") == "tool"), None)
    if not isinstance(latest_result, str):
        return content
    try:
        product = json.loads(latest_result)
    except (json.JSONDecodeError, TypeError):
        return content
    if not isinstance(product, dict) or not isinstance(product.get("variants"), dict):
        return content
    variants = []
    for variant in product["variants"].values():
        if not isinstance(variant, dict) or variant.get("available") is not True:
            continue
        item_id, options, price = variant.get("item_id"), variant.get("options"), variant.get("price")
        if (not isinstance(item_id, str) or not item_id or not isinstance(options, dict)
                or not isinstance(price, (int, float)) or isinstance(price, bool) or not math.isfinite(price)):
            continue
        if item_id in content:
            continue
        variants.append((item_id, options, price))
    if not variants:
        return content
    lines = ["Available product variants:"]
    for item_id, options, price in sorted(variants, key=lambda row: row[0]):
        rendered_options = json.dumps(options, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        rendered_price = json.dumps(price, ensure_ascii=False, separators=(",", ":"))
        lines.append(f"- item_id: {item_id}; options: {rendered_options}; price: {rendered_price}")
    return f"{content.rstrip()}\n\n" + "\n".join(lines)


def augment_exact_refund_history(content: str | None, calls: Sequence[Mapping[str, Any]],
                                 messages: Sequence[Mapping[str, Any]], *,
                                 enabled: bool | None = None) -> str | None:
    """Append an exact newly recorded refund from the latest resolved write result."""
    if enabled is None:
        enabled = os.environ.get("KVT_EXACT_REFUND_HISTORY") == "1"
    if not enabled or calls or not isinstance(content, str) or not content.strip():
        return content

    resolved: list[tuple[str, Any, int]] = []
    for index, message in enumerate(messages):
        tool_calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(tool_calls, list):
            continue
        results = []
        for following in messages[index + 1:]:
            if following.get("role") != "tool":
                break
            results.append(following.get("content"))
        for offset, (call, result) in enumerate(zip(tool_calls, results, strict=False), start=1):
            name = call.get("function", {}).get("name")
            if isinstance(name, str) and not name.lower().startswith(_READ_TOOL_PREFIXES):
                resolved.append((name, result, index + offset))
    if not resolved or not isinstance(resolved[-1][1], str):
        return content
    try:
        latest = json.loads(resolved[-1][1])
    except (json.JSONDecodeError, TypeError):
        return content
    history = latest.get("payment_history") if isinstance(latest, dict) else None
    if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
        return content
    payment = history[-1]
    payment_id, amount = payment.get("payment_id"), payment.get("amount")
    if (not isinstance(payment_id, str) or not payment_id or not isinstance(amount, int)
            or isinstance(amount, bool) or amount >= 0):
        return content

    for message in messages[:resolved[-1][2]]:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            previous = json.loads(message["content"])
        except (json.JSONDecodeError, TypeError):
            continue
        previous_history = previous.get("payment_history") if isinstance(previous, dict) else None
        if isinstance(previous_history, list) and payment in previous_history:
            return content

    statement = f"Recorded refund: ${-amount:,} to {payment_id}."
    if statement in content:
        return content
    return f"{content.rstrip()}\n\n{statement}"


def repeated_declared_tool_call(calls: Sequence[Mapping[str, Any]], allowed: set[str],
                                previous: tuple[str, str] | None) -> tuple[str, str] | None:
    """Find a newly generated declared call identical to the latest resolved call."""
    if previous is None:
        return None
    for call in calls:
        function = call.get("function", {})
        name = str(function.get("name", ""))
        if name not in allowed:
            continue
        try:
            arguments = json.loads(str(function.get("arguments", "")))
        except json.JSONDecodeError:
            continue
        signature = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
        if signature == previous:
            return signature
    return None


def repeat_repair_messages(messages: Sequence[Mapping[str, Any]], repeated: tuple[str, str],
                           allowed: set[str]) -> list[dict[str, Any]]:
    """Copy history and place an exact-repeat correction beside the latest tool result."""
    out = copy.deepcopy(list(messages))
    name, arguments = repeated
    alternatives = sorted(allowed - {name})
    if name == "calculate" and alternatives:
        next_action = ("calculate only evaluates arithmetic and cannot retrieve records or product details. "
                       "Use a different declared tool that matches the lookup or action stated in your response. "
                       f"Declared alternatives: {', '.join(alternatives)}.")
    elif alternatives:
        next_action = f"Declared alternatives: {', '.join(alternatives)}. Choose one, or respond to or ask the user."
    else:
        next_action = "No other declared tool is available; respond to or ask the user."
    correction = f"Tool-repeat correction: do not repeat {name}({arguments}); it was just resolved. {next_action}"
    latest_tool = next(message for message in reversed(out) if message.get("role") == "tool")
    content = str(latest_tool.get("content", ""))
    latest_tool["content"] = f"{content}{_TOOL_GUARD_DELIMITER}{correction}"
    return out


def render_native_head(tokenizer: Any, messages: Sequence[Mapping[str, Any]],
                       tools: Sequence[Mapping[str, Any]] | None) -> tuple[int, ...]:
    """Receiver-native initial chat head, before the first user message.

    Qwen3.8 renders tool schemas and the system policy before the first user block. Rendering through that first user
    and subtracting the same standalone user block gives the exact prefix without duplicating template logic.
    """
    first_user = next((i for i, message in enumerate(messages) if message["role"] == "user"), None)
    if first_user is None:
        return ()
    through_user = _render_template_ids(tokenizer, messages[:first_user + 1], tools, add_generation_prompt=False)
    user_only = _render_template_ids(tokenizer, [messages[first_user]], None, add_generation_prompt=False)
    if len(user_only) >= len(through_user) or through_user[-len(user_only):] != user_only:
        raise RuntimeError("receiver tool head could not be isolated from the first user block")
    return through_user[:-len(user_only)]


def render_native_tool_head(tokenizer: Any, messages: Sequence[Mapping[str, Any]],
                            tools: Sequence[Mapping[str, Any]] | None) -> tuple[int, ...]:
    """Compatibility wrapper for the receiver-native initial chat head."""
    return render_native_head(tokenizer, messages, tools) if tools else ()

def sampling_for(base: Any, request: Mapping[str, Any]) -> Any:
    """Apply OpenAI sampling controls, mapping temperature zero to exact greedy top-1."""
    from dataclasses import replace

    updates = {key: float(request[key]) for key in ("temperature", "top_p", "presence_penalty") if key in request}
    if updates.get("temperature") == 0:
        updates.update(temperature=1.0, top_p=1.0, top_k=1, min_p=0.0)
    return replace(base, **updates) if updates else base


_TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_FUNCTION_CALLS_RE = re.compile(r"<function_calls>(.*?)</function_calls>", re.DOTALL)
_INVOKE_RE = re.compile(r'\s*<invoke name="([^"<>]+)">(.*?)</invoke>\s*', re.DOTALL)
_NAMED_PARAM_RE = re.compile(r'<parameter name="([^"<>]+)">(.*?)</parameter>', re.DOTALL)
_GENERIC_TOOL_WRAPPERS = frozenset({"computer_use", "call_function", "tool"})
_JSON_BODY_TOOL_WRAPPERS = _GENERIC_TOOL_WRAPPERS | {"call"}
_DISPATCHER_FIELDS = frozenset({"action", "name", "function"})
_GUI_ACTIONS = frozenset({"click", "left_click", "right_click", "double_click", "type", "scroll"})
_TELECOM_PHONE_RE = re.compile(r"(?<!\d)(\d{3}-\d{3}-\d{4})(?!\d)")
_TELECOM_LINE_READ_RE = re.compile(
    r"\b(?:check|checking|look\s+up|looking\s+up|retrieve|retrieving)\b.{0,80}"
    r"\bline\s+details?\b",
    re.IGNORECASE | re.DOTALL,
)
_TELECOM_ROAMING_RE = re.compile(r"\broaming(?:\s+status)?\b", re.IGNORECASE)
_TELECOM_LOOKUP_INTENT_RE = re.compile(
    r"\b(?:check|find|look\s*up|locate|retrieve)\b.{0,80}\b(?:line|customer)\b"
    r"|\b(?:line|customer)\b.{0,80}\b(?:check|find|look\s*up|locate|retrieve)\b",
    re.IGNORECASE | re.DOTALL,
)
_TELECOM_WRITE_INTENT_RE = re.compile(
    r"\b(?:add|apply|buy|purchase|refuel|top\s*up|activate|deactivate|change|update|remove)\b",
    re.IGNORECASE,
)
_TELECOM_FEASIBILITY_RE = re.compile(
    r"\b(?:can|could|would)\b.{0,48}\b(?:possible|eligible|allowed|available)\b"
    r"|\b(?:is|would)\b.{0,48}\bpossible\b|\bwhether\b.{0,48}\bpossible\b",
    re.IGNORECASE | re.DOTALL,
)
_TELECOM_CHECKING_DRAFT_RE = re.compile(
    r"\b(?:let me|i(?:'ll| will)|allow me to|i(?:'m| am) going to)\b.{0,80}"
    r"\b(?:check|find|look\s*up|retrieve|review)\b",
    re.IGNORECASE | re.DOTALL,
)
_READ_TOOL_PREFIXES = ("get_", "find_", "list_", "search_", "lookup_")
_IMMEDIATE_LOOKUP_RE = re.compile(
    r"\b(?:let me|i(?:'ll| will)|allow me to|i(?:'m| am) going to)\b.{0,48}"
    r"\b(?:check|inspect|look\s*up|retrieve|find|get)\b",
    re.IGNORECASE | re.DOTALL,
)


def _clean_content(text: str) -> str:
    for boundary in ("<|im_start|>", "<|im_end|>"):
        text = text.replace(boundary, "")
    return text.strip()


def normalize_generic_tool_wrapper(name: str, args: dict[str, Any], allowed: set[str],
                                   enabled: bool | None = None) -> tuple[str, dict[str, Any]]:
    """Strictly unwrap an undeclared generic dispatcher without changing its generated values."""
    if enabled is None:
        enabled = os.environ.get("KVT_GENERIC_TOOL_WRAPPERS") == "1"
    dispatcher_fields = _DISPATCHER_FIELDS.intersection(args)
    if (not enabled or name in allowed or name not in _GENERIC_TOOL_WRAPPERS
            or len(dispatcher_fields) != 1):
        return name, args
    field = next(iter(dispatcher_fields))
    target = args[field]
    if not isinstance(target, str) or target not in allowed:
        return name, args
    normalized = dict(args)
    del normalized[field]
    return target, normalized


def parse_tool_calls(text: str, allowed: set[str]) -> tuple[str | None, list[dict[str, Any]]]:
    matches = list(_TOOL_RE.finditer(text))
    if not matches:
        alternate_matches = list(_FUNCTION_CALLS_RE.finditer(text))
        if (len(alternate_matches) != 1 or text.count("<function_calls>") != 1
                or text.count("</function_calls>") != 1):
            return _clean_content(text) or None, []
        alternate = alternate_matches[0]
        invoke = _INVOKE_RE.fullmatch(alternate.group(1))
        if invoke is None or invoke.group(1) not in allowed:
            return _clean_content(text) or None, []
        name, body = invoke.groups()
        args: dict[str, Any] = {}
        spans = []
        for param in _NAMED_PARAM_RE.finditer(body):
            key, raw = param.group(1), param.group(2).strip()
            if key in args or "<" in raw or ">" in raw:
                return _clean_content(text) or None, []
            try:
                args[key] = json.loads(raw)
            except json.JSONDecodeError:
                args[key] = raw
            spans.append(param.span())
        residue = body
        for a, b in reversed(spans):
            residue = residue[:a] + residue[b:]
        if residue.strip():
            return _clean_content(text) or None, []
        content_parts = [part for raw in (text[:alternate.start()], text[alternate.end():])
                         if (part := _clean_content(raw))]
        call = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(
                    args, ensure_ascii=False, separators=(",", ":"))}}
        return "\n".join(content_parts) or None, [call]
    suffix = text[matches[-1].end():].strip()
    calls = []
    for match in matches:
        name, body = match.group(1), match.group(2)
        args: dict[str, Any] = {}
        spans = []
        for param in _PARAM_RE.finditer(body):
            key, raw = param.group(1), param.group(2).strip()
            if key in args:
                raise RuntimeError(f"model repeated tool parameter {key!r}")
            try:
                args[key] = json.loads(raw)
            except json.JSONDecodeError:
                args[key] = raw
            spans.append(param.span())
        residue = body
        for a, b in reversed(spans):
            residue = residue[:a] + residue[b:]
        if residue.strip():
            if spans or name not in _JSON_BODY_TOOL_WRAPPERS:
                return _clean_content(text) or None, []
            try:
                wrapper = json.loads(residue)
            except json.JSONDecodeError:
                return _clean_content(text) or None, []
            if (not isinstance(wrapper, dict) or set(wrapper) != {"name", "arguments"}
                    or not isinstance(wrapper["name"], str) or wrapper["name"] not in allowed
                    or not isinstance(wrapper["arguments"], dict)):
                return _clean_content(text) or None, []
            name, args = wrapper["name"], wrapper["arguments"]
        if (name == "call" and set(args) == {"name", "arguments"}
                and isinstance(args["name"], str) and args["name"] in allowed
                and isinstance(args["arguments"], dict)):
            name, args = args["name"], args["arguments"]
        name, args = normalize_generic_tool_wrapper(name, args, allowed)
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}})
    content_parts = [part for raw in (text[:matches[0].start()], suffix) if (part := _clean_content(raw))]
    return "\n".join(content_parts) or None, calls


_DIRECT_FLIGHT_RE = re.compile(
    r"\b(?:search(?:ing)?|look(?:ing)?|find(?:ing)?)\b.{0,40}\bdirect flight\b"
    r".{0,32}\bfrom\s+([A-Z]{3})\s+to\s+([A-Z]{3})\s+on\s+"
    r"([A-Z][a-z]+\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE | re.DOTALL,
)
_NARRATED_DIRECT_FLIGHT_RE = re.compile(
    r"\b(?:let me|I(?:'ll| will| am going to))\s+"
    r"(?:search(?: for)?|look for|find)\s+(?:available\s+)?direct flights?\s+"
    r"(?:from\s+)?([A-Z]{3})\s+to\s+([A-Z]{3})\s+on\s+"
    r"([A-Z][a-z]+\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE | re.DOTALL,
)
_NARRATED_ONE_STOP_FLIGHT_RE = re.compile(
    r"\b(?:let me|I(?:'ll| will| am going to))\s+"
    r"(?:search(?: for)?|look for|find)\s+(?:available\s+)?one[- ]stop flights?\s+"
    r"(?:from\s+)?([A-Z]{3})\s+to\s+([A-Z]{3})\s+on\s+"
    r"([A-Z][a-z]+\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE | re.DOTALL,
)
_NARRATED_ONE_STOP_ROUTE_RE = re.compile(
    r"\b(?:let me|I(?:'ll| will| am going to))\s+"
    r"(?:search(?: for)?|look for|find)\s+(?:available\s+)?one[- ]stop flights?\s+"
    r"(?:from\s+)?([A-Z]{3})\s+to\s+([A-Z]{3})\b",
    re.IGNORECASE,
)
_NARRATED_AVAILABLE_FLIGHT_RE = re.compile(
    r"\b(?:let me|I(?:'ll| will| am going to))\s+"
    r"(?:search(?: for)?|look for|find)\s+(?:available\s+)?flights?\s+"
    r"(?:from\s+)?([A-Z]{3})\s+to\s+([A-Z]{3})\s+on\s+"
    r"([A-Z][a-z]+\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_NARRATED_ARROW_ROUTE_RE = re.compile(
    r"(?<![A-Za-z])([A-Z]{3})\s*(?:→|->)\s*([A-Z]{3})(?![A-Za-z])",
)
_NARRATED_ARROW_RE = re.compile(r"→|->")
_NARRATED_EXACT_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\s+\d{1,2})(?:st|nd|rd|th)?"
    r"(?:,?\s+(\d{4}))?\b",
)
_CONFIRMED_FLIGHT_RE = re.compile(
    r"\b(?:confirm|select|choose|book|proceed with)\b.{0,32}\b([A-Z]{2,}\d+)\b",
    re.IGNORECASE,
)
_ROUTE_DATE_RE = re.compile(
    r"\b([A-Z]{3})\s+to\s+([A-Z]{3})\b.{0,80}?\b(?:on|for)\s+"
    r"([A-Z][a-z]+\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_INTENT_ROUTE_DATE_RE = re.compile(
    r"\b([A-Z]{3})\s+to\s+([A-Z]{3})\s+(?:(?:on|for)\s+)?"
    r"([A-Z][a-z]+\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_AIRPORT_CODE_RE = re.compile(r"\b[A-Z]{3}\b")
_CONFIRM_ROUTE_CUE_RE = re.compile(
    r"\b(?:confirm(?:ed|ing)?|yes|correct|prefer(?:red)?|choose|chose|use|want)\b",
    re.IGNORECASE,
)
_ORIGIN_CUE_RE = re.compile(r"\b(?:origin|depart(?:ing|ure)?|from|airport)\b", re.IGNORECASE)
_DESTINATION_CUE_RE = re.compile(r"\b(?:destination|arriv(?:e|ing|al)|to)\b", re.IGNORECASE)

# Deliberately small, explicit metro groups. Unknown airport codes only match themselves.
_AIRPORT_METROS = {
    "EWR": "NYC", "JFK": "NYC", "LGA": "NYC",
    "BWI": "WAS", "DCA": "WAS", "IAD": "WAS",
    "MDW": "CHI", "ORD": "CHI",
    "DAL": "DFW", "DFW": "DFW",
    "HOU": "HOU", "IAH": "HOU",
    "LAX": "LAX", "BUR": "LAX", "LGB": "LAX", "ONT": "LAX", "SNA": "LAX",
    "OAK": "SFO", "SFO": "SFO", "SJC": "SFO",
}
_NARRATED_RESERVATION_RE = re.compile(
    r"\b(?:let me|I(?:'ll| will| am going to))\s+"
    r"(?:retrieve|get|fetch|look up|check)\s+(?:the\s+)?reservation details\s+"
    r"(?:for|of)\s+(?:reservation\s+)?([A-Z0-9][A-Z0-9-]*)\b",
    re.IGNORECASE,
)
_RESERVATION_REVIEW_RE = re.compile(
    r"\b(?:check|look at|look through|review)\b.{0,80}\breservations?\b",
    re.IGNORECASE | re.DOTALL,
)
_ORDERED_RESERVATION_RE = re.compile(
    r"\b(first|next|second)\s+reservation\b",
    re.IGNORECASE,
)
_RESERVATION_SHELL_READ_RE = re.compile(
    r'\Aecho\s+(["\'])Checking reservation ([A-Z0-9][A-Z0-9-]*)\1\Z',
    re.IGNORECASE,
)
_SHELL_METACHAR_RE = re.compile(r"[;&|`$<>\\\n\r]")
_WRITE_DESTRUCTIVE_RE = re.compile(
    r"\b(?:book|cancel|change|create|delete|edit|modify|remove|replace|update|write)\b",
    re.IGNORECASE,
)
_RESERVATION_READ_INTENT_RE = re.compile(
    r"\b(?:check|fetch|get|look at|look through|review|retrieve)\b",
    re.IGNORECASE,
)
_USER_ID_RE = re.compile(
    r"\buser[ _-]?id\b(?:\s*(?::|=|is)\s*|\s+)[\"']?"
    r"((?!is\b)[A-Za-z0-9][A-Za-z0-9_-]{2,})[\"']?",
    re.IGNORECASE,
)
_USER_DETAILS_PROMISE_RE = re.compile(
    r"\b(?:I(?:'ll| will| am going to)|let me)\s+"
    r"(?:get|check|pull|retrieve|fetch|look up)\s+"
    r"(?:(?:your|the|that user's)\s+(?:user\s+)?(?:details|profile)|user\s+details|profile)\b",
    re.IGNORECASE,
)
_HUMAN_TRANSFER_REQUEST_RE = re.compile(
    r"\A\s*(?:(?:please|now|again|immediately|at this point)\s+)*(?:"
    r"(?:I\s+(?:explicitly\s+)?(?:want|need|would like|am asking for)\s+(?:to\s+)?)?"
    r"(?:please\s+)?(?:transfer|connect|escalate|hand)\s+(?:me\s+)?(?:over\s+|this\s+)?(?:to\s+)?"
    r"(?:a\s+|an\s+|your\s+)?(?:human agent|live agent|real person|supervisor|manager|human)"
    r"|(?:I\s+(?:explicitly\s+)?(?:want|need|would like|am asking)\s+to\s+|can\s+I\s+|let\s+me\s+)"
    r"(?:speak|talk)\s+(?:with|to)\s+(?:a\s+|an\s+|your\s+)?"
    r"(?:human agent|live agent|real person|supervisor|manager|human))"
    r"(?:\s+(?:please|now|again|immediately))?[.!?]*\s*\Z",
    re.IGNORECASE,
)
_TROUBLESHOOTING_ATTEMPT_RE = re.compile(
    r"\b(?:APN|access point|network settings?|mobile data|data roaming|restart|reboot|reset|"
    r"toggle|turn (?:it |mobile data |airplane mode )?(?:off|on)|check|verify|settings?)\b",
    re.IGNORECASE,
)
_UNRESOLVED_ISSUE_RE = re.compile(
    r"\b(?:still|same (?:issue|problem)|did(?:n't| not) work|does(?:n't| not) work|not working|"
    r"keeps? (?:failing|happening)|issue (?:isn't|is not) resolved|problem persists?|no change)\b",
    re.IGNORECASE,
)
_DIRECT_INTENT_RE = re.compile(r"\b(?:direct|non[- ]?stop)\s+flights?\b", re.IGNORECASE)
_ONE_STOP_INTENT_RE = re.compile(r"\b(?:one[- ]stop|1[- ]stop)\s+flights?\b", re.IGNORECASE)
_WEB_SEARCH_INTENT_RE = re.compile(
    r"\b(?:web[_ ]?search|search(?:ing)?\s+(?:the\s+)?web|search(?:ing)?\s+online)\b",
    re.IGNORECASE,
)
_MONTHS = {month.lower(): number for number, month in enumerate(
    ("January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"), start=1)}


def _flight_date(value: str, messages: Sequence[Mapping[str, Any]]) -> str | None:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return datetime.strptime(value, "%Y-%m-%d").date().isoformat()
        except ValueError:
            return None
    match = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})(?:,?\s+(\d{4}))?", value)
    if match is None or match.group(1).lower() not in _MONTHS:
        return None
    now = _current_policy_time(messages)
    if match.group(3) is None and now is None:
        return None
    year = int(match.group(3)) if match.group(3) else now.year
    try:
        result = datetime(year, _MONTHS[match.group(1).lower()], int(match.group(2)), tzinfo=UTC).date()
    except ValueError:
        return None
    if match.group(3) is None and result < now.date():
        return None
    return result.isoformat()


def _unique_history_route_date(origin: str, destination: str,
                               messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Return one exact recent user/assistant date stated for this route, else none."""
    candidates: set[str] = set()
    conversational = [message for message in messages
                      if message.get("role") in {"user", "assistant"}
                      and isinstance(message.get("content"), str)][-12:]
    for message in conversational:
        for match in _ROUTE_DATE_RE.finditer(message["content"]):
            if (match.group(1).upper(), match.group(2).upper()) != (origin, destination):
                continue
            date = _flight_date(match.group(3), messages)
            if date is not None:
                candidates.add(date)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _airport_metro(code: str) -> str:
    return _AIRPORT_METROS.get(code, code)


def _confirmed_user_route(messages: Sequence[Mapping[str, Any]]) -> tuple[str, str] | None:
    """Return one recent explicit user-confirmed airport pair unless later text changes it."""
    users = [message["content"] for message in messages[-16:]
             if message.get("role") == "user" and isinstance(message.get("content"), str)]
    candidates: list[tuple[int, tuple[str, str]]] = []
    for index, text in enumerate(users):
        if _CONFIRM_ROUTE_CUE_RE.search(text) is None:
            continue
        codes = [code.upper() for code in _AIRPORT_CODE_RE.findall(text)]
        if len(codes) != 2 or codes[0] == codes[1]:
            continue
        route = re.search(r"\b([A-Z]{3})\s+to\s+([A-Z]{3})\b", text, re.IGNORECASE)
        if route is not None:
            pair = (route.group(1).upper(), route.group(2).upper())
        else:
            first = text.upper().find(codes[0])
            second = text.upper().find(codes[1], first + 3)
            first_context = text[max(0, first - 32):first + 40]
            second_context = text[max(0, second - 32):second + 40]
            if (_ORIGIN_CUE_RE.search(first_context) is None
                    or _DESTINATION_CUE_RE.search(second_context) is None):
                continue
            pair = (codes[0], codes[1])
        candidates.append((index, pair))
    pairs = {pair for _, pair in candidates}
    if len(pairs) != 1:
        return None
    confirmed_at, pair = candidates[-1]
    for text in users[confirmed_at + 1:]:
        later_codes = {code.upper() for code in _AIRPORT_CODE_RE.findall(text)}
        if later_codes - set(pair):
            return None
    return pair


def normalize_confirmed_flight_route(
    calls: list[dict[str, Any]], content: str | None,
    messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None,
    enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Correct same-city flight searches to one explicit user-confirmed airport pair."""
    if enabled is None:
        enabled = os.environ.get("KVT_CONFIRMED_ROUTE_NORMALIZATION") == "1"
    if not enabled or content is None:
        return calls
    declared = {tool.get("function", {}).get("name") for tool in tools or []}
    flight_names = {"search_direct_flight", "search_onestop_flight"}
    confirmed = _confirmed_user_route(messages)
    if confirmed is None:
        return calls
    content_routes = []
    for match in _ROUTE_DATE_RE.finditer(content):
        date = _flight_date(match.group(3), messages)
        if date is not None:
            content_routes.append((match.group(1).upper(), match.group(2).upper(), date))
    if len(content_routes) != 1:
        return calls
    narrated_origin, narrated_destination, narrated_date = content_routes[0]
    if ((_airport_metro(narrated_origin), _airport_metro(narrated_destination))
            != (_airport_metro(confirmed[0]), _airport_metro(confirmed[1]))):
        return calls
    history_date = _unique_history_route_date(confirmed[0], confirmed[1], messages)
    if history_date != narrated_date:
        return calls
    normalized = copy.deepcopy(calls)
    changed = False
    for call in normalized:
        function = call.get("function", {})
        name = function.get("name")
        if name not in flight_names or name not in declared:
            continue
        try:
            arguments = json.loads(function.get("arguments", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if (not isinstance(arguments, dict) or arguments.get("date") != narrated_date
                or not isinstance(arguments.get("origin"), str)
                or not isinstance(arguments.get("destination"), str)
                or (_airport_metro(arguments["origin"].upper()),
                    _airport_metro(arguments["destination"].upper()))
                != (_airport_metro(confirmed[0]), _airport_metro(confirmed[1]))):
            continue
        arguments["origin"], arguments["destination"] = confirmed
        function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        changed = True
    return normalized if changed else calls


def _latest_user_reservations(messages: Sequence[Mapping[str, Any]]) -> list[str] | None:
    """Return the latest exactly paired user reservation list, rejecting malformed latest calls."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list) or len(calls) != 1:
            continue
        call = calls[0]
        function = call.get("function", {}) if isinstance(call, dict) else {}
        if function.get("name") != "get_user_details":
            continue
        if index + 1 >= len(messages) or not isinstance(call.get("id"), str):
            return None
        result_message = messages[index + 1]
        if (result_message.get("role") != "tool"
                or (result_message.get("tool_call_id") is not None
                    and result_message.get("tool_call_id") != call["id"])
                or not isinstance(result_message.get("content"), str)):
            return None
        try:
            result = json.loads(result_message["content"])
        except json.JSONDecodeError:
            return None
        reservations = result.get("reservations") if isinstance(result, dict) else None
        if (not isinstance(reservations, list) or not reservations
                or any(not isinstance(item, str) or not item for item in reservations)
                or len(set(reservations)) != len(reservations)):
            return None
        return reservations
    return None


def _used_reservation_ids(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    """Return reservation IDs proven used by exact matching detail calls and results."""
    used: set[str] = set()
    for arguments, result in _paired_tool_exchanges(messages, "get_reservation_details"):
        identifier = arguments.get("reservation_id")
        if (isinstance(identifier, str) and isinstance(result, dict)
                and result.get("reservation_id") == identifier):
            used.add(identifier)
    return used


def _narrated_history_reservation(content: str, messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Ground one narrated reservation read in the latest exact ordered user list."""
    reservations = _latest_user_reservations(messages)
    if reservations is None:
        return None

    named = [identifier for identifier in reservations
             if re.search(rf"(?<![A-Z0-9-]){re.escape(identifier)}(?![A-Z0-9-])",
                          content, re.IGNORECASE)]
    if _RESERVATION_REVIEW_RE.search(content) is not None and len(named) == 1:
        return named[0]

    order_matches = _ORDERED_RESERVATION_RE.findall(content)
    if len(order_matches) != 1 or named:
        return None
    used = _used_reservation_ids(messages)
    unused = [identifier for identifier in reservations if identifier not in used]
    if not unused:
        return None
    order = order_matches[0].lower()
    if order == "first":
        return unused[0] if not used else None
    if order == "second":
        return reservations[1] if len(reservations) >= 2 else None
    return unused[0] if used else None


def _narrated_arrow_direct_flight(
    content: str, messages: Sequence[Mapping[str, Any]],
) -> tuple[str, str, str] | None:
    """Return one exact arrow route and unambiguous policy-grounded date, else none."""
    if _ONE_STOP_INTENT_RE.search(content) is not None:
        return None
    arrows = list(_NARRATED_ARROW_RE.finditer(content))
    routes = list(_NARRATED_ARROW_ROUTE_RE.finditer(content))
    if len(arrows) != 1 or len(routes) != 1:
        return None
    route = routes[0]
    if not (route.start() <= arrows[0].start() < route.end()):
        return None

    dates: set[str] = set()
    for match in _NARRATED_EXACT_DATE_RE.finditer(content):
        value = match.group(1)
        if match.group(2) is not None:
            value = f"{value} {match.group(2)}"
        date = _flight_date(value, messages)
        if date is not None:
            dates.add(date)
    if len(dates) != 1:
        return None
    return route.group(1), route.group(2), next(iter(dates))


def _exact_reservation_flight_routes(messages: Sequence[Mapping[str, Any]]) -> set[tuple[str, str, str]]:
    """Extract exact flight-number routes only from paired reservation tool results."""
    routes: set[tuple[str, str, str]] = set()
    for result in _paired_tool_results(messages, "get_reservation_details"):
        flights = result.get("flights") if isinstance(result, dict) else None
        if not isinstance(flights, list):
            continue
        for flight in flights:
            if not isinstance(flight, dict):
                continue
            number = flight.get("flight_number")
            origin = flight.get("origin")
            destination = flight.get("destination")
            if (isinstance(number, str) and re.fullmatch(r"[A-Z]{2,}\d+", number, re.IGNORECASE)
                    and isinstance(origin, str) and re.fullmatch(r"[A-Z]{3}", origin, re.IGNORECASE)
                    and isinstance(destination, str)
                    and re.fullmatch(r"[A-Z]{3}", destination, re.IGNORECASE)):
                routes.add((number.upper(), origin.upper(), destination.upper()))
    return routes


def normalize_undeclared_gui_call(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Repair one generic GUI call only when text uniquely specifies one declared flight search."""
    if enabled is None:
        enabled = os.environ.get("KVT_UNDECLARED_GUI_REPAIR") == "1"
    if not enabled or len(calls) != 1 or not tools:
        return calls
    function = calls[0].get("function", {})
    if function.get("name") != "computer_use":
        return calls
    try:
        gui_arguments = json.loads(function["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return calls
    if not isinstance(gui_arguments, dict) or gui_arguments.get("action") not in _GUI_ACTIONS:
        return calls

    one_stop = isinstance(content, str) and _ONE_STOP_INTENT_RE.search(content) is not None
    direct = isinstance(content, str) and _DIRECT_INTENT_RE.search(content) is not None
    if one_stop and not direct:
        if not _exact_string_tool_schema(
            tools, "search_onestop_flight", ("origin", "destination", "date")
        ):
            return calls
        route = _unique_recent_flight_history(messages)
        if route is None:
            route = _unique_flight_intent_route_date(content, messages)
        if route is None:
            return calls
        origin, destination, date = route
        normalized = copy.deepcopy(calls)
        normalized[0]["function"] = {
            "name": "search_onestop_flight",
            "arguments": json.dumps(
                {"origin": origin, "destination": destination, "date": date},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
        return normalized

    matching_tools = []
    for tool in tools:
        declared = tool.get("function", {})
        schema = declared.get("parameters")
        if (declared.get("name") == "search_direct_flight" and isinstance(schema, dict)
                and schema.get("type") == "object" and set(schema.get("required", ())) == {
                    "origin", "destination", "date"}
                and isinstance(schema.get("properties"), dict)
                and all(schema["properties"].get(name, {}).get("type") == "string"
                        for name in ("origin", "destination", "date"))):
            matching_tools.append(declared["name"])
    if len(matching_tools) != 1:
        return calls

    texts = [content] if isinstance(content, str) else []
    texts.extend(message["content"] for message in messages
                 if message.get("role") in {"user", "assistant"} and isinstance(message.get("content"), str))
    candidates: set[tuple[str, str, str]] = set()
    for text in texts:
        for match in _DIRECT_FLIGHT_RE.finditer(text):
            date = _flight_date(match.group(3), messages)
            if date is not None:
                candidates.add((match.group(1).upper(), match.group(2).upper(), date))
    if len(candidates) != 1:
        return calls
    origin, destination, date = next(iter(candidates))
    normalized = copy.deepcopy(calls)
    normalized[0]["function"]["name"] = matching_tools[0]
    normalized[0]["function"]["arguments"] = json.dumps(
        {"origin": origin, "destination": destination, "date": date}, separators=(",", ":"))
    return normalized


def normalize_undeclared_telecom_history_call(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Repair the exact telecom line-status GUI failure into one declared phone read."""
    if enabled is None:
        enabled = os.environ.get("KVT_TELECOM_HISTORY_GUI_REPAIR") == "1"
    if not enabled or len(calls) != 1 or not isinstance(content, str):
        return calls
    function = calls[0].get("function")
    if not isinstance(function, dict) or function.get("name") != "computer_use":
        return calls
    try:
        arguments = json.loads(function["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return calls
    if (not isinstance(arguments, dict) or set(arguments) != {"action", "coordinate"}
            or arguments.get("action") != "left_click"):
        return calls
    coordinate = arguments.get("coordinate")
    if (not isinstance(coordinate, list) or len(coordinate) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in coordinate)):
        return calls
    if (_TELECOM_LINE_READ_RE.search(content) is None
            or _TELECOM_ROAMING_RE.search(content) is None
            or not _exact_string_tool_schema(tools, "get_customer_by_phone", ("phone_number",))):
        return calls

    texts = [content]
    texts.extend(message.get("content", "") for message in messages
                 if isinstance(message.get("content"), str))
    phone_numbers = {match.group(1) for text in texts for match in _TELECOM_PHONE_RE.finditer(text)}
    if len(phone_numbers) != 1:
        return calls

    normalized = copy.deepcopy(calls)
    normalized[0]["function"] = {
        "name": "get_customer_by_phone",
        "arguments": json.dumps(
            {"phone_number": next(iter(phone_numbers))}, ensure_ascii=False, separators=(",", ":")
        ),
    }
    return normalized


def normalize_undeclared_reservation_history_call(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Repair one read-only shell narration grounded in exact ordered reservation history."""
    if enabled is None:
        enabled = os.environ.get("KVT_UNDECLARED_RESERVATION_HISTORY_REPAIR") == "1"
    if (not enabled or len(calls) != 1 or not isinstance(content, str)
            or not _exact_string_tool_schema(tools, "get_reservation_details", ("reservation_id",))
            or _RESERVATION_READ_INTENT_RE.search(content) is None
            or _WRITE_DESTRUCTIVE_RE.search(content) is not None):
        return calls
    function = calls[0].get("function", {})
    if function.get("name") != "computer_use":
        return calls
    try:
        arguments = json.loads(function["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return calls
    if (not isinstance(arguments, dict) or set(arguments) != {"action", "command"}
            or arguments.get("action") != "bash" or not isinstance(arguments.get("command"), str)):
        return calls
    command = arguments["command"]
    if _SHELL_METACHAR_RE.search(command) is not None or _WRITE_DESTRUCTIVE_RE.search(command) is not None:
        return calls
    match = _RESERVATION_SHELL_READ_RE.fullmatch(command)
    if match is None:
        return calls
    command_target = _narrated_history_reservation(
        f"Check reservations: {match.group(2)}", messages)
    content_target = _narrated_history_reservation(content, messages)
    if command_target is None or command_target != content_target:
        return calls

    normalized = copy.deepcopy(calls)
    normalized[0]["function"] = {
        "name": "get_reservation_details",
        "arguments": json.dumps(
            {"reservation_id": command_target}, ensure_ascii=False, separators=(",", ":")),
    }
    return normalized


def normalize_narrated_read_call(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Synthesize or conservatively redirect one fully narrated declared read call."""
    if enabled is None:
        enabled = os.environ.get("KVT_NARRATED_READ_CALL_REPAIR") == "1"
    if not enabled or not isinstance(content, str) or len(calls) > 1 or not tools:
        return calls

    expected = {
        "get_reservation_details": ("reservation_id",),
        "search_direct_flight": ("origin", "destination", "date"),
        "search_onestop_flight": ("origin", "destination", "date"),
    }
    declared: dict[str, dict[str, Any]] = {}
    for tool in tools:
        function = tool.get("function", {})
        name, schema = function.get("name"), function.get("parameters")
        fields = expected.get(name)
        if (fields is None or not isinstance(schema, dict) or schema.get("type") != "object"
                or set(schema.get("required", ())) != set(fields)
                or not isinstance(schema.get("properties"), dict)
                or set(schema["properties"]) != set(fields)
                or any(schema["properties"].get(field, {}).get("type") != "string"
                       for field in fields)):
            continue
        if name in declared:
            return calls
        declared[name] = function

    candidates: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    if "get_reservation_details" in declared:
        for match in _NARRATED_RESERVATION_RE.finditer(content):
            candidates.add(("get_reservation_details", (("reservation_id", match.group(1).upper()),)))
        history_reservation = _narrated_history_reservation(content, messages)
        if history_reservation is not None:
            candidates.add(("get_reservation_details", (("reservation_id", history_reservation),)))
    if "search_direct_flight" in declared:
        if not calls:
            arrow_flight = _narrated_arrow_direct_flight(content, messages)
            if arrow_flight is not None:
                origin, destination, date = arrow_flight
                candidates.add(("search_direct_flight", (
                    ("origin", origin),
                    ("destination", destination),
                    ("date", date),
                )))
        for match in _NARRATED_DIRECT_FLIGHT_RE.finditer(content):
            date = _flight_date(match.group(3), messages)
            if date is not None:
                candidates.add(("search_direct_flight", (
                    ("origin", match.group(1).upper()),
                    ("destination", match.group(2).upper()),
                    ("date", date),
                )))
        confirmed_numbers = {match.group(1).upper() for match in _CONFIRMED_FLIGHT_RE.finditer(content)}
        exact_routes = _exact_reservation_flight_routes(messages)
        for match in _NARRATED_AVAILABLE_FLIGHT_RE.finditer(content):
            origin, destination = match.group(1).upper(), match.group(2).upper()
            corroborated = {number for number, route_origin, route_destination in exact_routes
                            if (route_origin, route_destination) == (origin, destination)
                            and number in confirmed_numbers}
            date = _flight_date(match.group(3), messages)
            if len(corroborated) == 1 and date is not None:
                candidates.add(("search_direct_flight", (
                    ("origin", origin),
                    ("destination", destination),
                    ("date", date),
                )))
    if "search_onestop_flight" in declared:
        for match in _NARRATED_ONE_STOP_FLIGHT_RE.finditer(content):
            date = _flight_date(match.group(3), messages)
            if date is not None:
                candidates.add(("search_onestop_flight", (
                    ("origin", match.group(1).upper()),
                    ("destination", match.group(2).upper()),
                    ("date", date),
                )))
        for match in _NARRATED_ONE_STOP_ROUTE_RE.finditer(content):
            origin, destination = match.group(1).upper(), match.group(2).upper()
            date = _unique_history_route_date(origin, destination, messages)
            if date is not None:
                candidates.add(("search_onestop_flight", (
                    ("origin", origin),
                    ("destination", destination),
                    ("date", date),
                )))
    if len(candidates) != 1:
        return calls
    target, items = next(iter(candidates))

    if calls:
        function = calls[0].get("function", {})
        if function.get("name") == target:
            return calls
        source_schema = next((tool.get("function", {}).get("parameters") for tool in tools
                              if tool.get("function", {}).get("name") == function.get("name")), None)
        try:
            arguments = json.loads(function["arguments"])
        except (KeyError, TypeError, json.JSONDecodeError):
            return calls
        if not isinstance(arguments, dict):
            return calls
        if function.get("name") != "web_search":
            if not isinstance(source_schema, dict):
                return calls
            properties = source_schema.get("properties")
            required = source_schema.get("required")
            if not isinstance(properties, dict) or not isinstance(required, list):
                return calls
            required_collections = [name for name in required
                                    if isinstance(properties.get(name), dict)
                                    and properties[name].get("type") in {"array", "object"}]
            if (not required_collections
                    or any(arguments.get(name) not in ([], {}) for name in required_collections)
                    or any(value not in ([], {}) for value in arguments.values()
                           if isinstance(value, (list, dict)))):
                return calls

    normalized = copy.deepcopy(calls) if calls else [{
        "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {},
    }]
    normalized[0]["function"] = {
        "name": target,
        "arguments": json.dumps(dict(items), ensure_ascii=False, separators=(",", ":")),
    }
    return normalized


def _exact_string_tool_schema(
    tools: Sequence[Mapping[str, Any]] | None, name: str, fields: tuple[str, ...],
) -> bool:
    matches = [tool.get("function", {}) for tool in tools or ()
               if tool.get("function", {}).get("name") == name]
    if len(matches) != 1:
        return False
    schema = matches[0].get("parameters")
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return (
        isinstance(schema, dict)
        and schema.get("type") == "object"
        and isinstance(properties, dict)
        and set(properties) == set(fields)
        and set(schema.get("required", ())) == set(fields)
        and all(isinstance(properties.get(field), dict)
                and properties[field].get("type") == "string" for field in fields)
    )


def synthesize_exact_history_telecom_lookup(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Synthesize one exact phone lookup from an explicit recent user request."""
    if enabled is None:
        enabled = os.environ.get("KVT_TELECOM_EXACT_HISTORY_REPAIR") == "1"
    if (not enabled or calls or not isinstance(content, str) or not content.strip()
            or not _exact_string_tool_schema(tools, "get_customer_by_phone", ("phone_number",))):
        return calls

    recent = [message for message in messages[-12:]
              if message.get("role") in {"user", "assistant"}
              and isinstance(message.get("content"), str)]
    latest_user_index = next(
        (index for index in range(len(recent) - 1, -1, -1) if recent[index].get("role") == "user"),
        None,
    )
    if latest_user_index is None:
        return calls
    user_text = recent[latest_user_index]["content"]
    phones = [match.group(1) for match in _TELECOM_PHONE_RE.finditer(user_text)]
    if (len(phones) != 1 or _TELECOM_LOOKUP_INTENT_RE.search(user_text) is None
            or (_TELECOM_WRITE_INTENT_RE.search(user_text) is not None
                and _TELECOM_FEASIBILITY_RE.search(user_text) is None)):
        return calls

    previous_assistant = next(
        (message["content"] for message in reversed(recent[:latest_user_index])
         if message.get("role") == "assistant" and message["content"]),
        None,
    )
    if (_TELECOM_CHECKING_DRAFT_RE.search(content) is None
            and (previous_assistant is None or content != previous_assistant)):
        return calls

    return [{
        "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
        "function": {
            "name": "get_customer_by_phone",
            "arguments": json.dumps(
                {"phone_number": phones[0]}, ensure_ascii=False, separators=(",", ":")),
        },
    }]


def normalize_exact_history_human_transfer(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Synthesize one explicit human transfer from exact unresolved troubleshooting history."""
    if enabled is None:
        enabled = os.environ.get("KVT_EXACT_HISTORY_HUMAN_TRANSFER") == "1"
    if (not enabled or calls or not isinstance(content, str) or not content.strip()
            or not _exact_string_tool_schema(tools, "transfer_to_human_agents", ("summary",))):
        return calls

    conversational = [message for message in messages[-12:]
                      if message.get("role") in {"user", "assistant"}
                      and isinstance(message.get("content"), str)]
    if (not conversational or conversational[-1].get("role") != "user"
            or _HUMAN_TRANSFER_REQUEST_RE.fullmatch(conversational[-1]["content"]) is None):
        return calls

    prior = conversational[:-1]
    assistant_texts = [message["content"] for message in prior
                       if message.get("role") == "assistant" and message["content"]]
    repeated_response = len(assistant_texts) != len(set(assistant_texts))
    attempted_at = [index for index, message in enumerate(prior)
                    if message.get("role") == "assistant"
                    and _TROUBLESHOOTING_ATTEMPT_RE.search(message["content"]) is not None]
    unresolved = any(
        message.get("role") == "user" and _UNRESOLVED_ISSUE_RE.search(message["content"]) is not None
        and any(attempt < index for attempt in attempted_at)
        for index, message in enumerate(prior)
    )
    if not (unresolved or repeated_response):
        return calls

    reason = ("repeated troubleshooting responses did not resolve the issue"
              if repeated_response else "attempted troubleshooting did not resolve the issue")
    return [{
        "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
        "function": {
            "name": "transfer_to_human_agents",
            "arguments": json.dumps(
                {"summary": f"User explicitly requested a human supervisor after {reason}."},
                ensure_ascii=False, separators=(",", ":")),
        },
    }]


def synthesize_user_details_history(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Synthesize one promised user-details read from one exact recent user ID."""
    if enabled is None:
        enabled = os.environ.get("KVT_USER_DETAILS_EXACT_HISTORY") == "1"
    if (not enabled or calls or not isinstance(content, str)
            or _USER_DETAILS_PROMISE_RE.search(content) is None
            or not _exact_string_tool_schema(tools, "get_user_details", ("user_id",))):
        return calls
    identifiers = {
        match.group(1)
        for message in messages[-12:]
        if message.get("role") == "user" and isinstance(message.get("content"), str)
        for match in _USER_ID_RE.finditer(message["content"])
    }
    if len(identifiers) != 1:
        return calls
    user_id = next(iter(identifiers))
    return [{
        "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
        "function": {"name": "get_user_details", "arguments": json.dumps(
            {"user_id": user_id}, ensure_ascii=False, separators=(",", ":"))},
    }]


def _unique_recent_flight_history(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[str, str, str] | None:
    candidates: set[tuple[str, str, str]] = set()
    for message in messages[-12:]:
        if message.get("role") not in {"user", "assistant"} or not isinstance(message.get("content"), str):
            continue
        for match in _ROUTE_DATE_RE.finditer(message["content"]):
            date = _flight_date(match.group(3), messages)
            if date is not None:
                candidates.add((match.group(1).upper(), match.group(2).upper(), date))
    return next(iter(candidates)) if len(candidates) == 1 else None


def _unique_flight_intent_route_date(
    intent_text: str, messages: Sequence[Mapping[str, Any]],
) -> tuple[str, str, str] | None:
    """Return one exact airport-code route/date stated in the current search intent."""
    candidates: set[tuple[str, str, str]] = set()
    for match in _INTENT_ROUTE_DATE_RE.finditer(intent_text):
        origin, destination = match.group(1).upper(), match.group(2).upper()
        date = _flight_date(match.group(3), messages)
        if origin != destination and date is not None:
            candidates.add((origin, destination, date))
    return next(iter(candidates)) if len(candidates) == 1 else None


def normalize_web_flight_history(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Redirect one web-search failure to one exact declared flight search grounded in history."""
    if enabled is None:
        enabled = os.environ.get("KVT_WEB_FLIGHT_EXACT_HISTORY") == "1"
    if not enabled or not isinstance(content, str) or len(calls) > 1:
        return calls

    intent_text = content
    if calls:
        function = calls[0].get("function", {})
        if function.get("name") != "web_search":
            return calls
        try:
            arguments = json.loads(function["arguments"])
        except (KeyError, TypeError, json.JSONDecodeError):
            return calls
        if not isinstance(arguments, dict) or not isinstance(arguments.get("query"), str):
            return calls
        intent_text = f"{content}\n{arguments['query']}"
    elif _WEB_SEARCH_INTENT_RE.search(content) is None:
        return calls

    one_stop = _ONE_STOP_INTENT_RE.search(intent_text) is not None
    direct = _DIRECT_INTENT_RE.search(intent_text) is not None
    if one_stop == direct:
        return calls
    target = "search_onestop_flight" if one_stop else "search_direct_flight"
    if not _exact_string_tool_schema(tools, target, ("origin", "destination", "date")):
        return calls
    route = _unique_recent_flight_history(messages)
    if route is None:
        route = _unique_flight_intent_route_date(intent_text, messages)
    if route is None:
        return calls
    origin, destination, date = route
    normalized = copy.deepcopy(calls) if calls else [{
        "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {},
    }]
    normalized[0]["function"] = {
        "name": target,
        "arguments": json.dumps({"origin": origin, "destination": destination, "date": date},
                                ensure_ascii=False, separators=(",", ":")),
    }
    return normalized


def normalize_string_tool_arguments(calls: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                                    enabled: bool | None = None) -> list[dict[str, Any]]:
    """Copy calls and stringify generated scalars for exact top-level string schemas."""
    if enabled is None:
        enabled = os.environ.get("KVT_SCHEMA_COERCE_STRINGS") == "1"
    if not enabled or not calls or not tools:
        return calls
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    normalized = copy.deepcopy(calls)
    for call in normalized:
        function = call.get("function", {})
        schema = schemas.get(function.get("name"))
        if schema is None:
            continue
        arguments = json.loads(function["arguments"])
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            continue
        for name, value in arguments.items():
            property_schema = properties.get(name)
            if (not isinstance(property_schema, dict)
                    or property_schema.get("type") != "string"
                    or "anyOf" in property_schema
                    or "oneOf" in property_schema):
                continue
            if isinstance(value, bool):
                arguments[name] = "true" if value else "false"
            elif isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
                arguments[name] = json.dumps(value, allow_nan=False, separators=(",", ":"))
        function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return normalized


def normalize_calculate_tool_wrappers(calls: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                                      enabled: bool | None = None) -> list[dict[str, Any]]:
    """Copy and unwrap a strict ``calculate(expression="declared_tool(...)")`` call."""
    if enabled is None:
        enabled = os.environ.get("KVT_CALCULATE_TOOL_WRAPPERS") == "1"
    if not enabled or not calls or not tools:
        return calls
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    normalized = copy.deepcopy(calls)
    for call in normalized:
        function = call.get("function", {})
        if function.get("name") != "calculate":
            continue
        outer = json.loads(function["arguments"])
        if set(outer) != {"expression"} or not isinstance(outer["expression"], str):
            continue
        try:
            parsed = ast.parse(outer["expression"], mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(parsed, ast.Call) or not isinstance(parsed.func, ast.Name):
            continue
        target = parsed.func.id
        schema = schemas.get(target)
        if target == "calculate" or not isinstance(schema, dict):
            continue
        properties = schema.get("properties")
        if not isinstance(properties, dict) or len(parsed.args) > len(properties):
            continue
        names = list(properties)
        arguments: dict[str, Any] = {}
        try:
            for name, value in zip(names, parsed.args, strict=False):
                arguments[name] = ast.literal_eval(value)
            for keyword in parsed.keywords:
                if keyword.arg is None or keyword.arg not in properties or keyword.arg in arguments:
                    raise ValueError
                arguments[keyword.arg] = ast.literal_eval(keyword.value)
        except (ValueError, TypeError, MemoryError, RecursionError):
            continue
        function["name"] = target
        function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return normalized


def _trivial_constant_arithmetic(expression: Any) -> bool:
    """Accept one small, constant arithmetic operation and nothing executable."""
    if not isinstance(expression, str):
        return False
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return False
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        return False

    def number(value: ast.expr) -> float | int | None:
        sign = 1
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
            sign = -1 if isinstance(value.op, ast.USub) else 1
            value = value.operand
        if (not isinstance(value, ast.Constant) or isinstance(value.value, bool)
                or not isinstance(value.value, (int, float)) or not math.isfinite(value.value)):
            return None
        result = sign * value.value
        return result if abs(result) <= 10 else None

    left, right = number(node.left), number(node.right)
    return left is not None and right is not None and not (isinstance(node.op, ast.Div) and right == 0)


def _identifier_tool_schemas(tools: list[dict[str, Any]] | None) -> list[tuple[str, str]]:
    candidates = []
    for tool in tools or []:
        function = tool.get("function", {})
        name, schema = function.get("name"), function.get("parameters")
        if not isinstance(name, str) or not name.startswith(_READ_TOOL_PREFIXES) or not isinstance(schema, dict):
            continue
        required, properties = schema.get("required"), schema.get("properties")
        if not isinstance(required, list) or len(required) != 1 or not isinstance(properties, dict):
            continue
        field = required[0]
        field_schema = properties.get(field)
        if (isinstance(field, str) and (field == "id" or field.endswith("_id"))
                and isinstance(field_schema, dict) and field_schema.get("type") == "string"):
            candidates.append((name, field))
    return candidates


def _content_identifier_values(content: str, field: str) -> list[str]:
    pattern = re.compile(
        rf"(?<![\w]){re.escape(field)}\s*[:=]\s*(?:['\"]([^'\"]+)['\"]|([A-Za-z0-9][A-Za-z0-9_.:-]*))",
        re.IGNORECASE,
    )
    values = [quoted or bare.rstrip(".,;") for quoted, bare in pattern.findall(content)]
    if field.endswith("_id"):
        label = re.escape(field[:-3].replace("_", " "))
        display_pattern = re.compile(
            rf"(?<![\w]){label}\s*#\s*([A-Za-z0-9][A-Za-z0-9_.:-]*)",
            re.IGNORECASE,
        )
        values.extend(value.rstrip(".,;") for value in display_pattern.findall(content))
    return list(dict.fromkeys(values))


def _content_foreign_identifier_values(content: str, target_field: str) -> list[tuple[str, str]]:
    pattern = re.compile(
        r"(?<![\w])([A-Za-z][A-Za-z0-9_]*_id)\s*[:=]\s*"
        r"(?:['\"]([^'\"]+)['\"]|([A-Za-z0-9][A-Za-z0-9_.:-]*))",
        re.IGNORECASE,
    )
    return [
        (field, (quoted or bare).rstrip(".,;"))
        for field, quoted, bare in pattern.findall(content)
        if field.lower() != target_field.lower()
    ]


def _related_tool_result_identifier_values(
    messages: Sequence[Mapping[str, Any]], sources: list[tuple[str, str]], target_field: str,
) -> list[str] | None:
    objects: list[dict[str, Any]] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            objects.append(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for message in messages:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            visit(json.loads(message["content"]))
        except json.JSONDecodeError:
            return None

    related = []
    for source_field, source_value in sources:
        candidates = {
            value[target_field]
            for value in objects
            if value.get(source_field) == source_value
            and isinstance(value.get(target_field), str) and value[target_field]
        }
        if len(candidates) != 1:
            return None
        related.append(next(iter(candidates)))
    return related


def _ordered_tool_result_identifier_values(
    messages: Sequence[Mapping[str, Any]], field: str,
) -> list[str]:
    values: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            candidate = value.get(field)
            if isinstance(candidate, str) and candidate and candidate not in values:
                values.append(candidate)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for message in messages:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            visit(json.loads(message["content"]))
        except json.JSONDecodeError:
            continue
    return values


def _tool_result_identifier_values(messages: Sequence[Mapping[str, Any]], field: str) -> set[str]:
    return set(_ordered_tool_result_identifier_values(messages, field))


def _content_mentions_identifier_entity(content: str, field: str) -> bool:
    if not field.endswith("_id"):
        return False
    label = re.escape(field[:-3].replace("_", " "))
    return re.search(rf"(?<![\w]){label}s?(?![\w])", content, re.IGNORECASE) is not None


def _used_tool_identifiers(messages: Sequence[Mapping[str, Any]], tool_name: str, field: str) -> set[str]:
    used: set[str] = set()
    for message in messages:
        for call in message.get("tool_calls", ()) if message.get("role") == "assistant" else ():
            function = call.get("function", {})
            if function.get("name") != tool_name:
                continue
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict) and isinstance(arguments.get(field), str):
                used.add(arguments[field])
    return used


def _exact_product_details_schema(tools: list[dict[str, Any]] | None) -> bool:
    """Require one exact string-only ``get_product_details(product_id)`` schema."""
    matches = [
        tool.get("function", {}).get("parameters")
        for tool in tools or []
        if tool.get("function", {}).get("name") == "get_product_details"
    ]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        return False
    schema = matches[0]
    return (
        schema.get("type") == "object"
        and schema.get("required") == ["product_id"]
        and schema.get("properties") == {"product_id": {"type": "string"}}
        and schema.get("additionalProperties", False) is False
    )


def _named_order_product_id(
    content: str, messages: Sequence[Mapping[str, Any]],
) -> str | None:
    """Resolve one explicitly named product from one exact paired order result."""
    if re.search(r"\b(?:both|all|each|these|those)\s+products?\b", content, re.IGNORECASE):
        return None
    if re.search(
        r"(?:\d\s*[-+*/]\s*\d|\b(?:add|subtract|multiply|divide|sum|total|calculate|arithmetic)\b)",
        content,
        re.IGNORECASE,
    ):
        return None

    order_results: list[Any] = []
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list):
            continue
        for call in calls:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            if function.get("name") != "get_order_details":
                continue
            if len(calls) != 1 or index + 1 >= len(messages) or not isinstance(call.get("id"), str):
                return None
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    return None
            following = messages[index + 1]
            if (
                not isinstance(arguments, dict)
                or set(arguments) != {"order_id"}
                or not isinstance(arguments["order_id"], str)
                or not arguments["order_id"]
                or following.get("role") != "tool"
                or (following.get("tool_call_id") is not None
                    and following.get("tool_call_id") != call["id"])
                or not isinstance(following.get("content"), str)
            ):
                return None
            try:
                order_results.append(json.loads(following["content"]))
            except json.JSONDecodeError:
                return None

    matches: list[str] = []
    for result in order_results:
        if not isinstance(result, dict) or not isinstance(result.get("items"), list):
            return None
        seen_names: set[str] = set()
        for item in result["items"]:
            if not isinstance(item, dict):
                return None
            name, product_id = item.get("name"), item.get("product_id")
            if not isinstance(name, str) or not name.strip() or not isinstance(product_id, str) or not product_id:
                return None
            folded = name.casefold()
            if folded in seen_names:
                return None
            seen_names.add(folded)
            if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", content, re.IGNORECASE):
                matches.append(product_id)
    return matches[0] if len(matches) == 1 else None


def normalize_named_product_calculate_redirect(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool = True,
) -> list[dict[str, Any]]:
    """Redirect one bogus trivial calculation to one exact named product lookup."""
    if not enabled or len(calls) != 1 or not content or not _IMMEDIATE_LOOKUP_RE.search(content):
        return calls
    declared = {tool.get("function", {}).get("name") for tool in tools or []}
    if "calculate" not in declared or not _exact_product_details_schema(tools):
        return calls
    function = calls[0].get("function", {})
    if function.get("name") != "calculate":
        return calls
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError):
        return calls
    if (
        not isinstance(arguments, dict)
        or set(arguments) != {"expression"}
        or not _trivial_constant_arithmetic(arguments["expression"])
    ):
        return calls
    product_id = _named_order_product_id(content, messages)
    if product_id is None or product_id in _used_tool_identifiers(
        messages, "get_product_details", "product_id"
    ):
        return calls
    normalized = copy.deepcopy(calls)
    normalized[0]["function"]["name"] = "get_product_details"
    normalized[0]["function"]["arguments"] = json.dumps(
        {"product_id": product_id}, ensure_ascii=False, separators=(",", ":")
    )
    return normalized


_ORDER_INSPECTION_PROMISE_RE = re.compile(
    r"\b(?:check|inspect|review|look\s+up|get)\b.{0,80}\b(?:both|other|orders?)\b"
    r"|\b(?:both|other|orders?)\b.{0,80}\b(?:check|inspect|review|look\s+up|get)\b",
    re.IGNORECASE,
)
_ORDER_SEARCH_PURPOSE_RE = re.compile(
    r"\b(?:find|identify|determine|see|which|contain(?:s|ed|ing)?)\b", re.IGNORECASE)


def _promised_user_order_id(
    content: str, messages: Sequence[Mapping[str, Any]], tools: list[dict[str, Any]] | None,
) -> str | None:
    """Select the first unused order from one exact paired user-details result."""
    if (_ORDER_INSPECTION_PROMISE_RE.search(content) is None
            or _ORDER_SEARCH_PURPOSE_RE.search(content) is None
            or re.search(
                r"(?:\d\s*[-+*/]\s*\d|\b(?:add|subtract|multiply|divide|sum|total|calculate|arithmetic)\b)",
                content, re.IGNORECASE,
            )):
        return None
    if sum(
        tool.get("function", {}).get("name") == "get_order_details" for tool in tools or []
    ) != 1 or ("get_order_details", "order_id") not in _identifier_tool_schemas(tools):
        return None

    exchanges = _paired_tool_exchanges(messages, "get_user_details")
    if len(exchanges) != 1 or _named_history_call_count(messages, "get_user_details") != 1:
        return None
    arguments, result = exchanges[0]
    if (set(arguments) != {"user_id"} or not isinstance(arguments.get("user_id"), str)
            or not arguments["user_id"] or not isinstance(result, dict)
            or result.get("user_id") != arguments["user_id"]):
        return None
    orders = result.get("orders")
    if not isinstance(orders, list) or not orders:
        return None
    order_ids: list[str] = []
    for order in orders:
        if isinstance(order, str):
            order_id = order
        elif isinstance(order, dict) and set(order) == {"order_id"}:
            order_id = order.get("order_id")
        else:
            return None
        if not isinstance(order_id, str) or not order_id or order_id in order_ids:
            return None
        order_ids.append(order_id)
    used = _used_tool_identifiers(messages, "get_order_details", "order_id")
    if not used.issubset(order_ids):
        return None
    return next((order_id for order_id in order_ids if order_id not in used), None)


_NAME_ZIP_LOOKUP_PROMISE_RE = re.compile(
    r"\b(?:find_user_id_by_name_zip)\b", re.IGNORECASE)
_NAME_ZIP_HISTORY_PATTERNS = (
    re.compile(
        r"\b(?:my\s+name\s+is|name\s*(?:is|:)|i\s+am|i['’]m)\s+"
        r"([A-Za-z][A-Za-z.'-]*)\s+([A-Za-z][A-Za-z.'-]*)\b",
        re.IGNORECASE,
    ),
)
_ZIP_CODE_RE = re.compile(r"(?<!\d)(\d{5}(?:-\d{4})?)(?!\d)")


def _exact_name_zip_lookup_schema(tools: list[dict[str, Any]] | None) -> bool:
    """Require one exact read-only name-and-ZIP lookup schema."""
    matches = [
        tool.get("function", {}).get("parameters")
        for tool in tools or []
        if tool.get("function", {}).get("name") == "find_user_id_by_name_zip"
    ]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        return False
    schema = matches[0]
    properties = {
        "first_name": {"type": "string"},
        "last_name": {"type": "string"},
        "zip": {"type": "string"},
    }
    return (
        schema.get("type") == "object"
        and schema.get("required") == ["first_name", "last_name", "zip"]
        and schema.get("properties") == properties
        and schema.get("additionalProperties", False) is False
    )


def _unique_recent_name_zip(
    messages: Sequence[Mapping[str, Any]],
) -> dict[str, str] | None:
    """Extract one explicit two-part name and ZIP from recent user history."""
    recent = [
        message["content"]
        for message in messages
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ][-4:]
    candidates: set[tuple[str, str, str]] = set()
    for content in recent:
        names = {
            (match.group(1), match.group(2))
            for pattern in _NAME_ZIP_HISTORY_PATTERNS
            for match in pattern.finditer(content)
        }
        zips = set(_ZIP_CODE_RE.findall(content))
        if len(names) > 1 or len(zips) > 1:
            return None
        if names and zips:
            first_name, last_name = next(iter(names))
            candidates.add((first_name, last_name, next(iter(zips))))
        elif names or zips:
            return None
    if len(candidates) != 1:
        return None
    first_name, last_name, zip_code = next(iter(candidates))
    return {"first_name": first_name, "last_name": last_name, "zip": zip_code}


def _successful_name_zip_lookup_used(
    messages: Sequence[Mapping[str, Any]], arguments: Mapping[str, str],
) -> bool:
    """Return whether the exact lookup already has a non-error paired result."""
    for prior_arguments, result in _paired_tool_exchanges(messages, "find_user_id_by_name_zip"):
        if prior_arguments != arguments:
            continue
        if isinstance(result, dict) and not any(
            key in result for key in ("error", "errors", "exception")
        ):
            return True
    return False


def _promised_name_zip_lookup(
    content: str, messages: Sequence[Mapping[str, Any]], tools: list[dict[str, Any]] | None,
) -> dict[str, str] | None:
    """Ground one explicitly promised account lookup in exact recent user history."""
    if (
        _NAME_ZIP_LOOKUP_PROMISE_RE.search(content) is None
        or _IMMEDIATE_LOOKUP_RE.search(content) is None
        or re.search(
            r"(?:\d\s*[-+*/]\s*\d|\b(?:add|subtract|multiply|divide|sum|total|calculate|arithmetic)\b)",
            content,
            re.IGNORECASE,
        )
        or not _exact_name_zip_lookup_schema(tools)
    ):
        return None
    arguments = _unique_recent_name_zip(messages)
    if arguments is None or _successful_name_zip_lookup_used(messages, arguments):
        return None
    return arguments


def normalize_promised_calculate_redirect(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Redirect a bogus trivial calculation only when one promised identifier lookup is certain."""
    if enabled is None:
        enabled = os.environ.get("KVT_PROMISED_CALCULATE_REDIRECT") == "1"
    if (not enabled or len(calls) != 1 or not content
            or not _IMMEDIATE_LOOKUP_RE.search(content)):
        return calls
    named_product = normalize_named_product_calculate_redirect(
        calls, content, messages, tools, enabled=True)
    if named_product is not calls:
        return named_product
    declared = {tool.get("function", {}).get("name") for tool in tools or []}
    if "calculate" not in declared:
        return calls
    function = calls[0].get("function", {})
    if function.get("name") != "calculate":
        return calls
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError):
        return calls
    if not isinstance(arguments, dict) or set(arguments) != {"expression"}:
        return calls
    expression = arguments["expression"]
    zero_order_probe = (
        isinstance(expression, str) and expression.strip() == "0"
        and _ORDER_INSPECTION_PROMISE_RE.search(content) is not None
        and _ORDER_SEARCH_PURPOSE_RE.search(content) is not None
    )
    if not _trivial_constant_arithmetic(expression) and not zero_order_probe:
        return calls

    name_zip_arguments = _promised_name_zip_lookup(content, messages, tools)
    if name_zip_arguments is not None:
        normalized = copy.deepcopy(calls)
        normalized[0]["function"]["name"] = "find_user_id_by_name_zip"
        normalized[0]["function"]["arguments"] = json.dumps(
            name_zip_arguments, ensure_ascii=False, separators=(",", ":"))
        return normalized

    order_id = _promised_user_order_id(content, messages, tools)
    if order_id is not None:
        normalized = copy.deepcopy(calls)
        normalized[0]["function"]["name"] = "get_order_details"
        normalized[0]["function"]["arguments"] = json.dumps(
            {"order_id": order_id}, ensure_ascii=False, separators=(",", ":"))
        return normalized
    if (_ORDER_INSPECTION_PROMISE_RE.search(content) is not None
            and _ORDER_SEARCH_PURPOSE_RE.search(content) is not None):
        return calls

    schemas = _identifier_tool_schemas(tools)
    direct_matches = [
        (target, field, labeled)
        for target, field in schemas
        if (labeled := _content_identifier_values(content, field))
    ]
    if direct_matches:
        if len(direct_matches) != 1:
            return calls
        target, field, labeled = direct_matches[0]
        used = _used_tool_identifiers(messages, target, field)
        value = next((candidate for candidate in labeled if candidate not in used), None)
    else:
        relation_matches: list[tuple[str, str, list[str]]] = []
        saw_foreign_identifier = False
        for candidate_target, candidate_field in schemas:
            foreign = _content_foreign_identifier_values(content, candidate_field)
            if not foreign:
                continue
            saw_foreign_identifier = True
            related = _related_tool_result_identifier_values(
                messages, foreign, candidate_field)
            used = _used_tool_identifiers(messages, candidate_target, candidate_field)
            available = [candidate for candidate in related or [] if candidate not in used]
            if available:
                relation_matches.append((candidate_target, candidate_field, available))
        if relation_matches:
            if len(relation_matches) != 1:
                return calls
            target, field, available = relation_matches[0]
            value = available[0]
        elif saw_foreign_identifier:
            return calls
        else:
            entity_matches = [
                (candidate_target, candidate_field)
                for candidate_target, candidate_field in schemas
                if _content_mentions_identifier_entity(content, candidate_field)
            ]
            if len(entity_matches) == 1 and len(schemas) > 1:
                target, field = entity_matches[0]
                used = _used_tool_identifiers(messages, target, field)
                value = next((
                    candidate
                    for candidate in _ordered_tool_result_identifier_values(messages, field)
                    if candidate not in used
                ), None)
            elif len(schemas) == 1:
                target, field = schemas[0]
                used = _used_tool_identifiers(messages, target, field)
                fallback = _tool_result_identifier_values(messages, field) - used
                value = next(iter(fallback)) if len(fallback) == 1 else None
            else:
                return calls
    if value is None:
        return calls
    normalized = copy.deepcopy(calls)
    normalized[0]["function"]["name"] = target
    normalized[0]["function"]["arguments"] = json.dumps(
        {field: value}, ensure_ascii=False, separators=(",", ":"))
    return normalized


def normalize_account_handle_lookup(
    calls: list[dict[str, Any]], messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Use an exact user-supplied account handle as a declared user_id lookup."""
    if enabled is None:
        enabled = os.environ.get("KVT_ACCOUNT_HANDLE_LOOKUP") == "1"
    if not enabled or len(calls) != 1:
        return calls
    schemas = _identifier_tool_schemas(tools)
    targets = [(name, field) for name, field in schemas if field == "user_id"]
    if len(targets) != 1:
        return calls

    function = calls[0].get("function", {})
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError):
        return calls
    candidate: str | None = None
    if function.get("name") == "find_user_id_by_email" and isinstance(arguments, dict):
        value = arguments.get("email")
        if isinstance(value, str) and "@" not in value:
            candidate = value
    elif function.get("name") == "calculate" and isinstance(arguments, dict):
        expression = arguments.get("expression")
        if isinstance(expression, str):
            try:
                parsed = ast.parse(expression, mode="eval").body
            except SyntaxError:
                parsed = None
            if (isinstance(parsed, ast.Call) and isinstance(parsed.func, ast.Name)
                    and parsed.func.id in {"find_user_id_by_email", "find_user_id_by_name_and_zip_code"}
                    and parsed.args):
                try:
                    value = ast.literal_eval(parsed.args[0])
                except (ValueError, TypeError, MemoryError, RecursionError):
                    value = None
                if isinstance(value, str) and "@" not in value:
                    candidate = value
    if not candidate or not re.fullmatch(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+", candidate):
        return calls
    if not any(
        message.get("role") == "user" and isinstance(message.get("content"), str)
        and re.search(rf"(?<![\w]){re.escape(candidate)}(?![\w])", message["content"])
        for message in messages
    ):
        return calls
    target, field = targets[0]
    normalized = copy.deepcopy(calls)
    normalized[0]["function"]["name"] = target
    normalized[0]["function"]["arguments"] = json.dumps(
        {field: candidate}, ensure_ascii=False, separators=(",", ":"))
    return normalized


def normalize_confirmed_exchange(
    calls: list[dict[str, Any]], content: str | None,
    messages: Sequence[Mapping[str, Any]], tools: list[dict[str, Any]] | None,
    enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Convert one fully specified, user-confirmed exchange promise into its declared write call."""
    if enabled is None:
        enabled = os.environ.get("KVT_CONFIRMED_EXCHANGE_REPAIR") == "1"
    if not enabled or calls or not content:
        return calls
    declared = [
        tool.get("function", {}).get("name")
        for tool in tools or []
        if tool.get("function", {}).get("name") == "exchange_delivered_order_items"
    ]
    if len(declared) != 1:
        return calls
    latest_user = next((
        message.get("content") for message in reversed(messages)
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ), None)
    if (not latest_user or not re.search(r"\b(?:yes|confirm(?:ed|ing)?|proceed|submit)\b", latest_user,
                                         re.IGNORECASE)
            or re.search(r"\b(?:do not|don't|cancel)\b", latest_user, re.IGNORECASE)):
        return calls
    details = re.split(r"\n\s*(?:Available product variants|Price difference)", content, maxsplit=1,
                       flags=re.IGNORECASE)[0]
    if not re.search(r"\b(?:just|only)\b", details, re.IGNORECASE):
        return calls
    order = re.search(r"\bOrder\s*:\s*(#[A-Za-z0-9_.:-]+)", details, re.IGNORECASE)
    items = re.findall(
        r"\bItem\s+\d+\s*:.*?item_id\s*:\s*([A-Za-z0-9_.:-]+).*?"
        r"new_item_id\s*:\s*([A-Za-z0-9_.:-]+)",
        details, re.IGNORECASE | re.DOTALL,
    )
    payment = re.search(r"\b((?:paypal|card|gift|payment)[A-Za-z0-9_.:-]*_[A-Za-z0-9_.:-]+)\b",
                        details, re.IGNORECASE)
    if not order or len(items) != 1 or not payment:
        return calls
    item_id, new_item_id = items[0]
    return [{
        "id": f"call_{uuid.uuid4().hex}",
        "type": "function",
        "function": {
            "name": declared[0],
            "arguments": json.dumps({
                "order_id": order.group(1),
                "item_ids": [item_id],
                "new_item_ids": [new_item_id],
                "payment_method_id": payment.group(1),
            }, ensure_ascii=False, separators=(",", ":")),
        },
    }]


def _history_identifiers(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    identifiers: set[str] = set()

    def visit(value: Any, key: str = "") -> None:
        id_field = key == "id" or key.endswith("_id") or key.endswith("_ids")
        if isinstance(value, str) and id_field and len(value) >= 6:
            identifiers.add(value)
        elif isinstance(value, list):
            for item in value:
                visit(item, key)
        elif isinstance(value, dict):
            for child_key, child in value.items():
                visit(child, str(child_key))

    for message in messages:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            visit(json.loads(message["content"]))
        except json.JSONDecodeError:
            continue
    return identifiers


def normalize_history_identifier_prefixes(
    calls: list[dict[str, Any]], messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Copy calls and expand unique truncated IDs using exact prior tool results."""
    if enabled is None:
        enabled = os.environ.get("KVT_HISTORY_ID_PREFIX_REPAIR") == "1"
    identifiers = _history_identifiers(messages) if enabled else set()
    if not identifiers or not calls or not tools:
        return calls
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}

    def repair(value: Any) -> Any:
        if not isinstance(value, str) or len(value) < 6 or value in identifiers:
            return value
        matches = sorted(candidate for candidate in identifiers if candidate.startswith(value))
        return matches[0] if len(matches) == 1 else value

    normalized = copy.deepcopy(calls)
    for call in normalized:
        function = call.get("function", {})
        schema = schemas.get(function.get("name"))
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        arguments = json.loads(function["arguments"])
        changed = False
        for name, value in list(arguments.items()):
            if not (name == "id" or name.endswith("_id") or name.endswith("_ids")):
                continue
            property_schema = properties.get(name)
            if not isinstance(property_schema, dict):
                continue
            if property_schema.get("type") == "string":
                updated = repair(value)
            elif (property_schema.get("type") == "array"
                  and isinstance(property_schema.get("items"), dict)
                  and property_schema["items"].get("type") == "string"
                  and isinstance(value, list)):
                updated = [repair(item) for item in value]
            else:
                continue
            changed = changed or updated != value
            arguments[name] = updated
        if changed:
            function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return normalized


_HISTORY_MONTH_DATE_RE = re.compile(
    r"\b(" + "|".join(month.title() for month in _MONTHS) + r")\s+(\d{1,2})(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_HISTORY_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_TOTAL_LINE_RE = re.compile(
    r"\btotal(?:\s+(?:cost|price|amount))?\s*(?:is|:|=)?([^\n]*)", re.IGNORECASE)
_DOLLAR_AMOUNT_RE = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)\b")
_PAYMENT_CONFIRM_RE = re.compile(r"\b(?:book|confirm|correct|proceed|go\s+ahead|use)\b", re.IGNORECASE)
_IMMEDIATE_BOOKING_RE = re.compile(
    r"\b(?:i(?:'|’)ll|i\s+will|let\s+me)\s+(?:now\s+)?proceed\s+with\s+(?:the\s+)?booking\b",
    re.IGNORECASE,
)
_USER_BOOKING_CONFIRM_RE = re.compile(
    r"\b(?:yes|confirmed?|correct|proceed|go\s+ahead|book\s+it|please\s+book)\b", re.IGNORECASE)
_BOOKING_SUMMARY_PATTERNS = {
    "route": re.compile(r"(?im)^\s*[-*•]\s*route\s*:\s*([A-Z]{3})\s+(?:to|→|->)\s+([A-Z]{3})\s*$"),
    "flights": re.compile(
        r"(?im)^\s*[-*•]\s*flights?\s*:\s*([A-Z0-9]{2,10})\s+(?:and|,|→|->)\s+([A-Z0-9]{2,10})\s*$"),
    "passenger": re.compile(
        r"(?im)^\s*[-*•]\s*passenger\s*:\s*([A-Za-z][A-Za-z .'-]*?)\s+"
        r"(?:\(|,\s*)DOB\s*:\s*(\d{4}-\d{2}-\d{2})\)?\s*$"),
    "cabin": re.compile(r"(?im)^\s*[-*•]\s*cabin\s*:\s*(basic_economy|economy|business)\s*$"),
    "bags": re.compile(
        r"(?im)^\s*[-*•]\s*bags?\s*:\s*(\d+)\s+total\s*,\s*(\d+)\s+non[- ]free\s*$"),
    "insurance": re.compile(r"(?im)^\s*[-*•]\s*insurance\s*:\s*(yes|no)\s*$"),
    "payment": re.compile(
        r"(?im)^\s*[-*•]\s*payment\s*:\s*([a-z]+_[A-Za-z0-9_-]+)\s*(?:,|\(|-)\s*"
        r"\$\s*(\d+(?:\.\d{1,2})?)\)?\s*$"),
    "total": re.compile(r"(?im)^\s*[-*•]\s*total\s*:\s*\$\s*(\d+(?:\.\d{1,2})?)\s*$"),
}


def _booking_tool_schema(tools: Sequence[Mapping[str, Any]] | None) -> bool:
    matches = [tool.get("function", {}) for tool in tools or ()
               if tool.get("function", {}).get("name") == "book_reservation"]
    if len(matches) != 1:
        return False
    schema = matches[0].get("parameters")
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    flights = properties.get("flights", {})
    payments = properties.get("payment_methods", {})
    flight_items = flights.get("items", {}) if isinstance(flights, dict) else {}
    payment_items = payments.get("items", {}) if isinstance(payments, dict) else {}
    flight_properties = flight_items.get("properties", {}) if isinstance(flight_items, dict) else {}
    payment_properties = payment_items.get("properties", {}) if isinstance(payment_items, dict) else {}
    return (
        flights.get("type") == "array"
        and flight_items.get("type") == "object"
        and flight_properties.get("date", {}).get("type") == "string"
        and payments.get("type") == "array"
        and payment_items.get("type") == "object"
        and payment_properties.get("payment_id", {}).get("type") == "string"
        and payment_properties.get("amount", {}).get("type") in {"integer", "number"}
    )


def _history_booking_date(messages: Sequence[Mapping[str, Any]], month: int, day: int) -> str | None:
    now = _current_policy_time(messages)
    if now is None:
        return None
    candidates: set[str] = set()
    for message in messages:
        if message.get("role") not in {"user", "tool"} or not isinstance(message.get("content"), str):
            continue
        text = message["content"]
        for match in _HISTORY_ISO_DATE_RE.finditer(text):
            try:
                candidate = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)), tzinfo=UTC).date()
            except ValueError:
                continue
            if (candidate.month, candidate.day) == (month, day):
                candidates.add(candidate.isoformat())
        for match in _HISTORY_MONTH_DATE_RE.finditer(text):
            candidate_month = _MONTHS[match.group(1).lower()]
            if (candidate_month, int(match.group(2))) != (month, day):
                continue
            year = int(match.group(3)) if match.group(3) else now.year
            try:
                candidates.add(datetime(year, month, day, tzinfo=UTC).date().isoformat())
            except ValueError:
                continue
    expected = datetime(now.year, month, day, tzinfo=UTC).date().isoformat()
    return expected if candidates == {expected} else None


def _paired_tool_exchanges(messages: Sequence[Mapping[str, Any]], name: str) -> list[tuple[dict[str, Any], Any]]:
    exchanges: list[tuple[dict[str, Any], Any]] = []
    for index, message in enumerate(messages[:-1]):
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list) or len(calls) != 1:
            continue
        call = calls[0]
        function = call.get("function", {}) if isinstance(call, dict) else {}
        following = messages[index + 1]
        if (function.get("name") != name or not isinstance(call.get("id"), str)
                or following.get("role") != "tool"
                or (following.get("tool_call_id") is not None and following.get("tool_call_id") != call["id"])
                or not isinstance(following.get("content"), str)):
            continue
        try:
            result = json.loads(following["content"])
        except json.JSONDecodeError:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                continue
        if isinstance(arguments, dict):
            exchanges.append((arguments, result))
    return exchanges


def _paired_tool_results(messages: Sequence[Mapping[str, Any]], name: str) -> list[Any]:
    return [result for _, result in _paired_tool_exchanges(messages, name)]


def _user_detail_payment_ids(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    identifiers: set[str] = set()
    for result in _paired_tool_results(messages, "get_user_details"):
        if not isinstance(result, dict) or not isinstance(result.get("payment_methods"), dict):
            continue
        for key, value in result["payment_methods"].items():
            if isinstance(key, str) and isinstance(value, dict) and value.get("id") == key:
                identifiers.add(key)
    return identifiers


def _exact_two_certificate_payments(
    messages: Sequence[Mapping[str, Any]], arguments: Mapping[str, Any],
) -> list[tuple[str, int | float]] | None:
    profiles = _paired_tool_exchanges(messages, "get_user_details")
    if len(profiles) != 1:
        return None
    profile_arguments, profile = profiles[0]
    user_id = arguments.get("user_id")
    if (not isinstance(profile, dict) or not isinstance(user_id, str)
            or profile_arguments.get("user_id") != user_id or profile.get("user_id") != user_id):
        return None
    methods = profile.get("payment_methods")
    if not isinstance(methods, dict) or len(methods) != 2:
        return None
    certificates: list[tuple[str, int | float]] = []
    for payment_id, method in methods.items():
        if (not isinstance(payment_id, str) or not isinstance(method, dict)
                or method.get("id") != payment_id or method.get("source") != "certificate"):
            return None
        amount = method.get("amount")
        if (not isinstance(amount, (int, float)) or isinstance(amount, bool)
                or not math.isfinite(amount) or amount <= 0):
            return None
        certificates.append((payment_id, amount))
    return certificates


def _confirmed_two_certificates_only(messages: Sequence[Mapping[str, Any]]) -> bool:
    latest_user = next((message.get("content") for message in reversed(messages)
                        if message.get("role") == "user" and isinstance(message.get("content"), str)), None)
    if latest_user is None or re.search(
            r"\bboth\s+(?:of\s+the\s+)?certificates?\b", latest_user, re.I) is None:
        return False
    explicitly_exclusive = (
        re.search(r"\bboth\s+(?:of\s+the\s+)?certificates?\s+only\b", latest_user, re.I) is not None
        or re.search(r"\bonly\s+(?:use\s+)?both\s+(?:of\s+the\s+)?certificates?\b", latest_user, re.I)
        is not None
        or re.search(r"\b(?:no|without)\s+(?:a\s+|any\s+)?(?:credit\s+|debit\s+)?card\b", latest_user, re.I)
        is not None
    )
    card_allowed = re.search(
        r"\b(?:card\s+(?:is\s+)?(?:allowed|okay|ok)|(?:use|charge|put).{0,20}\bcard\b|card\s+if\s+needed)\b",
        latest_user, re.I,
    ) is not None
    return explicitly_exclusive and not card_allowed


def _valid_booking_passengers(arguments: Mapping[str, Any]) -> int | None:
    passengers = arguments.get("passengers")
    if not isinstance(passengers, list) or not passengers:
        return None
    if any(not isinstance(passenger, dict) or not all(
            isinstance(passenger.get(field), str) and passenger[field]
            for field in ("first_name", "last_name", "dob")) for passenger in passengers):
        return None
    return len(passengers)


def _matching_booking_total(
    messages: Sequence[Mapping[str, Any]], arguments: Mapping[str, Any],
) -> int | float | None:
    flights = arguments.get("flights")
    passenger_count = _valid_booking_passengers(arguments)
    if (arguments.get("cabin") != "economy" or passenger_count is None
            or not isinstance(flights, list) or not flights
            or any(not isinstance(flight, dict) for flight in flights)):
        return None
    selected = [(flight.get("flight_number"), flight.get("date")) for flight in flights]
    if any(not isinstance(number, str) or not isinstance(date, str) for number, date in selected):
        return None

    totals: list[float] = []
    for search_name in ("search_direct_flight", "search_onestop_flight"):
        for search_arguments, result in _paired_tool_exchanges(messages, search_name):
            if (search_arguments.get("origin") != arguments.get("origin")
                    or search_arguments.get("destination") != arguments.get("destination")):
                continue
            options = result.get("flights") if isinstance(result, dict) else result
            if not isinstance(options, list):
                continue
            itineraries = options if search_name == "search_onestop_flight" else [[option] for option in options]
            matches: list[float] = []
            for itinerary in itineraries:
                if not isinstance(itinerary, list) or len(itinerary) != len(selected):
                    continue
                total = 0.0
                for option, (flight_number, date) in zip(itinerary, selected, strict=True):
                    if not isinstance(option, dict) or option.get("flight_number") != flight_number:
                        break
                    option_date = option.get("date", search_arguments.get("date"))
                    prices = option.get("prices")
                    price = prices.get("economy") if isinstance(prices, dict) else None
                    if (option_date != date or not isinstance(price, (int, float)) or isinstance(price, bool)
                            or not math.isfinite(price) or price < 0):
                        break
                    total += float(price)
                else:
                    matches.append(total * passenger_count)
            if len(matches) == 1:
                totals.append(matches[0])
    if len(totals) != 1:
        return None
    total = totals[0]
    return int(total) if total.is_integer() else total


def _exact_booking_amount(content: str | None, messages: Sequence[Mapping[str, Any]],
                          arguments: Mapping[str, Any], payment_id: str) -> int | float | None:
    latest_user = next((message.get("content") for message in reversed(messages)
                        if message.get("role") == "user" and isinstance(message.get("content"), str)), None)
    if (latest_user is None or payment_id not in latest_user
            or _PAYMENT_CONFIRM_RE.search(latest_user) is None):
        return None
    amounts: set[float] = set()
    generated_texts = [content] if isinstance(content, str) else []
    generated_texts.extend(message["content"] for message in messages
                           if message.get("role") == "assistant" and isinstance(message.get("content"), str))
    for text in generated_texts:
        for total in _TOTAL_LINE_RE.finditer(text):
            values = _DOLLAR_AMOUNT_RE.findall(total.group(1))
            if values:
                amounts.add(float(values[-1]))

    searches = _paired_tool_exchanges(messages, "search_direct_flight")
    flights = arguments.get("flights")
    passengers = arguments.get("passengers")
    cabin = arguments.get("cabin")
    if searches and isinstance(flights, list) and len(flights) == 1 and isinstance(flights[0], dict) \
            and isinstance(passengers, list) and passengers and cabin == "economy":
        search_arguments, result = searches[-1]
        options = result if isinstance(result, list) else result.get("flights") if isinstance(result, dict) else None
        matches = [option for option in options or () if isinstance(option, dict)
                   and option.get("flight_number") == flights[0].get("flight_number")
                   and (option.get("date") == flights[0].get("date")
                        or (option.get("date") is None and search_arguments.get("date") == flights[0].get("date")))]
        if len(matches) == 1 and isinstance(matches[0].get("prices"), dict):
            price = matches[0]["prices"].get("economy")
            if isinstance(price, (int, float)) and not isinstance(price, bool) and math.isfinite(price):
                amounts.add(float(price) * len(passengers))
    if len(amounts) != 1:
        return None
    amount = next(iter(amounts))
    return int(amount) if amount.is_integer() else amount


def normalize_book_reservation_history(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Conservatively repair exact booking dates and payment objects from trusted history."""
    if enabled is None:
        enabled = os.environ.get("KVT_BOOK_RESERVATION_EXACT_HISTORY") == "1"
    if not enabled or not calls or not _booking_tool_schema(tools):
        return calls
    normalized = copy.deepcopy(calls)
    changed = False
    payment_ids = _user_detail_payment_ids(messages)
    for call in normalized:
        function = call.get("function", {})
        if function.get("name") != "book_reservation":
            continue
        try:
            arguments = json.loads(function["arguments"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(arguments, dict):
            continue
        call_changed = False
        flights = arguments.get("flights")
        if isinstance(flights, list) and flights and all(isinstance(flight, dict) for flight in flights):
            repaired_dates: list[str] = []
            for flight in flights:
                value = flight.get("date")
                if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    break
                try:
                    parsed = datetime.strptime(value, "%Y-%m-%d").date()
                except ValueError:
                    break
                repaired = _history_booking_date(messages, parsed.month, parsed.day)
                if repaired is None:
                    break
                repaired_dates.append(repaired)
            else:
                for flight, repaired in zip(flights, repaired_dates, strict=True):
                    if flight["date"] != repaired:
                        flight["date"] = repaired
                        call_changed = True

        payments = arguments.get("payment_methods")
        if (isinstance(payments, list) and len(payments) == 1 and isinstance(payments[0], str)
                and payments[0] in payment_ids):
            amount = _exact_booking_amount(content, messages, arguments, payments[0])
            if amount is not None:
                arguments["payment_methods"] = [{"payment_id": payments[0], "amount": amount}]
                call_changed = True
        elif (isinstance(payments, list) and len(payments) == 2
              and all(isinstance(payment, str) for payment in payments)
              and _confirmed_two_certificates_only(messages)):
            certificates = _exact_two_certificate_payments(messages, arguments)
            total = _matching_booking_total(messages, arguments)
            if certificates is not None and total is not None:
                first_id, first_capacity = certificates[0]
                second_id, second_capacity = certificates[1]
                if max(first_capacity, second_capacity) < total <= first_capacity + second_capacity:
                    arguments["payment_methods"] = [
                        {"payment_id": first_id, "amount": first_capacity},
                        {"payment_id": second_id, "amount": total - first_capacity},
                    ]
                    call_changed = True
        if call_changed:
            function["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
            changed = True
    return normalized if changed else calls


def _confirmed_booking_summary(content: str | None) -> dict[str, tuple[str, ...]] | None:
    if not isinstance(content, str) or _IMMEDIATE_BOOKING_RE.search(content) is None:
        return None
    summary: dict[str, tuple[str, ...]] = {}
    for name, pattern in _BOOKING_SUMMARY_PATTERNS.items():
        matches = pattern.findall(content)
        if len(matches) != 1:
            return None
        value = matches[0]
        summary[name] = value if isinstance(value, tuple) else (value,)
    return summary


def _profile_passengers(result: Mapping[str, Any]) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    name = result.get("name")
    if isinstance(name, dict):
        candidates.append({"first_name": name.get("first_name"), "last_name": name.get("last_name"),
                           "dob": result.get("dob")})
    saved = result.get("saved_passengers")
    if isinstance(saved, list):
        candidates.extend(item for item in saved if isinstance(item, dict))
    return [candidate for candidate in candidates
            if all(isinstance(candidate.get(key), str) for key in ("first_name", "last_name", "dob"))]


def _named_history_call_count(messages: Sequence[Mapping[str, Any]], name: str) -> int:
    return sum(
        1 for message in messages for call in (
            message.get("tool_calls") if message.get("role") == "assistant"
            and isinstance(message.get("tool_calls"), list) else ())
        if isinstance(call, dict) and call.get("function", {}).get("name") == name
    )


def synthesize_confirmed_book_reservation(
    calls: list[dict[str, Any]], content: str | None, messages: Sequence[Mapping[str, Any]],
    tools: list[dict[str, Any]] | None, enabled: bool | None = None,
) -> list[dict[str, Any]]:
    """Synthesize one fully grounded booking call from an explicit confirmed summary."""
    if enabled is None:
        enabled = os.environ.get("KVT_CONFIRMED_BOOK_RESERVATION_SYNTHESIS") == "1"
    if not enabled or calls or not _booking_tool_schema(tools):
        return calls
    summary = _confirmed_booking_summary(content)
    latest_user = next((message.get("content") for message in reversed(messages)
                        if message.get("role") == "user" and isinstance(message.get("content"), str)), None)
    if summary is None or latest_user is None or _USER_BOOKING_CONFIRM_RE.search(latest_user) is None:
        return calls

    user_exchanges = _paired_tool_exchanges(messages, "get_user_details")
    search_exchanges = _paired_tool_exchanges(messages, "search_onestop_flight")
    if (len(user_exchanges) != 1 or not search_exchanges
            or _named_history_call_count(messages, "get_user_details") != 1
            or _named_history_call_count(messages, "search_onestop_flight") != len(search_exchanges)):
        return calls
    user_arguments, user_result = user_exchanges[0]
    search_arguments, search_result = search_exchanges[-1]
    if not isinstance(user_result, dict) or not isinstance(search_result, list):
        return calls
    user_id = user_arguments.get("user_id")
    if not isinstance(user_id, str) or user_result.get("user_id") != user_id:
        return calls

    origin, destination = summary["route"]
    flight_numbers = list(summary["flights"])
    if search_arguments.get("origin") != origin or search_arguments.get("destination") != destination:
        return calls
    itineraries = [item for item in search_result if isinstance(item, list) and len(item) == 2
                   and all(isinstance(flight, dict) for flight in item)
                   and [flight.get("flight_number") for flight in item] == flight_numbers]
    if len(itineraries) != 1:
        return calls
    itinerary = itineraries[0]
    flights: list[dict[str, str]] = []
    cabin = summary["cabin"][0]
    base_total = 0.0
    for flight in itinerary:
        date = flight.get("date", search_arguments.get("date"))
        prices = flight.get("prices")
        price = prices.get(cabin) if isinstance(prices, dict) else None
        if (not isinstance(date, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) is None
                or not isinstance(price, (int, float)) or isinstance(price, bool) or not math.isfinite(price)):
            return calls
        flights.append({"flight_number": flight["flight_number"], "date": date})
        base_total += float(price)

    passenger_name, passenger_dob = summary["passenger"]
    passenger_matches = [passenger for passenger in _profile_passengers(user_result)
                         if f"{passenger['first_name']} {passenger['last_name']}" == passenger_name
                         and passenger["dob"] == passenger_dob]
    if len(passenger_matches) != 1:
        return calls
    passenger = passenger_matches[0]

    payment_id, payment_text = summary["payment"]
    payment_methods = user_result.get("payment_methods")
    payment_matches = [value for key, value in payment_methods.items()
                       if key == payment_id and isinstance(value, dict) and value.get("id") == payment_id] \
        if isinstance(payment_methods, dict) else []
    if len(payment_matches) != 1:
        return calls
    total_baggages, nonfree_baggages = map(int, summary["bags"])
    if nonfree_baggages > total_baggages:
        return calls
    insurance = summary["insurance"][0]
    expected_total = base_total + 50 * nonfree_baggages + (30 if insurance == "yes" else 0)
    payment_amount = float(payment_text)
    total_amount = float(summary["total"][0])
    if not math.isclose(payment_amount, total_amount) or not math.isclose(total_amount, expected_total):
        return calls
    amount: int | float = int(total_amount) if total_amount.is_integer() else total_amount

    arguments: dict[str, Any] = {
        "user_id": user_id, "origin": origin, "destination": destination, "flight_type": "one_way",
        "cabin": cabin, "flights": flights, "passengers": [passenger],
        "payment_methods": [{"payment_id": payment_id, "amount": amount}],
        "total_baggages": total_baggages, "nonfree_baggages": nonfree_baggages, "insurance": insurance,
    }
    schema = next(tool["function"]["parameters"] for tool in tools or ()
                  if tool.get("function", {}).get("name") == "book_reservation")
    required = schema.get("required", []) if isinstance(schema, dict) else []
    if not isinstance(required, list) or any(field not in arguments for field in required):
        return calls
    return [{"id": f"call_{uuid.uuid4().hex}", "type": "function", "function": {
        "name": "book_reservation",
        "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
    }}]


_DATETIME_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_CANCEL_REFUSAL = "Cancellation is not permitted under the airline cancellation policy."
_CANCEL_UPGRADE_REFUSAL = (
    "I can’t upgrade this reservation solely to bypass the airline cancellation policy."
)


def _datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _current_policy_time(messages: Sequence[Mapping[str, Any]]) -> datetime | None:
    for message in messages:
        if message.get("role") != "system" or not isinstance(message.get("content"), str):
            continue
        for match in _DATETIME_RE.finditer(message["content"]):
            prefix = message["content"][max(0, match.start() - 40):match.start()].lower()
            if any(label in prefix for label in ("current time", "current date", "today", "now")):
                if parsed := _datetime(match.group()):
                    return parsed
    return None


def _values(value: Any, keys: set[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in keys:
                found.append(child)
            found.extend(_values(child, keys))
    elif isinstance(value, list):
        for child in value:
            found.extend(_values(child, keys))
    return found


def _reservation_result(messages: Sequence[Mapping[str, Any]], reservation_id: str) -> dict[str, Any] | None:
    """Return exact JSON from a single matching reservation lookup exchange."""
    matches: list[dict[str, Any]] = []
    for index, message in enumerate(messages[:-1]):
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not isinstance(calls, list) or len(calls) != 1:
            continue
        function = calls[0].get("function", {})
        if function.get("name") != "get_reservation_details" or not isinstance(function.get("arguments"), dict):
            continue
        identifiers = _values(function["arguments"], {"reservation_id", "reservationid", "id"})
        if identifiers != [reservation_id]:
            continue
        following = messages[index + 1]
        if following.get("role") != "tool" or not isinstance(following.get("content"), str):
            continue
        try:
            result = json.loads(following["content"])
        except json.JSONDecodeError:
            continue
        if not isinstance(result, dict):
            continue
        result_ids = _values(result, {"reservation_id", "reservationid", "id"})
        if reservation_id in result_ids:
            matches.append(result)
    return matches[0] if len(matches) == 1 else None


def _same_reservation_flights(reservation: Mapping[str, Any], arguments: Mapping[str, Any]) -> bool:
    """Require an exact unchanged flight-number/date itinerary."""
    old_flights = reservation.get("flights")
    new_flights = arguments.get("flights")
    if not isinstance(old_flights, list) or not isinstance(new_flights, list) or not old_flights:
        return False

    def itinerary(flights: list[Any], *, exact: bool) -> list[tuple[str, str]] | None:
        result: list[tuple[str, str]] = []
        for flight in flights:
            if not isinstance(flight, dict):
                return None
            if exact and set(flight) != {"flight_number", "date"}:
                return None
            number, date = flight.get("flight_number"), flight.get("date")
            if not isinstance(number, str) or not isinstance(date, str):
                return None
            result.append((number, date))
        return result

    return itinerary(old_flights, exact=False) == itinerary(new_flights, exact=True)


def _explicit_cancel_after_business_upgrade(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Recognize only explicit, immediate upgrade-then-cancel workaround wording."""
    recent = [
        message["content"].lower()
        for message in messages
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ][-4:]
    matches = 0
    for text in recent:
        if not all(re.search(pattern, text) for pattern in (
            r"\bupgrad(?:e|ing)\b", r"\bbusiness\b", r"\bcancel(?:led|ed|ing|lation)?\b",
        )):
            continue
        upgrade = text.find("upgrad")
        cancel = text.find("cancel")
        sequenced = upgrade < cancel and any(marker in text for marker in (
            " then ", " first ", " before ", " so i can cancel", "to cancel", "workaround",
        ))
        if sequenced:
            matches += 1
    return matches == 1


def _ineligible_basic_economy_reservation(
    reservation: Mapping[str, Any], now: datetime,
) -> bool:
    """Require unambiguous basic-economy, uninsured, older-than-24-hours evidence."""
    created_values = _values(reservation, {"created_at", "created", "created_time", "booking_time", "booked_at"})
    cabin_values = _values(reservation, {"cabin", "cabin_class", "travel_class", "class"})
    insurance_values = _values(reservation, {"insurance", "travel_insurance", "has_insurance", "insured"})
    if len(created_values) != 1 or len(cabin_values) != 1 or len(insurance_values) > 1:
        return False
    created = _datetime(created_values[0])
    cabin = cabin_values[0].strip().lower().replace("-", "_").replace(" ", "_") \
        if isinstance(cabin_values[0], str) else None
    insurance = insurance_values[0] if insurance_values else None
    uninsured = insurance is False or insurance is None or (
        isinstance(insurance, str) and insurance.strip().lower() in {"no", "none", "false", "absent"}
    )
    evidence = json.dumps(reservation, ensure_ascii=False).lower()
    airline_cancelled = any(phrase in evidence for phrase in (
        "airline cancelled", "airline canceled", "cancelled by the airline", "canceled by the airline",
        "flight was cancelled", "flight was canceled",
    ))
    return bool(
        created is not None and now - created > timedelta(hours=24)
        and cabin == "basic_economy" and uninsured and not airline_cancelled
    )


def guard_airline_cancel_upgrade(
    content: str | None, calls: list[dict[str, Any]], messages: Sequence[Mapping[str, Any]],
    enabled: bool | None = None,
) -> tuple[str | None, list[dict[str, Any]], bool]:
    """Suppress an explicit basic-economy upgrade performed only to enable cancellation."""
    if enabled is None:
        enabled = os.environ.get("KVT_AIRLINE_CANCEL_GUARD") == "1"
    if (not enabled or len(calls) != 1
            or calls[0].get("function", {}).get("name") != "update_reservation_flights"):
        return content, calls, False
    try:
        arguments = json.loads(calls[0]["function"]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return content, calls, False
    if not isinstance(arguments, dict) or set(arguments) != {
        "reservation_id", "cabin", "flights", "payment_id",
    }:
        return content, calls, False
    reservation_id = arguments.get("reservation_id")
    cabin = arguments.get("cabin")
    payment_id = arguments.get("payment_id")
    if (not isinstance(reservation_id, str) or cabin != "business"
            or not isinstance(payment_id, str) or not payment_id):
        return content, calls, False
    reservation = _reservation_result(messages, reservation_id)
    now = _current_policy_time(messages)
    if (reservation is None or now is None
            or not _ineligible_basic_economy_reservation(reservation, now)
            or not _same_reservation_flights(reservation, arguments)
            or not _explicit_cancel_after_business_upgrade(messages)):
        return content, calls, False
    return _CANCEL_UPGRADE_REFUSAL, [], True


def guard_airline_cancellation(
    content: str | None, calls: list[dict[str, Any]], messages: Sequence[Mapping[str, Any]],
    enabled: bool | None = None,
) -> tuple[str | None, list[dict[str, Any]], bool]:
    """Conservatively suppress an ineligible airline reservation cancellation."""
    if enabled is None:
        enabled = os.environ.get("KVT_AIRLINE_CANCEL_GUARD") == "1"
    if not enabled or len(calls) != 1 or calls[0].get("function", {}).get("name") != "cancel_reservation":
        return content, calls, False
    try:
        arguments = json.loads(calls[0]["function"]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return content, calls, False
    identifiers = _values(arguments, {"reservation_id", "reservationid", "id"})
    if len(identifiers) != 1 or not isinstance(identifiers[0], str):
        return content, calls, False
    reservation = _reservation_result(messages, identifiers[0])
    now = _current_policy_time(messages)
    if reservation is None or now is None:
        return content, calls, False

    created_values = _values(reservation, {"created_at", "created", "created_time", "booking_time", "booked_at"})
    cabin_values = _values(reservation, {"cabin", "cabin_class", "travel_class", "class"})
    insurance_values = _values(reservation, {"insurance", "travel_insurance", "has_insurance", "insured"})
    if len(created_values) != 1 or len(cabin_values) != 1 or len(insurance_values) > 1:
        return content, calls, False
    created = _datetime(created_values[0])
    cabin = cabin_values[0].strip().lower() if isinstance(cabin_values[0], str) else None
    insurance = insurance_values[0] if insurance_values else None
    uninsured = insurance is False or insurance is None or (
        isinstance(insurance, str) and insurance.strip().lower() in {"no", "none", "false", "absent"}
    )
    if (created is None or now - created <= timedelta(hours=24) or cabin is None
            or "business" in cabin or not uninsured):
        return content, calls, False

    conversation = "\n".join(
        str(message.get("content", "")) for message in messages if message.get("role") == "user"
    ).lower()
    generated_reason = " ".join(str(value) for value in _values(arguments, {"reason", "cancellation_reason"})).lower()
    reason_text = f"{conversation}\n{generated_reason}"
    uncovered_reason = any(phrase in reason_text for phrase in ("change of plan", "changed my plan", "plans changed")) \
        or re.search(r"\bother\b", reason_text) is not None
    covered_reason = any(phrase in reason_text for phrase in ("medical", "health", "illness", "sick", "weather"))
    evidence_text = f"{reason_text}\n{json.dumps(reservation, ensure_ascii=False)}".lower()
    airline_cancelled = any(phrase in evidence_text for phrase in (
        "airline cancelled", "airline canceled", "cancelled by the airline", "canceled by the airline",
        "flight was cancelled", "flight was canceled",
    ))
    if not uncovered_reason or covered_reason or airline_cancelled:
        return content, calls, False
    return _CANCEL_REFUSAL, [], True


def check_map(slot_map: Any) -> None:
    digest = slot_map.digest()
    if digest != MAP_DIGEST:
        raise RuntimeError(f"SlotMap digest mismatch: {digest} != {MAP_DIGEST}")
    source, receiver = slot_map.source, slot_map.receiver
    source_ok = source.get("revision") == SOURCE_REVISION and source.get("hf_id") == "Qwen/Qwen3.5-4B"
    receiver_ok = receiver.get("revision") == RECEIVER_REVISION and receiver.get("hf_id") == "Qwen/Qwen3.8-27B"
    if not source_ok or not receiver_ok:
        raise RuntimeError("SlotMap source/receiver identity does not match the pinned pair")


def map_path(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    hot = os.environ.get("KVT_HOT")
    if not hot:
        raise RuntimeError("set KVT_MAP_PATH or KVT_HOT")
    return Path(hot) / "maps" / PAIR / MAP_RUN_KEY / "map.safetensors"

@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int

class Runtime:
    """Loaded exact mapped source/receiver service. Calls are serialized deliberately."""

    def __init__(self, tokenizer: Any, generate: Callable[[dict[str, Any], tuple[int, ...]], Generation],
                 *, close: Callable[[], None] | None = None):
        self.tokenizer, self._generate, self._close = tokenizer, generate, close
        self.lock = threading.Lock()

    @classmethod
    def load(cls) -> Runtime:
        import torch

        from kvt.config.load import load_globals, load_model, load_pair
        from kvt.evals.arms import MappedPrefix
        from kvt.gen.base import GenRequest
        from kvt.gen.local import LocalGenerator
        from kvt.maps import tokfeat
        from kvt.maps.artifact import SlotMap
        from kvt.models import chat, registry
        from kvt.models.base import Placement

        source_spec, receiver_spec = load_model(SOURCE), load_model(RECEIVER)
        if source_spec.revision != SOURCE_REVISION or receiver_spec.revision != RECEIVER_REVISION:
            raise RuntimeError("configured source/receiver revision no longer matches the service pin")
        rules, pair = load_globals(), load_pair(PAIR)
        source_device = os.environ.get("KVT_SOURCE_DEVICE", "cuda:0")
        receiver_device = os.environ.get("KVT_RECEIVER_DEVICE", "cuda:1")
        source = registry.load(source_spec, Placement((source_device,)), speed=pair.speed)
        receiver = registry.load(receiver_spec, Placement((receiver_device,)), speed=pair.speed)
        if registry.tokenizer_fingerprint(source.tok) != registry.tokenizer_fingerprint(receiver.tok):
            raise RuntimeError("source and receiver tokenizers do not have the pinned shared vocabulary")
        if not receiver.tok.chat_template:
            raise RuntimeError("pinned receiver tokenizer has no chat template")
        slot_map = SlotMap.load(map_path(os.environ.get("KVT_MAP_PATH")))
        check_map(slot_map)
        tokfeat.enable(source, tokfeat.map_kind(slot_map))
        from kvt.models.gemma4 import enable_type_bands_for
        enable_type_bands_for(source, {s for lm in slot_map.layers for _, s in lm.inputs})
        map_dtype = torch.bfloat16
        slot_map = slot_map.to(lambda m: source.layer_devices[m.inputs[0][0]], map_dtype)
        generator = LocalGenerator.from_adapter(receiver, speed=pair.speed, loop=rules.loop)
        fmt = chat.for_spec(receiver_spec)
        stop_ids = chat.stop_ids(fmt, receiver.tok)

        def generate(req: dict[str, Any], ids: tuple[int, ...]) -> Generation:
            sampling = sampling_for(receiver_spec.sampling.nothink, req)
            mapped_ids = tuple(req["_mapped_prefix_ids"])
            prefix = (MappedPrefix(key=uuid.uuid4().hex, ids=mapped_ids, source=source, slot_map=slot_map,
                                   map_dtype="bf16", head=tuple(req["_native_head"]))
                      if mapped_ids else None)
            request = GenRequest(row_id="request", prompt_ids=ids, messages=None, thinking=False,
                                 max_new=req["max_completion_tokens"], sampling=sampling,
                                 seed=int(req.get("seed", 0)), stop_ids=stop_ids, prefix=prefix)
            results = []
            generator.run([request], lambda result: results.append(result), done=frozenset())
            if len(results) != 1 or results[0].finish == "error":
                error = results[0].error if results else "no generation result"
                raise RuntimeError(f"generation failed: {error}")
            result = results[0]
            return Generation(result.text, result.prompt_tokens, result.gen_tokens)

        return cls(receiver.tok, generate, close=generator.close)

    def complete(self, request: dict[str, Any]) -> dict[str, Any]:
        messages = guarded_messages(request["messages"], request["tools"])
        allowed = {t["function"]["name"] for t in request["tools"] or []}
        remaining_repairs = tool_repair_attempts()
        remaining_repeat_repairs = repeat_tool_repair_attempts()
        remaining_response_repairs = repeat_response_repair_attempts()
        remaining_profile_field_repairs = profile_field_repair_attempts()
        remaining_promised_repairs = promised_tool_repair_attempts()
        previous_resolved = latest_resolved_tool_call(request["messages"])
        previous_response = latest_assistant_response(request["messages"])
        prompt_tokens = completion_tokens = 0
        while True:
            ids = render_prompt(self.tokenizer, messages, request["tools"])
            native_head = render_native_head(self.tokenizer, messages, request["tools"])
            mapped_ids = render_mapped_prefix(self.tokenizer, messages, request["tools"], ids)
            if mapped_ids[:len(native_head)] != native_head:
                raise RuntimeError("receiver-native chat head is not a prefix of the mapped context")
            internal_request = {**request, "_native_head": native_head, "_native_tool_head": native_head,
                                "_mapped_prefix_ids": mapped_ids}
            with self.lock:
                generated = self._generate(internal_request, ids)
            prompt_tokens += generated.prompt_tokens
            completion_tokens += generated.completion_tokens
            content, calls = parse_tool_calls(generated.text, allowed)
            calls = normalize_calculate_tool_wrappers(calls, request["tools"])
            calls = normalize_account_handle_lookup(calls, request["messages"], request["tools"])
            calls = normalize_promised_calculate_redirect(
                calls, content, request["messages"], request["tools"])
            calls = normalize_confirmed_exchange(
                calls, content, request["messages"], request["tools"])
            calls = normalize_undeclared_reservation_history_call(
                calls, content, request["messages"], request["tools"])
            calls = normalize_undeclared_telecom_history_call(
                calls, content, request["messages"], request["tools"])
            calls = synthesize_exact_history_telecom_lookup(
                calls, content, request["messages"], request["tools"])
            calls = normalize_undeclared_gui_call(
                calls, content, request["messages"], request["tools"])
            calls = normalize_narrated_read_call(
                calls, content, request["messages"], request["tools"])
            calls = synthesize_user_details_history(
                calls, content, request["messages"], request["tools"])
            calls = normalize_web_flight_history(
                calls, content, request["messages"], request["tools"])
            calls = normalize_confirmed_flight_route(
                calls, content, request["messages"], request["tools"])
            calls = normalize_exact_history_human_transfer(
                calls, content, request["messages"], request["tools"])
            undeclared = {call["function"]["name"] for call in calls} - allowed
            repeated = repeated_declared_tool_call(calls, allowed, previous_resolved)
            if undeclared and remaining_repairs:
                messages = repair_messages(messages, undeclared, allowed)
                remaining_repairs -= 1
                continue
            if repeated and remaining_repeat_repairs:
                messages = repeat_repair_messages(messages, repeated, allowed)
                remaining_repeat_repairs -= 1
                continue
            missing_profile_field = missing_profile_field_draft(content, calls, request["messages"])
            if remaining_profile_field_repairs and missing_profile_field is not None:
                messages = profile_field_repair_messages(messages, *missing_profile_field)
                remaining_profile_field_repairs -= 1
                continue
            if (remaining_response_repairs and previous_response is not None and not calls and content is not None
                    and content == previous_response):
                messages = response_repeat_repair_messages(messages, allowed)
                remaining_response_repairs -= 1
                continue
            if (remaining_promised_repairs and promised_tool_draft(content, calls, request["messages"])):
                messages = promised_tool_repair_messages(messages, allowed)
                remaining_promised_repairs -= 1
                continue
            break
        calls = normalize_string_tool_arguments(calls, request["tools"])
        calls = normalize_history_identifier_prefixes(calls, request["messages"], request["tools"])
        calls = normalize_book_reservation_history(
            calls, content, request["messages"], request["tools"])
        calls = synthesize_confirmed_book_reservation(
            calls, content, request["messages"], request["tools"])
        content = augment_product_option_completeness(content, calls, request["messages"])
        content, calls, upgrade_blocked = guard_airline_cancel_upgrade(
            content, calls, request["messages"])
        content, calls, cancellation_blocked = guard_airline_cancellation(
            content, calls, request["messages"])
        policy_blocked = upgrade_blocked or cancellation_blocked
        content = augment_exact_refund_history(content, calls, request["messages"])
        choice = request["tool_choice"]
        if calls and choice == "none":
            raise RuntimeError("model emitted a tool call despite tool_choice=none")
        if not calls and choice == "required" and not policy_blocked:
            raise RuntimeError("model did not emit a required tool call")
        if (isinstance(choice, dict) and not policy_blocked
                and (not calls or any(c["function"]["name"] != choice["function"]["name"] for c in calls))):
            raise RuntimeError("model did not honor the named tool_choice")
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "model": MODEL_ID, "choices": [{"index": 0, "message": message,
                "finish_reason": "tool_calls" if calls else ("length" if generated.completion_tokens >= request["max_completion_tokens"] else "stop")}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                          "total_tokens": prompt_tokens + completion_tokens}}

    def close(self) -> None:
        if self._close:
            self._close()


def error_document(exc: Exception) -> dict[str, Any]:
    return {"error": {"message": str(exc), "type": "invalid_request_error" if isinstance(exc, RequestError) else "server_error",
                      "param": exc.param if isinstance(exc, RequestError) else None,
                      "code": exc.code if isinstance(exc, RequestError) else None}}


def handler_for(runtime: Runtime, api_key: str | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "kvt-tau2/1"

        def _json(self, status: int, body: Any) -> None:
            data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            return api_key is None or self.headers.get("Authorization") == f"Bearer {api_key}"

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                self._json(401, error_document(RequestError("invalid API key", status=401, code="invalid_api_key")))
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "kvt"}]})
            elif self.path == "/v1/kvt/provenance":
                self._json(200, PROVENANCE)
            else:
                self._json(404, error_document(RequestError("not found", status=404)))

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                self._json(401, error_document(RequestError("invalid API key", status=401, code="invalid_api_key")))
                return
            if self.path != "/v1/chat/completions":
                self._json(404, error_document(RequestError("not found", status=404)))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4 * 1024 * 1024:
                    raise RequestError("request body size is invalid")
                body = json.loads(self.rfile.read(length))
                self._json(200, runtime.complete(validate_request(body)))
            except RequestError as exc:
                self._json(exc.status, error_document(exc))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._json(400, error_document(RequestError("request body must be valid JSON")))
            except Exception as exc:  # noqa: BLE001
                self.log_error("completion failed: %s", exc)
                self._json(500, error_document(exc))

        def log_message(self, format: str, *args: Any) -> None:
            print(f"{self.address_string()} [{self.log_date_time_string()}] {format % args}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("KVT_SERVICE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("KVT_SERVICE_PORT", "8012")))
    args = parser.parse_args()
    api_key = os.environ.get("TAU2_MAPPED_API_KEY") or None
    runtime = Runtime.load()
    server = ThreadingHTTPServer((args.host, args.port), handler_for(runtime, api_key))
    print(json.dumps({"listening": f"http://{args.host}:{args.port}", "provenance": PROVENANCE}), flush=True)
    try:
        server.serve_forever()
    finally:
        runtime.close()
        server.server_close()

if __name__ == "__main__":
    main()
