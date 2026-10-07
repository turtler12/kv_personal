"""Lazy multi-GPU Qwen3 small-to-large KV-cache transfer runtime.

The public API intentionally mirrors the demo's four operations: ``prefill``,
``transfer``, ``decode``, and ``delete``.  Sessions are immutable snapshots;
decode always advances a deep clone so one prefix can fan out to many queries.
``transfer_ms`` is total transfer latency and includes the ``refresh_ms``
subtotal. ``decode_ms`` and ``first_token_ms`` include cache-clone preparation;
``prepare_ms`` reports that clone/synchronization subtotal.

Qwen3-Thinking is run in bounded short-answer mode by default.  Its decode
suffix begins with an explicit empty, closed ``<think>`` block.  Call
``decode(..., thinking=True)`` to let the checkpoint produce a reasoning block.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch


@contextmanager
def _trace_forward_lengths(model):
    """Observe actual receiver invocations, including calls inside mapper code."""
    lengths = []

    def observe(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise RuntimeError("Audited model forward must provide input_ids")
        lengths.append(int(ids.shape[-1]))

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        yield lengths
    finally:
        hook.remove()


@dataclass(frozen=True, slots=True)
class ModelSpec:
    alias: str
    model_id: str
    revision: str
    device: str
    thinking: bool = True
    label: str | None = None
    device_map: Mapping[str, str | int] | str | None = None


@dataclass(frozen=True, slots=True)
class CacheSession:
    id: str
    model: str
    input_ids: tuple[int, ...]
    pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    context_sha256: str
    token_sha256: str
    approximate: bool

    @property
    def context_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def cache_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for pair in self.pairs
            for tensor in pair
        )


@dataclass(slots=True)
class _Runtime:
    spec: ModelSpec
    tokenizer: Any
    model: Any
    device: torch.device
    dtype: torch.dtype
    devices: tuple[torch.device, ...] = ()
    layer_devices: tuple[torch.device, ...] = ()
    input_device: torch.device | None = None


@dataclass(slots=True)
class _MapperRuntime:
    source: str
    target: str
    path: Path
    artifact: Any
    packed: Any
    digest: str
    format: str = "unknown"
    metadata: Mapping[str, Any] | None = None


class TransferEngine:
    """Serve pinned Qwen cache handoffs across a configurable model registry.

    Construction is cheap unless ``eager=True``.  The first inference request
    loads all configured checkpoints.  The built-in sibling pair places
    Qwen3-8B on GPU 0 and splits Qwen3-32B layers evenly across GPUs 1 and 2.
    ``ONETRIANGLE_MODELS`` can replace that registry; learned cross-geometry
    edges are declared through ``ONETRIANGLE_MAPPER_PATHS``.
    """

    V4_MAPPER_SHA256 = "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"

    DEFAULT_SPECS = {
        "qwen3-8b": ModelSpec(
            "qwen3-8b",
            "Qwen/Qwen3-8B",
            "b968826d9c46dd6066d109eabc6255188de91218",
            "cuda:0",
            True,
            "Qwen3 8B · prefill",
        ),
        "qwen3-32b": ModelSpec(
            "qwen3-32b",
            "Qwen/Qwen3-32B",
            "9216db5781bf21249d130ec9da846c4624c16137",
            "cuda:1",
            True,
            "Qwen3 32B · decode",
            {
                "model.embed_tokens": 1,
                "model.rotary_emb": 1,
                **{f"model.layers.{index}": 1 for index in range(32)},
                **{f"model.layers.{index}": 2 for index in range(32, 64)},
                "model.norm": 2,
                "lm_head": 2,
            },
        ),
    }

    def __init__(
        self,
        *,
        specs: Mapping[str, ModelSpec] | None = None,
        dtype: str | torch.dtype | None = None,
        attention_implementation: str | None = None,
        local_files_only: bool | None = None,
        max_context_tokens: int | None = None,
        max_sessions: int | None = None,
        max_total_cache_bytes: int | None = None,
        eager: bool = False,
        runtimes: Mapping[str, _Runtime] | None = None,
        mapper_paths: Mapping[tuple[str, str] | str, str | Path] | None = None,
    ) -> None:
        self._specs = dict(specs or self._specs_from_environment())
        if len(self._specs) < 2:
            raise ValueError("specs must define at least two models")
        if any(alias != spec.alias for alias, spec in self._specs.items()):
            raise ValueError("each model spec alias must match its registry key")
        self._dtype = _resolve_dtype(
            dtype or os.getenv("ONETRIANGLE_DTYPE", "bfloat16")
        )
        self._attention = attention_implementation or os.getenv(
            "ONETRIANGLE_ATTENTION_IMPLEMENTATION", "sdpa"
        )
        if self._attention not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        self._local_files_only = (
            _env_bool("ONETRIANGLE_LOCAL_FILES_ONLY", True)
            if local_files_only is None
            else bool(local_files_only)
        )
        self._max_context_tokens = _positive_limit(
            "max_context_tokens",
            max_context_tokens,
            "ONETRIANGLE_MAX_CONTEXT_TOKENS",
            16384,
        )
        self._max_sessions = _positive_limit(
            "max_sessions", max_sessions, "ONETRIANGLE_MAX_SESSIONS", 32
        )
        self._max_total_cache_bytes = _positive_limit(
            "max_total_cache_bytes",
            max_total_cache_bytes,
            "ONETRIANGLE_MAX_CACHE_BYTES",
            16 * 1024**3,
        )
        self._runtimes: dict[str, _Runtime] = dict(runtimes or {})
        unknown = set(self._runtimes) - set(self._specs)
        if unknown:
            raise ValueError(f"unknown injected runtimes: {sorted(unknown)}")
        self._sessions: dict[str, CacheSession] = {}
        self._mapper_paths = self._normalise_mapper_paths(mapper_paths)
        self._mappers: dict[tuple[str, str], _MapperRuntime] = {}
        self._load_error: str | None = None
        self._telemetry: dict[str, dict[str, int]] = {
            alias: {
                "prefill_tokens": 0,
                "transfer_native_tokens": 0,
                "transfer_refresh_tokens": 0,
                "decode_forward_tokens": 0,
            }
            for alias in self._specs
        }
        self._lock = threading.RLock()
        if eager:
            self._ensure_loaded()

    def health(self) -> dict[str, Any]:
        """Return loader state without triggering checkpoint loading."""

        with self._lock:
            loaded = sorted(self._runtimes)
            ready = len(loaded) == len(self._specs) and self._load_error is None
            status = "ready" if ready else ("error" if self._load_error else "idle")
            return {
                "status": status,
                "ready": ready,
                "error": self._load_error,
                "loaded_models": loaded,
                "sessions": len(self._sessions),
                "cache_bytes": sum(
                    item.cache_bytes for item in self._sessions.values()
                ),
                "loaded_mappers": [
                    f"{source}->{target}" for source, target in self._mappers
                ],
                "telemetry": {
                    alias: dict(values) for alias, values in self._telemetry.items()
                },
            }

    @property
    def ready(self) -> bool:
        """Whether models and every configured chat mapper are fully loaded."""

        with self._lock:
            return (
                self._load_error is None
                and bool(self._mapper_paths)
                and len(self._runtimes) == len(self._specs)
                and set(self._mappers) == set(self._mapper_paths)
            )

    def prepare_chat(self) -> dict[str, Any]:
        """Eagerly load and validate all model and mapper artifacts for serving."""

        with self._lock:
            if not self._mapper_paths:
                raise RuntimeError("chat serving requires at least one configured mapper")
            try:
                self._ensure_loaded()
                for source, target in self._mapper_paths:
                    mapper = self._mapper(source, target)
                    if (source, target) == ("qwen3-8b", "qwen3-32b"):
                        expected = os.getenv(
                            "ONETRIANGLE_CHAT_MAPPER_SHA256", self.V4_MAPPER_SHA256
                        )
                        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                            raise ValueError("expected mapper SHA-256 must be 64 lowercase hex characters")
                        if mapper.digest != expected:
                            raise ValueError("chat mapper SHA-256 does not match the approved checkpoint")
            except Exception as error:
                self._load_error = f"{type(error).__name__}: {error}"
                raise
            if not self.ready:
                raise RuntimeError("chat runtime did not become ready")
            return self.health()

    def chat_completion(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate an OpenAI-style payload and return its formatted response."""

        chat = _sibling_module("onetriangle_chat", "chat.py")
        request = chat.validate_chat_request(payload, engine=self)
        return chat.format_chat_completion(self.generate_chat(request))

    def generate_chat(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Generate from one canonical, validated complete-chat request.

        Public mapped requests use the trained V4 context/query boundary.
        The target handles the query/assistant suffix and generated tokens.
        Native controls consume the identical wire IDs without source work.
        Raw requests without context retain the N-1 diagnostic used by tests;
        the public chat validator rejects that unsupported mapped contract.
        """

        if not isinstance(request, Mapping):
            raise TypeError("canonical chat request must be a mapping")
        model_alias = self._model_alias(request["model"])
        mode = str(request.get("mode", "mapped"))
        if mode == "onetriangle":
            mode = "mapped"
        if mode == "native":
            mode = "normal"
        if mode not in {"mapped", "normal"}:
            raise ValueError("mode must be 'mapped' or 'normal'")
        max_tokens = request.get("max_tokens", 128)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("max_tokens must be an integer")
        if not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be between 1 and 4096")
        sampling = _sampling_policy(
            request.get("temperature", 0.0),
            request.get("top_p", 1.0),
            request.get("top_k", 0),
            request.get("seed", 0),
        )

        with self._lock:
            request_started = time.perf_counter()
            self._ensure_loaded()
            target = self._runtimes[model_alias]
            if sampling["top_k"] > target.model.config.vocab_size:
                raise ValueError("top_k must not exceed the target vocabulary size")
            tokenize_started = time.perf_counter()
            context = request.get("context")
            if context is not None:
                if not isinstance(context, str) or not context.strip():
                    raise ValueError("context must be a non-empty string")
                messages = request["messages"]
                if len(messages) != 1 or messages[0]["role"] != "user":
                    raise ValueError("context requires exactly one user query")
                context_ids = _canonical_context_ids(target.tokenizer, context)
                suffix_ids, _ = _decode_suffix_ids(
                    target.tokenizer, messages[0]["content"],
                    thinking=False, close_thinking=True,
                )
                prompt_ids = context_ids + suffix_ids
                boundary_length = len(context_ids)
                prompt_profile = "v4_context_query"
                prefill_boundary = "context"
            else:
                prompt_ids = _chat_prompt_ids(target.tokenizer, request["messages"])
                boundary_length = len(prompt_ids) - 1
                prompt_profile = "canonical_chat"
                prefill_boundary = "last_token"
            tokenization_ms = (time.perf_counter() - tokenize_started) * 1000.0
            total_budget = len(prompt_ids) + max_tokens
            if total_budget > self._max_context_tokens:
                raise ValueError(
                    f"chat completion would use {total_budget} tokens, exceeding the "
                    f"{self._max_context_tokens}-token request budget"
                )
            self._reserve_bytes(_estimated_cache_bytes(target, total_budget))
            transfer = _sibling_module("onetriangle_kv_transfer", "kv_transfer.py")
            # decode.py imports kv_transfer by its ordinary module name.
            sys.modules.setdefault("kv_transfer", transfer)
            decoder = _sibling_module("onetriangle_decode", "decode.py")
            devices: list[torch.device] = list(_runtime_devices(target))
            mapper_info = None
            source_prefill_ms = 0.0
            map_ms = 0.0
            cache_prepare_ms = 0.0
            first_token_ms = 0.0
            started = time.perf_counter()
            with _trace_forward_lengths(target.model) as target_forwards:
                if mode == "normal" or len(prompt_ids) == 1:
                    prefix_pairs = None
                else:
                    edges = [edge for edge in self._mapper_paths if edge[1] == model_alias]
                    if len(edges) != 1:
                        raise ValueError(
                            f"mapped chat requires exactly one configured source edge for {model_alias}"
                        )
                    source_alias, _ = edges[0]
                    source = self._runtimes[source_alias]
                    self._reserve_bytes(
                        2 * _estimated_cache_bytes(source, boundary_length)
                        + 2 * _estimated_cache_bytes(target, total_budget)
                    )
                    devices.extend(_runtime_devices(source))
                    mapper = self._mapper(source_alias, model_alias)
                    _synchronize_runtime(source)
                    prefill_started = time.perf_counter()
                    source_pairs = transfer.prefill_prefix(source, prompt_ids[:boundary_length])
                    _synchronize_runtime(source)
                    source_prefill_ms = (time.perf_counter() - prefill_started) * 1000.0
                    self._record_forward(
                        source_alias, "prefill_tokens", boundary_length
                    )
                    _synchronize_runtime(target)
                    map_started = time.perf_counter()
                    prefix_pairs = transfer.map_prefix(mapper, source_pairs, target)
                    del source_pairs
                    self._assert_cache_geometry(prefix_pairs, target)
                    _synchronize_runtime(target)
                    map_ms = (time.perf_counter() - map_started) * 1000.0
                    mapper_info = {
                        "source": source_alias,
                        "target": model_alias,
                        "sha256": mapper.digest,
                        "format": mapper.format,
                    }

                if target_forwards:
                    raise RuntimeError(
                        "target was invoked during source prefill or cache mapping"
                    )
                _synchronize_runtime(target)
                target_started = time.perf_counter()
                cache_prepared_at = target_started

                def mark_prepared() -> None:
                    nonlocal cache_prepared_at, cache_prepare_ms
                    cache_prepared_at = time.perf_counter()
                    cache_prepare_ms = (cache_prepared_at - target_started) * 1000.0

                initial = decoder.initial_target_forward(
                    target,
                    prompt_ids,
                    prefix_pairs=prefix_pairs,
                    prefix_length=boundary_length if prefix_pairs is not None else None,
                    on_prepared=mark_prepared,
                )
                _synchronize_runtime(target)
                first_target_ms = (time.perf_counter() - cache_prepared_at) * 1000.0

                def mark_first_token() -> None:
                    nonlocal first_token_ms
                    first_token_ms = (time.perf_counter() - request_started) * 1000.0

                result = decoder.generate_from_output(
                    target,
                    initial,
                    prompt_length=len(prompt_ids),
                    max_tokens=max_tokens,
                    sampling=sampling,
                    select_token=_select_token,
                    eos_ids=_eos_ids(target),
                    on_first_token=mark_first_token,
                )
            _synchronize_all(devices)
            total_ms = (time.perf_counter() - started) * 1000.0
            request_ms = (time.perf_counter() - request_started) * 1000.0
            target_decode_ms = max(0.0, total_ms - source_prefill_ms - map_ms)
            after_first_token_ms = max(0.0, request_ms - first_token_ms)
            expected_first = len(prompt_ids) if mode == "normal" else len(prompt_ids) - boundary_length
            if not target_forwards or target_forwards[0] != expected_first:
                raise RuntimeError(
                    "target forward audit observed an invalid prompt boundary: "
                    f"{target_forwards}"
                )
            if any(length != 1 for length in target_forwards[1:]):
                raise RuntimeError(
                    "target executed more than one token after its prompt suffix: "
                    f"{target_forwards}"
                )
            self._record_forward(
                model_alias, "decode_forward_tokens", sum(target_forwards)
            )
            text = target.tokenizer.decode(
                list(result.visible_token_ids), skip_special_tokens=True
            )
            return {
                "model": model_alias,
                "mode": "onetriangle" if mode == "mapped" else "normal",
                "text": text,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(result.token_ids),
                "finish_reason": result.finish_reason,
                "token_ids": list(result.token_ids),
                "target_forward_lengths": list(target_forwards),
                "forward_audit": "model_forward_pre_hook",
                "sampling_policy": sampling,
                "mapper": mapper_info,
                "prompt_profile": prompt_profile,
                "prefill_boundary": prefill_boundary if mode == "mapped" else "native_full",
                "source_prefill_tokens": boundary_length if mode == "mapped" else 0,
                "mapped_prefix_tokens": boundary_length if mode == "mapped" else 0,
                "saved_target_prefill_tokens": boundary_length if mode == "mapped" else 0,
                "target_prompt_tokens": expected_first,
                "timing_ms": {
                    "tokenization": tokenization_ms,
                    "source_prefill": source_prefill_ms,
                    "map": map_ms,
                    "cache_prepare": cache_prepare_ms,
                    "first_target_forward": first_target_ms,
                    "first_token": first_token_ms,
                    "target_decode": target_decode_ms,
                    "after_first_token": after_first_token_ms,
                    "total": total_ms,
                    "request": request_ms,
                },
            }

    def models(self) -> dict[str, Any]:
        """Describe configured checkpoints without loading them."""

        with self._lock:
            return {
                "models": [
                    {
                        "id": alias,
                        "alias": alias,
                        "label": spec.label or alias,
                        "model_id": spec.model_id,
                        "revision": spec.revision,
                        "device": spec.device,
                        "device_map": spec.device_map,
                        "loaded": alias in self._runtimes,
                    }
                    for alias, spec in self._specs.items()
                ],
                "transfer_modes": ["direct", "refresh", "mapped", "native"],
                "mapped_edges": [
                    {
                        "source": source,
                        "target": target,
                        "loaded": (source, target) in self._mappers,
                    }
                    for source, target in self._mapper_paths
                ],
                "thinking_default": "closed_think_short_answer",
            }

    def prefill(self, model: str, context: str) -> dict[str, Any]:
        alias = self._model_alias(model)
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be a non-empty string")
        with self._lock:
            self._ensure_loaded()
            runtime = self._runtimes[alias]
            ids = _canonical_context_ids(runtime.tokenizer, context)
            self._validate_context_length(len(ids))
            self._reserve_bytes(_estimated_cache_bytes(runtime, len(ids)))
            _synchronize_runtime(runtime)
            started = time.perf_counter()
            with _trace_forward_lengths(runtime.model) as forwarded:
                pairs = self._run_prefill(runtime, ids, phase="prefill_tokens")
            _synchronize_runtime(runtime)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            session = CacheSession(
                id=str(uuid.uuid4()),
                model=alias,
                input_ids=tuple(ids),
                pairs=pairs,
                context_sha256=_context_hash(context),
                token_sha256=_token_hash(ids),
                approximate=False,
            )
            self._insert(session)
            return {
                "id": session.id,
                "model": alias,
                "context_tokens": session.context_tokens,
                "cache_bytes": session.cache_bytes,
                "prefill_ms": elapsed_ms,
                "forward_lengths": forwarded,
                "forward_audit": "model_forward_pre_hook",
                "context_sha256": session.context_sha256,
                "token_sha256": session.token_sha256,
            }

    def transfer(
        self,
        source: str,
        target: str,
        mode: str = "direct",
        refresh_tokens: int = 0,
    ) -> dict[str, Any]:
        alias = self._model_alias(target)
        if mode not in {"direct", "refresh", "mapped", "native"}:
            raise ValueError("mode must be 'direct', 'refresh', 'mapped', or 'native'")
        if (
            isinstance(refresh_tokens, bool)
            or not isinstance(refresh_tokens, int)
            or refresh_tokens < 0
        ):
            raise ValueError("refresh_tokens must be a non-negative integer")
        with self._lock:
            self._ensure_loaded()
            original = self._session(source)
            source_runtime = self._runtimes[original.model]
            target_runtime = self._runtimes[alias]
            self._assert_token_identity(original, target_runtime)
            if mode == "direct" and refresh_tokens:
                raise ValueError(
                    "refresh_tokens is only valid with mode='refresh' or 'mapped'"
                )
            if mode == "refresh":
                if refresh_tokens <= 0:
                    raise ValueError("mode='refresh' requires refresh_tokens > 0")
                if refresh_tokens >= original.context_tokens:
                    raise ValueError(
                        "refresh_tokens must be smaller than the cached context; "
                        "use mode='native' for a full target prefill"
                    )
            if mode == "native" and refresh_tokens:
                raise ValueError("refresh_tokens is not valid with mode='native'")
            if mode == "mapped" and refresh_tokens >= original.context_tokens:
                raise ValueError(
                    "mapped refresh_tokens must be smaller than the cached context"
                )

            predicted_bytes = _estimated_cache_bytes(
                target_runtime, original.context_tokens
            )
            if mode == "mapped":
                # Covers FP32 source-content capture, BF16 mapper prediction, and
                # the final target cache before temporary mapper tensors retire.
                self._reserve_bytes(2 * original.cache_bytes + 2 * predicted_bytes)
            else:
                self._reserve_bytes(predicted_bytes)
            devices = (
                *_runtime_devices(source_runtime),
                *_runtime_devices(target_runtime),
            )
            _synchronize_all(devices)
            started = time.perf_counter()
            refresh_ms = 0.0
            refreshed = 0
            mapper = None
            with _trace_forward_lengths(target_runtime.model) as forwarded:
                if mode == "native":
                    pairs = self._run_prefill(
                        target_runtime,
                        list(original.input_ids),
                        phase="transfer_native_tokens",
                    )
                    approximate = False
                    refreshed = original.context_tokens
                elif mode == "mapped":
                    mapper = self._mapper(original.model, alias)
                    keep = original.context_tokens - refresh_tokens
                    if mapper.format == "learned-cache-translator-v1":
                        mapper_input = _slice_pairs(original.pairs, keep)
                    else:
                        mapper_input = _copy_pairs(
                            original.pairs,
                            target_runtime.device,
                            target_runtime.dtype,
                            keep,
                        )
                    mapped_layers = mapper.packed.map(mapper_input)
                    mapped_pairs = _mapped_pairs(mapped_layers)
                    pairs = _place_pairs_for_runtime(
                        mapped_pairs,
                        target_runtime,
                    )
                    self._assert_cache_geometry(pairs, target_runtime)
                    approximate = True
                    if refresh_tokens:
                        _synchronize_runtime(target_runtime)
                        refresh_started = time.perf_counter()
                        tail = list(original.input_ids[keep:])
                        pairs = self._extend_cache(target_runtime, pairs, tail, keep)
                        _synchronize_runtime(target_runtime)
                        refresh_ms = (time.perf_counter() - refresh_started) * 1000.0
                        refreshed = len(tail)
                else:
                    keep = original.context_tokens - (
                        refresh_tokens if mode == "refresh" else 0
                    )
                    pairs = _copy_pairs_for_runtime(
                        original.pairs, target_runtime, keep
                    )
                    self._assert_cache_geometry(pairs, target_runtime)
                    approximate = original.approximate or original.model != alias
                    if mode == "refresh":
                        _synchronize_runtime(target_runtime)
                        refresh_started = time.perf_counter()
                        tail = list(original.input_ids[keep:])
                        pairs = self._extend_cache(target_runtime, pairs, tail, keep)
                        _synchronize_runtime(target_runtime)
                        refresh_ms = (time.perf_counter() - refresh_started) * 1000.0
                        refreshed = len(tail)
            _synchronize_all(devices)
            transfer_ms = (time.perf_counter() - started) * 1000.0
            session = CacheSession(
                id=str(uuid.uuid4()),
                model=alias,
                input_ids=original.input_ids,
                pairs=pairs,
                context_sha256=original.context_sha256,
                token_sha256=original.token_sha256,
                approximate=approximate,
            )
            self._insert(session)
            return {
                "id": session.id,
                "source_id": original.id,
                "source_model": original.model,
                "model": alias,
                "mode": mode,
                "transfer_ms": transfer_ms,
                "transfer_core_ms": max(0.0, transfer_ms - refresh_ms),
                "refresh_ms": refresh_ms,
                "refreshed_tokens": refreshed,
                "saved_prefill_tokens": 0
                if mode == "native"
                else original.context_tokens - refreshed,
                "context_tokens": session.context_tokens,
                "cache_bytes": session.cache_bytes,
                "token_sha256": session.token_sha256,
                "approximate": session.approximate,
                "target_prefill_tokens": sum(forwarded),
                "target_forward_lengths": forwarded,
                "forward_audit": "model_forward_pre_hook",
                "mapper": (
                    {
                        "path": str(mapper.path),
                        "sha256": mapper.digest,
                        "format": mapper.format,
                        "metadata": dict(mapper.metadata or {}),
                    }
                    if mapper is not None
                    else None
                ),
            }

    def decode(
        self,
        cache: str,
        query: str,
        max_new_tokens: int = 128,
        *,
        thinking: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError("max_new_tokens must be an integer")
        if not 1 <= max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be between 1 and 4096")
        if not isinstance(thinking, bool):
            raise ValueError("thinking must be a boolean")
        sampling = _sampling_policy(temperature, top_p, top_k, seed)
        with self._lock:
            self._ensure_loaded()
            session = self._session(cache)
            runtime = self._runtimes[session.model]
            suffix_ids, query_tokens = _decode_suffix_ids(
                runtime.tokenizer,
                query,
                thinking=thinking and runtime.spec.thinking,
                close_thinking=not thinking,
            )
            total_budget = session.context_tokens + len(suffix_ids) + max_new_tokens
            if total_budget > self._max_context_tokens:
                raise ValueError(
                    f"decode would use {total_budget} tokens, exceeding the "
                    f"{self._max_context_tokens}-token session budget"
                )
            _synchronize_runtime(runtime)
            started = time.perf_counter()
            prepare_started = started
            self._reserve_bytes(_estimated_cache_bytes(runtime, total_budget))
            cache_object = _dynamic_cache(
                tuple((key.clone(), value.clone()) for key, value in session.pairs)
            )
            input_device = _input_device(runtime)
            input_ids = torch.tensor(
                [suffix_ids], dtype=torch.long, device=input_device
            )
            eos_ids = _eos_ids(runtime)
            generated: list[int] = []
            _synchronize_runtime(runtime)
            prepare_ms = (time.perf_counter() - prepare_started) * 1000.0
            with (
                _trace_forward_lengths(runtime.model) as forwarded,
                torch.inference_mode(),
            ):
                outputs = runtime.model(
                    input_ids=input_ids,
                    past_key_values=cache_object,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self._record_forward(
                    runtime.spec.alias, "decode_forward_tokens", len(suffix_ids)
                )
                generator = None
                if sampling["mode"] == "sample":
                    generator = torch.Generator(device=outputs.logits.device)
                    generator.manual_seed(sampling["seed"])
                token = _select_token(outputs.logits[0, -1], sampling, generator)
                generated.append(token)
                _synchronize_runtime(runtime)
                first_ms = (time.perf_counter() - started) * 1000.0
                cache_object = outputs.past_key_values
                while len(generated) < max_new_tokens and token not in eos_ids:
                    step = torch.tensor(
                        [[token]], dtype=torch.long, device=input_device
                    )
                    outputs = runtime.model(
                        input_ids=step,
                        past_key_values=cache_object,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    self._record_forward(runtime.spec.alias, "decode_forward_tokens", 1)
                    token = _select_token(outputs.logits[0, -1], sampling, generator)
                    generated.append(token)
                    cache_object = outputs.past_key_values
            _synchronize_runtime(runtime)
            decode_ms = (time.perf_counter() - started) * 1000.0
            stopped = bool(generated and generated[-1] in eos_ids)
            visible_ids = generated[:-1] if stopped else generated
            text = runtime.tokenizer.decode(visible_ids, skip_special_tokens=True)
            return {
                "id": session.id,
                "model": session.model,
                "text": text,
                "generated_tokens": len(visible_ids),
                "generation_token_ids": generated,
                "decode_ms": decode_ms,
                "first_token_ms": first_ms,
                "prepare_ms": prepare_ms,
                "tokens_per_second": len(generated) / max(decode_ms / 1000.0, 1e-9),
                "finish_reason": "eos" if stopped else "length",
                "query_tokens": query_tokens,
                "suffix_token_ids": list(suffix_ids),
                "suffix_token_sha256": _token_hash(suffix_ids),
                "cache_tokens": session.context_tokens,
                "target_prefill_tokens": 0,
                "target_forward_tokens": sum(forwarded),
                "target_forward_lengths": forwarded,
                "forward_audit": "model_forward_pre_hook",
                "approximate": session.approximate,
                "thinking": thinking and runtime.spec.thinking,
                "sampling_policy": sampling,
            }

    def delete(self, cache: str) -> dict[str, Any]:
        with self._lock:
            session = self._session(cache)
            del self._sessions[session.id]
            return {"id": session.id, "deleted": True}

    def _ensure_loaded(self) -> None:
        if len(self._runtimes) == len(self._specs):
            return
        if self._load_error:
            raise RuntimeError(f"model loading previously failed: {self._load_error}")
        try:
            for alias, spec in self._specs.items():
                if alias not in self._runtimes:
                    self._runtimes[alias] = self._load_runtime(spec)
            self._validate_registry()
        except Exception as error:
            self._load_error = f"{type(error).__name__}: {error}"
            raise

    def _load_runtime(self, spec: ModelSpec) -> _Runtime:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(spec.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA is unavailable; cannot load {spec.alias} on {spec.device}"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            local_files_only=self._local_files_only,
            trust_remote_code=False,
        )
        model: Any = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            local_files_only=self._local_files_only,
            trust_remote_code=False,
            dtype=self._dtype,
            attn_implementation=self._attention,
            **({"device_map": spec.device_map} if spec.device_map is not None else {}),
        )
        if spec.device_map is None:
            model.to(device)
        model.eval()
        return _Runtime(spec, tokenizer, model, device, self._dtype)

    def _validate_registry(self) -> None:
        fingerprints = {
            alias: _tokenizer_fingerprint(runtime.tokenizer)
            for alias, runtime in self._runtimes.items()
        }
        if len(set(fingerprints.values())) != 1:
            raise ValueError(
                "configured models do not have identical token vocabularies: "
                f"{sorted(fingerprints)}"
            )

    def _mapper(self, source: str, target: str) -> _MapperRuntime:
        edge = (source, target)
        if edge in self._mappers:
            return self._mappers[edge]
        try:
            path = self._mapper_paths[edge]
        except KeyError:
            raise ValueError(
                f"no learned mapper is configured for {source}->{target}"
            ) from None
        target_runtime = self._runtimes[target]
        source_spec = self._specs[source]
        target_spec = self._specs[target]
        if path.suffix in {".pt", ".pth"}:
            LoadedMapper = _learned_mapper_class()

            loaded = LoadedMapper(
                path,
                self._runtimes[source].model,
                target_runtime.model,
                target_runtime.device,
                source_identity=(source_spec.model_id, source_spec.revision),
                target_identity=(target_spec.model_id, target_spec.revision),
                layer_chunk_size=8,
            )
            runtime = _MapperRuntime(
                source=source,
                target=target,
                path=path,
                artifact=loaded,
                packed=loaded,
                digest=loaded.digest,
                format="learned-cache-translator-v1",
                metadata=loaded.metadata,
            )
            self._mappers[edge] = runtime
            return runtime

        from research.router.research.real_kv_transfer.mapper import (
            load_mapper_artifact,
            pack_linear_mapper,
        )

        artifact = load_mapper_artifact(
            path, device=str(target_runtime.device), dtype=target_runtime.dtype
        )
        identity = (
            artifact.source_model_id == source_spec.model_id
            and artifact.source_revision == source_spec.revision
            and artifact.target_model_id == target_spec.model_id
            and artifact.target_revision == target_spec.revision
        )
        if not identity:
            raise ValueError(
                "mapper checkpoint identity does not match the configured edge"
            )
        packed = pack_linear_mapper(
            artifact, device=target_runtime.device, dtype=target_runtime.dtype
        )
        runtime = _MapperRuntime(
            source,
            target,
            path,
            artifact,
            packed,
            artifact.digest(),
            artifact.format_version,
            artifact.metadata,
        )
        self._mappers[edge] = runtime
        return runtime

    def _run_prefill(
        self,
        runtime: _Runtime,
        ids: Sequence[int],
        *,
        phase: str,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        input_ids = torch.tensor(
            [list(ids)], dtype=torch.long, device=_input_device(runtime)
        )
        with torch.inference_mode():
            outputs = runtime.model(
                input_ids=input_ids, use_cache=True, logits_to_keep=1
            )
        self._record_forward(runtime.spec.alias, phase, len(ids))
        return _cache_pairs(outputs.past_key_values)

    def _extend_cache(
        self,
        runtime: _Runtime,
        pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        ids: Sequence[int],
        past_length: int,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        cache = _dynamic_cache(pairs)
        input_device = _input_device(runtime)
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=input_device)
        cache_position = torch.arange(
            past_length, past_length + len(ids), dtype=torch.long, device=input_device
        )
        with torch.inference_mode():
            outputs = runtime.model(
                input_ids=input_ids,
                past_key_values=cache,
                cache_position=cache_position,
                use_cache=True,
                logits_to_keep=1,
            )
        self._record_forward(runtime.spec.alias, "transfer_refresh_tokens", len(ids))
        return _cache_pairs(outputs.past_key_values)

    def _assert_token_identity(self, session: CacheSession, target: _Runtime) -> None:
        # Decode the canonical wire tokens and re-encode on the target tokenizer.
        source_tokenizer = self._runtimes[session.model].tokenizer
        wire = source_tokenizer.decode(
            list(session.input_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        target_ids = target.tokenizer.encode(wire, add_special_tokens=False)
        if (
            _token_hash(session.input_ids) != session.token_sha256
            or _token_hash(target_ids) != session.token_sha256
            or list(session.input_ids) != list(target_ids)
        ):
            raise ValueError(
                "source and target produced different canonical context token IDs"
            )

    def _assert_cache_geometry(
        self,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        runtime: _Runtime,
    ) -> None:
        expected_layers = getattr(runtime.model.config, "num_hidden_layers", None)
        if expected_layers is not None and len(pairs) != int(expected_layers):
            raise ValueError(
                "transferred cache layer count does not match target model"
            )
        expected_heads = getattr(runtime.model.config, "num_key_value_heads", None)
        expected_dim = getattr(runtime.model.config, "head_dim", None)
        for key, value in pairs:
            if key.ndim != 4 or value.shape != key.shape:
                raise ValueError("transferred cache contains invalid K/V tensor shapes")
            if expected_heads is not None and key.shape[1] != int(expected_heads):
                raise ValueError(
                    "transferred cache KV-head count does not match target model"
                )
            if expected_dim is not None and key.shape[-1] != int(expected_dim):
                raise ValueError(
                    "transferred cache head dimension does not match target model"
                )

    def _normalise_mapper_paths(
        self,
        explicit: Mapping[tuple[str, str] | str, str | Path] | None,
    ) -> dict[tuple[str, str], Path]:
        raw: Mapping[tuple[str, str] | str, str | Path]
        if explicit is not None:
            raw = explicit
        else:
            encoded = os.getenv("ONETRIANGLE_MAPPER_PATHS", "{}")
            try:
                decoded = json.loads(encoded)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "ONETRIANGLE_MAPPER_PATHS must be a JSON object"
                ) from error
            if not isinstance(decoded, dict):
                raise ValueError("ONETRIANGLE_MAPPER_PATHS must be a JSON object")
            raw = decoded
        result: dict[tuple[str, str], Path] = {}
        for edge, path in raw.items():
            if isinstance(edge, str):
                parts = edge.split("->")
                if len(parts) != 2:
                    raise ValueError("mapper path keys must use 'source->target'")
                source, target = parts
            else:
                source, target = edge
            if source not in self._specs or target not in self._specs:
                raise ValueError(
                    f"mapper edge references an unknown model: {source}->{target}"
                )
            result[(source, target)] = Path(path).expanduser().resolve()
        return result

    def _insert(self, session: CacheSession) -> None:
        if len(self._sessions) >= self._max_sessions:
            raise ValueError(
                f"session limit reached ({self._max_sessions}); delete a cache first"
            )
        resident = sum(item.cache_bytes for item in self._sessions.values())
        if resident + session.cache_bytes > self._max_total_cache_bytes:
            raise ValueError(
                "cache memory budget exceeded; delete caches or raise "
                "ONETRIANGLE_MAX_CACHE_BYTES"
            )
        self._sessions[session.id] = session

    def _reserve_bytes(self, requested: int) -> None:
        resident = sum(item.cache_bytes for item in self._sessions.values())
        if resident + requested > self._max_total_cache_bytes:
            raise ValueError(
                "cache memory budget would be exceeded before allocation; delete caches "
                "or raise ONETRIANGLE_MAX_CACHE_BYTES"
            )

    def _record_forward(self, alias: str, phase: str, tokens: int) -> None:
        self._telemetry[alias][phase] += int(tokens)

    def _session(self, cache: str) -> CacheSession:
        if not isinstance(cache, str) or not cache:
            raise ValueError("cache id must be a non-empty string")
        try:
            return self._sessions[cache]
        except KeyError:
            raise KeyError(f"unknown cache id: {cache}") from None

    def _model_alias(self, model: str) -> str:
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        if model not in self._specs:
            raise ValueError(
                f"unknown model {model!r}; choose one of {sorted(self._specs)}"
            )
        return model

    def _validate_context_length(self, length: int) -> None:
        if length > self._max_context_tokens:
            raise ValueError(
                f"context has {length} tokens, exceeding the "
                f"{self._max_context_tokens}-token session budget"
            )

    @classmethod
    def _specs_from_environment(cls) -> dict[str, ModelSpec]:
        encoded = os.getenv("ONETRIANGLE_MODELS")
        if encoded:
            try:
                decoded = json.loads(encoded)
            except json.JSONDecodeError as error:
                raise ValueError("ONETRIANGLE_MODELS must be a JSON object") from error
            if not isinstance(decoded, dict):
                raise ValueError("ONETRIANGLE_MODELS must be a JSON object")
            specs: dict[str, ModelSpec] = {}
            for alias, item in decoded.items():
                if not isinstance(alias, str) or not isinstance(item, dict):
                    raise ValueError("ONETRIANGLE_MODELS entries must be model objects")
                try:
                    device_map = item.get("device_map")
                    if device_map is not None and not isinstance(
                        device_map, (dict, str)
                    ):
                        raise ValueError(
                            f"ONETRIANGLE_MODELS model {alias!r} device_map must be an object or string"
                        )
                    specs[alias] = ModelSpec(
                        alias=alias,
                        model_id=str(item["model_id"]),
                        revision=str(item["revision"]),
                        device=str(item["device"]),
                        thinking=_json_bool(item.get("thinking", True), "thinking"),
                        label=str(item.get("label", alias)),
                        device_map=device_map,
                    )
                except KeyError as error:
                    raise ValueError(
                        f"ONETRIANGLE_MODELS model {alias!r} is missing {error.args[0]!r}"
                    ) from error
            return specs
        return dict(cls.DEFAULT_SPECS)


def _canonical_context_ids(tokenizer: Any, context: str) -> list[int]:
    # Deliberately leave the user turn open; decode adds the query, closes it,
    # and starts the assistant.  This bypasses checkpoint-specific templates.
    return list(
        tokenizer.encode(f"<|im_start|>user\n{context}", add_special_tokens=False)
    )


def _chat_prompt_ids(tokenizer: Any, messages: Any) -> list[int]:
    """Render one canonical non-thinking chat prompt exactly once."""

    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_template):
        raise ValueError("configured tokenizer does not provide a chat template")
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": None,
    }
    try:
        encoded = apply_template(messages, enable_thinking=False, **kwargs)
    except TypeError as error:
        if "enable_thinking" not in str(error):
            raise
        encoded = apply_template(messages, **kwargs)
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids")
        if isinstance(encoded, torch.Tensor):
            encoded = encoded.tolist()
    if (
        isinstance(encoded, list)
        and len(encoded) == 1
        and isinstance(encoded[0], list)
    ):
        encoded = encoded[0]
    if not isinstance(encoded, list) or not encoded:
        raise ValueError("chat template produced no prompt tokens")
    if any(isinstance(token, bool) or not isinstance(token, int) for token in encoded):
        raise ValueError("chat template returned invalid token IDs")
    return [int(token) for token in encoded]


def _sibling_module(module_name: str, filename: str) -> Any:
    module = sys.modules.get(module_name)
    if module is not None:
        return module
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _learned_mapper_class() -> Any:
    module_name = "onetriangle_learned_mapper"
    module = sys.modules.get(module_name)
    if module is None:
        path = Path(__file__).with_name("learned_mapper.py")
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load learned mapper module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module.LoadedMapper


def _decode_suffix_ids(
    tokenizer: Any,
    query: str,
    *,
    thinking: bool,
    close_thinking: bool,
) -> tuple[list[int], int]:
    query_wire = f"\n\n{query}"
    assistant = "<|im_end|>\n<|im_start|>assistant\n"
    if close_thinking:
        assistant += "<think>\n\n</think>\n\n"
    elif thinking:
        assistant += "<think>\n"
    suffix = tokenizer.encode(query_wire + assistant, add_special_tokens=False)
    query_tokens = len(tokenizer.encode(query, add_special_tokens=False))
    return list(suffix), query_tokens


def _cache_pairs(cache: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(cache, "to_legacy_cache"):
        raw = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        raw = tuple((layer.keys, layer.values) for layer in cache.layers)
    elif hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        raw = tuple(zip(cache.key_cache, cache.value_cache, strict=True))
    elif isinstance(cache, (tuple, list)):
        raw = cache
    else:
        raise TypeError(f"unsupported cache type: {type(cache).__name__}")
    pairs = tuple((key.detach(), value.detach()) for key, value in raw)
    if not pairs:
        raise ValueError("model returned an empty KV cache")
    return pairs


def _dynamic_cache(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> Any:
    from transformers import DynamicCache

    cache: Any = DynamicCache()
    if hasattr(cache, "layers"):
        from transformers.cache_utils import DynamicLayer

        layers = []
        for key, value in pairs:
            layer = DynamicLayer()
            layer.keys = key
            layer.values = value
            layer.dtype = key.dtype
            layer.device = key.device
            layer.is_initialized = True
            layers.append(layer)
        cache.layers = layers
        return cache
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        cache.key_cache = [key for key, _ in pairs]
        cache.value_cache = [value for _, value in pairs]
        return cache
    return cache.from_legacy_cache(tuple(pairs))


def _copy_pairs(
    pairs: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    length: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple(
        (
            key[..., :length, :].to(device=device, dtype=dtype).clone(),
            value[..., :length, :].to(device=device, dtype=dtype).clone(),
        )
        for key, value in pairs
    )


def _slice_pairs(
    pairs: Iterable[tuple[torch.Tensor, torch.Tensor]], length: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((key[..., :length, :], value[..., :length, :]) for key, value in pairs)


def _mapped_pairs(mapped: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    materialized = tuple(mapped)
    if not materialized:
        raise ValueError("mapper produced an empty cache")
    first = materialized[0]
    if isinstance(first, tuple) and len(first) == 2:
        return materialized
    if hasattr(first, "keys") and hasattr(first, "values"):
        return tuple((layer.keys, layer.values) for layer in materialized)
    raise TypeError("mapper returned an unsupported cache representation")


def _copy_pairs_for_runtime(
    pairs: Iterable[tuple[torch.Tensor, torch.Tensor]],
    runtime: _Runtime,
    length: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    layer_devices = _layer_devices(runtime)
    materialized = tuple(pairs)
    if len(materialized) != len(layer_devices):
        # Geometry validation will produce the public error after this cheap guard.
        if len(materialized) != int(
            getattr(runtime.model.config, "num_hidden_layers", -1)
        ):
            raise ValueError(
                "transferred cache layer count does not match target model"
            )
        layer_devices = tuple(runtime.device for _ in materialized)
    return tuple(
        (
            key[..., :length, :]
            .to(device=layer_devices[index], dtype=runtime.dtype)
            .clone(),
            value[..., :length, :]
            .to(device=layer_devices[index], dtype=runtime.dtype)
            .clone(),
        )
        for index, (key, value) in enumerate(materialized)
    )


def _place_pairs_for_runtime(
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]], runtime: _Runtime
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    layer_devices = _layer_devices(runtime)
    if len(pairs) != len(layer_devices):
        raise ValueError("mapped cache layer count does not match target model")
    return tuple(
        (
            key.to(device=layer_devices[index], dtype=runtime.dtype),
            value.to(device=layer_devices[index], dtype=runtime.dtype),
        )
        for index, (key, value) in enumerate(pairs)
    )


def _layer_devices(runtime: _Runtime) -> tuple[torch.device, ...]:
    if runtime.layer_devices:
        return runtime.layer_devices
    layers = getattr(getattr(runtime.model, "model", None), "layers", None)
    if layers is None:
        count = int(getattr(runtime.model.config, "num_hidden_layers", 0))
        runtime.layer_devices = tuple(runtime.device for _ in range(count))
        return runtime.layer_devices
    devices: list[torch.device] = []
    for layer in layers:
        parameter = next(layer.parameters(), None)
        devices.append(parameter.device if parameter is not None else runtime.device)
    runtime.layer_devices = tuple(devices)
    return runtime.layer_devices


def _input_device(runtime: _Runtime) -> torch.device:
    device = runtime.input_device
    if device is None:
        embedding = runtime.model.get_input_embeddings()
        parameter = next(embedding.parameters(), None)
        device = (
            parameter.device if parameter is not None else runtime.device
        )
        runtime.input_device = device
    return device


def _runtime_devices(runtime: _Runtime) -> tuple[torch.device, ...]:
    if not runtime.devices:
        devices = {_input_device(runtime), *_layer_devices(runtime)}
        output = runtime.model.get_output_embeddings()
        if output is not None:
            parameter = next(output.parameters(), None)
            if parameter is not None:
                devices.add(parameter.device)
        runtime.devices = tuple(sorted(devices, key=str))
    return runtime.devices


def _estimated_cache_bytes(runtime: _Runtime, tokens: int) -> int:
    config = runtime.model.config
    layers = int(getattr(config, "num_hidden_layers"))
    heads = int(getattr(config, "num_key_value_heads"))
    head_dim = int(getattr(config, "head_dim"))
    return 2 * layers * heads * head_dim * int(tokens) * runtime.dtype.itemsize


def _context_hash(context: str) -> str:
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def _token_hash(ids: Sequence[int]) -> str:
    encoded = json.dumps(list(ids), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    vocab = tokenizer.get_vocab()
    payload = json.dumps(
        sorted(vocab.items()), ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _eos_ids(runtime: _Runtime) -> set[int]:
    raw = getattr(runtime.tokenizer, "eos_token_id", None)
    if raw is None:
        raw = getattr(runtime.model.config, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(item) for item in raw}


def _sampling_policy(
    temperature: Any, top_p: Any, top_k: Any, seed: Any
) -> dict[str, Any]:
    for name, value in (("temperature", temperature), ("top_p", top_p)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    temperature = float(temperature)
    top_p = float(top_p)
    if not 0.0 <= temperature <= 100.0:
        raise ValueError("temperature must be between 0 and 100")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be greater than 0 and at most 1")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be a non-negative integer")
    if top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer between 0 and 2^63 - 1")
    if not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be an integer between 0 and 2^63 - 1")
    if temperature == 0.0:
        return {
            "mode": "greedy",
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "seed": None,
        }
    return {
        "mode": "sample",
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
    }


def _select_token(
    logits: torch.Tensor,
    sampling: Mapping[str, Any],
    generator: torch.Generator | None,
) -> int:
    if sampling["mode"] == "greedy":
        return int(logits.argmax(dim=-1).item())
    if generator is None:
        raise RuntimeError("sampling requires a per-request generator")
    scores = logits.float() / sampling["temperature"]
    top_k = sampling["top_k"]
    if top_k:
        if top_k > scores.shape[-1]:
            raise ValueError(
                f"top_k must not exceed the model vocabulary size ({scores.shape[-1]})"
            )
        values, indices = torch.topk(scores, top_k)
        filtered = torch.full_like(scores, -torch.inf)
        scores = filtered.scatter(0, indices, values)
    if sampling["top_p"] < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
        remove = cumulative > sampling["top_p"]
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        remove_original = torch.zeros_like(remove).scatter(0, sorted_indices, remove)
        scores = scores.masked_fill(remove_original, -torch.inf)
    probabilities = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _synchronize_all(devices: Iterable[torch.device]) -> None:
    seen: set[str] = set()
    for device in devices:
        if str(device) not in seen:
            _synchronize(device)
            seen.add(str(device))


def _synchronize_runtime(runtime: _Runtime) -> None:
    _synchronize_all(_runtime_devices(runtime))


def _resolve_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    aliases = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return aliases[value.lower()]
    except KeyError:
        raise ValueError(f"unsupported dtype: {value}") from None


def _positive_limit(
    name: str, explicit: int | None, environment: str, default: int
) -> int:
    raw: Any = (
        explicit if explicit is not None else os.getenv(environment, str(default))
    )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _json_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be a boolean")


__all__ = ["ModelSpec", "TransferEngine"]
