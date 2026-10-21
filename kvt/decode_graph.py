"""Optional reusable CUDA Graph target decoding for the serving path.

The module has no import-time dependency on torch or Transformers. Production callers
pass their already-loaded torch module and model, while tests can provide fake CUDA
operations around real CPU tensors.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Sequence

from .cache_adapter import to_legacy_cache

DEFAULT_BUCKET_CAPACITIES = (256, 512, 1024, 2048, 4096)

_LOG = logging.getLogger("kvt.decode_graph")


class DecodeGraphInvariantError(RuntimeError):
    """Raised when a captured runner can no longer be used safely."""


@dataclass(frozen=True, slots=True)
class GraphPreparation:
    allocation_ms: float = 0.0
    warmup_ms: float = 0.0
    capture_ms: float = 0.0
    validation_ms: float = 0.0
    captured_now: bool = False


class TorchCudaGraphOps:
    """Small injectable wrapper around the torch CUDA Graph APIs."""

    def __init__(self, torch: Any) -> None:
        self.torch = torch

    def supported(self, device: Any) -> bool:
        device_type = getattr(device, "type", str(device).split(":", 1)[0])
        cuda = getattr(self.torch, "cuda", None)
        return bool(
            device_type == "cuda"
            and cuda is not None
            and cuda.is_available()
            and hasattr(cuda, "CUDAGraph")
            and hasattr(cuda, "graph")
        )

    def synchronize(self, device: Any) -> None:
        self.torch.cuda.synchronize(device)

    def warmup(self, forward: Callable[[], Any], *, device: Any, iterations: int) -> Any:
        cuda = self.torch.cuda
        current = cuda.current_stream(device)
        stream = cuda.Stream(device=device)
        stream.wait_stream(current)
        output = None
        with cuda.stream(stream), self.torch.inference_mode():
            for _ in range(iterations):
                output = forward()
        current.wait_stream(stream)
        stream.synchronize()
        cuda.synchronize(device)
        return output

    def capture(self, forward: Callable[[], Any], *, device: Any) -> tuple[Any, Any]:
        cuda = self.torch.cuda
        cuda.synchronize(device)
        graph = cuda.CUDAGraph()
        with self.torch.inference_mode(), cuda.graph(graph):
            output = forward()
        cuda.synchronize(device)
        return graph, output

    @staticmethod
    def replay(graph: Any) -> None:
        graph.replay()


def select_capacity(
    prompt_tokens: int,
    max_tokens: int,
    capacities: Sequence[int] = DEFAULT_BUCKET_CAPACITIES,
) -> int | None:
    """Return the smallest fixed bucket that can hold the entire request."""

    if prompt_tokens < 1 or max_tokens < 1:
        raise ValueError("prompt_tokens and max_tokens must be positive")
    required = prompt_tokens + max_tokens
    for capacity in capacities:
        if capacity >= required:
            return int(capacity)
    return None


def _text_config(config: Any) -> Any:
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config(decoder=True) if callable(get_text_config) else config


def _target_geometry(config: Any) -> tuple[int, int | None, int | None]:
    text_config = _text_config(config)
    layers = int(getattr(text_config, "num_hidden_layers"))
    kv_heads = getattr(text_config, "num_key_value_heads", None)
    if kv_heads is not None:
        kv_heads = int(kv_heads)
    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(text_config, "hidden_size", None)
        attention_heads = getattr(text_config, "num_attention_heads", None)
        if hidden_size is not None and attention_heads is not None:
            head_dim = int(hidden_size) // int(attention_heads)
    elif head_dim is not None:
        head_dim = int(head_dim)
    return layers, kv_heads, head_dim


def validate_boundary_geometry(boundary_cache: object, config: Any) -> tuple[tuple[Any, Any], ...]:
    """Validate that a boundary cache has the exact target model geometry."""

    legacy = tuple(to_legacy_cache(boundary_cache))
    if not legacy:
        raise ValueError("cannot seed a StaticCache from an empty boundary cache")
    expected_layers, expected_kv_heads, expected_head_dim = _target_geometry(config)
    if len(legacy) != expected_layers:
        raise ValueError(
            f"boundary cache has {len(legacy)} layers, expected target geometry {expected_layers}"
        )

    prompt_tokens: int | None = None
    batch_size: int | None = None
    device = None
    dtype = None
    for layer_index, (keys, values) in enumerate(legacy):
        key_shape = tuple(int(size) for size in keys.shape)
        value_shape = tuple(int(size) for size in values.shape)
        if len(key_shape) != 4 or key_shape != value_shape:
            raise ValueError(f"boundary cache layer {layer_index} must have matching rank-4 K/V tensors")
        if prompt_tokens is None:
            batch_size = key_shape[0]
            prompt_tokens = key_shape[-2]
            device = keys.device
            dtype = keys.dtype
        if key_shape[0] != batch_size or key_shape[-2] != prompt_tokens:
            raise ValueError("boundary cache layers have inconsistent batch or sequence dimensions")
        if keys.device != device or values.device != device or keys.dtype != dtype or values.dtype != dtype:
            raise ValueError("boundary cache layers have inconsistent device or dtype")
        if expected_kv_heads is not None and key_shape[1] != expected_kv_heads:
            raise ValueError(
                f"boundary cache layer {layer_index} has {key_shape[1]} KV heads, "
                f"expected target geometry {expected_kv_heads}"
            )
        if expected_head_dim is not None and key_shape[-1] != expected_head_dim:
            raise ValueError(
                f"boundary cache layer {layer_index} has head dim {key_shape[-1]}, "
                f"expected target geometry {expected_head_dim}"
            )
    if batch_size != 1:
        raise ValueError(f"decode graphs require batch size 1, got {batch_size}")
    return legacy


def seed_static_cache(
    *,
    boundary_cache: object,
    config: Any,
    capacity: int,
    torch: Any,
    static_cache: Any | None = None,
    static_cache_factory: Callable[..., Any] | None = None,
) -> Any:
    """Create or refill a fixed-capacity StaticCache at absolute prefix positions."""

    legacy = validate_boundary_geometry(boundary_cache, config)
    prompt_tokens = int(legacy[0][0].shape[-2])
    if capacity < prompt_tokens:
        raise ValueError(
            f"StaticCache capacity {capacity} is smaller than the {prompt_tokens}-token boundary"
        )
    if static_cache is None:
        factory = static_cache_factory
        if factory is None:
            factory = getattr(import_module("transformers"), "StaticCache")
        static_cache = factory(config=config, max_cache_len=capacity)
    else:
        layers = getattr(static_cache, "layers", None)
        if not isinstance(layers, list) or any(
            int(getattr(layer, "max_cache_len", capacity)) != capacity for layer in layers
        ):
            raise ValueError("reusable StaticCache does not match the requested capacity")
        static_cache.reset()

    positions = torch.arange(
        prompt_tokens,
        dtype=torch.long,
        device=legacy[0][0].device,
    )
    for layer_index, (keys, values) in enumerate(legacy):
        static_cache.update(
            keys,
            values,
            layer_index,
            {"cache_position": positions},
        )
    return static_cache


def static_cache_pointers(cache: Any) -> tuple[tuple[int, int], ...]:
    """Return initialized K/V storage addresses for invariant checks."""

    pointers = []
    for layer in cache.layers:
        if not getattr(layer, "is_initialized", False):
            raise DecodeGraphInvariantError("StaticCache layer was not initialized")
        pointers.append((int(layer.keys.data_ptr()), int(layer.values.data_ptr())))
    return tuple(pointers)


class DecodeGraphBucketRunner:
    """One fixed-capacity graph, persistent cache, and stable buffer set."""

    def __init__(
        self,
        *,
        model: Any,
        torch: Any,
        device: Any,
        capacity: int,
        ops: Any,
        static_cache_factory: Callable[..., Any] | None = None,
        warmup_iterations: int = 3,
    ) -> None:
        self.model = model
        self.torch = torch
        self.device = device
        self.capacity = int(capacity)
        self.ops = ops
        self.static_cache_factory = static_cache_factory
        self.warmup_iterations = warmup_iterations
        self.cache: Any | None = None
        self.input_ids: Any | None = None
        self.cache_position: Any | None = None
        self.position_ids: Any | None = None
        self.selected_token: Any | None = None
        self.output_logits: Any | None = None
        self.graph: Any | None = None
        self._capture_output: Any | None = None
        self._addresses: dict[str, Any] | None = None
        self.capture_count = 0
        self.validation_replay_count = 0
        self.replay_count = 0
        self.allocation_ms = 0.0
        self.warmup_ms = 0.0
        self.capture_ms = 0.0
        self.validation_ms = 0.0

    def _seed(self, boundary_cache: object) -> None:
        self.cache = seed_static_cache(
            boundary_cache=boundary_cache,
            config=self.model.config,
            capacity=self.capacity,
            torch=self.torch,
            static_cache=self.cache,
            static_cache_factory=self.static_cache_factory,
        )

    def _model_forward(self, cache: Any, input_ids: Any, cache_position: Any, position_ids: Any) -> Any:
        return self.model(
            input_ids=input_ids,
            past_key_values=cache,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=True,
            logits_to_keep=1,
        )

    def _warmup(self, boundary_cache: object, prompt_tokens: int) -> Any:
        warm_cache = seed_static_cache(
            boundary_cache=boundary_cache,
            config=self.model.config,
            capacity=self.capacity,
            torch=self.torch,
            static_cache_factory=self.static_cache_factory,
        )
        warm_input = self.torch.zeros((1, 1), dtype=self.torch.long, device=self.device)
        warm_position = self.torch.full((1,), prompt_tokens, dtype=self.torch.long, device=self.device)
        warm_position_ids = warm_position.unsqueeze(0)
        return self.ops.warmup(
            lambda: self._model_forward(warm_cache, warm_input, warm_position, warm_position_ids),
            device=self.device,
            iterations=self.warmup_iterations,
        )

    def _snapshot_addresses(self) -> dict[str, Any]:
        cache = self.cache
        input_ids = self.input_ids
        cache_position = self.cache_position
        position_ids = self.position_ids
        selected_token = self.selected_token
        output_logits = self.output_logits
        if (
            cache is None
            or input_ids is None
            or cache_position is None
            or position_ids is None
            or selected_token is None
            or output_logits is None
        ):
            raise DecodeGraphInvariantError("decode graph buffers are incomplete")
        return {
            "cache": static_cache_pointers(cache),
            "input_ids": int(input_ids.data_ptr()),
            "cache_position": int(cache_position.data_ptr()),
            "position_ids": int(position_ids.data_ptr()),
            "selected_token": int(selected_token.data_ptr()),
            "output_logits": int(output_logits.data_ptr()),
        }

    def _assert_stable_addresses(self) -> None:
        current = self._snapshot_addresses()
        if self._addresses is None:
            self._addresses = current
        elif current != self._addresses:
            raise DecodeGraphInvariantError("captured decode graph storage addresses changed")

    def _captured_forward(self) -> Any:
        cache = self.cache
        input_ids = self.input_ids
        cache_position = self.cache_position
        position_ids = self.position_ids
        selected_token = self.selected_token
        output_logits = self.output_logits
        if (
            cache is None
            or input_ids is None
            or cache_position is None
            or position_ids is None
            or selected_token is None
            or output_logits is None
        ):
            raise DecodeGraphInvariantError("decode graph buffers are incomplete")
        output = self._model_forward(
            cache,
            input_ids,
            cache_position,
            position_ids,
        )
        output_logits.copy_(output.logits[:, -1, :])
        selected_token.copy_(self.torch.argmax(output_logits, dim=-1))
        return output

    def prepare(self, boundary_cache: object, *, prompt_tokens: int) -> GraphPreparation:
        if prompt_tokens >= self.capacity:
            raise ValueError("prompt leaves no decode slot in the selected graph bucket")
        if self.graph is not None:
            self._assert_stable_addresses()
            self._seed(boundary_cache)
            self._assert_stable_addresses()
            return GraphPreparation()

        warmup_started = time.perf_counter()
        warm_output = self._warmup(boundary_cache, prompt_tokens)
        self.warmup_ms = (time.perf_counter() - warmup_started) * 1000.0
        if warm_output is None or not hasattr(warm_output, "logits"):
            raise DecodeGraphInvariantError("warmup did not return logits")

        allocation_started = time.perf_counter()
        self._seed(boundary_cache)
        self.input_ids = self.torch.zeros((1, 1), dtype=self.torch.long, device=self.device)
        cache_position = self.torch.full(
            (1,), prompt_tokens, dtype=self.torch.long, device=self.device
        )
        self.cache_position = cache_position
        self.position_ids = cache_position.unsqueeze(0)
        self.selected_token = self.torch.empty((1,), dtype=self.torch.long, device=self.device)
        self.output_logits = self.torch.empty_like(warm_output.logits[:, -1, :])
        self.ops.synchronize(self.device)
        self.allocation_ms = (time.perf_counter() - allocation_started) * 1000.0
        self._addresses = self._snapshot_addresses()

        capture_started = time.perf_counter()
        self.graph, self._capture_output = self.ops.capture(
            self._captured_forward,
            device=self.device,
        )
        self.capture_ms = (time.perf_counter() - capture_started) * 1000.0
        self.capture_count += 1
        self._assert_stable_addresses()

        validation_started = time.perf_counter()
        expected_token = int(
            self.torch.argmax(warm_output.logits[:, -1, :], dim=-1).item()
        )
        self.ops.replay(self.graph)
        self.ops.synchronize(self.device)
        self.validation_replay_count += 1
        actual_token = int(self.selected_token.item())
        if actual_token != expected_token:
            raise DecodeGraphInvariantError(
                f"captured decode validation selected token {actual_token}, expected {expected_token}"
            )
        self._assert_stable_addresses()
        self.validation_ms = (time.perf_counter() - validation_started) * 1000.0

        # Capture and its validation replay execute one dummy token at the same slot.
        # Restore the exact mapped boundary before the first real decode forward.
        self._seed(boundary_cache)
        self._assert_stable_addresses()
        return GraphPreparation(
            allocation_ms=self.allocation_ms,
            warmup_ms=self.warmup_ms,
            capture_ms=self.capture_ms,
            validation_ms=self.validation_ms,
            captured_now=True,
        )

    def replay(self, token: int, position: int) -> Any:
        if self.graph is None:
            raise DecodeGraphInvariantError("decode graph was not captured")
        if not 0 <= position < self.capacity:
            raise DecodeGraphInvariantError(
                f"decode position {position} is outside bucket capacity {self.capacity}"
            )
        self._assert_stable_addresses()
        input_ids = self.input_ids
        cache_position = self.cache_position
        selected_token = self.selected_token
        if input_ids is None or cache_position is None or selected_token is None:
            raise DecodeGraphInvariantError("decode graph buffers are incomplete")
        input_ids.fill_(int(token))
        cache_position.fill_(int(position))
        self.ops.replay(self.graph)
        self.replay_count += 1
        self._assert_stable_addresses()
        return selected_token

    def synchronize(self) -> None:
        self.ops.synchronize(self.device)

    def health(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "capture_count": self.capture_count,
            "validation_replay_count": self.validation_replay_count,
            "replay_count": self.replay_count,
            "allocation_ms": round(self.allocation_ms, 3),
            "warmup_ms": round(self.warmup_ms, 3),
            "capture_ms": round(self.capture_ms, 3),
            "validation_ms": round(self.validation_ms, 3),
            "captured": self.graph is not None,
        }


class DecodeGraphSession:
    """Per-request sequencing guard around a persistent bucket runner."""

    def __init__(
        self,
        *,
        manager: DecodeGraphManager,
        runner: DecodeGraphBucketRunner,
        prompt_tokens: int,
        max_tokens: int,
        preparation: GraphPreparation,
    ) -> None:
        self.manager = manager
        self.runner = runner
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.preparation = preparation
        self.steps = 0

    @property
    def capacity(self) -> int:
        return self.runner.capacity

    def replay(self, token: int, position: int) -> Any:
        with self.manager._lock:
            expected = self.prompt_tokens + self.steps
            if position != expected:
                error = DecodeGraphInvariantError(
                    f"decode position {position} is not the expected absolute position {expected}"
                )
                self.manager.disable_runner(self.capacity, error)
                raise error
            if self.steps >= self.max_tokens - 1:
                error = DecodeGraphInvariantError("decode graph replay exceeds the request generation budget")
                self.manager.disable_runner(self.capacity, error)
                raise error
            try:
                selected = self.runner.replay(token, position)
            except Exception as exc:
                self.manager.disable_runner(self.capacity, exc)
                raise
            self.steps += 1
            return selected

    def synchronize(self) -> None:
        with self.manager._lock:
            self.runner.synchronize()


class DecodeGraphManager:
    """Lazily owns one persistent runner per measured-safe capacity bucket."""

    def __init__(
        self,
        *,
        model: Any,
        torch: Any,
        device: Any,
        enabled: bool = False,
        capacities: Sequence[int] = DEFAULT_BUCKET_CAPACITIES,
        ops: Any | None = None,
        static_cache_factory: Callable[..., Any] | None = None,
        runner_factory: Callable[..., DecodeGraphBucketRunner] = DecodeGraphBucketRunner,
    ) -> None:
        ordered = tuple(sorted({int(capacity) for capacity in capacities}))
        if not ordered or ordered[0] < 1:
            raise ValueError("decode graph capacities must be positive")
        self.model = model
        self.torch = torch
        self.device = device
        self.enabled = bool(enabled)
        self.capacities = ordered
        self.ops = TorchCudaGraphOps(torch) if ops is None else ops
        self.static_cache_factory = static_cache_factory
        self.runner_factory = runner_factory
        self.runners: dict[int, DecodeGraphBucketRunner] = {}
        self.failed_buckets: dict[int, str] = {}
        self.fallback_counts: Counter[str] = Counter()
        self.capture_failures = 0
        self.runtime_failures = 0
        self._lock = threading.RLock()

    def _fallback(self, reason: str) -> None:
        self.fallback_counts[reason] += 1

    def begin_request(
        self,
        boundary_cache: object,
        *,
        prompt_tokens: int,
        max_tokens: int,
        profiling: bool = False,
    ) -> DecodeGraphSession | None:
        """Prepare a whole-request graph backend or explicitly choose eager before decode."""

        with self._lock:
            return self._begin_request(
                boundary_cache,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                profiling=profiling,
            )

    def _begin_request(
        self,
        boundary_cache: object,
        *,
        prompt_tokens: int,
        max_tokens: int,
        profiling: bool,
    ) -> DecodeGraphSession | None:

        if not self.enabled:
            self._fallback("disabled")
            return None
        if profiling:
            self._fallback("instrumentation")
            return None
        if max_tokens <= 1:
            self._fallback("no_decode_step")
            return None
        if not self.ops.supported(self.device):
            self._fallback("unsupported_device")
            return None
        capacity = select_capacity(prompt_tokens, max_tokens, self.capacities)
        if capacity is None:
            self._fallback("bucket_overflow")
            return None
        if capacity in self.failed_buckets:
            self._fallback("bucket_disabled")
            return None

        runner = self.runners.get(capacity)
        if runner is None:
            runner = self.runner_factory(
                model=self.model,
                torch=self.torch,
                device=self.device,
                capacity=capacity,
                ops=self.ops,
                static_cache_factory=self.static_cache_factory,
            )
        try:
            preparation = runner.prepare(boundary_cache, prompt_tokens=prompt_tokens)
        except Exception as exc:
            self.capture_failures += 1
            self.failed_buckets[capacity] = f"{type(exc).__name__}: {exc}"
            self.runners.pop(capacity, None)
            self._fallback("capture_or_prepare_failure")
            _LOG.warning("decode graph bucket %d disabled before request: %s", capacity, exc)
            return None
        self.runners[capacity] = runner
        return DecodeGraphSession(
            manager=self,
            runner=runner,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            preparation=preparation,
        )

    def disable_runner(self, capacity: int, error: Exception) -> None:
        with self._lock:
            self.runtime_failures += 1
            self.failed_buckets[capacity] = f"{type(error).__name__}: {error}"
            self.runners.pop(capacity, None)
            _LOG.error("decode graph bucket %d disabled after runtime invariant failure: %s", capacity, error)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "eligible_capacities": list(self.capacities),
                "initialized_buckets": {
                    str(capacity): runner.health()
                    for capacity, runner in sorted(self.runners.items())
                },
                "failed_buckets": dict(sorted(self.failed_buckets.items())),
                "fallback_counts": dict(sorted(self.fallback_counts.items())),
                "capture_failures": self.capture_failures,
                "runtime_failures": self.runtime_failures,
            }
