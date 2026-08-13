# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportAttributeAccessIssue=false
"""Correctness controls for real-checkpoint KV-cache transfer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

ControlKind = Literal["positive", "layer", "head", "position", "rope_roundtrip"]


@dataclass(frozen=True, slots=True)
class BoundaryTokenProtocol:
    """Token split used when a mapped prefix cache is handed to the target."""

    prefix_token_ids: tuple[int, ...]
    boundary_token_id: int
    original_token_ids: tuple[int, ...]

    @property
    def prefix_length(self) -> int:
        return len(self.prefix_token_ids)


@dataclass(frozen=True, slots=True)
class ControlResult:
    """Pass/fail result with a scalar diagnostic."""

    kind: ControlKind
    passed: bool
    max_abs_error: float
    message: str


@dataclass(frozen=True, slots=True)
class ReinjectionControlReport:
    """Positive target-cache reinjection plus negative corruption controls."""

    positive: ControlResult
    negatives: tuple[ControlResult, ...]

    @property
    def passed(self) -> bool:
        return self.positive.passed and all(result.passed for result in self.negatives)


def split_boundary_token(input_ids: Sequence[int]) -> BoundaryTokenProtocol:
    """Map ``input_ids[:-1]`` and decode ``input_ids[-1]`` as the boundary token."""

    tokens = tuple(int(token) for token in input_ids)
    if len(tokens) < 2:
        raise ValueError("boundary-token protocol requires at least two tokens")
    return BoundaryTokenProtocol(
        prefix_token_ids=tokens[:-1],
        boundary_token_id=tokens[-1],
        original_token_ids=tokens,
    )


def validate_target_cache_reinjection(
    *,
    input_ids: Sequence[int],
    prefill: Callable[[tuple[int, ...]], tuple[Any, Any]],
    decode_boundary: Callable[[int, Any], Any],
    cache_roundtrip: Callable[[Any], Any] | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> ControlResult:
    """Positive control: saved target prefix cache must reproduce target prefill logits."""

    protocol = split_boundary_token(input_ids)
    full_logits, _full_cache = prefill(protocol.original_token_ids)
    _prefix_logits, prefix_cache = prefill(protocol.prefix_token_ids)
    cache = cache_roundtrip(prefix_cache) if cache_roundtrip is not None else prefix_cache
    boundary_logits = decode_boundary(protocol.boundary_token_id, cache)
    expected = _last_logits(full_logits)
    error = max_abs_error(boundary_logits, expected)
    return ControlResult(
        kind="positive",
        passed=logits_close(boundary_logits, expected, atol=atol, rtol=rtol),
        max_abs_error=error,
        message="target cache reinjection preserves boundary-token logits"
        if error <= atol + rtol * _max_abs(expected)
        else "target cache reinjection changed boundary-token logits",
    )


def run_cache_control_suite(
    *,
    input_ids: Sequence[int],
    prefill: Callable[[tuple[int, ...]], tuple[Any, Any]],
    decode_boundary: Callable[[int, Any], Any],
    cache_roundtrip: Callable[[Any], Any] | None = None,
    negative_controls: Sequence[Literal["layer", "head", "position"]] = (
        "layer",
        "head",
        "position",
    ),
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> ReinjectionControlReport:
    """Run the positive reinjection check and required negative controls."""

    protocol = split_boundary_token(input_ids)
    full_logits, _full_cache = prefill(protocol.original_token_ids)
    _prefix_logits, prefix_cache = prefill(protocol.prefix_token_ids)
    cache = cache_roundtrip(prefix_cache) if cache_roundtrip is not None else prefix_cache
    expected = _last_logits(full_logits)
    positive_logits = decode_boundary(protocol.boundary_token_id, cache)
    positive = ControlResult(
        kind="positive",
        passed=logits_close(positive_logits, expected, atol=atol, rtol=rtol),
        max_abs_error=max_abs_error(positive_logits, expected),
        message="target cache reinjection preserves boundary-token logits",
    )

    negative_results: list[ControlResult] = []
    for control in negative_controls:
        corrupted = corrupt_cache(cache, control)
        logits = decode_boundary(protocol.boundary_token_id, corrupted)
        close = logits_close(logits, expected, atol=atol, rtol=rtol)
        negative_results.append(
            ControlResult(
                kind=control,
                passed=not close,
                max_abs_error=max_abs_error(logits, expected),
                message=f"{control} negative control was detected"
                if not close
                else f"{control} negative control was not detected",
            )
        )
    return ReinjectionControlReport(positive=positive, negatives=tuple(negative_results))


def validate_rope_roundtrip(
    keys: Any,
    *,
    positions: Any,
    strip: Callable[[Any, Any], Any],
    apply: Callable[[Any, Any], Any],
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> ControlResult:
    """Check that RoPE strip and reapply return keys to the original frame."""

    restored = apply(strip(keys, positions), positions)
    error = max_abs_error(restored, keys)
    return ControlResult(
        kind="rope_roundtrip",
        passed=logits_close(restored, keys, atol=atol, rtol=rtol),
        max_abs_error=error,
        message="RoPE strip/apply round trip passed"
        if error <= atol + rtol * _max_abs(keys)
        else "RoPE strip/apply round trip failed",
    )


def corrupt_cache(cache: Any, control: Literal["layer", "head", "position"]) -> Any:
    """Return a cache with a deterministic layer/head/position permutation."""

    layers = list(cache)
    if control == "layer":
        if len(layers) < 2:
            raise ValueError("layer control requires at least two layers")
        layers[0], layers[-1] = layers[-1], layers[0]
        return _same_cache_type(cache, layers)
    if control not in {"head", "position"}:
        raise ValueError(f"unknown negative control: {control}")
    axis = 1 if control == "head" else 2
    return _same_cache_type(
        cache, [_map_layer(layer, lambda value: _roll_axis(value, axis=axis)) for layer in layers]
    )


def logits_close(actual: Any, expected: Any, *, atol: float, rtol: float) -> bool:
    """Backend-neutral allclose for NumPy and torch tensors."""

    if _is_torch_tensor(actual) or _is_torch_tensor(expected):
        import torch  # type: ignore

        return bool(
            torch.allclose(torch.as_tensor(actual), torch.as_tensor(expected), atol=atol, rtol=rtol)
        )
    return bool(np.allclose(np.asarray(actual), np.asarray(expected), atol=atol, rtol=rtol))


def max_abs_error(actual: Any, expected: Any) -> float:
    """Maximum absolute difference for NumPy or torch-like tensors."""

    if _is_torch_tensor(actual) or _is_torch_tensor(expected):
        import torch  # type: ignore

        diff = torch.as_tensor(actual) - torch.as_tensor(expected)
        return float(torch.max(torch.abs(diff)).item())
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def _last_logits(logits: Any) -> Any:
    array_shape = tuple(int(dim) for dim in logits.shape)
    if len(array_shape) == 1:
        return logits
    if len(array_shape) == 2:
        return logits[-1]
    if len(array_shape) == 3:
        return logits[:, -1, :]
    raise ValueError(f"unsupported logits rank: {array_shape}")


def _map_layer(layer: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(layer, tuple) and len(layer) >= 2:
        return (fn(layer[0]), fn(layer[1]), *layer[2:])
    if hasattr(layer, "keys") and hasattr(layer, "values"):
        return type(layer)(keys=fn(layer.keys), values=fn(layer.values))
    if hasattr(layer, "key") and hasattr(layer, "value"):
        return type(layer)(key=fn(layer.key), value=fn(layer.value))
    raise TypeError(f"unsupported cache layer type: {type(layer)!r}")


def _same_cache_type(original: Any, layers: list[Any]) -> Any:
    if isinstance(original, tuple):
        return tuple(layers)
    if isinstance(original, list):
        return layers
    return tuple(layers)


def _roll_axis(tensor: Any, *, axis: int) -> Any:
    if int(tensor.shape[axis]) < 2:
        raise ValueError(f"axis {axis} must have length at least two")
    if _is_torch_tensor(tensor):
        import torch  # type: ignore

        return torch.roll(tensor, shifts=1, dims=axis)
    return np.roll(np.asarray(tensor), shift=1, axis=axis)


def _max_abs(value: Any) -> float:
    if _is_torch_tensor(value):
        import torch  # type: ignore

        return float(torch.max(torch.abs(value)).item())
    return float(np.max(np.abs(np.asarray(value))))


def _is_torch_tensor(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch")
