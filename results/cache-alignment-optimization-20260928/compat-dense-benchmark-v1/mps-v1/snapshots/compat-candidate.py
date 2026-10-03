"""Sparse-construction compatibility application using a bounded dense GEMM."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
from typing import Any, Callable

import torch
from torch import Tensor


MATRIX_BYTE_LIMIT = 8 * 1024 * 1024


def matrix_bytes(target_tokens: int, source_tokens: int, element_size: int) -> int:
    values = (target_tokens, source_tokens, element_size)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise ValueError("matrix dimensions and element size must be nonnegative integers")
    return target_tokens * source_tokens * element_size


def _plan_tensors(value: Any, seen: set[int] | None = None) -> list[tuple[str, Tensor]]:
    visited = set() if seen is None else seen
    identifier = id(value)
    if identifier in visited:
        return []
    visited.add(identifier)
    if isinstance(value, Tensor):
        return [("tensor", value)]
    items: list[tuple[str, Tensor]] = []
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            for suffix, tensor in _plan_tensors(getattr(value, field.name), visited):
                items.append((f"{field.name}.{suffix}", tensor))
    elif isinstance(value, dict):
        for key, child in value.items():
            for suffix, tensor in _plan_tensors(child, visited):
                items.append((f"{key}.{suffix}", tensor))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            for suffix, tensor in _plan_tensors(child, visited):
                items.append((f"{index}.{suffix}", tensor))
    return items


def sparse_plan_storage(plan: Any) -> dict[str, Any]:
    """Return exact unique underlying storage accounting for all plan tensors."""

    unique: dict[tuple[str, int, int], dict[str, Any]] = {}
    components = []
    for name, tensor in _plan_tensors(plan):
        storage = tensor.untyped_storage()
        size = int(storage.nbytes())
        key = (str(tensor.device), int(storage.data_ptr()), size)
        components.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "device": str(tensor.device),
                "storage_key": [*key],
                "storage_bytes": size,
            }
        )
        unique.setdefault(key, {"storage_key": [*key], "bytes": size})
    return {
        "sparse_plan_bytes": sum(item["bytes"] for item in unique.values()),
        "components": components,
        "unique_storages": list(unique.values()),
    }


def plan_digest(plan: Any) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(_plan_tensors(plan), key=lambda item: item[0]):
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(contiguous.dtype).encode())
        digest.update(json.dumps(list(contiguous.shape), separators=(",", ":")).encode())
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


@dataclass
class AlignmentRecorder:
    """Per-physical-row side channel; one alignment application is permitted."""

    constructor: str
    reducer: str
    preflight_digest: str
    calls: list[dict[str, Any]]
    _plan: Any | None
    _finalized: bool

    def __init__(self, constructor: str, reducer: str, preflight_digest: str) -> None:
        self.constructor = constructor
        self.reducer = reducer
        self.preflight_digest = preflight_digest
        self.calls = []
        self._plan = None
        self._finalized = False

    def record(self, matrix: Tensor, *, plan: Any | None) -> None:
        if self.calls:
            raise RuntimeError("alignment reducer was called more than once")
        if matrix.ndim != 2:
            raise ValueError("alignment matrix must be rank two")
        byte_count = matrix.numel() * matrix.element_size()
        if byte_count > MATRIX_BYTE_LIMIT:
            raise MemoryError("dense alignment matrix exceeds 8 MiB ceiling")
        self.calls.append(
            {
                "alignment_applied": True,
                "alignment_constructor": self.constructor,
                "alignment_reducer": self.reducer,
                "alignment_call_count": 1,
                "matrix_metadata": {
                    "target_tokens": int(matrix.shape[0]),
                    "source_tokens": int(matrix.shape[1]),
                    "shape": list(matrix.shape),
                    "dtype": str(matrix.dtype),
                    "element_size": matrix.element_size(),
                    "matrix_bytes": byte_count,
                    "sparse_plan_bytes": None,
                    "accounted_live_bytes": byte_count,
                    "matrix_byte_limit": MATRIX_BYTE_LIMIT,
                    "preflight_variant_digest": self.preflight_digest,
                    "plan_storage": None,
                    "runtime_plan_digest": None,
                },
            }
        )
        self._plan = plan

    def finalize(self) -> None:
        """Assemble storage/digest evidence after the synchronized timing boundary."""

        if len(self.calls) != 1 or self._finalized:
            raise RuntimeError("alignment evidence cannot be finalized")
        metadata = self.calls[0]["matrix_metadata"]
        if self._plan is not None:
            storage = sparse_plan_storage(self._plan)
            sparse_bytes = storage["sparse_plan_bytes"]
            metadata["sparse_plan_bytes"] = sparse_bytes
            metadata["accounted_live_bytes"] += sparse_bytes
            metadata["plan_storage"] = storage
            metadata["runtime_plan_digest"] = plan_digest(self._plan)
        self._plan = None
        self._finalized = True

    def row_metadata(self, *, applied: bool) -> dict[str, Any]:
        if not applied:
            if self.calls:
                raise RuntimeError("reference row unexpectedly applied alignment")
            return {
                "alignment_applied": False,
                "alignment_constructor": "none",
                "alignment_reducer": "none",
                "alignment_call_count": 0,
                "matrix_metadata": None,
            }
        if len(self.calls) != 1:
            raise RuntimeError("mapped row must apply alignment exactly once")
        if not self._finalized:
            raise RuntimeError("alignment evidence must be finalized after timing")
        return dict(self.calls[0])


def make_sparse_dense_reducer(recorder: AlignmentRecorder) -> Callable[[Tensor, Any], Tensor]:
    def apply(features: Tensor, plan: Any) -> Tensor:
        byte_count = matrix_bytes(
            int(plan.target_tokens), int(plan.source_tokens), int(plan.weight.element_size())
        )
        if byte_count > MATRIX_BYTE_LIMIT:
            raise MemoryError("dense alignment matrix exceeds 8 MiB ceiling")
        dense = plan.to_dense()
        recorder.record(dense, plan=plan)
        return torch.matmul(dense, features)

    return apply


class TorchMatmulProxy:
    """Module-local torch proxy that records only the frozen dense-plan matmul."""

    def __init__(self, real_torch: Any, recorder: AlignmentRecorder) -> None:
        self._real_torch = real_torch
        self._recorder = recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_torch, name)

    def matmul(self, left: Tensor, right: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        if left.ndim != 2 or right.ndim < 2 or left.shape[1] != right.shape[-2]:
            raise ValueError("unexpected dense alignment matmul geometry")
        byte_count = left.numel() * left.element_size()
        if byte_count > MATRIX_BYTE_LIMIT:
            raise MemoryError("dense alignment matrix exceeds 8 MiB ceiling")
        self._recorder.record(left, plan=None)
        return self._real_torch.matmul(left, right, *args, **kwargs)
