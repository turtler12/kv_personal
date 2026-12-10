"""Byte-exact source-projection reuse across separately pinned compact mappers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_protocol import require


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence(source_index, target_index):
    """Return proof from actual immutable weights; never modify capture identity."""
    loaded = []
    for index in map(Path, (source_index, target_index)):
        metadata = json.loads(index.read_text())
        weight = index.parent / "weights.pt"
        require(
            metadata["complete"] and file_sha(weight) == metadata["weights_sha256"],
            "projection checkpoint bytes changed",
        )
        tensor = torch.load(weight, weights_only=True, mmap=True, map_location="cpu")["projection"]
        require(
            tensor.ndim == 2 and tensor.numel() > 0 and bool(torch.isfinite(tensor).all()), "invalid compact projection"
        )
        loaded.append((index, weight, tensor))
    source, target = loaded
    a, b = source[2].contiguous(), target[2].contiguous()
    require(
        a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
        "compact source projections are not byte-identical",
    )
    return dict(
        format="inkling-compact-projection-equivalence-v1",
        source_index_sha256=file_sha(source[0]),
        source_weights_sha256=file_sha(source[1]),
        target_index_sha256=file_sha(target[0]),
        target_weights_sha256=file_sha(target[1]),
        projection_shape=list(a.shape),
        projection_dtype=str(a.dtype),
        projection_bytes_sha256=hashlib.sha256(a.view(torch.uint8).numpy().tobytes()).hexdigest(),
        exact_equal=True,
    )


def validate(source_index, target_index, receipt):
    require(
        receipt == evidence(source_index, target_index),
        "projection equivalence receipt differs from actual checkpoint bytes",
    )
    return receipt
