"""FP8 -> bf16 at load (Mistral-Medium-3.5: per-tensor / block scales), streamed per safetensors shard, with the
weight key-prefix remap (``ModelSpec.weight_key_remap``). Owner: agent A (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

from torch import Tensor

_OWNER = "agent A: kvt/models/fp8_dequant.py"


def dequantize(weight: Tensor, scale: Tensor, *, block: tuple[int, int] | None) -> Tensor:
    """bf16 weight from an FP8 tensor and its scale (``block`` None = per-tensor scale)."""
    raise NotImplementedError(_OWNER)


def stream_state_dict(files: list[Path], remap: Mapping[str, str], skip: tuple[str, ...]) -> Iterator[tuple[str, Tensor]]:
    """(model key, bf16 tensor) per checkpoint tensor, dequantised, remapped, skipping ``skip`` prefixes."""
    raise NotImplementedError(_OWNER)
