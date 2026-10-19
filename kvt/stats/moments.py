"""MomentAccumulator (fp64, nu-free, checkpointable; weighted variant for rwridge) over feature groups, and the
stats safetensors format (SCHEMAS.md "Stats"). Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from kvt.models.base import CacheSpec, Routing, Slots
from kvt.stats.base import FeatureGroup, Moments

_OWNER = "agent C: kvt/stats/moments.py"


class MomentAccumulator:
    def __init__(self, groups: tuple[FeatureGroup, ...], route: Routing, tgt: CacheSpec, *, target_cov: bool,
                 device: torch.device) -> None:
        raise NotImplementedError(_OWNER)

    def add(self, src: Slots, tgt: Slots, weights: Mapping[str, Tensor] | None = None) -> None:
        """Accumulate one strided doc (bf16-rounded features, fp64 sums)."""
        raise NotImplementedError(_OWNER)

    def state(self) -> tuple[dict[str, Tensor], dict[str, object]]:
        raise NotImplementedError(_OWNER)

    def load_state(self, tensors: Mapping[str, Tensor], state: Mapping[str, object]) -> None:
        raise NotImplementedError(_OWNER)

    def result(self, *, docs_sha: str, stride: int, n_docs: int) -> Moments:
        raise NotImplementedError(_OWNER)


def save_moments(path: Path, m: Moments, *, stats_key: str, identities: Mapping[str, object]) -> None:
    raise NotImplementedError(_OWNER)


def load_moments(path: Path, device: str = "cpu") -> Moments:
    raise NotImplementedError(_OWNER)
