"""Streaming paired per-doc slot capture with both models resident (no capture store): chunked prefill of a doc on
source and receiver, ``to_slots(stride)``, bf16 rounding, into the MomentAccumulator; checkpoint every
``SpeedConfig.moments_checkpoint_docs`` docs; rwridge's hot CaptureSet. Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Callable

from kvt.config.schema import SpeedConfig
from kvt.data.base import DocSet
from kvt.models.base import ModelAdapter, Routing
from kvt.stats.base import CaptureSet, FeatureGroup, Moments
from kvt.store.checkpoint import Checkpoint

_OWNER = "agent C: kvt/stats/capture.py"


def capture_moments(src: ModelAdapter, tgt: ModelAdapter, docs: DocSet, route: Routing,
                    groups: tuple[FeatureGroup, ...], *, stride: int, target_cov: bool, ckpt: Checkpoint,
                    speed: SpeedConfig, log: Callable[[str], None]) -> Moments:
    raise NotImplementedError(_OWNER)


def capture_set(src: ModelAdapter, tgt: ModelAdapter, docs: DocSet, *, stride: int, query_every: int, min_gap: int,
                sinks: int, speed: SpeedConfig, log: Callable[[str], None]) -> CaptureSet:
    raise NotImplementedError(_OWNER)
