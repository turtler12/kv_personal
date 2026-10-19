"""Held-out NRMSE diagnostic per target slot: stride-1 re-prefill of each select doc on both models (resumable per
doc); also decides ``intercept="auto"``. Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from kvt.maps.artifact import SlotMap
from kvt.methods.base import Stage1Context

_OWNER = "agent C: kvt/methods/nrmse.py"


def heldout_nrmse(m: SlotMap, ctx: Stage1Context, *, tag: str) -> dict[str, float]:
    """slot -> NRMSE over the held-out docs (``tag`` names the resume unit, e.g. "intercept-fit")."""
    raise NotImplementedError(_OWNER)
