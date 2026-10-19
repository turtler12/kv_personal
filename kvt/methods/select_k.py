"""The CANONICAL k selection (CLAUDE rule 3): every candidate fitted; on the held-out select docs map the source's
RoPE-free cache of [0, L-2), the receiver decodes token L-2, NLL of token L-1; lowest mean NLL wins, ties -> higher
attention-output cosine (``o_proj_inputs``) -> lower mapping time -> smaller k. Resumable per (k, doc).
Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Mapping

from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context

_OWNER = "agent C: kvt/methods/select_k.py"


def select(candidates: Mapping[int, SlotMap], ctx: Stage1Context) -> tuple[int, Record]:
    """(chosen k, record with every candidate's k, digest, mean NLL, cosine, time and the decision)."""
    raise NotImplementedError(_OWNER)
