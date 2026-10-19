"""Padded batches of examples (left padding, masks, positions; ``train/base.Batch``) and the batched source prefill;
batched = unbatched up to float noise. Generalises GLM ``doc_kl_many``. Owner: agent D (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Sequence

from kvt.data.base import Example
from kvt.train.base import Batch

_OWNER = "agent D: kvt/train/batching.py"


def make_batch(examples: Sequence[Example], *, pad_id: int) -> Batch:
    raise NotImplementedError(_OWNER)


def plan_batches(examples: Sequence[Example], *, max_batch: int, max_tokens: int) -> list[list[int]]:
    """Index groups for padded forwards (similar lengths together), deterministic."""
    raise NotImplementedError(_OWNER)
