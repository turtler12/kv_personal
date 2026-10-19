"""Token-count cache on hot disk (dataset pin, rows, tokenizer digest) for deterministic doc selection.
Owner: agent G (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_OWNER = "agent G: kvt/data/tokcache.py"


class TokCache:
    def __init__(self, dataset_pin: str, tok: PreTrainedTokenizerBase) -> None:
        raise NotImplementedError(_OWNER)

    def counts(self, rows: Sequence[int], texts: Sequence[str]) -> list[int]:
        raise NotImplementedError(_OWNER)
