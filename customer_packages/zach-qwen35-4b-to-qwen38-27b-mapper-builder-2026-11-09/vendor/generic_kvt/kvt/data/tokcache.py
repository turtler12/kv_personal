"""Token-count cache for deterministic doc selection: ``_hot/tokcache/docs-<pin sha>-<tokenizer digest>.json``.

Keyed by ``"<row>:<text sha16>"`` so changed text is a new entry, never a stale count; counts are
``len(tok.encode(text.strip(), add_special_tokens=False))``. Grow-only, hot-only; affects speed, never results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import h16
from kvt.evals.benches.sources import tokenizer_digest
from kvt.store.atomic import read_text, write_text_atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["TokCache"]

FORMAT = "kvt-tokcache-v1"


class TokCache:
    """Token counts of one dataset pin's rows under one tokenizer; ``dataset_pin`` is any stable pin string."""

    def __init__(self, dataset_pin: str, tok: PreTrainedTokenizerBase) -> None:
        self.dataset_pin = dataset_pin
        self.digest = tokenizer_digest(tok)
        self.path: Path = paths.tokcache_dir() / f"docs-{h16(dataset_pin)}-{self.digest}.json"
        self._counts: dict[str, int] = {}
        if self.path.exists():
            rec = json.loads(read_text(self.path))
            if rec.get("format") != FORMAT or rec.get("pin") != dataset_pin or rec.get("tokenizer") != self.digest:
                raise ValueError(f"{self.path}: token cache of another pin / tokenizer ({rec.get('pin')!r})")
            self._counts = {str(k): int(v) for k, v in rec["counts"].items()}
        self._dirty = False

    @staticmethod
    def entry(row: int, text: str) -> str:
        return f"{row}:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"

    def get(self, row: int, text: str) -> int | None:
        """The cached count of ``text`` at ``row``, or None."""
        return self._counts.get(self.entry(row, text))

    def put(self, row: int, text: str, n: int) -> None:
        key = self.entry(row, text)
        if self._counts.get(key) != n:
            self._counts[key] = int(n)
            self._dirty = True

    def flush(self) -> None:
        """Write the cache if it gained entries (atomic)."""
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(self.path, json.dumps({"format": FORMAT, "pin": self.dataset_pin, "tokenizer": self.digest,
                                                 "counts": self._counts}, sort_keys=True))
        self._dirty = False
