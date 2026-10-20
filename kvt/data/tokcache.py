"""Token-count cache for deterministic doc selection: ``_hot/tokcache/docs-<pin sha>-<tokenizer digest>.json``.

Selection walks a dataset in canonical key order and keeps the docs that reach a length; counting (encoding) every
candidate again on each fit is the slow part for long docs, so counts are cached per (dataset pin, tokenizer content
digest) and keyed by ``"<row>:<text sha16>"``: a row whose text changed is a different entry, never a stale count.
Counts are ``len(tok.encode(text, add_special_tokens=False))`` of the text as selection normalises it (stripped).
The cache only ever grows; it is hot-only (never pushed) and changes no result, only speed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import h16
from kvt.evals.benches.sources import tokenizer_digest
from kvt.store.atomic import read_text, write_text_atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["TokCache", "count_tokens", "text_sha"]

FORMAT = "kvt-tokcache-v1"


def text_sha(text: str) -> str:
    """sha256 (16 hex) of the UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def count_tokens(tok: PreTrainedTokenizerBase, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


class TokCache:
    """Token counts of one dataset pin's rows under one tokenizer (see the module docstring). ``dataset_pin`` is any
    stable pin string (``pool:generic-mix-v1@<file sha>``, an ``hf`` spec, ...)."""

    def __init__(self, dataset_pin: str, tok: PreTrainedTokenizerBase) -> None:
        self.dataset_pin = dataset_pin
        self.tok = tok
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
        return f"{row}:{text_sha(text)}"

    def get(self, row: int, text: str) -> int | None:
        """The cached count of ``text`` at ``row``, or None."""
        return self._counts.get(self.entry(row, text))

    def put(self, row: int, text: str, n: int) -> None:
        key = self.entry(row, text)
        if self._counts.get(key) != n:
            self._counts[key] = int(n)
            self._dirty = True

    def counts(self, rows: Sequence[int], texts: Sequence[str]) -> list[int]:
        """Token counts of ``texts`` (row ``rows[i]``), computing and caching the missing ones."""
        if len(rows) != len(texts):
            raise ValueError(f"{len(rows)} rows for {len(texts)} texts")
        out = []
        for r, t in zip(rows, texts, strict=True):
            n = self.get(r, t)
            if n is None:
                n = count_tokens(self.tok, t)
                self.put(r, t, n)
            out.append(n)
        self.flush()
        return out

    def flush(self) -> None:
        """Write the cache if it gained entries (atomic; the file only ever grows)."""
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(self.path, json.dumps({"format": FORMAT, "pin": self.dataset_pin, "tokenizer": self.digest,
                                                 "counts": self._counts}, sort_keys=True))
        self._dirty = False
