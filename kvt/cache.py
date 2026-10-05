"""Per-prompt result cache so an (arm, model(s), mapper, prompt) is never recomputed.

Stores the FULL scoring result (e.g. per-choice NLLs), not just a score. Keyed by the
exact computation inputs — model ids+revisions, mapper digest, the example's content
hash (`exact_id`), dtype, and a scorer version — so a hit is provably identical work.

One JSON file per (prefill, decode, benchmark) group, loaded once and rewritten after a
run (geesefs-friendly: whole-file writes, no per-row appends or locks). A cache is
rebuildable, so a corrupt/partial file is treated as empty.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic

CACHE_ROOT = Path(os.environ.get("KVT_CACHE_ROOT", "/workspace/kvt/cache"))
# Bump when scoring logic changes in a way that invalidates stored results.
SCORER_VERSION = "1"


def make_key(components: dict[str, Any]) -> str:
    payload = dict(components)
    payload["scorer_version"] = SCORER_VERSION
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


class ResultCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict[str, Any]] = {}
        self._dirty = False
        if path.exists():
            try:
                self.data = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                self.data = {}

    def get(self, key: str) -> Any | None:
        row = self.data.get(key)
        return row["value"] if row else None

    def put(self, key: str, components: dict[str, Any], value: Any) -> None:
        self.data[key] = {"components": components, "value": value}
        self._dirty = True

    def flush(self) -> None:
        if self._dirty:
            write_json_atomic(self.path, self.data)
            self._dirty = False


def _safe(name: str) -> str:
    return name.replace("/", "_")


def native_cache(model: str, benchmark: str) -> ResultCache:
    """Native (prefill==decode) results, keyed by MODEL only.

    A->A and B->B are the same computation ("native model M"), so this store is shared:
    native(A) is reused as A->A across every decode model in a fan-out, and native(B)
    as B->B wherever B appears.
    """

    return ResultCache(CACHE_ROOT / "native" / _safe(model) / f"{benchmark}.json")


def transfer_cache(prefill: str, decode: str, benchmark: str) -> ResultCache:
    """A->B (mapped/direct) results, keyed by the (prefill, decode) pair."""

    path = CACHE_ROOT / "transfer" / f"{_safe(prefill)}-to-{_safe(decode)}" / f"{benchmark}.json"
    return ResultCache(path)


def lm_cache(prefill: str, decode: str) -> ResultCache:
    safe = lambda s: s.replace("/", "_")  # noqa: E731
    path = CACHE_ROOT / "lm" / f"{safe(prefill)}-to-{safe(decode)}.json"
    return ResultCache(path)
