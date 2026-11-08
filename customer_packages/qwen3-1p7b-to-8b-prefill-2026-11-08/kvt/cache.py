"""Per-prompt result cache so an (arm, model(s), mapper, prompt) is never recomputed.

Stores the FULL scoring result (e.g. per-choice NLLs), not just a score. Keyed by the
exact computation inputs — model ids+revisions, mapper digest, the example's content
hash (`exact_id`), dtype, and a scorer version — so a hit is provably identical work.

One JSON file per (prefill, decode, benchmark) group, loaded once and rewritten after a
run (geesefs-friendly: whole-file writes, no per-row appends or locks). A cache is
rebuildable, so a corrupt/partial file is treated as empty.

Concurrency (no locks -- NFS/geesefs locking is unreliable):
  - Multi-GPU shard workers (env KVT_CACHE_SHARD="<run>-<i>") read the main file but write
    ONLY their new entries to a sibling `<name>.shard-<run>-<i>.json`; the parent folds them
    into the main file with `merge_shards(run)` once every worker has exited. Nothing shared
    is ever written concurrently.
  - Main-file flushes re-read the file and union it with this process's entries before the
    atomic replace, so two unrelated runs sharing a file (e.g. the same native model) lose at
    most an entry written inside that millisecond window -- and a lost entry is recomputed.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from .artifacts import shared_write_lock, write_json_atomic

CACHE_ROOT = Path(os.environ.get("KVT_CACHE_ROOT", str(Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt")) / "cache")))
# Bump when scoring logic changes in a way that invalidates stored results.
SCORER_VERSION = "1"


def make_key(components: dict[str, Any]) -> str:
    payload = dict(components)
    payload["scorer_version"] = SCORER_VERSION
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _read(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def shard_path(path: Path, shard: str) -> Path:
    return path.with_name(f"{path.stem}.shard-{shard}{path.suffix}")


class ResultCache:
    def __init__(self, path: Path, *, shard: str | None = None) -> None:
        self.path = path
        self.shard = shard if shard is not None else os.environ.get("KVT_CACHE_SHARD") or None
        self.data: dict[str, dict[str, Any]] = _read(path)
        self._new: dict[str, dict[str, Any]] = {}  # entries computed by this process
        self._dirty = False
        self._last_flush = time.monotonic()

    def get(self, key: str) -> Any | None:
        row = self.data.get(key)
        return row["value"] if row else None

    def get_fresh(self, key: str, min_interval_s: float = 30.0) -> Any | None:
        """``get`` that, on a miss, first re-reads the file (at most every ``min_interval_s``; rows written by
        concurrent jobs -- e.g. ``tools/native_eval.py`` filling the shared native cache -- are merged in, this
        process's own rows win) so a job started before the natives finished does not recompute them."""
        row = self.data.get(key)
        if row is None and time.monotonic() - getattr(self, "_last_refresh", float("-inf")) >= min_interval_s:
            self._last_refresh = time.monotonic()
            self.data = {**_read(self.path), **self.data}
            row = self.data.get(key)
        return row["value"] if row else None

    def put(self, key: str, components: dict[str, Any], value: Any) -> None:
        self.data[key] = self._new[key] = {"components": components, "value": value}
        self._dirty = True

    def flush(self) -> None:
        if not self._dirty:
            return
        if self.shard:
            write_json_atomic(shard_path(self.path, self.shard), self._new)
        else:
            with shared_write_lock(self.path):  # no-op unless KVT_SHARED_LOCK is set (multi-worker queues)
                self.data = {**_read(self.path), **self.data}
                write_json_atomic(self.path, self.data)
        self._dirty = False
        self._last_flush = time.monotonic()

    def maybe_flush(self, min_interval_s: float) -> None:
        """flush() at most every ``min_interval_s`` seconds (each flush re-reads and rewrites the whole file);
        the caller must still call flush() at the end."""
        if self._dirty and time.monotonic() - self._last_flush >= min_interval_s:
            self.flush()


def merge_shards(run: str, root: Path | None = None) -> int:
    """Fold every `*.shard-<run>-*.json` under the cache root into its main file; returns the
    number of entries merged. Call only after all of that run's workers have exited."""

    merged = 0
    by_main: dict[Path, list[Path]] = {}
    for shard in sorted((root or CACHE_ROOT).rglob(f"*.shard-{run}-*.json")):
        main = shard.with_name(shard.name.split(".shard-")[0] + shard.suffix)
        by_main.setdefault(main, []).append(shard)
    for main, shards in by_main.items():
        with shared_write_lock(main):
            data = _read(main)
            for shard in shards:
                rows = _read(shard)
                merged += sum(key not in data for key in rows)
                data.update(rows)
            write_json_atomic(main, data)
        for shard in shards:
            shard.unlink()
    return merged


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


def latency_cache(gpu: str, name: str, benchmark: str) -> ResultCache:
    """Inline per-prompt latency (TTFT + phases) from evaluate-benchmark, per GPU model; `name` is
    a model (native arms, shared across pairs) or "<A>-to-<B>" (transfer arms)."""

    return ResultCache(CACHE_ROOT / "latency" / _safe(gpu) / _safe(name) / f"{benchmark}.json")


def lm_cache(prefill: str, decode: str) -> ResultCache:
    safe = lambda s: s.replace("/", "_")  # noqa: E731
    path = CACHE_ROOT / "lm" / f"{safe(prefill)}-to-{safe(decode)}.json"
    return ResultCache(path)
