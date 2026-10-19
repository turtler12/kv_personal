"""``kvt push`` / ``kvt restore``: single writer from a local snapshot (copy -> hash -> upload, ``.sha256`` sidecar
last), ``_hot/push.sqlite`` ledger instead of rsync, never deletes, ``_hot/`` never pushed, one I/O stream; restore is a
serial reader of only what the DAG needs. Owner: agent J (phase 2). STUB."""

from __future__ import annotations

from collections.abc import Iterable

_OWNER = "agent J: kvt/store/sync.py"


def push(relpaths: Iterable[str] | None = None) -> int:
    """Push new / changed hot files (all when None); returns files copied."""
    raise NotImplementedError(_OWNER)


def restore(relpaths: Iterable[str]) -> int:
    raise NotImplementedError(_OWNER)
