"""RowLog: the one per-row JSONL stream (answers, natives, mapped evals, traces, scores).
Line 1 is ``{"header": {...}}``; each later line is a row with a string ``"rid"`` (dedup key, first wins); append-only.
One writer per file (``flock``), flushed on close / exit / SIGTERM. Readers drop a torn LAST line with a warning; any
other bad line is mid-file corruption and raises :class:`RowLogError`. Shards ``<stem>.shard<i>.jsonl`` union in
order."""

from __future__ import annotations

import atexit
import fcntl
import json
import logging
import os
import re
import signal
import threading
import time
import weakref
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Literal

from kvt.store.atomic import read_bytes

log = logging.getLogger(__name__)

Header = dict[str, object]
Rows = dict[str, dict[str, object]]
Pass = Literal["first", "retry"]
PASSES: tuple[Pass, ...] = ("first", "retry")


class RowLogError(RuntimeError):
    """Mid-file corruption, a header that does not match the expected one, or a file held by another writer."""


# --- parsing (shared by the reader and the writer)
def _parse(data: bytes | bytearray, name: str) -> tuple[Header, Rows, int]:
    """(header, rows by rid (first wins), byte length of the good prefix); a torn last line is dropped with a
    warning."""
    header: Header = {}
    rows: Rows = {}
    pos, lineno, size = 0, 0, len(data)
    while pos < size:
        nl = data.find(b"\n", pos)
        end = size if nl < 0 else nl + 1
        raw = bytes(data[pos:end])
        lineno += 1
        last = end >= size
        try:
            if nl < 0:
                raise ValueError("no trailing newline")
            obj = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as e:
            if last:
                log.warning("%s: dropping torn last line %d (%d bytes: %s)", name, lineno, len(raw), e)
                return header, rows, pos
            raise RowLogError(f"{name}: corrupt line {lineno} ({e}); the file is left as it is") from None
        if lineno == 1:
            if not (isinstance(obj, dict) and set(obj) == {"header"} and isinstance(obj["header"], dict)):
                raise RowLogError(f"{name}: line 1 is not a {{\"header\": {{...}}}} object")
            header = obj["header"]
        else:
            if not (isinstance(obj, dict) and isinstance(obj.get("rid"), str)):
                raise RowLogError(f"{name}: line {lineno} is not a row object with a string 'rid'")
            rows.setdefault(obj["rid"], obj)
        pos = end
    return header, rows, pos


def default_key_fields(header: Mapping[str, object]) -> tuple[str, ...]:
    """Header fields two files of one stream must agree on: ``format`` and every ``*_key`` field."""
    return tuple(k for k in header if k == "format" or k.endswith("_key"))


def _check_header(name: str, have: Mapping[str, object], want: Mapping[str, object],
                  key_fields: Iterable[str] | None) -> None:
    fields = tuple(key_fields) if key_fields is not None else default_key_fields(want)
    bad = [f for f in fields if have.get(f) != want.get(f)]
    if bad:
        diff = ", ".join(f"{f}: {have.get(f)!r} != {want.get(f)!r}" for f in bad)
        raise RowLogError(f"{name}: header mismatch ({diff})")


def read_rowlog(path: Path) -> tuple[Header, Rows]:
    """(header, rows by rid) of one file, tolerant of a torn last line; an empty file reads as ``({}, {})``."""
    header, rows, _ = _parse(read_bytes(Path(path)), str(path))
    return header, rows


def shard_path(base: Path, shard: int) -> Path:
    """``<stem>.jsonl`` -> ``<stem>.shard<i>.jsonl``."""
    base = Path(base)
    return base.with_name(f"{base.name.removesuffix('.jsonl')}.shard{int(shard)}.jsonl")


def shard_paths(base: Path) -> list[Path]:
    """Existing shard files of ``base`` (one directory listing), in ascending shard index."""
    base = Path(base)
    stem = base.name.removesuffix(".jsonl")
    pat = re.compile(re.escape(stem) + r"\.shard(\d+)\.jsonl")
    if not base.parent.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in base.parent.iterdir() if (m := pat.fullmatch(p.name))]
    return [p for _, p in sorted(found)]


def read_union(paths: Iterable[Path], *, key_fields: Iterable[str] | None = None) -> tuple[Header, Rows]:
    """Union of a RowLog and its shards in the given order, deduplicated by rid (first wins); headers must agree on
    ``key_fields``. Returns the first header."""
    key_fields = tuple(key_fields) if key_fields is not None else None
    header: Header = {}
    rows: Rows = {}
    for p in paths:
        try:
            h, r = read_rowlog(p)
        except FileNotFoundError:
            continue
        if not h:
            continue
        if not header:
            header = h
        else:
            _check_header(str(p), h, header, key_fields)
        for rid, row in r.items():
            rows.setdefault(rid, row)
    return header, rows


def read_with_shards(base: Path, *, key_fields: Iterable[str] | None = None) -> tuple[Header, Rows]:
    """:func:`read_union` of ``base`` and every existing ``base`` shard."""
    return read_union([Path(base), *shard_paths(base)], key_fields=key_fields)


def todo(wanted: Iterable[str], present: Collection[str]) -> list[str]:
    """``wanted - present`` in ``wanted`` order (duplicates dropped)."""
    seen: set[str] = set()
    out: list[str] = []
    for rid in wanted:
        if rid not in present and rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out


def rows_of_pass(rows: Mapping[str, Mapping[str, object]], pass_: Pass) -> dict[str, Mapping[str, object]]:
    """The rows whose ``"pass"`` field equals ``pass_`` (``"first"`` / ``"retry"``), by rid."""
    if pass_ not in PASSES:
        raise ValueError(f"pass must be one of {PASSES}, got {pass_!r}")
    return {rid: row for rid, row in rows.items() if row.get("pass") == pass_}


# --- process-wide flush on exit / SIGTERM
_OPEN: weakref.WeakSet[RowLog] = weakref.WeakSet()
_INSTALL_LOCK = threading.Lock()
_atexit_installed = False
_sigterm_installed = False
_prev_sigterm: object = signal.SIG_DFL


def flush_all(*, timeout: float = 1.0) -> None:
    """Flush every open RowLog of this process (a log whose lock is busy past ``timeout`` is skipped)."""
    for rl in list(_OPEN):
        try:
            rl._flush_quiet(timeout)
        except Exception as e:  # noqa: BLE001 - exit paths must not raise
            log.warning("%s: flush on exit failed (%r)", rl.path, e)


def _on_sigterm(signum: int, frame: object) -> None:
    flush_all()
    prev = _prev_sigterm
    if callable(prev):
        prev(signum, frame)
    elif prev == signal.SIG_IGN:
        return
    else:  # default action: terminate with the signal, exactly as without the handler
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)


def _install_handlers() -> None:
    """Install the atexit flush once and the SIGTERM handler once from the main thread (signal handlers need it)."""
    global _atexit_installed, _sigterm_installed, _prev_sigterm
    with _INSTALL_LOCK:
        if not _atexit_installed:
            atexit.register(flush_all)
            _atexit_installed = True
        if not _sigterm_installed and threading.current_thread() is threading.main_thread():
            _prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_sigterm)
            _sigterm_installed = True


# --- writer
class RowLog:
    """Append-only writer of one RowLog file; an existing file must agree with ``header`` on ``key_fields`` and keeps
    its own header."""

    def __init__(self, path: Path, header: Mapping[str, object], *, flush_rows: int = 32, flush_s: float = 30.0,
                 key_fields: Iterable[str] | None = None) -> None:
        if flush_rows < 1 or flush_s < 0:
            raise ValueError("flush_rows must be >= 1 and flush_s >= 0")
        self.path = Path(path)
        self.flush_rows = flush_rows
        self.flush_s = flush_s
        self._lock = threading.Lock()
        self._pending: list[bytes] = []
        self._closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RowLogError(f"{self.path}: held by another writer") from None
            data = _read_fd(self._fd)
            have, rows, good = _parse(data, str(self.path))
            if good < len(data):
                log.warning("%s: cutting %d torn bytes before appending", self.path, len(data) - good)
                os.ftruncate(self._fd, good)
            if have:
                _check_header(str(self.path), have, header, key_fields)
                self.header: Header = have
            else:
                self.header = json.loads(json.dumps(dict(header)))
                _write_all(self._fd, _line({"header": self.header}))
                os.fsync(self._fd)
            self._rows: Rows = rows
        except BaseException:
            os.close(self._fd)
            raise
        self._last_write = time.monotonic()
        _install_handlers()
        _OPEN.add(self)

    # -- reads ------------------------------------------------------------------------------------------------------
    def present(self) -> frozenset[str]:
        """rids written or buffered."""
        with self._lock:
            return frozenset(self._rows)

    def rows(self) -> Rows:
        """Every row (written or buffered) by rid; a shallow copy."""
        with self._lock:
            return dict(self._rows)

    def todo(self, wanted: Iterable[str]) -> list[str]:
        return todo(wanted, self.present())

    # -- writes -----------------------------------------------------------------------------------------------------
    def append(self, row: Mapping[str, object]) -> bool:
        """Buffer one row; returns False (nothing written) when its rid is already present."""
        rid = row.get("rid")
        if not isinstance(rid, str):
            raise ValueError("a RowLog row needs a string 'rid'")
        line = _line(row)
        with self._lock:
            if self._closed:
                raise RowLogError(f"{self.path}: append after close")
            if rid in self._rows:
                return False
            self._rows[rid] = json.loads(line)
            self._pending.append(line)
            if len(self._pending) >= self.flush_rows or time.monotonic() - self._last_write >= self.flush_s:
                self._write_pending()
        return True

    def flush(self) -> None:
        with self._lock:
            if not self._closed:
                self._write_pending()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._write_pending()
            finally:
                self._closed = True
                _OPEN.discard(self)
                os.close(self._fd)  # releases the flock

    def __enter__(self) -> RowLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- internals --------------------------------------------------------------------------------------------------
    def _write_pending(self) -> None:
        """Write the buffered rows in one write and fsync (caller holds the lock)."""
        if self._pending:
            data, self._pending = b"".join(self._pending), []
            _write_all(self._fd, data)
            os.fsync(self._fd)
        self._last_write = time.monotonic()

    def _flush_quiet(self, timeout: float) -> None:
        if not self._lock.acquire(timeout=timeout):
            log.warning("%s: busy at exit; unflushed rows are lost", self.path)
            return
        try:
            if not self._closed:
                self._write_pending()
        finally:
            self._lock.release()


def _line(obj: Mapping[str, object]) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _read_fd(fd: int) -> bytes:
    size = os.fstat(fd).st_size
    chunks: list[bytes] = []
    off = 0
    while off < size:
        b = os.pread(fd, min(size - off, 64 * 1024 * 1024), off)
        if not b:
            break
        chunks.append(b)
        off += len(b)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
