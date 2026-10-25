"""``kvt push`` / ``kvt restore``: hot <-> durable (``$KVT_DURABLE``, geesefs) by relpath, one serial I/O stream.

Push: files :func:`kvt.paths.pushable` marks durable, changed since the ledger row (``_hot/push.sqlite``), streamed
once from an open fd (hash on the way), sidecar last. Never deletes; overwrites a durable file only when it is ours
(ledger), a prefix of hot, or a torn copy no larger than hot. Resume A/B slots: latest consistent slot only, SLOT.json
last, only when asked (``resume=True``: pause / exit). Restore: sidecar-verified copies (large files by parallel range
reads with a per-chunk watchdog); a hot file newer than its last sync is kept; any other differing hot file is set
aside under ``_hot/restore_displaced`` (deleted when over :data:`DISPLACE_KEEP_MAX`).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from kvt import paths
from kvt.store import atomic

log = logging.getLogger(__name__)

PROBE_TIMEOUT_S = 10
SLOT_FILE = "SLOT.json"          # kvt.store.checkpoint.SIDECAR
CHUNK = 64 << 20                 # bytes per durable range read
BIG = 256 << 20                  # files above this are read by READERS parallel range reads
READERS = 4                      # parallel range reads per big file (16 hit ENOMEM on geesefs)
SMALL_WORKERS = 4                # small files restored at once
CHUNK_TIMEOUT_S = 120.0          # a range read that hangs longer is abandoned and re-read on a fresh fd
READ_RETRIES = 6
DISPLACE_KEEP_MAX = 100 << 20    # displaced hot files above this are deleted, not kept
_PROCESS_LOCK = threading.Lock()
_REFUSED_SEEN: set[str] = set()


class DurableUnavailable(RuntimeError):
    """The durable root did not answer a ``stat`` within the probe timeout."""


@dataclass
class SyncReport:
    """What one push / restore did (relpaths); ``deferred`` = big files a restore left for later."""

    copied: list[str] = field(default_factory=list)
    skipped: int = 0
    refused: list[tuple[str, str]] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)

    def __int__(self) -> int:
        return len(self.copied)

    def merge(self, other: SyncReport) -> SyncReport:
        self.copied += other.copied
        self.skipped += other.skipped
        self.refused += other.refused
        self.deferred += other.deferred
        return self


# ------------------------------------------------------------------------------------------------- shared helpers
def probe(timeout: int = PROBE_TIMEOUT_S) -> None:
    """``timeout <t> stat <durable root>`` in a child process; raise :class:`DurableUnavailable` on failure."""
    root = paths.durable_root()
    try:
        r = subprocess.run(["timeout", str(timeout), "stat", "-c", "%n", str(root)], capture_output=True,
                           timeout=timeout + 5, check=False)
    except subprocess.TimeoutExpired:
        raise DurableUnavailable(f"stat {root} hung for > {timeout} s") from None
    if r.returncode != 0:
        raise DurableUnavailable(f"stat {root} failed (rc {r.returncode}): {r.stderr.decode(errors='replace')[:200]}")


@contextlib.contextmanager
def io_stream() -> Iterator[None]:
    """The one durable I/O stream: in-process lock + an exclusive flock on a hot-disk lock file."""
    lock = paths.push_lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    with _PROCESS_LOCK:
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _skip_name(name: str) -> bool:
    """Sidecars and dot names (atomic-write and safetensors temporaries) are never synced."""
    return name.endswith(".sha256") or name.startswith(".")


class PushLedger:
    """``_hot/push.sqlite``: (size, mtime_ns, sha256) of what was last pushed or restored, by relpath."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = paths.push_ledger_path() if path is None else Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._c = sqlite3.connect(self.path, timeout=30.0, isolation_level=None, check_same_thread=False)
        self._c.execute("CREATE TABLE IF NOT EXISTS files(relpath TEXT PRIMARY KEY, size INTEGER NOT NULL, "
                        "mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL, pushed REAL NOT NULL)")

    def close(self) -> None:
        self._c.close()

    def get(self, rel: str) -> tuple[int, int, str] | None:
        with self._lock:
            r = self._c.execute("SELECT size, mtime_ns, sha256 FROM files WHERE relpath=?", (rel,)).fetchone()
        return None if r is None else (int(r[0]), int(r[1]), str(r[2]))

    def put(self, rel: str, size: int, mtime_ns: int, sha: str) -> None:
        with self._lock:
            self._c.execute("INSERT INTO files(relpath, size, mtime_ns, sha256, pushed) VALUES (?, ?, ?, ?, ?) "
                            "ON CONFLICT(relpath) DO UPDATE SET size=excluded.size, mtime_ns=excluded.mtime_ns, "
                            "sha256=excluded.sha256, pushed=excluded.pushed", (rel, size, mtime_ns, sha, time.time()))


def _sha_fd(fd: int, n: int) -> str:
    """sha256 of the first ``n`` bytes of an open fd."""
    h, off = hashlib.sha256(), 0
    while off < n:
        b = os.pread(fd, min(n - off, 8 << 20), off)
        if not b:
            break
        h.update(b)
        off += len(b)
    return h.hexdigest()


def _sha_prefix(path: Path, n: int) -> str:
    fd = os.open(path, os.O_RDONLY)
    try:
        return _sha_fd(fd, n)
    finally:
        os.close(fd)


def push_stats() -> bool:
    """``globals [runner] push_stats``: whether stage-1 moments are durable (``paths.pushable``)."""
    from kvt.config.load import load_globals

    return load_globals().runner.push_stats


def _rel_of(path: Path, root: Path) -> str:
    return PurePosixPath(path.relative_to(root)).as_posix()


# ------------------------------------------------------------------------------------------------- durable reads
def _read_range(path: Path, off: int, n: int, timeout: float) -> bytes:
    """``n`` bytes at ``off`` read on a fresh fd in a watchdog thread; TimeoutError when it hangs (thread abandoned)."""
    box: dict[str, object] = {}

    def run() -> None:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                buf = bytearray()
                while len(buf) < n:
                    b = os.pread(fd, n - len(buf), off + len(buf))
                    if not b:
                        raise OSError(errno.EIO, f"short read at {off + len(buf)}", str(path))
                    buf += b
                box["data"] = bytes(buf)
            finally:
                os.close(fd)
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            box["err"] = e

    t = threading.Thread(target=run, name="kvt-range-read", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"read of {path} [{off}, +{n}) hung > {timeout:g} s")
    if "err" in box:
        raise box["err"]  # type: ignore[misc]
    return box["data"]  # type: ignore[return-value]


def _read_retry(path: Path, off: int, n: int) -> bytes:
    """:func:`_read_range` retried with backoff on a hang or a transient errno (ENOMEM, EIO, ...)."""
    for attempt in range(READ_RETRIES + 1):
        try:
            return _read_range(path, off, n, CHUNK_TIMEOUT_S)
        except (TimeoutError, OSError) as e:
            if attempt == READ_RETRIES or (isinstance(e, OSError) and not isinstance(e, TimeoutError)
                                           and not atomic.is_transient(e)):
                raise
            delay = min(60.0, 2.0 ** attempt)
            log.warning("durable read %s @%d failed (%r); retry %d in %gs", path, off, e, attempt + 1, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _copy_verified(src: Path, dest: Path, want: str, *, size: int | None = None, readers: int = 1) -> bool:
    """Copy ``src`` (durable) to ``dest`` (hot) via tmp + rename, ``readers`` range reads in flight, hashing in
    order; False (and no change) when the bytes do not match ``want``."""
    size = os.stat(src).st_size if size is None else size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic.tmp_path(dest)
    h = hashlib.sha256()
    offs = iter(range(0, size, CHUNK))
    try:
        with open(tmp, "wb") as out, ThreadPoolExecutor(max(1, readers)) as ex:
            window: deque[Future[bytes]] = deque()

            def submit() -> None:
                off = next(offs, None)
                if off is not None:
                    window.append(ex.submit(_read_retry, src, off, min(CHUNK, size - off)))

            for _ in range(2 * max(1, readers)):
                submit()
            while window:
                data = window.popleft().result()
                h.update(data)
                out.write(data)
                submit()
            out.flush()
            os.fsync(out.fileno())
        if h.hexdigest() != want:
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return True


# ------------------------------------------------------------------------------------------------- push
def _hot_files(relpaths: Iterable[str] | None, *, resume: bool = True) -> list[str]:
    """Durable-table hot files under ``relpaths`` (files or dirs; None = every :data:`paths.DURABLE_TOPS` dir, without
    ``resume`` unless ``resume``)."""
    root = paths.hot_root()
    starts = [root / t for t in paths.DURABLE_TOPS if resume or t != "resume"] if relpaths is None else \
        [paths.hot(r) for r in relpaths]
    out: set[str] = set()
    for start in starts:
        if start.is_file():
            out.add(_rel_of(start, root))
            continue
        if not start.is_dir():
            continue
        for d, dirs, files in os.walk(start):
            dirs[:] = [x for x in dirs if x != "_raw"]
            for f in files:
                out.add(_rel_of(Path(d) / f, root))
    stats = push_stats()
    return sorted(r for r in out if paths.pushable(r, stats=stats) and not _skip_name(PurePosixPath(r).name))


def _resume_slot(rel: str) -> tuple[str, str, str, str] | None:
    """(owner_key, job_key, name, slot) of a ``resume/<owner>/<job>/<name>/<A|B>/<file>`` relpath, else None."""
    parts = PurePosixPath(rel).parts
    return parts[1:5] if len(parts) == 6 and parts[4] in ("A", "B") else None   # type: ignore[return-value]


def _refuse(report: SyncReport, rel: str, why: str) -> None:
    report.refused.append((rel, why))
    if rel not in _REFUSED_SEEN:
        _REFUSED_SEEN.add(rel)
        log.info("push refused for %s: %s", rel, why)


class _Pusher:
    def __init__(self, ledger: PushLedger, report: SyncReport) -> None:
        self.ledger, self.report = ledger, report

    def changed(self, rel: str) -> bool:
        st = paths.hot(rel).stat()
        row = self.ledger.get(rel)
        return row is None or (row[0], row[1]) != (st.st_size, st.st_mtime_ns)

    def _verdict(self, rel: str, fd: int, size: int) -> tuple[str, str | None]:
        """("new" | "ours" | "torn" | "prefix", None), ("same", sha) or ("refuse", why)."""
        dest = paths.durable(rel)
        if not dest.exists():
            return "new", None
        dsha = atomic.read_sidecar(dest)
        row = self.ledger.get(rel)
        if row is not None and dsha is not None and dsha == row[2]:
            return "ours", None
        dsize = dest.stat().st_size
        if dsha is None:
            return ("torn", None) if dsize <= size else \
                ("refuse", f"durable has no sidecar and is larger ({dsize} > {size} bytes)")
        if dsize <= size and _sha_fd(fd, dsize) == dsha:
            return ("same", dsha) if dsize == size else ("prefix", None)
        return "refuse", f"durable copy differs and is not a prefix of hot ({dsize} vs {size} bytes)"

    def push_file(self, rel: str, want: str | None = None) -> None:
        """Stream ``rel`` to durable from one open fd, hashing on the way; sidecar + ledger only for a consistent
        copy (``want``: the sha the file must have)."""
        fd = os.open(paths.hot(rel), os.O_RDONLY)
        try:
            st = os.fstat(fd)
            row = self.ledger.get(rel)
            if row is not None and (row[0], row[1]) == (st.st_size, st.st_mtime_ns) and want in (None, row[2]):
                self.report.skipped += 1
                return
            verdict, why = self._verdict(rel, fd, st.st_size)
            if verdict == "refuse":
                _refuse(self.report, rel, str(why))
                return
            if verdict == "same":
                self.report.skipped += 1
                self.ledger.put(rel, st.st_size, st.st_mtime_ns, str(why))
                return
            dest = paths.durable(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            h, off = hashlib.sha256(), 0
            with open(dest, "wb") as out:
                while off < st.st_size:
                    b = os.pread(fd, min(st.st_size - off, 8 << 20), off)
                    if not b:
                        break
                    h.update(b)
                    out.write(b)
                    off += len(b)
            after = os.fstat(fd)
            sha = h.hexdigest()
            if off != st.st_size or (not rel.endswith(".jsonl")
                                     and (after.st_size, after.st_mtime_ns) != (st.st_size, st.st_mtime_ns)):
                log.info("push: %s changed while it was copied; pushed next round", rel)
                return
            if want is not None and sha != want:
                log.info("push: %s does not match its SLOT.json; pushed next round", rel)
                return
            atomic.write_sidecar(dest, sha)
            self.report.copied.append(rel)
            self.ledger.put(rel, st.st_size, st.st_mtime_ns, sha)
        finally:
            os.close(fd)

    def push_slot(self, slot_rels: list[str]) -> None:
        """One resume slot as a consistent snapshot (files match SLOT.json), ``SLOT.json`` last."""
        side = next(r for r in slot_rels if r.endswith("/" + SLOT_FILE))
        others = [r for r in slot_rels if r != side]
        if not self.changed(side) and not any(self.changed(r) for r in others):
            self.report.skipped += len(slot_rels)
            return
        want = dict(json.loads(paths.hot(side).read_bytes()).get("files", {}))
        have = {PurePosixPath(r).name: atomic.sha256_file(paths.hot(r)) for r in others}
        if any(have.get(name) != sha for name, sha in want.items()):
            log.info("resume slot %s changed during the push; pushed next round", side)
            return
        for r in others:
            self.push_file(r, want=have[PurePosixPath(r).name])
        if all((row := self.ledger.get(r)) is not None and row[2] == have[PurePosixPath(r).name] for r in others):
            self.push_file(side)


def _newest_slots(rels: list[str]) -> tuple[list[str], list[list[str]]]:
    """Split relpaths into plain files and latest-only resume slots (each a list of relpaths)."""
    plain: list[str] = []
    slots: dict[tuple[str, str, str, str], list[str]] = {}
    for r in rels:
        p = _resume_slot(r)
        if PurePosixPath(r).parts[0] != "resume":
            plain.append(r)
        elif p is not None:
            slots.setdefault(p, []).append(r)
    best: dict[tuple[str, str, str], tuple[int, tuple[str, str, str, str]]] = {}
    for key, files in slots.items():
        side = [f for f in files if f.endswith("/" + SLOT_FILE)]
        if not side:
            continue                    # no SLOT.json: incomplete, never pushed
        try:
            seq = int(json.loads(paths.hot(side[0]).read_bytes()).get("seq", -1))
        except (OSError, ValueError):
            continue
        if seq > best.get(key[:3], (-2, key))[0]:
            best[key[:3]] = (seq, key)
    return plain, [slots[key] for _, key in best.values()]


def push(relpaths: Iterable[str] | None = None, *, resume: bool = True, probe_first: bool = True) -> int:
    """Push new / changed hot files (all when None); returns files copied (see :func:`push_report`)."""
    return int(push_report(relpaths, resume=resume, probe_first=probe_first))


def push_report(relpaths: Iterable[str] | None = None, *, resume: bool = True,
                probe_first: bool = True) -> SyncReport:
    """Push (module doc); ``resume`` = also the latest resume slots. Returns what was copied, skipped, refused."""
    report = SyncReport()
    with io_stream():
        if probe_first:
            probe()
        rels = _hot_files(None if relpaths is None else list(relpaths), resume=resume)
        files, slots = _newest_slots(rels)
        ledger = PushLedger()
        pusher = _Pusher(ledger, report)
        try:
            for rel in files:
                try:
                    pusher.push_file(rel)
                except FileNotFoundError:
                    log.info("push: %s vanished before it was copied", rel)
            for slot in slots if resume else ():
                try:
                    pusher.push_slot(sorted(slot))
                except FileNotFoundError:
                    log.info("push: resume slot %s vanished", slot[0])
        finally:
            ledger.close()
    return report


# ------------------------------------------------------------------------------------------------- restore
def _restore_skip_dir(rel_dir: str) -> bool:
    """Durable dirs a restore never walks: answer ``_raw/`` replies and ``runs/<p>/logs``."""
    parts = PurePosixPath(rel_dir).parts
    return parts[-1] == "_raw" or (len(parts) == 3 and parts[0] == "runs" and parts[2] == "logs")


def _durable_files(relpaths: Iterable[str]) -> list[str]:
    """Durable data files under ``relpaths`` (files or dirs), sidecars and temporaries excluded."""
    root = paths.durable_root()
    out: list[str] = []
    seen: set[str] = set()
    stats = push_stats()
    for rel in relpaths:
        start = paths.durable(rel)
        if start.is_file():
            cand = [rel]
        elif start.is_dir():
            cand = []
            for d, dirs, files in os.walk(start):
                drel = _rel_of(Path(d), root)
                dirs[:] = sorted(x for x in dirs if not _restore_skip_dir(f"{drel}/{x}"))
                cand += [f"{drel}/{f}" for f in sorted(files)]
        else:
            continue
        for r in cand:
            if r not in seen and paths.pushable(r, stats=stats) and not _skip_name(PurePosixPath(r).name):
                seen.add(r)
                out.append(r)
    return out


def _sweep_displaced() -> None:
    """Delete displaced hot files over :data:`DISPLACE_KEEP_MAX`."""
    root = paths.restore_displaced_dir()
    for d, _, files in os.walk(root):
        for f in files:
            p = Path(d) / f
            with contextlib.suppress(OSError):
                if p.stat().st_size > DISPLACE_KEEP_MAX:
                    p.unlink()


def _displace(rel: str, dest: Path, size: int) -> None:
    if size > DISPLACE_KEEP_MAX:
        dest.unlink()
        log.warning("restore: hot %s differed from durable; deleted (%d bytes)", rel, size)
        return
    aside = paths.restore_displaced_dir() / f"{rel}.{int(time.time())}"
    aside.parent.mkdir(parents=True, exist_ok=True)
    os.replace(dest, aside)
    log.warning("restore: hot %s differed from durable; kept at %s", rel, aside)


class _Restorer:
    def __init__(self, ledger: PushLedger, report: SyncReport, defer_over: int | None) -> None:
        self.ledger, self.report, self.defer_over = ledger, report, defer_over
        self._lock = threading.Lock()

    def plan(self, rel: str) -> tuple[str, str, int]:
        """("skip" | "copy" | "defer" | "refuse:<why>", sidecar sha, durable size)."""
        src, dest = paths.durable(rel), paths.hot(rel)
        want = atomic.read_sidecar(src)
        if want is None:
            return "refuse:durable file has no sidecar (incomplete push); skipped", "", 0
        dsize = src.stat().st_size
        if not dest.exists():
            return ("defer" if self.defer_over is not None and dsize > self.defer_over else "copy"), want, dsize
        st = dest.stat()
        row = self.ledger.get(rel)
        synced = row is not None and (row[0], row[1]) == (st.st_size, st.st_mtime_ns)
        if synced and row is not None and row[2] == want:
            return "skip", want, dsize
        if not synced and row is not None and row[2] == want:
            return "skip", want, dsize          # durable unchanged since our last sync: hot is newer work
        if self.defer_over is not None and dsize > self.defer_over:
            return "defer", want, dsize
        have = row[2] if synced and row is not None else atomic.sha256_file(dest)
        if have == want:
            self.ledger.put(rel, st.st_size, st.st_mtime_ns, have)
            return "skip", want, dsize
        if st.st_size > dsize and _sha_prefix(dest, dsize) == want:
            return "skip", want, dsize          # hot already extends the durable copy
        _displace(rel, dest, st.st_size)
        return "copy", want, dsize

    def one(self, rel: str, readers: int = 1) -> None:
        verdict, want, dsize = self.plan(rel)
        with self._lock:
            if verdict == "skip":
                self.report.skipped += 1
                return
            if verdict == "defer":
                self.report.deferred.append(rel)
                return
            if verdict.startswith("refuse:"):
                self.report.refused.append((rel, verdict[len("refuse:"):]))
                return
        dest = paths.hot(rel)
        if not _copy_verified(paths.durable(rel), dest, want, size=dsize, readers=readers):
            with self._lock:
                self.report.refused.append((rel, "durable file does not match its sidecar; skipped"))
            return
        st = dest.stat()
        self.ledger.put(rel, st.st_size, st.st_mtime_ns, want)
        with self._lock:
            self.report.copied.append(rel)


def restore(relpaths: Iterable[str]) -> int:
    """Copy the durable files under ``relpaths`` to hot (module doc); returns files copied."""
    return int(restore_report(relpaths))


def restore_report(relpaths: Iterable[str], *, probe_first: bool = True, defer_over: int | None = None,
                   progress: Callable[[str], None] | None = None) -> SyncReport:
    """Restore (module doc): small files :data:`SMALL_WORKERS` at a time, then big ones with :data:`READERS` range
    reads each, then resume ``SLOT.json`` files. ``defer_over``: files above it that hot lacks go to ``deferred``."""
    hot_root, dur_root = paths.hot_root().resolve(), paths.durable_root().resolve()
    if hot_root == dur_root or dur_root in hot_root.parents or hot_root in dur_root.parents:
        raise ValueError(f"restore copies durable -> hot only; {hot_root} and {dur_root} overlap")
    report = SyncReport()
    with io_stream():
        if probe_first:
            probe()
        _sweep_displaced()
        files = _durable_files(list(relpaths))
        slots = [r for r in files if PurePosixPath(r).name == SLOT_FILE]
        rest = [r for r in files if PurePosixPath(r).name != SLOT_FILE]
        sizes = {r: paths.durable(r).stat().st_size for r in rest}
        small = [r for r in rest if sizes[r] <= BIG]
        big = sorted((r for r in rest if sizes[r] > BIG), key=lambda r: sizes[r])
        ledger = PushLedger()
        r = _Restorer(ledger, report, defer_over)
        try:
            with ThreadPoolExecutor(SMALL_WORKERS) as ex:
                for f in [ex.submit(r.one, rel) for rel in small]:
                    f.result()
            for rel in big:
                if progress is not None:
                    progress(f"restore {rel} ({sizes[rel] / 2**30:.1f} GB)")
                r.one(rel, readers=READERS)
            for rel in slots:
                r.one(rel)
        finally:
            ledger.close()
    return report
