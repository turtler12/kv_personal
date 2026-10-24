"""``kvt push`` / ``kvt restore``: the only code that touches the durable tree (``$KVT_DURABLE``, a geesefs volume
that wedges under concurrent heavy I/O) besides the WRITERS/ claims.

**Push** (hot -> durable; single writer):

* One I/O stream: an exclusive ``flock`` on a hot-disk lock file plus an in-process lock, so pushes never overlap.
* A ``timeout 10 stat`` probe of the durable root first; a hung volume raises :class:`DurableUnavailable` instead of
  leaving the caller in an uninterruptible read.
* ``_hot/push.sqlite`` holds ``(relpath, size, mtime_ns, sha256, pushed)`` per pushed file (SCHEMAS.md section 11). A
  file is pushed when its ``(size, mtime_ns)`` differs from its row: rsync's quick check cannot work on geesefs (no
  utime), so this ledger replaces it.
* Each file goes **local snapshot -> hash -> upload**: ``shutil.copyfile`` to a hot snapshot, sha256 of the snapshot,
  ``shutil.copyfile`` of the snapshot straight to the final durable name (a rename of a big file on geesefs is a
  copy), then the ``<file>.sha256`` sidecar LAST. A growing JSONL is re-copied whole when its size changes; its
  snapshot is a consistent prefix (RowLog readers drop a torn last line). A file of at least :data:`DIRECT_MIN` bytes
  that is not a JSONL (stats moments, maps: written once by an atomic rename) is pushed WITHOUT a snapshot: hashed in
  place, copied, and its sidecar written only when the hot file is still the same inode / size / mtime (else the copy
  is left torn and pushed next round), so a 158 GB stats file never needs 158 GB of snapshot room on a RAM-backed hot.
* **Never deletes, never truncates.** A durable file is only overwritten when its sidecar equals the sha this ledger
  pushed last, or its bytes are a prefix of the new snapshot (a growing file; checked by hashing the snapshot's first
  ``size`` bytes against the durable sidecar, no durable read), or it has no sidecar (a torn push) and is not larger.
  Anything else (another pod's file, a fresh pod that did not restore it) is refused and reported.
* ``_hot/``, ``WRITERS/``, atomic-write temporaries (``.<name>.<host>.<pid>.<token>.tmp``) and ``*.sha256`` are never
  pushed; nor, unless ``globals [runner] push_stats`` (default false, :func:`push_stats`), the stage-1 moments
  (``stats/<pair>/<key>/moments.safetensors`` and ``moments`` resume slots; ``record.json`` is pushed), which restore
  then never copies back either: a pod without them recaptures (``kvt.paths.pushable``). Durable copies pushed
  earlier stay where they are.
* **Resume slots** (``resume/<owner_key>/<job_key>/<name>/{A,B}/``) are pushed latest-only: per checkpoint name, only the slot
  with the highest ``SLOT.json`` seq, only when its files match the shas ``SLOT.json`` lists (a consistent snapshot),
  with ``SLOT.json`` uploaded after the slot's files. The other slot on durable keeps the previous good state, so a
  torn push never destroys it (``Checkpoint.load`` verifies the shas). ``stale-*`` dirs are not pushed. ``resume`` =
  ``"all"`` | ``"none"`` | ``"moments"`` (only ``moments`` checkpoints, ``kvt.stats.capture.CKPT_NAME``) |
  ``"other"`` lets the runner push moments hourly and stage-2 state every 30 min.

**Restore** (durable -> hot; serial reader): only the relpaths asked for (files or directories; the DAG decides),
one file at a time; a durable file without a sidecar is incomplete and skipped; a hot file whose sha equals the
sidecar is kept (the push ledger answers without hashing when size and mtime match); a hot file that already extends
the durable one (prefix) is kept; any other differing hot file is moved aside to ``_hot/restore_displaced/`` (never
deleted) before the verified copy lands via tmp + rename. ``SLOT.json`` files are restored after their slot's files.
Restore writes only under ``$KVT_HOT`` (never durable -> durable) and records what it copied in the push ledger, so
the next push does not upload it back.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import itertools
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from kvt import paths
from kvt.store import atomic

log = logging.getLogger(__name__)

PROBE_TIMEOUT_S = 10
SLOT_FILE = "SLOT.json"          # kvt.store.checkpoint.SIDECAR
DIRECT_MIN = 1 << 30             # non-JSONL files this big are pushed without a hot snapshot (module doc)
MOMENTS_CKPT = paths.MOMENTS_CKPT  # kvt.stats.capture.CKPT_NAME
ResumeMode = Literal["all", "none", "moments", "other"]
_PROCESS_LOCK = threading.Lock()


class DurableUnavailable(RuntimeError):
    """The durable root did not answer a ``stat`` within the probe timeout."""


@dataclass
class SyncReport:
    """What one push / restore did (relpaths)."""

    copied: list[str] = field(default_factory=list)
    skipped: int = 0
    refused: list[tuple[str, str]] = field(default_factory=list)

    def __int__(self) -> int:
        return len(self.copied)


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
    """Sidecars and every dot-prefixed name are never synced: our atomic-write temporaries
    (``.<name>.<host>.<pid>.<token>.tmp``) and the in-progress sibling ``.tmpXXXXXX`` that safetensors' Rust writer
    (the ``tempfile`` crate) creates in the same directory while a file is being saved; no artifact is dot-named."""
    return name.endswith(".sha256") or name.startswith(".")


class PushLedger:
    """``_hot/push.sqlite``: what was pushed (or restored), by relpath."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = paths.push_ledger_path() if path is None else Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS files(relpath TEXT PRIMARY KEY, size INTEGER NOT NULL, "
                      "mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL, pushed REAL NOT NULL)")

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        try:
            yield c
        finally:
            c.close()

    def get(self, rel: str) -> tuple[int, int, str] | None:
        with self._conn() as c:
            r = c.execute("SELECT size, mtime_ns, sha256 FROM files WHERE relpath=?", (rel,)).fetchone()
        return None if r is None else (int(r[0]), int(r[1]), str(r[2]))

    def put(self, rel: str, size: int, mtime_ns: int, sha: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO files(relpath, size, mtime_ns, sha256, pushed) VALUES (?, ?, ?, ?, ?) "
                      "ON CONFLICT(relpath) DO UPDATE SET size=excluded.size, mtime_ns=excluded.mtime_ns, "
                      "sha256=excluded.sha256, pushed=excluded.pushed", (rel, size, mtime_ns, sha, time.time()))


def _sha_prefix(path: Path, n: int) -> str:
    h, left = hashlib.sha256(), n
    with open(path, "rb") as f:
        while left > 0:
            chunk = f.read(min(left, 8 * 1024 * 1024))
            if not chunk:
                break
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def push_stats() -> bool:
    """``globals [runner] push_stats``: whether stage-1 moments are pushed / restored at all (``paths.pushable``)."""
    from kvt.config.load import load_globals

    return load_globals().runner.push_stats


def _rel_of(path: Path, root: Path) -> str:
    return PurePosixPath(path.relative_to(root)).as_posix()


# ------------------------------------------------------------------------------------------------- push
def _hot_files(relpaths: Iterable[str] | None) -> list[str]:
    """Pushable hot files under ``relpaths`` (files or dirs; None = the whole hot tree), sorted."""
    root = paths.hot_root()
    starts = [root] if relpaths is None else [paths.hot(r) for r in relpaths]
    out: set[str] = set()
    for start in starts:
        if start.is_file():
            out.add(_rel_of(start, root))
            continue
        if not start.is_dir():
            continue
        for d, dirs, files in os.walk(start):
            dpath = Path(d)
            if dpath == root:
                dirs[:] = [x for x in dirs if x != paths.HOT_ONLY]
            for f in files:
                out.add(_rel_of(dpath / f, root))
    stats = push_stats()
    return sorted(r for r in out if paths.pushable(r, stats=stats) and not _skip_name(PurePosixPath(r).name))


def _resume_slot(rel: str) -> tuple[str, str, str, str] | None:
    """(owner_key, job_key, name, slot) of a ``resume/<owner>/<job>/<name>/<A|B>/<file>`` relpath, else None."""
    parts = PurePosixPath(rel).parts
    return parts[1:5] if len(parts) == 6 and parts[4] in ("A", "B") else None   # type: ignore[return-value]


class _Pusher:
    def __init__(self, ledger: PushLedger, report: SyncReport) -> None:
        self.ledger, self.report = ledger, report
        self.snap_dir = paths.push_snapshot_dir()
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self._n = itertools.count()

    def changed(self, rel: str) -> bool:
        st = paths.hot(rel).stat()
        row = self.ledger.get(rel)
        return row is None or (row[0], row[1]) != (st.st_size, st.st_mtime_ns)

    def snapshot(self, rel: str) -> tuple[Path, int, int, str]:
        """(snapshot path, source size, source mtime_ns, snapshot sha) of a consistent local copy of ``rel``."""
        src = paths.hot(rel)
        st = src.stat()
        snap = self.snap_dir / f"{os.getpid()}-{threading.get_ident()}-{next(self._n)}.snap"
        try:
            shutil.copyfile(src, snap)
        except BaseException:          # a full disk (ENOSPC) must not also leave the partial copy behind
            snap.unlink(missing_ok=True)
            raise
        return snap, st.st_size, st.st_mtime_ns, atomic.sha256_file(snap)

    def may_overwrite(self, rel: str, dest: Path, snap: Path, sha: str) -> tuple[bool, str]:
        """Whether ``dest`` may be replaced by the snapshot (module doc: never truncate another writer's file)."""
        if not dest.exists():
            return True, "new"
        dsha = atomic.read_sidecar(dest)
        if dsha == sha:
            return True, "same"
        row = self.ledger.get(rel)
        if row is not None and dsha is not None and dsha == row[2]:
            return True, "ours"
        dsize, ssize = dest.stat().st_size, snap.stat().st_size
        if dsha is None:
            return (dsize <= ssize), ("torn" if dsize <= ssize else f"durable has no sidecar and is larger "
                                      f"({dsize} > {ssize} bytes)")
        if dsize <= ssize and _sha_prefix(snap, dsize) == dsha:
            return True, "prefix"
        return False, f"durable copy differs and is not a prefix of hot ({dsize} vs {ssize} bytes)"

    def upload(self, rel: str, snap: Path, size: int, mtime_ns: int, sha: str) -> None:
        dest = paths.durable(rel)
        ok, why = self.may_overwrite(rel, dest, snap, sha)
        if not ok:
            log.warning("push refused for %s: %s", rel, why)
            self.report.refused.append((rel, why))
            return
        if why != "same":
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(snap, dest)
            atomic.write_sidecar(dest, sha)
            self.report.copied.append(rel)
        else:
            self.report.skipped += 1
        self.ledger.put(rel, size, mtime_ns, sha)

    def push_direct(self, rel: str) -> None:
        """A big file written once (module doc): hash in place, copy, sidecar only if the file did not change."""
        src = paths.hot(rel)
        st = src.stat()
        sha = atomic.sha256_file(src)
        dest = paths.durable(rel)
        ok, why = self.may_overwrite(rel, dest, src, sha)
        if not ok:
            log.warning("push refused for %s: %s", rel, why)
            self.report.refused.append((rel, why))
            return
        if why != "same":
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        after = src.stat()
        if (after.st_ino, after.st_size, after.st_mtime_ns) != (st.st_ino, st.st_size, st.st_mtime_ns):
            log.info("push: %s changed while it was copied; pushed next round", rel)
            return
        if why != "same":
            atomic.write_sidecar(dest, sha)
            self.report.copied.append(rel)
        else:
            self.report.skipped += 1
        self.ledger.put(rel, st.st_size, st.st_mtime_ns, sha)

    def push_file(self, rel: str) -> None:
        if not self.changed(rel):
            self.report.skipped += 1
            return
        if not rel.endswith(".jsonl") and paths.hot(rel).stat().st_size >= DIRECT_MIN:
            self.push_direct(rel)
            return
        snap, size, mtime_ns, sha = self.snapshot(rel)
        try:
            self.upload(rel, snap, size, mtime_ns, sha)
        finally:
            snap.unlink(missing_ok=True)

    def push_slot(self, slot_rels: list[str]) -> None:
        """One resume slot: files first, ``SLOT.json`` last, only as a consistent snapshot."""
        side = next(r for r in slot_rels if r.endswith("/" + SLOT_FILE))
        others = [r for r in slot_rels if r != side]
        if not self.changed(side) and not any(self.changed(r) for r in others):
            self.report.skipped += len(slot_rels)
            return
        snaps: list[tuple[str, Path, int, int, str]] = []
        try:
            s_snap = self.snapshot(side)
            snaps.append((side, *s_snap))
            meta = json.loads(s_snap[0].read_bytes())
            want = dict(meta.get("files", {}))
            for r in others:
                snaps.append((r, *self.snapshot(r)))
            got = {PurePosixPath(r).name: sha for r, _, _, _, sha in snaps[1:]}
            if any(got.get(name) != sha for name, sha in want.items()):
                log.info("resume slot %s changed during the snapshot; pushed next round", side)
                return
            for r, snap, size, mtime_ns, sha in [*snaps[1:], snaps[0]]:
                self.upload(r, snap, size, mtime_ns, sha)
        finally:
            for _, snap, *_ in snaps:
                snap.unlink(missing_ok=True)


def _newest_slots(rels: list[str], mode: ResumeMode) -> tuple[list[str], list[list[str]]]:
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
        name = key[2]
        if mode == "none" or (mode == "moments" and name != MOMENTS_CKPT) or (mode == "other" and name == MOMENTS_CKPT):
            continue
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


def push(relpaths: Iterable[str] | None = None, *, resume: ResumeMode = "all", probe_first: bool = True) -> int:
    """Push new / changed hot files (all when None); returns files copied (see :func:`push_report`)."""
    return int(push_report(relpaths, resume=resume, probe_first=probe_first))


def push_report(relpaths: Iterable[str] | None = None, *, resume: ResumeMode = "all",
                probe_first: bool = True) -> SyncReport:
    """Push (module doc) and return what was copied, skipped and refused."""
    report = SyncReport()
    with io_stream():
        if probe_first:
            probe()
        rels = _hot_files(None if relpaths is None else list(relpaths))
        files, slots = _newest_slots(rels, resume)
        pusher = _Pusher(PushLedger(), report)
        for rel in files:
            try:
                pusher.push_file(rel)
            except FileNotFoundError:
                log.info("push: %s vanished before it was copied", rel)
        for slot in slots:
            try:
                pusher.push_slot(sorted(slot))
            except FileNotFoundError:
                log.info("push: resume slot %s vanished", slot[0])
    return report


# ------------------------------------------------------------------------------------------------- restore
RESTORE_SKIP_DIRS = frozenset({"_raw"})
"""Durable dirs a restore never walks: ``_raw`` = an answer set's per-row provider responses (audit / resume of a
generation run on the pod that made them; ``rows.jsonl`` is the artifact). Listing 1,380 of them on geesefs hung the
restore for 15+ min (2026-10-23)."""


def _durable_files(relpaths: Iterable[str]) -> list[str]:
    """Durable data files under ``relpaths`` (files or dirs), sidecars and temporaries excluded; within a dir the
    resume ``SLOT.json`` comes after its slot's files."""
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
                dirs[:] = sorted(x for x in dirs if x not in RESTORE_SKIP_DIRS)
                cand += [_rel_of(Path(d) / f, root) for f in sorted(files)]
        else:
            continue
        for r in cand:
            name = PurePosixPath(r).name
            if r not in seen and paths.pushable(r, stats=stats) and not _skip_name(name):
                seen.add(r)
                out.append(r)
    return sorted(out, key=lambda r: (str(PurePosixPath(r).parent), PurePosixPath(r).name == SLOT_FILE, r))


def _copy_verified(src: Path, dest: Path, want: str) -> bool:
    """Copy ``src`` to ``dest`` on hot via tmp + rename, hashing on the way; False (and no change) on a mismatch."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic.tmp_path(dest)
    h = hashlib.sha256()
    try:
        with open(tmp, "wb") as out:
            for chunk in atomic.iter_chunks(src, chunk_size=8 * 1024 * 1024):
                h.update(chunk)
                out.write(chunk)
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


def restore(relpaths: Iterable[str]) -> int:
    """Copy the durable files under ``relpaths`` to hot (module doc); returns files copied."""
    return int(restore_report(relpaths))


def restore_report(relpaths: Iterable[str], *, probe_first: bool = True) -> SyncReport:
    """Restore (module doc) and return what was copied, skipped and refused."""
    hot_root, dur_root = paths.hot_root().resolve(), paths.durable_root().resolve()
    if hot_root == dur_root or dur_root in hot_root.parents or hot_root in dur_root.parents:
        raise ValueError(f"restore copies durable -> hot only; {hot_root} and {dur_root} overlap")
    report = SyncReport()
    with io_stream():
        if probe_first:
            probe()
        ledger = PushLedger()
        for rel in _durable_files(list(relpaths)):
            src, dest = paths.durable(rel), paths.hot(rel)
            want = atomic.read_sidecar(src)
            if want is None:
                report.refused.append((rel, "durable file has no sidecar (incomplete push); skipped"))
                continue
            if dest.exists():
                st = dest.stat()
                row = ledger.get(rel)
                have = row[2] if row is not None and (row[0], row[1]) == (st.st_size, st.st_mtime_ns) else \
                    atomic.sha256_file(dest)
                if have == want:
                    ledger.put(rel, st.st_size, st.st_mtime_ns, have)
                    report.skipped += 1
                    continue
                dsize = src.stat().st_size
                if st.st_size > dsize and _sha_prefix(dest, dsize) == want:
                    report.skipped += 1          # hot already extends the durable copy
                    continue
                aside = paths.restore_displaced_dir() / f"{rel}.{int(time.time())}"
                aside.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dest, aside)
                log.warning("restore: hot %s differed from durable; kept at %s", rel, aside)
            if not _copy_verified(src, dest, want):
                report.refused.append((rel, "durable file does not match its sidecar; skipped"))
                continue
            st = dest.stat()
            ledger.put(rel, st.st_size, st.st_mtime_ns, want)
            report.copied.append(rel)
    return report
