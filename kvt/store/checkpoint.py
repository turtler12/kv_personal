"""``Checkpoint(job_key, fields)``: crash-resume state of one unit, as tensors + JSON in alternating A / B slots.

``save`` writes the slot NOT holding the newest valid state, ``SLOT.json`` (seq, fields, file sha256s) last, so a
crash leaves the last good state intact. ``load`` returns the valid slot with the highest seq; a ``fields`` mismatch
is a clean start that keeps the old state aside. Use :func:`hexf` for floats a resume must reproduce bit-exactly."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from kvt.store import atomic

log = logging.getLogger(__name__)

SLOTS = ("A", "B")
TENSORS = "tensors.safetensors"
STATE = "state.json"
SIDECAR = "SLOT.json"
RANK_MARK = "@rank"
"""Per-rank state is named ``<name>@rank<r>of<world>`` (``kvt.train.parallel.rank_name``)."""


def hexf(x: float) -> str:
    """Bit-exact float for a JSON state (``float.hex``)."""
    return float(x).hex()


def unhexf(s: str) -> float:
    return float.fromhex(s)


def _normalise(fields: Mapping[str, object]) -> dict[str, object]:
    return json.loads(json.dumps(dict(fields), sort_keys=True, allow_nan=False))


def _fields_hash(fields: object) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class _SlotInfo:
    slot: str
    seq: int
    fields: object
    files: Mapping[str, str]


class Checkpoint:
    """Resume state of one job under ``root`` (default ``hot(resume_rel(owner, job_key))``; exactly one of the two)."""

    def __init__(self, job_key: str, fields: Mapping[str, object], *, owner: str | None = None,
                 root: Path | None = None) -> None:
        if not job_key or "/" in job_key:
            raise ValueError(f"bad job_key {job_key!r}")
        if (owner is None) == (root is None):
            raise ValueError("Checkpoint needs exactly one of owner= (the owning artifact key) or root=")
        self.job_key = job_key
        self.fields = _normalise(fields)
        if root is None:
            from kvt import paths

            root = paths.hot(paths.resume_rel(owner, job_key))   # type: ignore[arg-type]
        self.root = Path(root)
        self._current: dict[str, tuple[str, int]] = {}  # name -> (slot, seq) last saved / loaded by this object

    # -- public -----------------------------------------------------------------------------------------------------
    def save(self, name: str, tensors: Mapping[str, Tensor], state: Mapping[str, object]) -> None:
        """Atomically save ``(tensors, state)`` as the newest state of ``name``."""
        _check_name(name)
        ndir = self.root / name
        infos = {i.slot: i for i in (self._info(name, s) for s in SLOTS) if i is not None}
        newest = self._newest_valid(name, infos)
        target = "B" if newest == "A" else "A"
        seq = 1 + max((i.seq for i in infos.values()), default=0)
        self._keep_stale(name, infos, newest)
        sdir = ndir / target
        sdir.mkdir(parents=True, exist_ok=True)
        side = sdir / SIDECAR
        if side.exists():
            os.unlink(side)
            atomic.fsync_dir(sdir)
        atomic.save_safetensors_atomic(sdir / TENSORS, tensors, {"job_key": self.job_key, "name": name})
        state_bytes = atomic.dumps_json(dict(state), indent=None, allow_nan=True).encode("utf-8")
        atomic.write_bytes_atomic(sdir / STATE, state_bytes)
        files = {TENSORS: atomic.sha256_file(sdir / TENSORS), STATE: atomic.sha256_bytes(state_bytes)}
        atomic.write_json_atomic(side, {"seq": seq, "job_key": self.job_key, "name": name, "fields": self.fields,
                                        "files": files, "saved": _now()})
        self._current[name] = (target, seq)

    def load(self, name: str) -> tuple[dict[str, Tensor], dict[str, object]] | None:
        """``(tensors, state)`` of the newest valid slot of ``name``, or None (nothing saved, torn, or ``fields``
        mismatch)."""
        _check_name(name)
        infos = [i for i in (self._info(name, s) for s in SLOTS) if i is not None]
        for info in sorted(infos, key=lambda i: -i.seq):
            if info.fields != self.fields:
                log.warning("%s/%s slot %s seq %d: fields differ from this run; starting clean (old state kept)",
                            self.root, name, info.slot, info.seq)
                continue
            got = self._read_slot(name, info)
            if got is not None:
                self._current[name] = (info.slot, info.seq)
                return got
        return None

    def names(self) -> tuple[str, ...]:
        """Checkpoint names with at least one completed slot (``SLOT.json`` present), sorted."""
        if not self.root.is_dir():
            return ()
        return tuple(sorted(p.name for p in self.root.iterdir()
                            if p.is_dir() and any((p / s / SIDECAR).is_file() for s in SLOTS)))

    # -- internals --------------------------------------------------------------------------------------------------
    def _info(self, name: str, slot: str) -> _SlotInfo | None:
        try:
            raw = atomic.read_json(self.root / name / slot / SIDECAR)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            log.warning("%s/%s/%s: unreadable %s (%r); slot ignored", self.root, name, slot, SIDECAR, e)
            return None
        if not (isinstance(raw, dict) and isinstance(raw.get("seq"), int) and isinstance(raw.get("files"), dict)):
            log.warning("%s/%s/%s: malformed %s; slot ignored", self.root, name, slot, SIDECAR)
            return None
        return _SlotInfo(slot, raw["seq"], raw.get("fields"), raw["files"])

    def _files_ok(self, name: str, info: _SlotInfo) -> bool:
        sdir = self.root / name / info.slot
        try:
            return all(atomic.sha256_file(sdir / f) == info.files.get(f) for f in (TENSORS, STATE))
        except FileNotFoundError:
            return False

    def _newest_valid(self, name: str, infos: Mapping[str, _SlotInfo]) -> str | None:
        """The slot holding the newest valid state of this run's fields, or None."""
        cur = self._current.get(name)
        if cur is not None and cur[0] in infos and infos[cur[0]].seq == cur[1]:
            return cur[0]
        for info in sorted(infos.values(), key=lambda i: -i.seq):
            if info.fields == self.fields and self._files_ok(name, info):
                return info.slot
        return None

    def _keep_stale(self, name: str, infos: dict[str, _SlotInfo], newest: str | None) -> None:
        """Before the first save over a mismatching state, move its newest slot aside so it is kept."""
        stale = [i for i in infos.values() if i.fields != self.fields]
        if not stale:
            return
        top = max(stale, key=lambda i: i.seq)
        if newest is not None and infos[newest].seq > top.seq:
            return  # this run has saved since; the old state was kept already
        dest = self.root / name / f"stale-{_fields_hash(top.fields)}-seq{top.seq}"
        if dest.exists():
            dest = dest.with_name(f"{dest.name}-{os.getpid()}-{int(time.time())}")
        os.rename(self.root / name / top.slot, dest)
        log.warning("%s/%s: state saved with other fields moved to %s", self.root, name, dest)
        del infos[top.slot]
        # the remaining slot (if mismatching too) is simply overwritten below

    def _read_slot(self, name: str, info: _SlotInfo) -> tuple[dict[str, Tensor], dict[str, object]] | None:
        sdir = self.root / name / info.slot
        try:
            tbuf = atomic.read_bytes(sdir / TENSORS)
            sbuf = atomic.read_bytes(sdir / STATE)
            if atomic.sha256_bytes(tbuf) != info.files.get(TENSORS) or atomic.sha256_bytes(sbuf) != info.files.get(
                    STATE):
                log.warning("%s/%s slot %s seq %d: file sha mismatch (torn); trying the other slot", self.root, name,
                            info.slot, info.seq)
                return None
            tensors, _ = atomic.parse_safetensors(tbuf, name=str(sdir / TENSORS))
            state = json.loads(bytes(sbuf).decode("utf-8"))
        except (OSError, ValueError) as e:
            log.warning("%s/%s slot %s seq %d: unreadable (%r); trying the other slot", self.root, name, info.slot,
                        info.seq, e)
            return None
        return tensors, state


def saved_world(roots: Iterable[Path], unmarked: Iterable[str] = ()) -> int | None:
    """The TP world of the newest per-rank state saved under ``roots`` (``unmarked`` names: world 1; None: none)."""
    plain = set(unmarked)
    best: tuple[float, int] | None = None
    for root in roots:
        for p in root.iterdir() if root.is_dir() else ():
            m = re.fullmatch(rf".+{re.escape(RANK_MARK)}\d+of(\d+)", p.name)
            sides = [f for f in (p / s / SIDECAR for s in SLOTS) if f.is_file()]
            if (m or p.name in plain) and sides:
                t = max(f.stat().st_mtime for f in sides)
                if best is None or t > best[0]:
                    best = (t, int(m[1]) if m else 1)
    return None if best is None else best[1]


def _check_name(name: str) -> None:
    if not name or "/" in name or name.startswith((".", "stale-")):
        raise ValueError(f"bad checkpoint name {name!r}")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
