"""``Checkpoint(job_key, fields)``: crash-resume state of one resumable unit (moments pass, select_k, NRMSE, stage 2,
attn_calib, control), as tensors + JSON state in alternating A / B slots.

Layout (SCHEMAS.md "Checkpoint A/B slots"): ``resume/<owner_key>/<job_key>/<name>/{A,B}/`` on hot
(``kvt.paths.resume_rel``; ``owner_key`` = the stats / run / control key the state belongs to), each slot holding
``tensors.safetensors``, ``state.json`` and ``SLOT.json``. ``SLOT.json`` = ``{"seq", "job_key", "name", "fields",
"files": {file: sha256}, "saved"}`` is written LAST, so a slot without it is incomplete.

* ``save`` writes into the slot that does NOT hold the newest valid state: it deletes that slot's ``SLOT.json``
  first, writes both files atomically, then ``SLOT.json`` with ``seq`` = 1 + the highest seq seen. A crash at any
  point leaves the other slot (the last good state) untouched; so does a torn push of the slot being written.
* ``load`` returns ``(tensors, state)`` of the valid slot with the highest seq, else None. Valid = ``SLOT.json``
  present and readable, ``fields`` equal to this run's, and both files' sha256 equal to the recorded ones.
* ``fields`` = everything the saved state depends on beyond ``job_key`` (compared after a JSON round trip). A
  mismatch is a clean start (``load`` -> None) that keeps the old state: the first ``save`` moves the newest
  mismatching slot aside to ``<name>/stale-<fields hash>-seq<seq>/`` (a rename on hot) and reuses the other.
* The state is plain JSON (tuples come back as lists); store floats with :func:`hexf` where a resumed run must take
  bit-identical decisions. Tensors come back on CPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Mapping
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
    """Resume state of one job (module doc) under ``root``, the job directory: by default
    ``hot(resume_rel(owner, job_key))`` (exactly one of ``owner`` / ``root``)."""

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
        """Atomically save ``(tensors, state)`` as the newest state of ``name`` (module doc)."""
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
        """``(tensors, state)`` of the newest valid slot of ``name``, or None (nothing saved, every slot torn, or a
        ``fields`` mismatch: a clean start that keeps the old files)."""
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
        """The slot holding the newest valid state of this run's fields (cached after a save / load by this object,
        else verified by sha), or None."""
        cur = self._current.get(name)
        if cur is not None and cur[0] in infos and infos[cur[0]].seq == cur[1]:
            return cur[0]
        for info in sorted(infos.values(), key=lambda i: -i.seq):
            if info.fields == self.fields and self._files_ok(name, info):
                return info.slot
        return None

    def _keep_stale(self, name: str, infos: dict[str, _SlotInfo], newest: str | None) -> None:
        """Before the first save over a mismatching state, move its newest slot aside so it is kept (module doc)."""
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


def _check_name(name: str) -> None:
    if not name or "/" in name or name.startswith((".", "stale-")):
        raise ValueError(f"bad checkpoint name {name!r}")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
