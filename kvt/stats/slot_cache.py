"""Per-model captured slots on hot disk (``<hot>/_hot/slots``): one safetensors entry per (model, doc tokens, stride)
holding ``ModelAdapter.capture_slots`` exactly as computed, so a hit is bitwise the prefill's tensors. The model key
hashes identity, slot scheme, dtype, slot code and library versions (a change is a miss, never stale). LRU-evicted
within ``DISK_SHARE`` of free hot disk; any unreadable or mismatched entry is a miss."""

from __future__ import annotations

import contextlib
import functools
import importlib
import json
import logging
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor

from kvt import paths
from kvt.config.keys import h16
from kvt.models.base import ModelAdapter, Slots
from kvt.store import atomic

log = logging.getLogger(__name__)

SLOTS_FORMAT = "kvt-slots-v1"
DISK_SHARE = 0.5  # share of (free hot disk + the cache's own bytes)
ENTRY_SHARE = 0.25  # largest entry, as a share of that budget
READ_THREADS = 8  # parallel preads per read
ALIGN = 4096  # data offset of an entry (page-aligned reads)
PIECE = 64 << 20
SLOT_CODE = ("kvt.models.base", "kvt.models.rope", "kvt.models.fuse", "kvt.models.fp8_dequant")
_ST = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}


def root() -> Path:
    return paths.hot_only() / "slots"


def enabled() -> bool:
    """True only with ``KVT_SLOT_CACHE=on`` (it may fill half the free hot disk)."""
    return paths.slot_cache_on()


@functools.cache
def _code_sha(module: str) -> str:
    return h16([atomic.sha256_file(Path(importlib.import_module(m).__file__))  # type: ignore[arg-type]
                for m in (module, *SLOT_CODE)])


@functools.cache
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=READ_THREADS, thread_name_prefix="kvt-slot-read")


class SlotCache:
    """One model's entries at one stride."""

    def __init__(self, adapter: ModelAdapter, stride: int) -> None:
        import transformers

        self.adapter, self.stride = adapter, int(stride)
        cls = type(adapter)
        tag = getattr(adapter, "slot_cache_tag", None)  # extra slots switched on get own entries
        self.dir = root() / h16({"format": SLOTS_FORMAT, "model": adapter.spec.identity(),
                                 "scheme": getattr(cls, "SLOT_SCHEME", cls.__qualname__),
                                 "dtype": str(adapter.dtype), "code": _code_sha(cls.__module__),
                                 "torch": torch.__version__, "transformers": transformers.__version__,
                                 **({"tag": tag} if tag else {})})
        self.names = [(s, layer) for s in adapter.cache.slot_names for layer in adapter.cache.slot(s).layers]
        self.enabled = enabled()

    def path(self, ids: Sequence[int]) -> Path:
        return self.dir / f"{h16(list(ids))}-s{self.stride}.safetensors"

    # ---------------------------------------------------------------------------------------------- read
    def header(self, path: Path) -> tuple[int, dict[str, tuple[int, int]]] | None:
        """(rows, name -> (data offset, row bytes)) of an entry of this model, or None (miss)."""
        if not self.enabled:
            return None
        try:
            with open(path, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                head = json.loads(fh.read(n))
        except (OSError, ValueError):
            return None
        meta = head.pop("__metadata__", {})
        want = {f"{s}.{layer}" for s, layer in self.names}
        if meta.get("format") != SLOTS_FORMAT or set(head) != want:
            return None
        rows = int(meta["rows"])
        out = {}
        for name, info in head.items():
            r, w = info["shape"]
            if r != rows or w != self.adapter.cache.slot(name.split(".")[0]).width or info["dtype"] != _ST.get(
                    self.adapter.dtype):
                return None
            out[name] = (8 + n + int(info["data_offsets"][0]), w * self.adapter.dtype.itemsize)
        return rows, out

    def read(self, path: Path, layout: dict[str, tuple[int, int]], r0: int, r1: int) -> dict[str, Tensor]:
        """Rows [r0, r1) of every tensor as (pinned) host tensors; OSError on a failed read."""
        dtype, pin = self.adapter.dtype, torch.cuda.is_available()
        jobs, out = [], {}
        for name, (off, rb) in layout.items():
            out[name] = t = torch.empty(r1 - r0, rb // dtype.itemsize, dtype=dtype, pin_memory=pin)
            view, n = memoryview(t.view(torch.uint8).numpy()).cast("B"), (r1 - r0) * rb
            jobs += [(view[p:p + PIECE], off + r0 * rb + p) for p in range(0, n, PIECE)]
        fd = os.open(path, os.O_RDONLY)
        try:
            def one(job: tuple[memoryview, int]) -> None:
                if os.preadv(fd, [job[0]], job[1]) != len(job[0]):
                    raise OSError(f"{path}: short read")
            list(_pool().map(one, jobs))
        finally:
            os.close(fd)
        with contextlib.suppress(OSError):
            os.utime(path)  # LRU: a hit refreshes mtime
        return out

    def to_slots(self, host: dict[str, Tensor]) -> Slots:
        """Host tensors of :meth:`read` as slots [1, rows, width] on each layer's device."""
        a = self.adapter
        out: Slots = {s: [None] * a.cache.n_layers for s in a.cache.slot_names}
        for s, layer in self.names:
            out[s][layer] = host[f"{s}.{layer}"].to(a.layer_devices[layer], non_blocking=True)[None]
        return out

    # ---------------------------------------------------------------------------------------------- write
    def write(self, path: Path, pieces: Sequence[dict[str, Tensor]], ready: Sequence[object]) -> None:
        """Write one doc's host pieces (after their ``ready`` CUDA events) as an entry, evicting to the budget. Best
        effort: a failure logs and leaves no entry."""
        for ev in ready:
            ev.synchronize()                                   # type: ignore[attr-defined]
        rows = sum(int(next(iter(p.values())).shape[0]) for p in pieces)
        head: dict[str, object] = {}
        at = 0
        for s, layer in self.names:
            w = self.adapter.cache.slot(s).width
            n = rows * w * self.adapter.dtype.itemsize
            head[f"{s}.{layer}"] = {"dtype": _ST[self.adapter.dtype], "shape": [rows, w], "data_offsets": [at, at + n]}
            at += n
        head["__metadata__"] = {"format": SLOTS_FORMAT, "rows": str(rows)}
        text = json.dumps(head).encode()
        text += b" " * (-(8 + len(text)) % ALIGN)
        try:
            if not self._make_room(8 + len(text) + at):
                return
            with atomic.atomic_target(path) as tmp:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                try:
                    _write_all(fd, len(text).to_bytes(8, "little") + text)
                    for s, layer in self.names:
                        for p in pieces:
                            _write_all(fd, memoryview(p[f"{s}.{layer}"].contiguous().view(torch.uint8).numpy()))
                finally:
                    os.close(fd)
        except OSError as e:
            log.warning("slot cache: could not write %s (%r); the doc will be prefilled again", path, e)

    def _make_room(self, nbytes: int) -> bool:
        """Evict LRU entries (every model's) until ``nbytes`` fit the budget; False = never fits."""
        top = root()
        top.mkdir(parents=True, exist_ok=True)
        entries = []
        for d in top.iterdir():
            if d.is_dir():
                for f in d.iterdir():
                    if f.suffix == ".safetensors" and not f.name.startswith("."):
                        try:
                            st = f.stat()
                        except FileNotFoundError:
                            continue
                        entries.append((st.st_mtime, st.st_size, f))
        held = sum(size for _t, size, _f in entries)
        budget = DISK_SHARE * (shutil.disk_usage(top).free + held)
        if nbytes > ENTRY_SHARE * budget:
            log.warning("slot cache: a %.1f GB entry exceeds %.0f%% of the %.1f GB budget; not cached", nbytes / 1e9,
                        100 * ENTRY_SHARE, budget / 1e9)
            return False
        for _t, size, f in sorted(entries):
            if held + nbytes <= budget:
                break
            f.unlink(missing_ok=True)
            held -= size
        return True


def _write_all(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
