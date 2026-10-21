"""The teacher memo (``kvt.train.base.TeacherMemo``): teacher outputs keyed by ``teacher_key`` in a GPU tier, then a
host-RAM tier, and, for held-out examples, on hot disk (``_hot/teacher/<receiver>/<teacher_key>.safetensors``) so a
restart or a refit of the same data skips every held-out teacher pass.

Exact: the teacher forward is an inference pass (deterministic), so a replayed output equals a recomputed one. A put
fills the GPU tier while ``gpu_gb`` allows (the tensors themselves, no copy), else the host tier while ``host_gb``
allows, else keeps nothing in memory; a held-out put is ALSO written to disk (once; atomic) when ``disk_dir`` is set.
A get looks in memory, then on disk (a disk hit is promoted into a memory tier when it fits). Logits keep the dtype the
teacher produced (bf16 on a bf16 receiver: the old memo did the same; losses cast to fp32). Per-layer traces are never
memoised (stored outputs carry ``trace = None``).

Training on CUDA, nothing of a put waits on the host:

* the host tier is page-locked memory carved out of :class:`PinnedArena` slabs, filled by an async copy on a side
  stream (a get waits for that copy's event only). A fresh pinned buffer per entry would cost ~0.5 ms/MB on the
  critical path (``cudaHostAlloc`` faults the pages in while holding the driver lock, stalling every launch) and 1.7x
  its size (the pinned allocator rounds to a power of two); a slab is faulted in on a background thread (no CUDA
  call), then registered with ``cudaHostRegister`` (~0.07 ms/MB), one slab ahead of its use;
* held-out disk writes run on one writer thread (at most ``MAX_WRITES`` in flight, each holding its tensors); a
  failed write raises at the next put / get or at :meth:`TeacherCache.flush`.

:func:`memo_for` sizes the two memory tiers from ``SpeedConfig`` (explicit GB, or ``"auto"`` = a share of the free
memory, capped at what the run can use).
"""

from __future__ import annotations

import weakref
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor

from kvt.config.schema import SpeedConfig
from kvt.models.placement import free_bytes
from kvt.store import atomic
from kvt.train.base import TeacherOut

GiB = 2 ** 30
AUTO_GPU_SHARE = 0.15       # "auto" GPU tier: this share of the free device memory after the models loaded
AUTO_HOST_SHARE = 0.25      # "auto" host tier: this share of MemAvailable
SLAB_BYTES = 2 ** 32        # page-locked host slab of the host tier (ops: registration granularity)
ALIGN = 4096                # byte alignment of an entry inside a slab
HOST_REGISTER_PORTABLE = 1  # cudaHostRegisterPortable: pinned for every device's context (multi-GPU placements)
MAX_WRITES = 4              # held-out disk writes in flight (ops: bounds the memory they hold)
FIELDS = ("logits", "topk_values", "topk_indices")


def _tensors(out: TeacherOut) -> dict[str, Tensor]:
    if out.logits is not None:
        return {"logits": out.logits}
    if out.topk_values is None or out.topk_indices is None:
        raise ValueError("TeacherOut has neither logits nor a top-K support")
    return {"topk_values": out.topk_values, "topk_indices": out.topk_indices}


def _nbytes(out: TeacherOut) -> int:
    return sum(t.numel() * t.element_size() for t in _tensors(out).values())


def _out(tensors: dict[str, Tensor]) -> TeacherOut:
    return TeacherOut(**{f: tensors.get(f) for f in FIELDS}, trace=None)


def _aligned(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


class PinnedArena:
    """``budget`` bytes of page-locked host memory in slabs of at most ``SLAB_BYTES``, handed out as aligned views
    (never freed one by one: the memo lives as long as its run; an entry that does not fit the rest of a slab starts
    the next one). Nothing is allocated before the first ``take`` (a run whose entries all fit the GPU tier pins
    nothing); from then on the next slab is allocated, faulted in and registered on a background thread while the
    current one fills. The slabs are unregistered when the arena is garbage collected (before their memory can be
    freed)."""

    def __init__(self, budget: int) -> None:
        self.left = budget
        self._slab: Tensor | None = None
        self._at = 0
        self._slabs: list[Future[Tensor]] = []
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="kvt-pin")
        self._next: Future[Tensor] | None = None
        weakref.finalize(self, _unregister, self._slabs)

    def _ahead(self) -> Future[Tensor] | None:
        size = min(SLAB_BYTES, self.left)
        if size <= 0:
            return None
        self.left -= size
        self._slabs.append(self._pool.submit(_pinned, size))
        return self._slabs[-1]

    def take(self, nbytes: int) -> Tensor | None:
        """A pinned uint8 view of ``nbytes`` bytes, or None when the budget cannot hold it."""
        need = _aligned(nbytes)
        if not self._slabs:
            self._next = self._ahead()
        while self._slab is None or self._at + need > self._slab.numel():
            if self._next is None:
                return None
            self._slab, self._at = self._next.result(), 0
            self._next = self._ahead()
        view = self._slab[self._at:self._at + nbytes]
        self._at += need
        return view


def _pinned(size: int) -> Tensor:
    """``size`` bytes of host memory, faulted in (no CUDA call, so no driver lock), then page-locked."""
    cudart = torch.cuda.cudart()
    slab = torch.empty(size, dtype=torch.uint8).zero_()
    err = cudart.cudaHostRegister(slab.data_ptr(), size, HOST_REGISTER_PORTABLE)
    if err != cudart.cudaError.success:
        raise RuntimeError(f"cudaHostRegister of {size} bytes failed: {err}")
    return slab


def _unregister(slabs: list[Future[Tensor]]) -> None:
    """Unregister every slab (waiting for one still being prepared) before its memory can be freed."""
    for fut in slabs:
        try:
            slab = fut.result()
        except Exception:          # noqa: BLE001 - a slab that never registered has nothing to undo
            continue
        torch.cuda.cudart().cudaHostUnregister(slab.data_ptr())
    slabs.clear()


class TeacherCache:
    """GPU -> host -> hot-disk teacher memo (module doc). ``device`` = the GPU tier's device (the train device)."""

    def __init__(self, *, gpu_gb: float, host_gb: float, disk_dir: Path | None,
                 device: str | torch.device = "cpu") -> None:
        self.gpu_budget, self.host_budget = int(gpu_gb * GiB), int(host_gb * GiB)
        self.disk_dir = None if disk_dir is None else Path(disk_dir)
        self.device = torch.device(device)
        self._gpu: dict[str, TeacherOut] = {}
        self._host: dict[str, tuple[TeacherOut, torch.cuda.Event | None]] = {}
        self.gpu_bytes = self.host_bytes = 0
        self.hits = self.disk_hits = self.misses = 0
        self._cuda = self.device.type == "cuda"
        self._arena = PinnedArena(self.host_budget) if self._cuda and self.host_budget > 0 else None
        self._stream = torch.cuda.Stream(self.device) if self._cuda else None
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="kvt-memo-write") if self._cuda else None
        self._writes: deque[Future[None]] = deque()

    def _path(self, key: str) -> Path | None:
        return None if self.disk_dir is None else self.disk_dir / f"{key}.safetensors"

    # ---------------------------------------------------------------------------------------------- tiers
    def _to_host(self, out: TeacherOut) -> tuple[TeacherOut, torch.cuda.Event | None] | None:
        """``out`` in the host tier: pinned arena views filled asynchronously (CUDA), or plain CPU copies."""
        if self._arena is None:
            return _out({k: t.detach().to("cpu", copy=True) for k, t in _tensors(out).items()}), None
        assert self._stream is not None
        views = {}
        for k, t in _tensors(out).items():
            raw = self._arena.take(t.numel() * t.element_size())
            if raw is None:
                return None
            views[k] = raw.view(t.dtype).view(t.shape)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._stream):
            for k, t in _tensors(out).items():
                views[k].copy_(t.detach(), non_blocking=True)
                if t.is_cuda:
                    t.record_stream(self._stream)
            done = self._stream.record_event()
        return _out(views), done

    def _remember(self, key: str, out: TeacherOut) -> bool:
        nb = _nbytes(out)
        if self.gpu_bytes + nb <= self.gpu_budget:
            self._gpu[key] = _out({k: t.detach().to(self.device) for k, t in _tensors(out).items()})
            self.gpu_bytes += nb
            return True
        if self.host_bytes + nb <= self.host_budget and (held := self._to_host(out)) is not None:
            self._host[key] = held
            self.host_bytes += nb
            return True
        return False

    def _memory(self, key: str) -> TeacherOut | None:
        out = self._gpu.get(key)
        if out is not None:
            return out
        held = self._host.get(key)
        if held is None:
            return None
        if held[1] is not None:
            held[1].synchronize()         # that entry's copy only (long done by the time an entry is replayed)
        return held[0]

    # ---------------------------------------------------------------------------------------------- disk
    def _write(self, key: str, path: Path, out: TeacherOut, done: torch.cuda.Event | None) -> None:
        if done is not None:
            done.synchronize()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.save_safetensors_atomic(path, {k: t.detach().cpu() for k, t in _tensors(out).items()},
                                       {"format": "kvt-teacher-v1", "key": key})

    def _reap(self) -> None:
        while self._writes and self._writes[0].done():
            self._writes.popleft().result()          # a failed write raises here

    def flush(self) -> None:
        """Wait for every disk write in flight (raising a failed one's error)."""
        while self._writes:
            self._writes.popleft().result()

    # ---------------------------------------------------------------------------------------------- memo
    def get(self, key: str) -> TeacherOut | None:
        self._reap()
        out = self._memory(key)
        if out is not None:
            self.hits += 1
            return out
        path = self._path(key)
        if path is not None and path.is_file():
            try:
                tensors, _ = atomic.load_safetensors(path)
            except (OSError, ValueError):
                tensors = None            # torn / unreadable: recompute (and rewrite on the next put)
            if tensors is not None:
                out = _out(tensors)
                self.disk_hits += 1
                self._remember(key, out)
                return self._memory(key) or out
        self.misses += 1
        return None

    def put(self, key: str, out: TeacherOut, *, heldout: bool) -> None:
        self._reap()
        if key not in self._gpu and key not in self._host:
            self._remember(key, out)
        path = self._path(key)
        if not heldout or path is None or path.is_file():
            return
        held = self._host.get(key)
        src, done = (held if held is not None else (self._gpu.get(key) or out, None))
        if self._writer is None:
            self._write(key, path, src, done)
            return
        while len(self._writes) >= MAX_WRITES:
            self._writes.popleft().result()
        self._writes.append(self._writer.submit(self._write, key, path, src, done))

    def nbytes(self) -> int:
        return self.gpu_bytes + self.host_bytes


# ------------------------------------------------------------------------------------------------- sizing
def memo_budgets(speed: SpeedConfig, *, device: str | torch.device, need_bytes: int,
                 free_gpu: int | None = None, free_host: int | None = None) -> tuple[float, float]:
    """(gpu_gb, host_gb) of the memo: explicit ``SpeedConfig`` values, or for ``"auto"`` a share of the free memory
    capped at ``need_bytes`` (what every memoised teacher of the run takes). The GPU tier is 0 off CUDA."""
    on_cuda = torch.device(device).type == "cuda"
    if speed.teacher_memo_gpu_gb == "auto":
        free = (free_bytes(device) if on_cuda else 0) if free_gpu is None else free_gpu
        gpu = min(need_bytes, int(AUTO_GPU_SHARE * free)) if on_cuda else 0
    else:
        gpu = int(float(speed.teacher_memo_gpu_gb) * GiB)
    if speed.teacher_memo_gb == "auto":
        free = free_bytes("cpu") if free_host is None else free_host
        host = min(max(need_bytes - gpu, 0), int(AUTO_HOST_SHARE * free))
    else:
        host = int(float(speed.teacher_memo_gb) * GiB)
    return gpu / GiB, host / GiB


def memo_for(speed: SpeedConfig, *, device: str | torch.device, receiver: str, need_bytes: int,
             free_gpu: int | None = None, free_host: int | None = None) -> TeacherCache:
    """The run's TeacherCache: tiers from :func:`memo_budgets`, disk at ``_hot/teacher/<receiver>/`` when
    ``speed.heldout_teacher_disk``."""
    from kvt import paths

    gpu_gb, host_gb = memo_budgets(speed, device=device, need_bytes=need_bytes, free_gpu=free_gpu,
                                   free_host=free_host)
    disk = paths.teacher_path(receiver, "x").parent if speed.heldout_teacher_disk else None
    return TeacherCache(gpu_gb=gpu_gb, host_gb=host_gb, disk_dir=disk, device=device)
