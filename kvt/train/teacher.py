"""The teacher memo (``kvt.train.base.TeacherMemo``): the receiver's FINAL HIDDEN STATES [c, d] (the output-embedding
input at every continuation row) per ``teacher_key``, in one memory tier on the training device and on hot disk
(``_hot/teacher/<receiver>/<teacher_key>.safetensors``), for train and held-out examples alike, so a restart, a refit
or another fit of the same receiver on the same data skips every teacher pass.

Why hidden states and not logits: an entry is ``d`` wide instead of ``V`` (4096 vs 151,936 bf16 values per row on
Qwen3-8B: 8.4 MB vs 311 MB per 1024-row example), so every teacher of a run fits on the GPU and on disk, and the
logits cost one ``[rows, d] x [d, V]`` GEMM per visit (``PairObjective`` applies the output embedding). Exact: the
teacher forward is an inference pass (deterministic), and the logits are the same output-embedding GEMM of the same
bf16 rows the forward itself would apply.

A put keeps the tensor itself in memory while the budget allows (no copy) and, with ``disk_dir``, writes it once
(atomic) on one writer thread (at most ``MAX_WRITES`` in flight; a failed write raises at the next put / get or at
:meth:`TeacherCache.flush`). A get looks in memory, then on disk (a disk hit moves to the device and stays in memory
when it fits). :func:`memo_for` sizes the memory tier from ``SpeedConfig``.

Tensor parallelism (``docs/TP.md``): every rank keeps its own memo of the (replicated) hidden states; the memory budget
is the same on every rank (``tp.agree_min``; the host tier is shared, so each rank takes 1 / world of it), so the
memory tier holds the same entries everywhere; a disk entry counts as a hit only when every rank read it (a miss
runs the teacher forward, a collective every rank must join), and rank 0 alone writes them.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor

from kvt.config.schema import SpeedConfig
from kvt.dist import tp
from kvt.store import atomic

GiB = 2 ** 30
MAX_WRITES = 4              # disk writes in flight (ops: bounds the memory they hold)
FORMAT = "kvt-teacher-hidden-v1"


class TeacherCache:
    """Device-memory -> hot-disk memo of teacher hidden states (module doc). ``device`` = the training device; the
    memory budget is ``gpu_gb`` on a CUDA device and ``host_gb`` on the CPU."""

    def __init__(self, *, gpu_gb: float, host_gb: float, disk_dir: Path | None,
                 device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.budget = int((gpu_gb if self.device.type == "cuda" else host_gb) * GiB)
        if tp.active:
            self.budget = tp.agree_min(self.budget)
        self.disk_dir = None if disk_dir is None else Path(disk_dir)
        self._mem: dict[str, Tensor] = {}
        self.mem_bytes = 0
        self.hits = self.disk_hits = self.misses = 0
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="kvt-memo-write")
        self._writes: deque[Future[None]] = deque()

    def _path(self, key: str) -> Path | None:
        return None if self.disk_dir is None else self.disk_dir / f"{key}.safetensors"

    def _remember(self, key: str, hidden: Tensor) -> Tensor:
        """``hidden`` on the device, kept in memory when the budget allows."""
        hidden = hidden.detach().to(self.device, non_blocking=True)
        nb = hidden.numel() * hidden.element_size()
        if key not in self._mem and self.mem_bytes + nb <= self.budget:
            self._mem[key] = hidden
            self.mem_bytes += nb
        return hidden

    @staticmethod
    def _write(key: str, path: Path, hidden: Tensor) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.save_safetensors_atomic(path, {"hidden": hidden.cpu()}, {"format": FORMAT, "key": key})

    def _reap(self) -> None:
        while self._writes and self._writes[0].done():
            self._writes.popleft().result()          # a failed write raises here

    def flush(self) -> None:
        """Wait for every disk write in flight (raising a failed one's error)."""
        while self._writes:
            self._writes.popleft().result()

    def get(self, key: str) -> Tensor | None:
        self._reap()
        hidden = self._mem.get(key)
        if hidden is not None:
            self.hits += 1
            return hidden
        path = self._path(key)
        tensors: dict[str, Tensor] | None = None
        if path is not None and path.is_file():
            try:
                tensors, meta = atomic.load_safetensors(path)
            except (OSError, ValueError):
                tensors, meta = None, {}           # torn / unreadable: recompute (and rewrite on the next put)
            if tensors is not None and (meta.get("format") != FORMAT or "hidden" not in tensors):
                tensors = None
        if path is not None and tp.active and not tp.agree_min(int(tensors is not None)):
            tensors = None                         # tensor parallel: a hit on every rank or a miss on every rank
        if tensors is not None:
            self.disk_hits += 1
            return self._remember(key, tensors["hidden"])
        self.misses += 1
        return None

    def put(self, key: str, hidden: Tensor) -> None:
        self._reap()
        hidden = self._remember(key, hidden)
        path = self._path(key)
        if path is None or not tp.is_main or path.is_file():
            return
        while len(self._writes) >= MAX_WRITES:
            self._writes.popleft().result()
        self._writes.append(self._writer.submit(self._write, key, path, hidden))

    def nbytes(self) -> int:
        return self.mem_bytes


def memo_for(speed: SpeedConfig, *, device: str | torch.device, receiver: str, need_bytes: int,
             free: int | None = None) -> TeacherCache:
    """The run's TeacherCache. Memory tier: the explicit ``teacher_memo_gpu_gb`` (CUDA) / ``teacher_memo_gb`` (CPU), or
    for ``"auto"`` ``need_bytes`` (every teacher of the run: rows x hidden size x dtype bytes) within the device's room
    (``batching.room_bytes``; ``free`` overrides, for tests): ``resolve_speed`` sets those entries aside before it
    plans the forwards. Disk at ``_hot/teacher/<receiver>/`` when ``speed.heldout_teacher_disk``."""
    from kvt import paths
    from kvt.train.batching import room_bytes

    dev = torch.device(device)
    field = speed.teacher_memo_gpu_gb if dev.type == "cuda" else speed.teacher_memo_gb
    gb = min(need_bytes, room_bytes(dev, free)) / GiB if field == "auto" else float(field)
    if dev.type != "cuda":
        gb /= tp.world                  # tensor parallel: the ranks share the host
    disk = paths.teacher_path(receiver, "x").parent if speed.heldout_teacher_disk else None
    return TeacherCache(gpu_gb=gb, host_gb=gb, disk_dir=disk, device=dev)
