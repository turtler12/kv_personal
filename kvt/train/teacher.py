"""The teacher memo: the receiver's FINAL HIDDEN STATES [c, d] per ``teacher_key`` in memory and on hot disk, so a
restart or refit on the same receiver and data skips every teacher pass.

Hidden states, not logits: ``d`` wide instead of ``V``; the logits are the same output-embedding GEMM (exact). Under TP
every rank keeps the same memo, a disk hit counts only when every rank read it, and rank 0 alone writes."""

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
MAX_WRITES = 4              # disk writes in flight (bounds the memory they hold)
FORMAT = "kvt-teacher-hidden-v1"


class TeacherCache:
    """Device-memory -> hot-disk memo of teacher hidden states; memory budget ``gpu_gb`` on CUDA, ``host_gb`` on CPU."""

    def __init__(self, *, gpu_gb: float, host_gb: float, disk_dir: Path | None,
                 device: str | torch.device = "cpu", strict: bool = False) -> None:
        self.device, self.strict = torch.device(device), bool(strict)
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
        if self.strict:     # a preloaded memo (vLLM teacher): a miss never runs a teacher forward
            raise RuntimeError(f"teacher memo {self.disk_dir}: no entry {key} (its capture step stores every example)")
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
             free: int | None = None, preloaded: Path | None = None) -> TeacherCache:
    """The run's TeacherCache: the memory tier from ``SpeedConfig`` (``"auto"``: what the run needs, within the
    device's room), disk when ``speed.heldout_teacher_disk``; ``preloaded``: the disk tier a capture step filled
    (every example present, a miss raises)."""
    from kvt import paths
    from kvt.train.batching import room_bytes

    dev = torch.device(device)
    field = speed.teacher_memo_gpu_gb if dev.type == "cuda" else speed.teacher_memo_gb
    gb = min(need_bytes, room_bytes(dev, free)) / GiB if field == "auto" else float(field)
    if dev.type != "cuda":
        gb /= tp.world                  # tensor parallel: the ranks share the host
    disk = paths.teacher_path(receiver, "x").parent if speed.heldout_teacher_disk else None
    return TeacherCache(gpu_gb=gb, host_gb=gb, disk_dir=preloaded or disk, device=dev, strict=preloaded is not None)


def vllm_memo_dir(receiver: str, server: object) -> Path:
    """The disk tier of ``receiver``'s teacher memo from vLLM server ``server`` (its config is the namespace)."""
    from kvt import paths
    from kvt.config.keys import h16, plain

    return paths.teacher_path(receiver, "x").parent / f"vllm-{h16(plain(server))}"
