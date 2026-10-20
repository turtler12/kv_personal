"""The teacher memo (``kvt.train.base.TeacherMemo``): teacher outputs keyed by ``teacher_key`` in a GPU tier, then a
host-RAM tier, and, for held-out examples, on hot disk (``_hot/teacher/<receiver>/<teacher_key>.safetensors``) so a
restart or a refit of the same data skips every held-out teacher pass.

Exact: the teacher forward is an inference pass (deterministic), so a replayed output equals a recomputed one. A put
fills the GPU tier while ``gpu_gb`` allows, else the host tier while ``host_gb`` allows, else keeps nothing in memory;
a held-out put is ALSO written to disk (once; atomic) when ``disk_dir`` is set. A get looks in memory, then on disk
(a disk hit is promoted into a memory tier when it fits). Logits keep the dtype the teacher produced (bf16 on a bf16
receiver: the old memo did the same; losses cast to fp32). Per-layer traces are never memoised (stored outputs carry
``trace = None``).

:func:`memo_for` sizes the two memory tiers from ``SpeedConfig`` (explicit GB, or ``"auto"`` = a share of the free
memory, capped at what the run can use).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import Tensor

from kvt.config.schema import SpeedConfig
from kvt.store import atomic
from kvt.train.base import TeacherOut

GiB = 2 ** 30
AUTO_GPU_SHARE = 0.15       # "auto" GPU tier: this share of the free device memory after the models loaded
AUTO_HOST_SHARE = 0.25      # "auto" host tier: this share of MemAvailable


def _tensors(out: TeacherOut) -> dict[str, Tensor]:
    if out.logits is not None:
        return {"logits": out.logits}
    if out.topk_values is None or out.topk_indices is None:
        raise ValueError("TeacherOut has neither logits nor a top-K support")
    return {"topk_values": out.topk_values, "topk_indices": out.topk_indices}


def _nbytes(out: TeacherOut) -> int:
    return sum(t.numel() * t.element_size() for t in _tensors(out).values())


def _moved(out: TeacherOut, device: torch.device | str) -> TeacherOut:
    def mv(t: Tensor | None) -> Tensor | None:
        return None if t is None else t.detach().to(device, copy=True)

    return TeacherOut(logits=mv(out.logits), topk_values=mv(out.topk_values), topk_indices=mv(out.topk_indices),
                      trace=None)


class TeacherCache:
    """GPU -> host -> hot-disk teacher memo (module doc). ``device`` = the GPU tier's device (the train device)."""

    def __init__(self, *, gpu_gb: float, host_gb: float, disk_dir: Path | None,
                 device: str | torch.device = "cpu") -> None:
        self.gpu_budget, self.host_budget = int(gpu_gb * GiB), int(host_gb * GiB)
        self.disk_dir = None if disk_dir is None else Path(disk_dir)
        self.device = torch.device(device)
        self._gpu: dict[str, TeacherOut] = {}
        self._host: dict[str, TeacherOut] = {}
        self.gpu_bytes = self.host_bytes = 0
        self.hits = self.disk_hits = self.misses = 0

    def _path(self, key: str) -> Path | None:
        return None if self.disk_dir is None else self.disk_dir / f"{key}.safetensors"

    def _remember(self, key: str, out: TeacherOut) -> bool:
        if key in self._gpu or key in self._host:
            return True
        nb = _nbytes(out)
        if self.gpu_bytes + nb <= self.gpu_budget:
            self._gpu[key] = _moved(out, self.device)
            self.gpu_bytes += nb
            return True
        if self.host_bytes + nb <= self.host_budget:
            self._host[key] = _moved(out, "cpu")
            self.host_bytes += nb
            return True
        return False

    def get(self, key: str) -> TeacherOut | None:
        out = self._gpu.get(key) or self._host.get(key)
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
                out = TeacherOut(logits=tensors.get("logits"), topk_values=tensors.get("topk_values"),
                                 topk_indices=tensors.get("topk_indices"), trace=None)
                self.disk_hits += 1
                self._remember(key, out)
                return self._gpu.get(key) or self._host.get(key) or out
        self.misses += 1
        return None

    def put(self, key: str, out: TeacherOut, *, heldout: bool) -> None:
        self._remember(key, out)
        path = self._path(key)
        if heldout and path is not None and not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic.save_safetensors_atomic(path, {k: t.detach() for k, t in _tensors(out).items()},
                                           {"format": "kvt-teacher-v1", "key": key})

    def nbytes(self) -> int:
        return self.gpu_bytes + self.host_bytes


# ------------------------------------------------------------------------------------------------- sizing
def device_free_bytes(device: str | torch.device) -> int:
    """Free memory of a CUDA device (``torch.cuda.mem_get_info``); 0 for a non-CUDA device."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    free, _total = torch.cuda.mem_get_info(dev)
    return int(free)


def host_free_bytes() -> int:
    """``MemAvailable`` of /proc/meminfo (Linux); 0 when unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 0


def memo_budgets(speed: SpeedConfig, *, device: str | torch.device, need_bytes: int,
                 free_gpu: int | None = None, free_host: int | None = None) -> tuple[float, float]:
    """(gpu_gb, host_gb) of the memo: explicit ``SpeedConfig`` values, or for ``"auto"`` a share of the free memory
    capped at ``need_bytes`` (what every memoised teacher of the run takes). The GPU tier is 0 off CUDA."""
    on_cuda = torch.device(device).type == "cuda"
    if speed.teacher_memo_gpu_gb == "auto":
        free = device_free_bytes(device) if free_gpu is None else free_gpu
        gpu = min(need_bytes, int(AUTO_GPU_SHARE * free)) if on_cuda else 0
    else:
        gpu = int(float(speed.teacher_memo_gpu_gb) * GiB)
    if speed.teacher_memo_gb == "auto":
        free = host_free_bytes() if free_host is None else free_host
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
