"""Opt-in request-scoped serving phase instrumentation.

This module intentionally does not import torch. Callers may attach an already-loaded
module to a collector, keeping ``kvt.serve`` importable in dependency-light processes.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Iterator

_PROFILE_ENV = "KVT_PROFILE_PHASES"
_NVTX_ENV = "KVT_PROFILE_NVTX"
_SCHEMA_VERSION = 1
_CURRENT: ContextVar[PhaseCollector | None] = ContextVar("kvt_phase_collector", default=None)


@dataclass(slots=True)
class _Phase:
    name: str
    cpu_started: float
    cpu_ms: float = 0.0
    cuda_start: Any = None
    cuda_end: Any = None
    allocated_start: int | None = None
    allocated_end: int | None = None
    reserved_start: int | None = None
    reserved_end: int | None = None


class PhaseCollector:
    """Collect phase boundaries for one request and resolve CUDA events once."""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.started = time.perf_counter()
        self.phases: list[_Phase] = []
        self.torch: Any = None
        self.device: Any = None
        self._cuda_enabled = False
        self._nvtx_enabled = False

    def attach_torch(self, torch: Any, device: Any = None) -> None:
        self.torch = torch
        self.device = device
        cuda = getattr(torch, "cuda", None)
        self._cuda_enabled = bool(cuda is not None and cuda.is_available())
        self._nvtx_enabled = self._cuda_enabled and os.environ.get(_NVTX_ENV) == "1" and hasattr(cuda, "nvtx")

    def _memory(self) -> tuple[int | None, int | None]:
        if not self._cuda_enabled:
            return None, None
        cuda = self.torch.cuda
        return int(cuda.memory_allocated(self.device)), int(cuda.memory_reserved(self.device))

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        allocated, reserved = self._memory()
        item = _Phase(name=name, cpu_started=time.perf_counter(), allocated_start=allocated, reserved_start=reserved)
        if self._cuda_enabled:
            with self.torch.cuda.device(self.device):
                item.cuda_start = self.torch.cuda.Event(enable_timing=True)
                item.cuda_end = self.torch.cuda.Event(enable_timing=True)
                item.cuda_start.record()
        if self._nvtx_enabled:
            self.torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if self._nvtx_enabled:
                self.torch.cuda.nvtx.range_pop()
            if item.cuda_end is not None:
                with self.torch.cuda.device(self.device):
                    item.cuda_end.record()
            item.cpu_ms = (time.perf_counter() - item.cpu_started) * 1000.0
            item.allocated_end, item.reserved_end = self._memory()
            self.phases.append(item)

    def finish(self, **fields: Any) -> dict[str, Any]:
        for item in self.phases:
            if item.cuda_end is not None:
                item.cuda_end.synchronize()
        phase_rows = []
        for item in self.phases:
            row: dict[str, Any] = {"name": item.name, "cpu_ms": round(item.cpu_ms, 3)}
            if item.cuda_start is not None and item.cuda_end is not None:
                row["cuda_ms"] = round(float(item.cuda_start.elapsed_time(item.cuda_end)), 3)
            if item.allocated_start is not None:
                row["allocated_bytes"] = {"start": item.allocated_start, "end": item.allocated_end}
                row["reserved_bytes"] = {"start": item.reserved_start, "end": item.reserved_end}
            phase_rows.append(row)
        return {
            "event": "kvt_request_complete",
            "schema_version": _SCHEMA_VERSION,
            "request_id": self.request_id,
            "total_cpu_ms": round((time.perf_counter() - self.started) * 1000.0, 3),
            "phases": phase_rows,
            **fields,
        }


def enabled() -> bool:
    return os.environ.get(_PROFILE_ENV) == "1"


def start(request_id: str) -> tuple[PhaseCollector | None, Token[PhaseCollector | None] | None]:
    if not enabled():
        return None, None
    collector = PhaseCollector(request_id)
    return collector, _CURRENT.set(collector)


def stop(token: Token[PhaseCollector | None] | None) -> None:
    if token is not None:
        _CURRENT.reset(token)


def current() -> PhaseCollector | None:
    return _CURRENT.get()


def attach_torch(torch: Any, device: Any = None) -> None:
    collector = _CURRENT.get()
    if collector is not None:
        collector.attach_torch(torch, device)


@contextmanager
def phase(name: str) -> Iterator[None]:
    collector = _CURRENT.get()
    if collector is None:
        yield
    else:
        with collector.phase(name):
            yield
