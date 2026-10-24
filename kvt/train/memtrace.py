"""Opt-in CUDA memory measurement of stage-2 forwards / backwards (off by default; no effect on results).

* ``KVT_MEM_TRACE=1``: every pack logs, per rank, its prefix / continuation tokens, the allocated GiB before it, the
  peak allocated GiB of its forward and of its backward (``max_memory_allocated``, reset per phase) and the reserved
  GiB, as ``memtrace rank R pack N ...`` lines.
* ``KVT_MEM_HISTORY=<dir>``: also records the caching allocator's history (``torch.cuda.memory._record_memory_history``)
  and writes ``<dir>/rank<R>-pack<N>.pickle`` snapshots (view at https://pytorch.org/memory_viz) when a pack raises
  (an OOM included; the error is re-raised) and after the first ``KVT_MEM_HISTORY_PACKS`` packs (default 4).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch

from kvt import paths

GIB = 2 ** 30


class MemTrace:
    def __init__(self, device: torch.device | str, emit: Callable[[str], None]) -> None:
        self.dev = torch.device(device)
        cuda = self.dev.type == "cuda"
        hist, self.dump_packs = paths.mem_history()
        self.hist = hist if cuda else None
        self.on = cuda and (paths.mem_trace() or hist is not None)
        self.emit, self.n = emit, 0
        from kvt.dist import tp

        self.rank = tp.rank if tp.active else 0
        if self.hist is not None:
            self.hist.mkdir(parents=True, exist_ok=True)
            torch.cuda.memory._record_memory_history(max_entries=200_000)

    def _peak(self) -> float:
        return torch.cuda.max_memory_allocated(self.dev) / GIB

    def _dump(self, tag: str) -> None:
        if self.hist is not None:
            path = self.hist / f"rank{self.rank}-pack{self.n}{tag}.pickle"
            torch.cuda.memory._dump_snapshot(str(path))
            self.emit(f"memtrace rank {self.rank}: snapshot {path}")

    @contextmanager
    def pack(self, prefix: int, cont: int) -> Iterator[Callable[[], None]]:
        """Around one pack's forward + backward; call the yielded function between them (end of the forward)."""
        if not self.on:
            yield lambda: None
            return
        self.n += 1
        torch.cuda.synchronize(self.dev)
        before = torch.cuda.memory_allocated(self.dev) / GIB
        torch.cuda.reset_peak_memory_stats(self.dev)
        fwd: list[float] = []

        def mid() -> None:
            torch.cuda.synchronize(self.dev)
            fwd.append(self._peak())
            torch.cuda.reset_peak_memory_stats(self.dev)

        try:
            yield mid
        except BaseException:
            self.emit(f"memtrace rank {self.rank} pack {self.n} prefix {prefix} cont {cont}: RAISED; before "
                      f"{before:.2f} GiB, fwd peak {fwd[0] if fwd else self._peak():.2f}, peak since "
                      f"{self._peak():.2f}, reserved {torch.cuda.memory_reserved(self.dev) / GIB:.2f}")
            self._dump("-raised")
            raise
        torch.cuda.synchronize(self.dev)
        self.emit(f"memtrace rank {self.rank} pack {self.n} prefix {prefix} cont {cont}: before {before:.2f} GiB, "
                  f"fwd peak {fwd[0] if fwd else float('nan'):.2f}, bwd peak {self._peak():.2f}, reserved "
                  f"{torch.cuda.memory_reserved(self.dev) / GIB:.2f}, after "
                  f"{torch.cuda.memory_allocated(self.dev) / GIB:.2f}")
        if self.n <= self.dump_packs:
            self._dump("")
