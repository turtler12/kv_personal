"""GPU-slot scheduling for the runner.

Ready steps go in critical-path order (``Dag.priorities``); a GPU step gets the lowest free aligned (else contiguous)
block. A moldable step (``Resources.layouts``) takes the widest layout within its share of the free GPUs, less up to
half for the fixed-size GPU steps behind it. A GPU step unplaced for :data:`STARVE_S` blocks narrower new GPU steps.
Named tokens (:data:`TOKEN_CAPS`, unknown = 1) and optional CPU-thread / host-RAM budgets cap concurrency."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from kvt.pipeline.base import Resources, StepKey

STARVE_S = 900.0
"""A big step waiting longer than this blocks smaller GPU steps."""
TOKEN_CAPS: dict[str, int] = {"io_heavy": 2}
DEFAULT_TOKEN_CAP = 1


@dataclass(frozen=True)
class Assignment:
    """Where a placed step runs: its GPU ids and what it holds."""

    key: StepKey
    gpus: tuple[int, ...]
    res: Resources


class Scheduler:
    """Allocation state of one runner: ``gpus`` devices, optional CPU / RAM budgets and token capacities."""

    def __init__(self, gpus: int, *, cpu_threads: int | None = None, host_ram_gb: float | None = None,
                 tokens: Mapping[str, int] | None = None, starve_s: float = STARVE_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if gpus < 0:
            raise ValueError("gpus >= 0")
        self.gpus = gpus
        self.cpu_threads = cpu_threads
        self.host_ram_gb = host_ram_gb
        self.token_caps = {**TOKEN_CAPS, **dict(tokens or {})}
        self.starve_s = starve_s
        self.clock = clock
        self.placed: dict[StepKey, Assignment] = {}
        self.foreign: set[int] = set()   # GPUs another process holds
        self._waiting: dict[StepKey, float] = {}

    # -- state
    def busy(self) -> set[int]:
        return {g for p in self.placed.values() for g in p.gpus} | self.foreign

    def free_block(self, n: int) -> tuple[int, ...] | None:
        """The lowest free run of ``n`` devices starting at a multiple of ``n``, else any contiguous run, or None."""
        if n == 0:
            return ()
        busy = self.busy()
        starts = range(0, self.gpus - n + 1)
        for start in [*(x for x in starts if x % n == 0), *(x for x in starts if x % n)]:
            block = tuple(range(start, start + n))
            if not busy.intersection(block):
                return block
        return None

    def _tokens_ok(self, res: Resources) -> bool:
        for name, n in res.tokens.items():
            used = sum(p.res.tokens.get(name, 0) for p in self.placed.values())
            if used + n > self.token_caps.get(name, DEFAULT_TOKEN_CAP):
                return False
        return True

    def _budget_ok(self, res: Resources) -> bool:
        if not self.placed:
            return True
        if self.cpu_threads is not None:
            if sum(p.res.cpu_threads for p in self.placed.values()) + res.cpu_threads > self.cpu_threads:
                return False
        if self.host_ram_gb is not None:
            if sum(p.res.host_ram_gb for p in self.placed.values()) + res.host_ram_gb > self.host_ram_gb:
                return False
        return True

    def fits(self, res: Resources) -> bool:
        """Whether ``res`` can ever be placed on this pod."""
        return res.gpus <= self.gpus

    # -- allocation
    def allocate(self, key: StepKey, res: Resources) -> tuple[int, ...] | None:
        """Place ``key`` now (GPU block, tokens, budgets) or return None."""
        if key in self.placed:
            raise ValueError(f"{key} is already placed")
        if not self.fits(res) or not self._tokens_ok(res) or not self._budget_ok(res):
            return None
        block = self.free_block(res.gpus)
        if block is None:
            return None
        self.placed[key] = Assignment(key, block, res)
        self._waiting.pop(key, None)
        return block

    def adopt(self, key: StepKey, gpus: Sequence[int], res: Resources) -> None:
        """Record a step already running on ``gpus`` (a restarted runner adopting a live child)."""
        clash = self.busy().intersection(gpus)
        if clash:
            raise ValueError(f"{key}: GPUs {sorted(clash)} are already held")
        self.placed[key] = Assignment(key, tuple(gpus), res)

    def release(self, key: StepKey) -> None:
        self.placed.pop(key, None)
        self._waiting.pop(key, None)

    def pick(self, ready: Sequence[tuple[StepKey, Resources]], claims: Collection[StepKey] = ()) -> list[Assignment]:
        """Place as many of ``ready`` (priority order) as fit; ``claims`` also take a share of the free GPUs."""
        now = self.clock()
        live = {k for k, _ in ready}
        for k in list(self._waiting):
            if k not in live:
                del self._waiting[k]
        for k, res in ready:
            if res.gpus > 0:
                self._waiting.setdefault(k, now)
        starving = [(k, res) for k, res in ready
                    if res.gpus > 0 and now - self._waiting.get(k, now) >= self.starve_s and self.fits(res)]
        ordered = [*starving, *[(k, r) for k, r in ready if (k, r) not in starving]]
        sharers = sum(bool(r.layouts) or k in claims for k, r in ready)   # still to place: split the free GPUs
        out: list[Assignment] = []
        block_below = 0
        for i, (k, res) in enumerate(ordered):
            free = self.gpus - len(self.busy())
            if res.layouts:
                free -= self._reserve(ordered[i + 1:], claims, free // 2)
            share = free // max(1, sharers)
            sharers -= bool(res.layouts) or k in claims
            for opt in self.options(res, share):
                if 0 < opt.gpus < block_below:
                    continue
                if self.allocate(k, opt) is not None:
                    out.append(self.placed[k])
                    break
            else:
                if (k, res) in starving:
                    block_below = max(block_below, min((a.gpus for a in res.layouts), default=res.gpus))
        return out

    @staticmethod
    def _reserve(later: Sequence[tuple[StepKey, Resources]], claims: Collection[StepKey], cap: int) -> int:
        """GPUs kept for the fixed-size GPU steps in ``later`` (priority order, each whole, at most ``cap``)."""
        held = 0
        for k, res in later:
            if res.gpus and not res.layouts and k not in claims and held + res.gpus <= cap:
                held += res.gpus
        return held

    @staticmethod
    def options(res: Resources, share: int) -> list[Resources]:
        """``res``'s layouts to try: those within ``share`` GPUs widest first, then the wider narrowest first."""
        if not res.layouts:
            return [res]
        return [*reversed([a for a in res.layouts if a.gpus <= share]), *[a for a in res.layouts if a.gpus > share]]
