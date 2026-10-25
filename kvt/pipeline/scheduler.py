"""GPU-slot scheduling for the runner (one process, ticking every 5 s).

* **Order.** Ready steps are tried in critical-path order (``kvt.pipeline.dag.Dag.priorities``: longest estimated
  chain of work below the step first; ties by kind tier: answers / stats / traces / fit / control, natives, screens,
  scores, full evals, plots; then by key).
* **GPUs.** A step gets the LOWEST free CONTIGUOUS set of ``Resources.gpus`` devices, atomically, and a device holds
  at most one step (never co-located). 0-GPU steps (scoring, plots, scorer envs, OpenRouter generations) take none.
* **Starvation guard.** A GPU step that has been ready but unplaced for :data:`STARVE_S` (15 min) because no
  contiguous block is free blocks every new GPU step that needs FEWER devices, so the GPUs drain until it fits.
  0-GPU steps are never blocked.
* **Tokens.** Named concurrency tokens (``Resources.tokens``): ``io_heavy`` (2 at once: steps that load both models
  and write large checkpoints), ``openrouter:<endpoint>`` (1 step per endpoint at a time; each step runs the
  endpoint's ``workers`` threads and the cross-process rate limiter spaces requests). Unknown tokens default to 1.
* **CPU threads / host RAM** budgets are enforced when given (a step larger than the whole budget still runs alone).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from kvt.pipeline.base import Resources, StepKey

STARVE_S = 900.0
"""A big step waiting longer than this blocks smaller GPU steps."""
TOKEN_CAPS: dict[str, int] = {"io_heavy": 2}
DEFAULT_TOKEN_CAP = 1


@dataclass(frozen=True)
class Assignment:
    """Where a placed step runs: its GPU ids (on the pod) and what it holds."""

    key: StepKey
    gpus: tuple[int, ...]
    res: Resources


class Scheduler:
    """Allocation state of one runner: ``gpus`` devices (ids ``0..gpus-1``), optional CPU-thread / host-RAM budgets
    and token capacities (``tokens`` overrides :data:`TOKEN_CAPS`)."""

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
        self.foreign: set[int] = set()   # GPUs another process holds (the runner's nvidia-smi check)
        self._waiting: dict[StepKey, float] = {}

    # -- state --------------------------------------------------------------------------------------------------------
    def busy(self) -> set[int]:
        return {g for p in self.placed.values() for g in p.gpus} | self.foreign

    def free_block(self, n: int) -> tuple[int, ...] | None:
        """The lowest free contiguous run of ``n`` devices, or None."""
        if n == 0:
            return ()
        busy = self.busy()
        for start in range(0, self.gpus - n + 1):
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

    # -- allocation ---------------------------------------------------------------------------------------------------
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
        """Record a step that is already running on ``gpus`` (a runner restart adopting a live child)."""
        clash = self.busy().intersection(gpus)
        if clash:
            raise ValueError(f"{key}: GPUs {sorted(clash)} are already held")
        self.placed[key] = Assignment(key, tuple(gpus), res)

    def release(self, key: StepKey) -> None:
        self.placed.pop(key, None)
        self._waiting.pop(key, None)

    def pick(self, ready: Sequence[tuple[StepKey, Resources]]) -> list[Assignment]:
        """Place as many of ``ready`` (already in priority order) as fit, applying the starvation guard; returns the
        new placements in order."""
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
        out: list[Assignment] = []
        block_below = 0
        for k, res in ordered:
            if 0 < res.gpus < block_below:
                continue
            gpus = self.allocate(k, res)
            if gpus is not None:
                out.append(self.placed[k])
            elif (k, res) in starving:
                block_below = max(block_below, res.gpus)
        return out
