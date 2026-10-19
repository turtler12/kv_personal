"""GPU-slot scheduling: critical-path order, lowest free contiguous GPU set, no co-location, big-step starvation
guard, concurrency tokens. Owner: agent J (phase 2). STUB."""

from __future__ import annotations

from kvt.pipeline.base import Resources, StepKey

_OWNER = "agent J: kvt/pipeline/scheduler.py"


class Scheduler:
    def __init__(self, gpus: int) -> None:
        raise NotImplementedError(_OWNER)

    def allocate(self, key: StepKey, res: Resources) -> tuple[int, ...] | None:
        raise NotImplementedError(_OWNER)

    def release(self, key: StepKey) -> None:
        raise NotImplementedError(_OWNER)
