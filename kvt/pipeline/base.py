"""Pipeline types: step keys, resources and the ``Step`` protocol the DAG, scheduler and runner work on.

Each step runs as ``python -m kvt step <step_key> --pipeline P`` on its contiguous GPU set. ``done()`` is a pure
predicate on durable outputs; the ledger is advisory.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

if TYPE_CHECKING:
    from kvt.config.schema import SpeedConfig

StepKind: TypeAlias = str
"""A step kind: a key of ``kvt.pipeline.steps.STEP_KINDS`` (= ``kvt.config.keys.STEP_EXTENTS``). Kind names contain
no ``-``. ``weights`` = one node per model that fetches its checkpoint (an ``io_heavy`` token); every step that loads
the model locally depends on it."""
Phase = Literal["screen", "full"]


@dataclass(frozen=True, order=True)
class StepKey:
    """``<kind>-<name>``: kind plus a LOGICAL ``/``-joined config id (stable across fits finishing); equal names share
    one DAG node."""

    kind: StepKind
    name: str

    def __post_init__(self) -> None:
        if not self.kind or "-" in self.kind or not self.name:
            raise ValueError(f"bad step key kind={self.kind!r} name={self.name!r}")

    def __str__(self) -> str:
        return f"{self.kind}-{self.name}"

    @classmethod
    def parse(cls, s: str) -> StepKey:
        kind, sep, name = s.partition("-")
        if not sep:
            raise ValueError(f"bad step key {s!r} (<kind>-<name>)")
        return cls(kind=kind, name=name)


@dataclass(frozen=True)
class Resources:
    """What a step holds while running: contiguous ``gpus``, named concurrency ``tokens``, and ``tp``/``source_tp``
    (speed only, never keyed)."""

    gpus: int
    cpu_threads: int
    host_ram_gb: float
    tokens: Mapping[str, int] = field(default_factory=dict)
    tp: int = 1
    source_tp: bool = False
    two_phase: bool = False
    layouts: tuple[Resources, ...] = ()
    """Every layout a moldable fit may launch with, smallest first (the planned one last); () = this one only."""


@dataclass
class StepContext:
    """Handed to ``Step.run`` in the step subprocess: visible GPU ids, resolved speed knobs, the two roots and a
    logger."""

    gpus: tuple[int, ...]
    speed: SpeedConfig
    hot: Path
    durable: Path
    attempt: int
    log: Callable[[str], None]


class Step(Protocol):
    """One DAG node."""

    key: StepKey
    deps: tuple[StepKey, ...]
    phase: Phase | None

    def resources(self) -> Resources: ...

    def outputs(self) -> tuple[str, ...]:
        """Durable relpaths this step writes (push and restore scope)."""
        ...

    def inputs(self) -> tuple[str, ...]:
        """Durable relpaths it reads (restore copies only these)."""
        ...

    def resume_rels(self) -> tuple[str, ...]:
        """Durable relpaths of its resume state, restored for steps not done so a killed step resumes elsewhere."""
        ...

    def result_key(self) -> str | None:
        """Content key of its primary output, resolved lazily; None before its inputs exist."""
        ...

    def done(self) -> bool:
        """Pure predicate on the (hot mirror of the) durable outputs."""
        ...

    def run(self, ctx: StepContext) -> None:
        """Do the work; resumable; raise on failure (the runner retries)."""
        ...

    def describe(self) -> str:
        """One-line human description for ``kvt status``."""
        ...
