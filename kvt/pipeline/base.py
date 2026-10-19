"""Pipeline types: step keys, resources and the ``Step`` protocol the DAG, scheduler and runner work on.
Owner: phase 1 (types); ``kvt/pipeline/{dag,scheduler,ledger,runner}.py`` (agent J), ``kvt/pipeline/steps.py``
(phase 3).

Each step runs as ``python -m kvt step <step_key>`` with ``CUDA_VISIBLE_DEVICES`` set to its contiguous GPU set.
``done()`` is a pure predicate on durable outputs (a map record exists, a RowLog has n rows, scores cover all rows);
the ledger is advisory.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from kvt.config.schema import SpeedConfig

StepKind = Literal["scorer_env", "answers", "traces", "stats", "fit", "native", "eval", "control", "score", "plot",
                   "parity"]
Phase = Literal["screen", "full"]


@dataclass(frozen=True, order=True)
class StepKey:
    """``<kind>-<hash16>`` where hash16 = ``kvt.config.keys.step_key`` over the step's kind, its primary output key and
    its extent (n / phase). Steps with the same outputs collapse into one DAG node (natives shared by pairs, stats
    shared by nu variants)."""

    kind: StepKind
    digest: str

    def __str__(self) -> str:
        return f"{self.kind}-{self.digest}"

    @classmethod
    def parse(cls, s: str) -> StepKey:
        kind, _, digest = s.rpartition("-")
        return cls(kind=kind, digest=digest)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Resources:
    """What a step holds while it runs. ``gpus`` = contiguous devices (pair layout: Qwen fit 1, Mistral fit 3, GLM
    8; scoring 0); ``tokens`` = named concurrency tokens (``openrouter:<endpoint>``, ``io_heavy``)."""

    gpus: int
    cpu_threads: int
    host_ram_gb: float
    tokens: Mapping[str, int] = field(default_factory=dict)


@dataclass
class StepContext:
    """Handed to ``Step.run`` inside the step subprocess: its visible GPU ids (0..gpus-1 after CUDA_VISIBLE_DEVICES),
    the resolved speed knobs (``"auto"`` already sized or halved after an OOM), the two roots and a logger."""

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

    def done(self) -> bool:
        """Pure predicate on the (hot mirror of the) durable outputs."""
        ...

    def run(self, ctx: StepContext) -> None:
        """Do the work; resumable; raise on failure (the runner retries)."""
        ...

    def describe(self) -> str:
        """One-line human description for ``kvt status``."""
        ...
