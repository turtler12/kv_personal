"""Pipeline types: step keys, resources and the ``Step`` protocol the DAG (``dag.py``), scheduler and runner work on.

Each step runs as ``python -m kvt step <step_key> --pipeline P`` with ``CUDA_VISIBLE_DEVICES`` set to its contiguous
GPU set.
``done()`` is a pure predicate on durable outputs (a map record exists, a RowLog has n rows, scores cover all rows);
the ledger is advisory.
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
    """``<kind>-<name>``: the step's kind and its LOGICAL id within the kind, ``/``-joined config names (e.g.
    ``fit-<pair>/<map>``; ``kvt/pipeline/dag.py``), so the plan is stable across a fit finishing (content keys such as
    a map digest are resolved by the step body, :meth:`Step.result_key`). Steps with the same name are one DAG node
    (natives shared by pairs, stats shared by nu variants). ``<kind>/<name>`` (``keys.step_id``) is its log dir."""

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
    """What a step holds while it runs. ``gpus`` = contiguous devices (derived from GPU memory,
    ``kvt.models.placement.pair_layout``: e.g. Qwen 1, Mistral 3 x H200 / 2 x B300, GLM 8 x H200; scoring 0); ``tokens`` = named concurrency tokens (``openrouter:<endpoint>``, ``io_heavy``).
    ``tp`` > 1: a tensor-parallel step of ``tp`` rank processes on its ``gpus`` (``kvt.pipeline.tensor_parallel``;
    speed only, never in a key or digest); ``source_tp``: its source sharded over the ranks too, as planned
    (``Layout.source_tp``; handed to the rank processes, ``placement.SOURCE_TP_ENV``)."""

    gpus: int
    cpu_threads: int
    host_ram_gb: float
    tokens: Mapping[str, int] = field(default_factory=dict)
    tp: int = 1
    source_tp: bool = False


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

    def resume_rels(self) -> tuple[str, ...]:
        """Durable relpaths of its resume state (``paths.resume_rel``): restored for steps not done, so a step
        killed on one pod resumes on another."""
        ...

    def result_key(self) -> str | None:
        """The content key of its primary output, resolved lazily (may need finished dependencies, e.g. a mapped
        eval's map digest); None before its inputs exist."""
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
