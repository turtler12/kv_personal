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
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

if TYPE_CHECKING:
    from kvt.config.schema import SpeedConfig

StepKind: TypeAlias = str
"""A step kind: a key of the step registry (``kvt/pipeline/steps.py`` ``STEP_KINDS``): ``weights``, ``scorer_env``,
``answers``, ``traces``, ``stats``, ``fit``, ``native``, ``eval``, ``control``, ``score``, ``plot``, ``parity``.
Kind names contain no ``-``. ``weights`` = one node per model that fetches its checkpoint (an ``io_heavy`` token);
every step that loads the model depends on it."""
Phase = Literal["screen", "full"]


@dataclass(frozen=True, order=True)
class StepKey:
    """``<kind>-<name>``: the step's kind and its id within the kind. ``name`` is a LOGICAL id computed from configs
    only (``kvt/pipeline/dag.py``; ext critic A1 #13), so the plan is stable across a fit finishing (content keys such
    as a map digest are resolved by the step body, :meth:`Step.result_key`). Steps with the same name collapse into
    one DAG node (natives shared by pairs, stats shared by nu variants). A name may contain ``-`` and ``/``; code that
    uses ``str(key)`` as a file name must escape ``/``."""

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
