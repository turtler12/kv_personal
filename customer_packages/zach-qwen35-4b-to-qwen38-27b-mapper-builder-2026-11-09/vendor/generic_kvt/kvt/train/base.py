"""Stage-2 training types: student / teacher outputs, the teacher memo, stage-2 data and the stop signal."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

from torch import Tensor

if TYPE_CHECKING:
    from kvt.data.base import Example
    from kvt.models.base import PerLayerTrace


@dataclass
class StudentOut:
    """Student logits [N, V] at the supervised rows, example by example; ``example`` [N] int64 (host) = each row's
    example."""

    logits: Tensor
    example: Tensor
    trace: PerLayerTrace | None
    copy: Tensor | None = None     # [N] bool on the host: copy rows (loss_terms.copy_rows); None = not computed


@dataclass
class TeacherOut:
    """Teacher at the same rows: exact ``logits`` [N, V] (receiver dtype), or the renormalised top-K support with
    ``teacher_topk``."""

    logits: Tensor | None
    topk_values: Tensor | None
    topk_indices: Tensor | None
    trace: PerLayerTrace | None


class TeacherMemo(Protocol):
    """Teacher FINAL HIDDEN STATES [c, d] keyed by ``teacher_key``; one entry serves any loss and any supervised rows.
    GPU -> CPU -> hot-disk tiers; exact."""

    def get(self, key: str) -> Tensor | None: ...

    def put(self, key: str, hidden: Tensor) -> None: ...

    def nbytes(self) -> int: ...

    def flush(self) -> None:
        """Wait for writes still in flight (raising a failed one's error)."""


@dataclass(frozen=True)
class Stage2Data:
    """Resolved stage-2 / control examples; ``inputs_key`` enters run_key / control_key, ``sha`` covers every Example
    field (resume checks), ``notes`` never hashed."""

    kind: str
    train: tuple[Example, ...]
    heldout: tuple[Example, ...]
    inputs_key: str
    sha: str
    notes: Mapping[str, object] = field(default_factory=dict)


class StopSignal(Protocol):
    """The runner's stop file: ``finalize`` = keep the best so far and finish; ``pause`` = checkpoint and exit."""

    def requested(self) -> Literal["none", "finalize", "pause"]: ...
