"""Stage-2 training types: student / teacher outputs, the teacher-logit memo, stage-2 data and the
stop signal. Owner: phase 1 (types); ``kvt/train/*`` (agent D) implements the loop, batching, memo and losses;
``kvt/methods/attn_calib.py`` (agent E) shares PatienceTracker, the held-out KL evaluator and Checkpoint only.
"""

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
    """The student pass (receiver over the mapped prefix + native cont): ``logits`` [N, V] at the supervised rows
    (``Example.mask`` order, example by example; row j = the distribution after ``cont[j]``), ``example`` [N] int64 on
    the host = the example of each row, ``trace`` = per-layer tensors when a per-layer loss term is on
    (ATTENTION_PROBS)."""

    logits: Tensor
    example: Tensor
    trace: PerLayerTrace | None


@dataclass
class TeacherOut:
    """The teacher pass (receiver native on the whole sequence) at the same rows: exact ``logits`` [N, V] in the
    receiver's logit dtype (bf16 on a bf16 receiver; losses cast to fp32), or the top-K support (``topk_values`` /
    ``topk_indices`` [N, K], renormalised over K) when the KL term sets ``teacher_topk``; ``trace`` as for the
    student."""

    logits: Tensor | None
    topk_values: Tensor | None
    topk_indices: Tensor | None
    trace: PerLayerTrace | None


class TeacherMemo(Protocol):
    """Teacher outputs keyed by ``teacher_key`` (receiver identity + example id + token sha + teacher_topk). An entry
    holds the teacher at EVERY continuation row and losses select by ``Example.mask``, so runs that supervise
    different rows of the same tokens share entries safely. GPU tier
    (``SpeedConfig.teacher_memo_gpu_gb``) -> host tier (``teacher_memo_gb``) -> hot disk for held-out examples
    (``heldout_teacher_disk``; ``_hot/teacher/<receiver>/<key>``). Exact: the inference forward is deterministic."""

    def get(self, key: str) -> TeacherOut | None: ...

    def put(self, key: str, out: TeacherOut, *, heldout: bool) -> None: ...

    def nbytes(self) -> int: ...

    def flush(self) -> None:
        """Wait for writes still in flight (raising a failed one's error)."""


@dataclass(frozen=True)
class Stage2Data:
    """Resolved stage-2 / control examples. ``kind`` = the data kind's registry name (``kvt/data`` ``DATA_KINDS``:
    ``selfstudy``, ``traces``, ``corpus``, ``targets`` for SftControl gold / eval-row targets); ``inputs_key`` = what
    the examples were built from (answers_key for selfstudy, canonical ``{"train": rkey, "val": rkey}`` JSON of the
    result keys for traces and eval-row targets, corpus DocSet sha, gold target sha) and enters run_key / control_key
    (``data_key``); ``sha`` = sha256 (16 hex) over the canonical example list (every Example field, so ids, tokens
    and supervised rows) for resume checks. ``notes`` = the builder's report for the record (counts, dropped ids by
    reason: unclosed think blocks, over-cap prompts, looped / out-of-budget targets); never hashed."""

    kind: str
    train: tuple[Example, ...]
    heldout: tuple[Example, ...]
    inputs_key: str
    sha: str
    notes: Mapping[str, object] = field(default_factory=dict)


class StopSignal(Protocol):
    """The runner's stop file (``kvt stop --finalize|--pause``): ``finalize`` = keep the best so far and finish;
    ``pause`` = checkpoint and exit (resumable)."""

    def requested(self) -> Literal["none", "finalize", "pause"]: ...
