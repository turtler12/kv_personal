"""Stage-2 training types: padded batches, student / teacher outputs, the teacher-logit memo, stage-2 data and the
stop signal. Owner: phase 1 (types); ``kvt/train/*`` (agent D) implements the loop, batching, memo and losses;
``kvt/methods/attn_calib.py`` (agent E) shares PatienceTracker, the held-out KL evaluator and Checkpoint only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from torch import Tensor

if TYPE_CHECKING:
    from kvt.data.base import Example
    from kvt.models.base import PerLayerTrace


@dataclass
class Batch:
    """B examples, LEFT-padded as one sequence each: ``ids`` [B, T] = prefix + cont with padding on the left.

    ``attention_mask`` [B, T] bool (True = real token); ``position_ids`` [B, T] int64 (0 at the first real token);
    ``mapped_len`` [B] = leading real tokens whose KV comes from the map (= len(prefix)); ``loss_mask`` [B, T] bool =
    positions whose next-token distribution is supervised (last prefix token .. cont[-2]); per example the KL is the
    mean over its supervised positions and the batch loss the mean over examples (old recipe: a short turn weighs as
    much as a capped one). The source prefill uses the same left-padded prefix (batched source prefill)."""

    examples: tuple[Example, ...]
    ids: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    mapped_len: Tensor
    loss_mask: Tensor


@dataclass
class StudentOut:
    """The student pass (receiver over the mapped prefix + native cont): ``logits`` [N, V] fp32 at the supervised
    positions (``loss_mask`` order, row-major), ``example`` [N] int64 = batch row of each position, ``trace`` =
    per-layer tensors when a per-layer loss is on (ATTENTION_PROBS)."""

    logits: Tensor
    example: Tensor
    trace: PerLayerTrace | None


@dataclass
class TeacherOut:
    """The teacher pass (receiver native on the whole sequence) at the same positions: exact ``logits`` [N, V] fp32,
    or the top-K support (``topk_values`` / ``topk_indices`` [N, K], renormalised over K) when
    ``LossConfig.teacher_topk`` is set; ``trace`` as for the student."""

    logits: Tensor | None
    topk_values: Tensor | None
    topk_indices: Tensor | None
    trace: PerLayerTrace | None


class TeacherMemo(Protocol):
    """Teacher outputs keyed by ``teacher_key`` (receiver identity + example id + token sha + teacher_topk): GPU tier
    (``SpeedConfig.teacher_memo_gpu_gb``) -> host tier (``teacher_memo_gb``) -> hot disk for held-out examples
    (``heldout_teacher_disk``; ``_hot/teacher/<receiver>/<key>``). Exact: the inference forward is deterministic."""

    def get(self, key: str) -> TeacherOut | None: ...

    def put(self, key: str, out: TeacherOut, *, heldout: bool) -> None: ...

    def nbytes(self) -> int: ...


@dataclass(frozen=True)
class Stage2Data:
    """Resolved stage-2 / control examples. ``kind`` mirrors DataConfig.kind, plus ``targets`` (SftControl gold /
    eval-row targets); ``inputs_key`` = what the examples were built from (answers_key for selfstudy, canonical
    ``{"train": rkey, "val": rkey}`` JSON of the result keys for traces and eval-row targets, corpus DocSet sha, gold
    target sha) and enters run_key / control_key (``data_key``); ``sha`` = sha256 (16 hex) over the canonical example
    list (ids + tokens) for resume checks."""

    kind: Literal["selfstudy", "traces", "corpus", "targets"]
    train: tuple[Example, ...]
    heldout: tuple[Example, ...]
    inputs_key: str
    sha: str


class StopSignal(Protocol):
    """The runner's stop file (``kvt stop --finalize|--pause``): ``finalize`` = keep the best so far and finish;
    ``pause`` = checkpoint and exit (resumable)."""

    def requested(self) -> Literal["none", "finalize", "pause"]: ...
