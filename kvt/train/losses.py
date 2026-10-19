"""``compute_loss(LossConfig, StudentOut, TeacherOut)``: per-example mean forward / reverse KL (exact or top-K),
per-layer attention-output / attention-map / hidden terms. Checkpoint selection always uses held-out forward KL.
Owner: agent D (phase 2). STUB."""

from __future__ import annotations

from torch import Tensor

from kvt.config.schema import LossConfig
from kvt.train.base import StudentOut, TeacherOut

_OWNER = "agent D: kvt/train/losses.py"


def compute_loss(cfg: LossConfig, student: StudentOut, teacher: TeacherOut) -> tuple[Tensor, dict[str, float]]:
    """(scalar loss, {term: value})."""
    raise NotImplementedError(_OWNER)


def forward_kl_per_example(student_logits: Tensor, teacher_logits: Tensor, example: Tensor, n_examples: int) -> Tensor:
    """[n_examples] mean forward KL over each example's supervised positions (held-out selection metric)."""
    raise NotImplementedError(_OWNER)
