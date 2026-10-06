from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F


DEMO = Path(__file__).parents[1]
sys.path.insert(0, str(DEMO))

import reasoning_loss  # noqa: E402


def _frozen_head(hidden: int = 5, vocab: int = 11, dtype=torch.float32):
    head = torch.nn.Linear(hidden, vocab, bias=False, dtype=dtype)
    head.requires_grad_(False)
    return head


def _full_losses(student, teacher, head, labels):
    mask = labels.ne(-100)
    head_dtype = head.weight.dtype
    student_logits = head(student[mask].to(head_dtype)).float()
    with torch.no_grad():
        teacher_logits = head(teacher.detach()[mask].to(head_dtype)).float()
    ce = F.cross_entropy(student_logits, labels[mask], reduction="mean")
    kl = F.kl_div(
        F.log_softmax(student_logits, dim=-1),
        F.softmax(teacher_logits, dim=-1),
        reduction="sum",
    ) / int(mask.sum())
    return ce, kl


def test_chunked_losses_and_student_gradients_match_full_logits(monkeypatch) -> None:
    torch.manual_seed(17)
    head = _frozen_head()
    teacher = torch.randn(2, 6, 5, requires_grad=True)
    student_full = torch.randn(2, 6, 5, requires_grad=True)
    student_chunked = student_full.detach().clone().requires_grad_(True)
    labels = torch.tensor(
        [[1, -100, 3, 4, -100, 6], [-100, 2, 8, -100, 7, 0]],
        dtype=torch.long,
    )

    full_ce, full_kl = _full_losses(student_full, teacher, head, labels)
    (full_ce + 0.37 * full_kl).backward()

    calls = []
    original_checkpoint = reasoning_loss.checkpoint

    def checkpoint_spy(function, *args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(reasoning_loss, "checkpoint", checkpoint_spy)
    chunked_ce, chunked_kl, count = reasoning_loss.chunked_reasoning_losses(
        student_chunked,
        teacher,
        head,
        labels,
        token_chunk_size=3,
    )
    (chunked_ce + 0.37 * chunked_kl).backward()

    assert count == 8
    assert calls == [False, False, False]
    torch.testing.assert_close(chunked_ce, full_ce, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(chunked_kl, full_kl, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        student_chunked.grad, student_full.grad, rtol=2e-6, atol=2e-7
    )
    assert teacher.grad is None
    assert all(parameter.grad is None for parameter in head.parameters())


def test_bfloat16_head_projects_in_head_dtype_and_scores_in_fp32() -> None:
    torch.manual_seed(23)
    head = _frozen_head(hidden=4, vocab=9, dtype=torch.bfloat16)
    student = torch.randn(1, 4, 4, dtype=torch.float32, requires_grad=True)
    teacher = torch.randn(1, 4, 4, dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([[1, -100, 3, 5]], dtype=torch.long)
    ce, kl, count = reasoning_loss.chunked_reasoning_losses(
        student, teacher, head, labels, token_chunk_size=2
    )
    assert ce.dtype == torch.float32
    assert kl.dtype == torch.float32
    assert count == 3
    (ce + kl).backward()
    assert student.grad is not None
    assert student.grad.dtype == torch.float32
    assert teacher.grad is None
    assert head.weight.grad is None


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda values: values.update(token_chunk_size=0), "positive integer"),
        (lambda values: values.update(token_chunk_size=True), "positive integer"),
        (
            lambda values: values.update(
                teacher_hidden=torch.randn(1, 2, 4)
            ),
            "identical shapes",
        ),
        (
            lambda values: values.update(labels=torch.full((2, 3), -100)),
            "no supervised tokens",
        ),
    ],
)
def test_invalid_inputs_fail_closed(mutation, message) -> None:
    values = {
        "student_hidden": torch.randn(2, 3, 5, requires_grad=True),
        "teacher_hidden": torch.randn(2, 3, 5),
        "lm_head": _frozen_head(),
        "labels": torch.tensor([[1, 2, 3], [4, -100, 5]], dtype=torch.long),
        "token_chunk_size": 2,
    }
    mutation(values)
    with pytest.raises(ValueError, match=message):
        reasoning_loss.chunked_reasoning_losses(**values)


def test_trainable_or_dimensionally_incompatible_head_is_rejected() -> None:
    student = torch.randn(1, 2, 5, requires_grad=True)
    teacher = torch.randn(1, 2, 5)
    labels = torch.tensor([[1, 2]], dtype=torch.long)
    trainable = torch.nn.Linear(5, 7, bias=False)
    with pytest.raises(ValueError, match="must be frozen"):
        reasoning_loss.chunked_reasoning_losses(
            student, teacher, trainable, labels, token_chunk_size=1
        )
    wrong_width = _frozen_head(hidden=6, vocab=7)
    with pytest.raises(ValueError, match="input width"):
        reasoning_loss.chunked_reasoning_losses(
            student, teacher, wrong_width, labels, token_chunk_size=1
        )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two CUDA devices to exercise cross-device index placement",
)
def test_supervised_indices_follow_each_hidden_device() -> None:
    head = _frozen_head(hidden=4, vocab=7).to("cuda:0")
    student = torch.randn(1, 4, 4, device="cuda:0", requires_grad=True)
    teacher = torch.randn(1, 4, 4, device="cuda:1", requires_grad=True)
    labels = torch.tensor([[1, -100, 3, 5]], dtype=torch.long, device="cpu")
    ce, kl, count = reasoning_loss.chunked_reasoning_losses(
        student, teacher, head, labels, token_chunk_size=2
    )
    assert count == 3
    (ce + kl).backward()
    assert student.grad is not None
    assert teacher.grad is None
