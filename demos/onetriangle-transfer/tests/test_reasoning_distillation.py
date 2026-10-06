from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM


DEMO = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(ROOT / "research"))

from reasoning_distillation import reasoning_distillation_losses  # noqa: E402
from router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    _capture_content_to_device,
)
from train_mapper import _forward_with_content  # noqa: E402


def _target() -> Qwen3ForCausalLM:
    torch.manual_seed(41)
    config = Qwen3Config(
        vocab_size=67,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def _native_content(target: Qwen3ForCausalLM) -> torch.Tensor:
    prefix_ids = torch.tensor([[3, 5, 7, 11]], dtype=torch.long)
    with torch.inference_mode():
        cache = target(input_ids=prefix_ids, use_cache=True).past_key_values
        content = _capture_content_to_device(cache, target, torch.device("cpu"))
    return content.clone()


def _batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[13, 17, 19, 23, 29]], dtype=torch.long),
        "attention_mask": torch.ones((1, 5), dtype=torch.long),
        "labels": torch.tensor([[-100, 17, 19, -100, 29]], dtype=torch.long),
    }


def _full_losses(target, student_content, teacher_content, batch):
    student_logits = _forward_with_content(target, student_content, batch)
    with torch.no_grad():
        teacher_logits = _forward_with_content(target, teacher_content, batch)
    supervised = batch["labels"].ne(-100)
    student = student_logits[supervised]
    teacher = teacher_logits[supervised]
    ce = F.cross_entropy(student, batch["labels"][supervised])
    kl = F.kl_div(
        F.log_softmax(student, dim=-1),
        F.softmax(teacher, dim=-1),
        reduction="sum",
    ) / int(supervised.sum())
    return ce, kl


def test_hidden_path_matches_full_logits_and_mapper_gradients() -> None:
    target = _target()
    native = _native_content(target)
    width = native.shape[-1]
    mapper_full = torch.nn.Linear(width, width, bias=False)
    mapper_chunked = torch.nn.Linear(width, width, bias=False)
    with torch.no_grad():
        mapper_full.weight.copy_(torch.eye(width))
        mapper_chunked.weight.copy_(mapper_full.weight)
    batch = _batch()

    full_ce, full_kl = _full_losses(
        target, mapper_full(native), native, batch
    )
    (full_ce + 0.31 * full_kl).backward()

    observed_lengths = []

    def capture_input_length(_module, _args, kwargs):
        observed_lengths.append(int(kwargs["input_ids"].shape[1]))

    teacher = native.detach().clone().requires_grad_(True)
    handle = target.model.register_forward_pre_hook(capture_input_length, with_kwargs=True)
    try:
        chunked_ce, chunked_kl, count = reasoning_distillation_losses(
            target,
            mapper_chunked(native),
            teacher,
            batch,
            token_chunk_size=2,
        )
    finally:
        handle.remove()
    (chunked_ce + 0.31 * chunked_kl).backward()

    assert count == 3
    assert observed_lengths == [batch["input_ids"].shape[1]] * 2
    torch.testing.assert_close(chunked_ce, full_ce, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(chunked_kl, full_kl, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        mapper_chunked.weight.grad, mapper_full.weight.grad, rtol=3e-6, atol=3e-7
    )
    assert teacher.grad is None
    assert all(parameter.grad is None for parameter in target.parameters())


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda target, batch, student, teacher: target.train(), "eval mode"),
        (
            lambda target, batch, student, teacher: target.requires_grad_(True),
            "must be frozen",
        ),
        (
            lambda target, batch, student, teacher: batch.pop("labels"),
            "missing required",
        ),
        (
            lambda target, batch, student, teacher: batch.update(
                attention_mask=torch.ones((1, 4), dtype=torch.long)
            ),
            "must align",
        ),
    ],
)
def test_contract_failures(mutation, message) -> None:
    target = _target()
    content = _native_content(target)
    batch = _batch()
    mutation(target, batch, content, content)
    with pytest.raises(ValueError, match=message):
        reasoning_distillation_losses(
            target, content, content, batch, token_chunk_size=2
        )
