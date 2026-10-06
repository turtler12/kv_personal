"""Differentiable Qwen receiver losses from supplied prefix cache content."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from reasoning_loss import chunked_reasoning_losses
from train_mapper import _build_cache, _model_input


def _validate_target(target: Any) -> None:
    if getattr(getattr(target, "config", None), "model_type", None) not in {
        "qwen2",
        "qwen3",
    }:
        raise ValueError("target must use the Qwen2 or Qwen3 architecture")
    if target.training:
        raise ValueError("target must be in eval mode")
    if any(parameter.requires_grad for parameter in target.parameters()):
        raise ValueError("target, including lm_head, must be frozen")


def _hidden_with_content(
    target: Any,
    content: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    folded: bool,
) -> torch.Tensor:
    input_ids = batch["input_ids"]
    suffix_mask = batch["attention_mask"]
    count = int(input_ids.shape[0])
    prefix = int(content.shape[1])
    cache = _build_cache(content, target, count, folded=folded)
    input_device = _model_input(target)
    input_ids = input_ids.to(input_device)
    suffix_mask = suffix_mask.to(input_device)
    mask = torch.cat(
        (
            torch.ones(count, prefix, dtype=suffix_mask.dtype, device=input_device),
            suffix_mask,
        ),
        dim=1,
    )
    return target.model(
        input_ids=input_ids,
        attention_mask=mask,
        past_key_values=cache,
        use_cache=False,
    ).last_hidden_state


def reasoning_distillation_losses(
    target: Any,
    student_content: torch.Tensor,
    teacher_content: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    token_chunk_size: int,
    *,
    folded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return CE/KL losses while forwarding only suffix tokens through Qwen.

    ``student_content`` remains differentiable through the receiver cache. The
    native teacher cache and hidden states are evaluated under ``no_grad``.
    Objective weights, optimization, and example selection remain caller-owned.
    """
    _validate_target(target)
    required = {"input_ids", "attention_mask", "labels"}
    missing = required.difference(batch)
    if missing:
        raise ValueError(f"batch is missing required tensors: {sorted(missing)}")
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    if input_ids.ndim != 2 or input_ids.dtype != torch.long:
        raise ValueError("input_ids must be a nonempty torch.long [batch, tokens] tensor")
    if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must be a nonempty torch.long [batch, tokens] tensor")
    if attention_mask.shape != input_ids.shape or labels.shape != input_ids.shape:
        raise ValueError("attention_mask and labels must align with input_ids")
    if student_content.shape != teacher_content.shape:
        raise ValueError("student and teacher prefix content must have identical shapes")
    if student_content.ndim != 3 or student_content.shape[1] == 0:
        raise ValueError("prefix content must be nonempty [layers, tokens, width]")

    student_hidden = _hidden_with_content(
        target, student_content, batch, folded=folded
    )
    with torch.no_grad():
        teacher_hidden = _hidden_with_content(
            target, teacher_content.detach(), batch, folded=folded
        )
    return chunked_reasoning_losses(
        student_hidden,
        teacher_hidden,
        target.lm_head,
        labels,
        token_chunk_size,
    )
