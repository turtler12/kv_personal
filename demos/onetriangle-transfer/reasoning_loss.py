"""Memory-bounded full-vocabulary reasoning distillation losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def chunked_reasoning_losses(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head: Any,
    labels: torch.Tensor,
    token_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return mean label CE, native-to-mapped KL, and supervised-token count.

    Only positions whose label is not ``-100`` are projected. Each token chunk
    projects through the frozen head and computes FP32 full-vocabulary losses
    inside a non-reentrant checkpoint, so backward recomputes chunk logits
    instead of retaining full-sequence logits or softmax tensors.
    """
    if isinstance(token_chunk_size, bool) or not isinstance(token_chunk_size, int):
        raise ValueError("token_chunk_size must be a positive integer")
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be a positive integer")
    if student_hidden.ndim != 3 or teacher_hidden.ndim != 3:
        raise ValueError("student_hidden and teacher_hidden must be [batch, tokens, hidden]")
    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError("student_hidden and teacher_hidden must have identical shapes")
    if labels.shape != student_hidden.shape[:2]:
        raise ValueError("labels must align with the batch and token dimensions")
    if labels.dtype != torch.long:
        raise ValueError("labels must use torch.long dtype")
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("lm_head must expose a two-dimensional weight tensor")
    if weight.shape[1] != student_hidden.shape[-1]:
        raise ValueError("lm_head input width does not match hidden-state width")
    if any(parameter.requires_grad for parameter in lm_head.parameters()):
        raise ValueError("lm_head must be frozen before computing distillation losses")

    supervised = labels.ne(-100).reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    supervised_tokens = int(supervised.numel())
    if supervised_tokens == 0:
        raise ValueError("labels contain no supervised tokens")

    hidden_width = student_hidden.shape[-1]
    student_tokens = student_hidden.reshape(-1, hidden_width).index_select(
        0, supervised.to(student_hidden.device)
    )
    teacher_tokens = (
        teacher_hidden.detach()
        .reshape(-1, hidden_width)
        .index_select(0, supervised.to(teacher_hidden.device))
    )
    target_tokens = labels.reshape(-1).index_select(0, supervised)
    head_device = weight.device
    head_dtype = weight.dtype

    def chunk_losses(
        student_chunk: torch.Tensor,
        teacher_chunk: torch.Tensor,
        label_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        student_logits = lm_head(
            student_chunk.to(device=head_device, dtype=head_dtype)
        ).float()
        with torch.no_grad():
            teacher_logits = lm_head(
                teacher_chunk.to(device=head_device, dtype=head_dtype)
            ).float()
            teacher_probabilities = F.softmax(teacher_logits, dim=-1)
        labels_on_head = label_chunk.to(device=head_device)
        ce_sum = F.cross_entropy(student_logits, labels_on_head, reduction="sum")
        kl_sum = F.kl_div(
            F.log_softmax(student_logits, dim=-1),
            teacher_probabilities,
            reduction="sum",
        )
        return ce_sum, kl_sum

    ce_total = torch.zeros((), device=head_device, dtype=torch.float32)
    kl_total = torch.zeros((), device=head_device, dtype=torch.float32)
    for start in range(0, supervised_tokens, token_chunk_size):
        stop = min(start + token_chunk_size, supervised_tokens)
        ce_chunk, kl_chunk = checkpoint(
            chunk_losses,
            student_tokens[start:stop],
            teacher_tokens[start:stop],
            target_tokens[start:stop],
            use_reentrant=False,
        )
        ce_total = ce_total + ce_chunk
        kl_total = kl_total + kl_chunk

    return ce_total / supervised_tokens, kl_total / supervised_tokens, supervised_tokens
