"""Exact eight-question gradient accumulation with one-question target forwards."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F


MemoryObserver = Callable[[dict[str, Any]], None]


def _observe(
    observer: MemoryObserver | None, event: str, *, microbatch: int | None = None
) -> None:
    if observer is not None:
        observer({"event": event, "microbatch": microbatch})


def release_mps_memory(
    device: torch.device | str,
    memory_observer: MemoryObserver | None = None,
    *,
    label: str = "cleanup:after",
    microbatch: int | None = None,
) -> None:
    """Synchronize and empty MPS cached allocations, then emit one observation."""
    if torch.device(device).type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    _observe(memory_observer, label, microbatch=microbatch)


def _packed_question(
    pack_teacher_forcing: Callable[..., dict[str, torch.Tensor]],
    tokenizer: Any,
    question: Mapping[str, Any],
    device: torch.device | str,
    eos_id: int,
) -> dict[str, torch.Tensor]:
    packed = pack_teacher_forcing(tokenizer, [question], device, eos_id)
    required = {"input_ids", "attention_mask", "labels"}
    if set(packed) != required or any(
        not isinstance(packed[name], torch.Tensor) for name in required
    ):
        raise ValueError("teacher-forcing packer returned an invalid microbatch")
    return packed


def microbatch_training_step(
    *,
    mapper: torch.nn.Module,
    target: torch.nn.Module,
    target_tokenizer: Any,
    capture: Mapping[str, Any],
    questions: Sequence[Mapping[str, Any]],
    optimizer: torch.optim.Optimizer,
    pack_teacher_forcing: Callable[..., dict[str, torch.Tensor]],
    cache_from_content: Callable[..., Any],
    device: torch.device | str,
    normalize_keys: bool = False,
    mse_weight: float = 0.05,
    max_grad_norm: float = 1.0,
    memory_observer: MemoryObserver | None = None,
) -> dict[str, Any]:
    """Apply one original-equivalent update using eight sequential target forwards.

    CE is accumulated as a token sum divided by the total number of supervised
    tokens across all questions.  The identical capture MSE is recomputed for
    each microbatch and weighted by ``mse_weight / 8``, so its total coefficient
    remains exactly ``mse_weight``.  Mapper graphs are released after each
    backward; the optimizer is zeroed, clipped, and stepped once.
    """
    if len(questions) != 8:
        raise ValueError("microbatch update requires exactly eight questions")
    if not math.isfinite(mse_weight) or mse_weight < 0:
        raise ValueError("mse_weight must be finite and non-negative")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    if any(parameter.requires_grad for parameter in target.parameters()):
        raise ValueError("target model parameters must remain frozen")
    trainable = [
        parameter for parameter in mapper.parameters() if parameter.requires_grad
    ]
    if not trainable or any(
        parameter.dtype != torch.float32 for parameter in trainable
    ):
        raise ValueError("trainable adapter parameters must remain FP32")
    groups = getattr(optimizer, "param_groups", None)
    if (
        not isinstance(groups, list)
        or not groups
        or any(
            group.get("lr") != 1e-5
            or group.get("eps") != 1e-6
            or group.get("weight_decay") != 0.001
            or group.get("foreach") is not False
            for group in groups
        )
    ):
        raise ValueError(
            "optimizer must retain AdamW lr=1e-5 eps=1e-6 decay=.001 foreach=False"
        )
    source = capture.get("source")
    expected = capture.get("target")
    if not isinstance(source, torch.Tensor) or not isinstance(expected, torch.Tensor):
        raise ValueError("capture requires source and target tensors")
    y_scale = getattr(mapper, "y_scale", None)
    if not isinstance(y_scale, torch.Tensor):
        raise ValueError("mapper requires the frozen y_scale buffer")
    eos = getattr(getattr(target, "generation_config", None), "eos_token_id", None)
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target requires a non-negative EOS token ID")

    packed = [
        _packed_question(pack_teacher_forcing, target_tokenizer, question, device, eos)
        for question in questions
    ]
    supervised_counts = [
        int((batch["labels"] != -100).sum().item()) for batch in packed
    ]
    total_supervised = sum(supervised_counts)
    if any(count <= 0 for count in supervised_counts) or total_supervised <= 0:
        raise ValueError("every question requires supervised target tokens")

    optimizer.zero_grad(set_to_none=True)
    release_mps_memory(device, memory_observer, label="update:after-zero-grad-cleanup")
    ce_sum_value = 0.0
    mse_sum_value = 0.0
    forward_records: list[dict[str, int]] = []
    question_batch = packed[0]
    for index, (question_batch, supervised_count) in enumerate(
        zip(packed, supervised_counts, strict=True)
    ):
        _observe(memory_observer, "microbatch:before-forward", microbatch=index)
        x = source.to(device).float()
        y = expected.to(device).float()
        prediction = mapper(x)
        mse = ((prediction - y) / y_scale).square().mean()
        prefix_mask = question_batch["attention_mask"].new_ones(
            (1, prediction.shape[1])
        )
        attention_mask = torch.cat(
            (prefix_mask, question_batch["attention_mask"]), dim=-1
        )
        translated = cache_from_content(prediction, target, normalize_keys, 1)
        supervised_columns = (question_batch["labels"] != -100).any(dim=0)
        first_supervised = int(torch.nonzero(supervised_columns)[0].item())
        keep = int(question_batch["input_ids"].shape[-1] - first_supervised)
        output = target(
            input_ids=question_batch["input_ids"],
            attention_mask=attention_mask,
            past_key_values=translated,
            use_cache=True,
            logits_to_keep=keep,
        )
        labels = question_batch["labels"][:, first_supervised:]
        ce_sum = F.cross_entropy(
            output.logits.float().reshape(-1, output.logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        micro_loss = ce_sum / total_supervised + (mse_weight / len(questions)) * mse
        try:
            if not bool(torch.isfinite(micro_loss)):
                raise FloatingPointError(f"microbatch {index} produced nonfinite loss")
            _observe(memory_observer, "microbatch:before-backward", microbatch=index)
            micro_loss.backward()
            ce_value = float(ce_sum.detach().item())
            mse_value = float(mse.detach().item())
        finally:
            try:
                _observe(memory_observer, "microbatch:before-cleanup", microbatch=index)
            finally:
                del (
                    x,
                    y,
                    prediction,
                    mse,
                    prefix_mask,
                    attention_mask,
                    translated,
                    supervised_columns,
                    output,
                    labels,
                    ce_sum,
                    micro_loss,
                )
                release_mps_memory(
                    device,
                    memory_observer,
                    label="microbatch:after-cleanup",
                    microbatch=index,
                )
        ce_sum_value += ce_value
        mse_sum_value += mse_value
        forward_records.append(
            {
                "index": index,
                "batch_size": 1,
                "supervised_tokens": supervised_count,
                "logits_to_keep": keep,
            }
        )
    try:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            mapper.parameters(), max_grad_norm, error_if_nonfinite=True
        )
    except RuntimeError as error:
        raise FloatingPointError(
            "microbatch accumulation produced nonfinite gradients"
        ) from error
    optimizer.step()
    grad_norm_value = float(grad_norm)
    del grad_norm, packed, question_batch
    gc.collect()
    release_mps_memory(device, memory_observer, label="update:after-step")
    return {
        "questions": 8,
        "target_forwards": len(forward_records),
        "optimizer_steps": 1,
        "total_supervised_tokens": total_supervised,
        "supervised_tokens_per_question": supervised_counts,
        "ce_mean": ce_sum_value / total_supervised,
        "mse_mean": mse_sum_value / len(questions),
        "loss": ce_sum_value / total_supervised
        + mse_weight * (mse_sum_value / len(questions)),
        "grad_norm": grad_norm_value,
        "finite_grad_norm": math.isfinite(grad_norm_value),
        "forwards": forward_records,
    }


__all__ = ["MemoryObserver", "microbatch_training_step", "release_mps_memory"]
