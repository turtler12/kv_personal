"""Batch preparation utilities for cross-family behavioral cache training."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor


_FACT_PATTERN = re.compile(r"The (\w+) box is (\w+)\.")
_QUESTION_PATTERN = re.compile(r"What color is the \w+ box\?")


def enumerate_training_questions(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return one genuine question per factual box record in ``case``.

    The prefix and all other metadata are copied unchanged.  Only the declared
    question inside ``suffix`` and its answer are replaced.
    """
    prefix = case.get("prefix")
    suffix = case.get("suffix")
    if not isinstance(prefix, str) or not isinstance(suffix, str):
        raise ValueError("training case requires string prefix and suffix")
    facts = _FACT_PATTERN.findall(prefix)
    if not facts:
        raise ValueError("training prefix contains no box records")

    questions: list[dict[str, Any]] = []
    for name, color in facts:
        replaced, count = _QUESTION_PATTERN.subn(
            f"What color is the {name} box?", suffix
        )
        if count != 1:
            raise ValueError("training question does not match the declared task")
        questions.append({**case, "suffix": replaced, "answer": color})
    return questions


def pack_teacher_forcing(
    tokenizer: Any,
    cases: Sequence[Mapping[str, Any]],
    device: torch.device | str,
    eos_id: int,
) -> dict[str, Tensor]:
    """Right-pad question/answer inputs and causal answer labels.

    For each case the model input is ``suffix + answer[:-1]`` after EOS is
    appended to the answer.  Labels are ``-100`` except from the final suffix
    position onward, so that position predicts the first answer token and the
    final supervised position predicts EOS.

    Right padding keeps every real suffix token at the same relative position.
    With a prefix cache, callers can prepend prefix ones to ``attention_mask``;
    position IDs are then simply ``prefix_length + cumsum(mask) - 1`` for the
    suffix portion (padded positions are ignored by both mask and labels).
    """
    if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
        raise ValueError("eos_id must be a non-negative integer")
    if not cases:
        raise ValueError("at least one training case is required")
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id
    if isinstance(pad_id, bool) or not isinstance(pad_id, int) or pad_id < 0:
        raise ValueError("tokenizer pad_token_id must be a non-negative integer")

    packed_inputs: list[list[int]] = []
    packed_labels: list[list[int]] = []
    for index, case in enumerate(cases):
        suffix = case.get("suffix")
        answer = case.get("answer")
        if not isinstance(suffix, str) or not isinstance(answer, str):
            raise ValueError(f"case {index} requires string suffix and answer")
        suffix_ids = list(tokenizer.encode(suffix, add_special_tokens=False))
        raw_answer_ids = list(tokenizer.encode(answer, add_special_tokens=False))
        combined_ids = list(
            tokenizer.encode(suffix + answer, add_special_tokens=False)
        )
        if suffix_ids + raw_answer_ids != combined_ids:
            raise ValueError(f"case {index} tokenization crosses suffix/answer boundary")
        if not suffix_ids:
            raise ValueError(f"case {index} suffix must contain at least one token")
        if not raw_answer_ids:
            raise ValueError(f"case {index} answer must contain at least one token")

        answer_ids = raw_answer_ids + [eos_id]
        input_ids = suffix_ids + answer_ids[:-1]
        labels = [-100] * (len(suffix_ids) - 1) + answer_ids
        if len(input_ids) != len(labels):
            raise AssertionError("teacher-forcing input and labels differ in length")
        packed_inputs.append(input_ids)
        packed_labels.append(labels)

    maximum = max(len(row) for row in packed_inputs)
    input_tensor = torch.full(
        (len(cases), maximum), pad_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(
        (len(cases), maximum), dtype=torch.long, device=device
    )
    label_tensor = torch.full(
        (len(cases), maximum), -100, dtype=torch.long, device=device
    )
    for row_index, (input_ids, labels) in enumerate(
        zip(packed_inputs, packed_labels, strict=True)
    ):
        length = len(input_ids)
        input_tensor[row_index, :length] = torch.tensor(
            input_ids, dtype=torch.long, device=device
        )
        attention_mask[row_index, :length] = 1
        label_tensor[row_index, :length] = torch.tensor(
            labels, dtype=torch.long, device=device
        )
    return {
        "input_ids": input_tensor,
        "attention_mask": attention_mask,
        "labels": label_tensor,
    }


__all__ = ["enumerate_training_questions", "pack_teacher_forcing"]
