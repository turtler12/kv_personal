from __future__ import annotations

import argparse

import pytest
import torch

from dense_latent_replication.capacity import (
    allocate_simulated_adamw_states,
    cache_summary,
    parser,
    repeated_token_ids,
    simulated_adamw_summary,
    teacher_forcing_ids,
)


class Tokenizer:
    eos_token_id = 2

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        if "Continue" in text:
            return [31, 32, 33]
        if "teacher-forcing" in text:
            return [41, 42]
        return [11, 12, 13, 14]


def test_repeated_token_ids_has_exact_length_and_stable_cycle() -> None:
    tokenizer = Tokenizer()
    assert repeated_token_ids(tokenizer, "source", 10) == [
        11, 12, 13, 14, 11, 12, 13, 14, 11, 12
    ]
    with pytest.raises(ValueError, match="positive"):
        repeated_token_ids(tokenizer, "source", 0)


def test_teacher_forcing_ids_has_exact_suffix_and_predicts_eos() -> None:
    prompt, trace, teacher = teacher_forcing_ids(Tokenizer(), suffix_tokens=9)
    assert prompt == [31, 32, 33]
    assert trace == [41, 42, 41, 42, 41, 42, 2]
    assert teacher == prompt + trace[:-1]
    assert len(teacher) == 9
    assert trace[-1] == Tokenizer.eos_token_id


def test_teacher_forcing_rejects_suffix_shorter_than_prompt() -> None:
    with pytest.raises(ValueError, match="exceeding suffix"):
        teacher_forcing_ids(Tokenizer(), suffix_tokens=2)


def test_teacher_forcing_allows_prompt_only_input_predicting_eos() -> None:
    prompt, trace, teacher = teacher_forcing_ids(Tokenizer(), suffix_tokens=3)
    assert teacher == prompt
    assert trace == [Tokenizer.eos_token_id]


def test_cache_summary_reports_exact_shapes_dtypes_and_bytes() -> None:
    cache = (
        (
            torch.zeros(1, 2, 3, 4, dtype=torch.float32),
            torch.zeros(1, 2, 3, 4, dtype=torch.bfloat16),
        ),
    )
    summary = cache_summary(cache)
    assert summary["layer_count"] == 1
    assert summary["total_bytes"] == 24 * 4 + 24 * 2
    assert summary["layers"][0]["key_shape"] == [1, 2, 3, 4]
    assert summary["layers"][0]["value_dtype"] == "torch.bfloat16"


def test_simulated_adamw_states_are_two_fp32_buffers_without_parameter_update() -> None:
    module = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    before = [parameter.detach().clone() for parameter in module.parameters()]
    states = allocate_simulated_adamw_states(module)
    summary = simulated_adamw_summary(states)

    expected_elements = 2 * sum(parameter.numel() for parameter in module.parameters())
    assert len(states) == 2 * len(list(module.parameters()))
    assert summary["elements"] == expected_elements
    assert summary["bytes"] == expected_elements * torch.tensor([], dtype=torch.float32).element_size()
    assert summary["dtypes"] == ["torch.float32"]
    assert all(not state.requires_grad and torch.count_nonzero(state) == 0 for state in states)
    for original, parameter in zip(before, module.parameters(), strict=True):
        torch.testing.assert_close(parameter, original)


def test_capacity_cli_defaults_to_worst_requested_direction() -> None:
    args: argparse.Namespace = parser().parse_args(["--models", "m.json", "--output", "o.json"])
    assert args.source == "Qwen/Qwen3-8B"
    assert args.target == "Qwen/Qwen3-14B"
    assert args.source_tokens == 1024
    assert args.suffix_tokens == 3200
