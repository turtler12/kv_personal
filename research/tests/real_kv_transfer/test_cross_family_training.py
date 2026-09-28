# pyright: reportMissingImports=false
"""Tests for cross-family behavioral batch preparation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from router.research.real_kv_transfer.cross_family_prefill import (
    cache_from_content,
    pairs,
)
from router.research.real_kv_transfer.cross_family_training import (
    enumerate_training_questions,
    pack_teacher_forcing,
)


class _CharacterTokenizer:
    pad_token_id = 0

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [3 + ord(character) % 37 for character in text]


def test_enumerate_training_questions_covers_all_eight_prefix_facts() -> None:
    names = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow")
    colors = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
    prefix = "Box records:\n" + "\n".join(
        f"The {name} box is {color}." for name, color in zip(names, colors, strict=True)
    )
    case = {
        "id": "train-0",
        "prefix": prefix,
        "suffix": "<user>What color is the cedar box?</user><assistant>",
        "answer": "red",
        "records": 8,
    }

    questions = enumerate_training_questions(case)
    assert len(questions) == 8
    assert all(question["prefix"] is prefix for question in questions)
    assert {
        (question["suffix"], question["answer"]) for question in questions
    } == {
        (f"<user>What color is the {name} box?</user><assistant>", color)
        for name, color in zip(names, colors, strict=True)
    }
    assert all(question["id"] == case["id"] for question in questions)


def test_pack_teacher_forcing_has_exact_answer_and_eos_alignment() -> None:
    tokenizer = _CharacterTokenizer()
    cases = [
        {"suffix": "Q?", "answer": "red"},
        {"suffix": "Long Q?", "answer": "purple"},
    ]
    packed = pack_teacher_forcing(tokenizer, cases, "cpu", eos_id=2)
    input_ids = packed["input_ids"]
    attention_mask = packed["attention_mask"]
    labels = packed["labels"]

    for row, case in enumerate(cases):
        suffix = tokenizer.encode(case["suffix"], add_special_tokens=False)
        answer = tokenizer.encode(case["answer"], add_special_tokens=False) + [2]
        expected_input = suffix + answer[:-1]
        length = len(expected_input)
        assert input_ids[row, :length].tolist() == expected_input
        assert attention_mask[row, :length].tolist() == [1] * length
        assert attention_mask[row, length:].tolist() == [0] * (
            input_ids.shape[1] - length
        )
        assert labels[row, : len(suffix) - 1].tolist() == [-100] * (
            len(suffix) - 1
        )
        assert labels[row, len(suffix) - 1 : length].tolist() == answer
        assert labels[row, length:].tolist() == [-100] * (
            input_ids.shape[1] - length
        )


def _tiny_qwen3() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval().requires_grad_(False)


def _expand_cache(cache, batch: int) -> DynamicCache:
    expanded = DynamicCache()
    for layer_index, (key, value) in enumerate(pairs(cache)):
        expanded.update(
            key.expand(batch, -1, -1, -1),
            value.expand(batch, -1, -1, -1),
            layer_index,
        )
    return expanded


def test_real_qwen3_batched_and_single_losses_and_cache_gradients_match() -> None:
    torch.manual_seed(29)
    tokenizer = _CharacterTokenizer()
    cases = [
        {"suffix": "Q?", "answer": "red"},
        {"suffix": "Which box?", "answer": "purple"},
        {"suffix": "Color?", "answer": "blue"},
    ]
    model = _tiny_qwen3()
    prefix_length = 4
    batch_content = torch.randn(1, prefix_length, 32, requires_grad=True)
    packed = pack_teacher_forcing(tokenizer, cases, "cpu", eos_id=2)
    input_ids = packed["input_ids"]
    suffix_mask = packed["attention_mask"]
    labels = packed["labels"]
    batch_cache = _expand_cache(
        cache_from_content(batch_content, model), len(cases)
    )
    full_mask = torch.cat(
        (torch.ones(len(cases), prefix_length, dtype=torch.long), suffix_mask), dim=1
    )
    position_ids = prefix_length + suffix_mask.cumsum(-1) - 1
    batch_output = model(
        input_ids=input_ids,
        attention_mask=full_mask,
        position_ids=position_ids,
        past_key_values=batch_cache,
        use_cache=True,
    )
    batch_loss = F.cross_entropy(
        batch_output.logits.reshape(-1, model.config.vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
    )
    batch_loss.backward()
    assert batch_content.grad is not None
    batch_gradient = batch_content.grad.detach().clone()

    single_content = batch_content.detach().clone().requires_grad_(True)
    loss_sum = single_content.new_zeros(())
    supervised_tokens = 0
    for case in cases:
        single = pack_teacher_forcing(tokenizer, [case], "cpu", eos_id=2)
        ids = single["input_ids"]
        mask = single["attention_mask"]
        single_labels = single["labels"]
        single_cache = cache_from_content(single_content, model)
        attention_mask = torch.cat(
            (torch.ones(1, prefix_length, dtype=torch.long), mask), dim=1
        )
        single_positions = prefix_length + mask.cumsum(-1) - 1
        output = model(
            input_ids=ids,
            attention_mask=attention_mask,
            position_ids=single_positions,
            past_key_values=single_cache,
            use_cache=True,
        )
        loss_sum = loss_sum + F.cross_entropy(
            output.logits.reshape(-1, model.config.vocab_size),
            single_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        supervised_tokens += int((single_labels != -100).sum())
    single_loss = loss_sum / supervised_tokens
    single_loss.backward()

    torch.testing.assert_close(batch_loss, single_loss, rtol=2e-5, atol=2e-6)
    assert single_content.grad is not None
    torch.testing.assert_close(batch_gradient, single_content.grad, rtol=3e-5, atol=3e-6)


def test_qwen3_trailing_supervised_logits_match_full_loss_and_cache_gradients() -> None:
    torch.manual_seed(43)
    tokenizer = _CharacterTokenizer()
    cases = [
        {"suffix": "Ask?", "answer": "red"},
        {"suffix": "Which box color?", "answer": "purple"},
        {"suffix": "Color now?", "answer": "blue"},
    ]
    model = _tiny_qwen3()
    prefix_length = 4
    packed = pack_teacher_forcing(tokenizer, cases, "cpu", eos_id=2)
    input_ids = packed["input_ids"]
    suffix_mask = packed["attention_mask"]
    labels = packed["labels"]
    full_mask = torch.cat(
        (torch.ones(len(cases), prefix_length, dtype=torch.long), suffix_mask), dim=1
    )
    position_ids = prefix_length + suffix_mask.cumsum(-1) - 1
    supervised_columns = torch.nonzero(
        (labels != -100).any(0), as_tuple=False
    ).flatten()
    first_supervised = int(supervised_columns[0].item())
    logits_to_keep = input_ids.shape[-1] - first_supervised
    assert 0 < logits_to_keep < input_ids.shape[-1]

    initial = torch.randn(1, prefix_length, 32)
    full_content = initial.clone().requires_grad_(True)
    full_cache = _expand_cache(
        cache_from_content(full_content, model), len(cases)
    )
    full_output = model(
        input_ids=input_ids,
        attention_mask=full_mask,
        position_ids=position_ids,
        past_key_values=full_cache,
        use_cache=True,
    )
    full_loss = F.cross_entropy(
        full_output.logits.reshape(-1, model.config.vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
    )
    full_loss.backward()
    assert full_content.grad is not None
    full_gradient = full_content.grad.detach().clone()

    trailing_content = initial.clone().requires_grad_(True)
    trailing_cache = _expand_cache(
        cache_from_content(trailing_content, model), len(cases)
    )
    trailing_output = model(
        input_ids=input_ids,
        attention_mask=full_mask,
        position_ids=position_ids,
        past_key_values=trailing_cache,
        use_cache=True,
        logits_to_keep=logits_to_keep,
    )
    trailing_labels = labels[:, first_supervised:]
    assert trailing_output.logits.shape[1] == trailing_labels.shape[1]
    trailing_loss = F.cross_entropy(
        trailing_output.logits.reshape(-1, model.config.vocab_size),
        trailing_labels.reshape(-1),
        ignore_index=-100,
    )
    trailing_loss.backward()

    torch.testing.assert_close(trailing_loss, full_loss, rtol=1e-6, atol=1e-6)
    assert trailing_content.grad is not None
    torch.testing.assert_close(
        trailing_content.grad, full_gradient, rtol=2e-5, atol=2e-7
    )
