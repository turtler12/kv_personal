# pyright: reportMissingImports=false
"""CPU integration tests for the standalone cross-family prefill experiment."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from router.research.real_kv_transfer.cross_family_prefill import (
    CacheTranslator,
    alternate_training_question,
    cache_from_content,
    case_fingerprints,
    content_cache,
    make_cases,
    pairs,
)


def test_query_augmentation_reuses_prefix_and_uses_its_actual_facts() -> None:
    import random

    case = {"prefix": "The cedar box is purple.\nThe oak box is blue.",
            "suffix": "What color is the cedar box?", "answer": "purple", "id": "train-1"}
    rng = random.Random(32)
    observed = set()
    for _ in range(20):
        augmented = alternate_training_question(case, rng)
        assert augmented["prefix"] == case["prefix"]
        assert (augmented["suffix"], augmented["answer"]) in {
            ("What color is the cedar box?", "purple"),
            ("What color is the oak box?", "blue"),
        }
        observed.add(augmented["answer"])
    assert observed == {"purple", "blue"}
    with pytest.raises(ValueError, match="duplicate examples"):
        case_fingerprints([case, {**case, "id": "a-different-id"}])


def _tiny_llama() -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return LlamaForCausalLM(config).eval()


def _tiny_qwen3() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rope_theta=1_000_000.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.mark.parametrize(
    "model_factory", [_tiny_llama, _tiny_qwen3], ids=["llama", "qwen3"]
)
def test_content_cache_rope_round_trip_on_real_tiny_models(
    model_factory: Callable[[], Any],
) -> None:
    torch.manual_seed(11)
    model = model_factory()
    input_ids = torch.tensor([[1, 5, 7, 9]])

    with torch.no_grad():
        output = model(input_ids=input_ids, use_cache=True)
        content = content_cache(output.past_key_values, model)
        restored = cache_from_content(content, model)

    expected_width = (
        2 * model.config.num_key_value_heads * model.config.head_dim
    )
    assert content.shape == (
        model.config.num_hidden_layers,
        input_ids.shape[-1],
        expected_width,
    )
    for (expected_key, expected_value), (key, value) in zip(
        pairs(output.past_key_values), pairs(restored), strict=True
    ):
        torch.testing.assert_close(key, expected_key, rtol=1e-5, atol=3e-7)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)


def test_qwen3_key_normalization_sets_weighted_rms_preserves_values_and_gradients(
) -> None:
    torch.manual_seed(17)
    model = _tiny_qwen3().requires_grad_(False)
    weights = []
    with torch.no_grad():
        for layer_index, layer in enumerate(model.model.layers):
            weight = torch.linspace(0.5, 1.5, model.config.head_dim) + layer_index * 0.1
            layer.self_attn.k_norm.weight.copy_(weight)
            weights.append(weight)

    content = torch.randn(3, 5, 32, requires_grad=True)
    original_values = content[..., 16:].detach().clone()
    normalized_cache = cache_from_content(content, model, normalize_keys=True)
    recovered = content_cache(normalized_cache, model)
    recovered_keys = recovered[..., :16].reshape(3, 5, 2, 8)
    layer_weights = torch.stack(weights)[:, None, None, :]
    weighted_rms = (recovered_keys / layer_weights).square().mean(-1).sqrt()

    torch.testing.assert_close(weighted_rms, torch.ones_like(weighted_rms), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(recovered[..., 16:], original_values, atol=0, rtol=0)

    loss = content.new_zeros(())
    for key, value in pairs(normalized_cache):
        loss = loss + key[..., 0].sum() + value.square().mean()
    loss.backward()
    assert content.grad is not None
    assert torch.isfinite(content.grad).all()
    assert content.grad[..., :16].abs().max().item() > 0


def test_llama_rejects_explicit_key_normalization() -> None:
    model = _tiny_llama()
    content = torch.randn(2, 4, 16)
    with pytest.raises(ValueError, match="explicit k_norm"):
        cache_from_content(content, model, normalize_keys=True)


def test_translator_handles_different_geometry_and_backpropagates_through_suffix(
) -> None:
    torch.manual_seed(23)
    source = _tiny_llama().requires_grad_(False)
    target = _tiny_qwen3().requires_grad_(False)
    prefix_ids = torch.tensor([[1, 4, 6, 8]])

    with torch.no_grad():
        source_output = source(input_ids=prefix_ids, use_cache=True)
        target_output = target(input_ids=prefix_ids, use_cache=True)
        source_content = content_cache(source_output.past_key_values, source)
        target_content = content_cache(target_output.past_key_values, target)

    assert source_content.shape == (2, 4, 16)
    assert target_content.shape == (3, 4, 32)
    translator = CacheTranslator(
        source_layers=source_content.shape[0],
        source_width=source_content.shape[-1],
        target_layers=target_content.shape[0],
        target_width=target_content.shape[-1],
        rank=4,
    )
    prediction = translator(source_content)
    assert prediction.shape == target_content.shape
    assert translator.selected.tolist() == [0, 0, 1]

    translated_cache = cache_from_content(prediction, target)
    for key, value in pairs(translated_cache):
        assert key.shape == (1, 2, 4, 8)
        assert value.shape == (1, 2, 4, 8)

    suffix_ids = torch.tensor([[10, 12]])
    output = target(
        input_ids=suffix_ids,
        past_key_values=translated_cache,
        use_cache=True,
    )
    loss = output.logits.square().mean()
    loss.backward()

    assert translator.weight.grad is not None
    assert translator.weight.grad.abs().max().item() > 0
    assert translator.up.grad is not None
    assert translator.up.grad.abs().max().item() > 0
    assert all(parameter.grad is None for parameter in target.parameters())


class _CharacterChatTokenizer:
    """Minimal concatenative tokenizer with a deterministic chat template."""

    @staticmethod
    def apply_chat_template(
        messages,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        assert not tokenize
        assert not enable_thinking
        rendered = "".join(
            f"<{message['role']}>{message['content']}</{message['role']}>\n"
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(character) for character in text]


def test_make_cases_is_seed_stable_and_keeps_answer_out_of_query() -> None:
    tokenizer = _CharacterChatTokenizer()
    first = make_cases(tokenizer, seed=37, count=5, records=6)
    second = make_cases(tokenizer, seed=37, count=5, records=6)

    assert first == second
    assert [case["id"] for case in first] == [f"37-{index}" for index in range(5)]
    for case in first:
        assert case["suffix"].startswith("<user>What color is the ")
        assert case["answer"].lower() not in case["suffix"].lower()
        assert case["answer"].lower() not in case["empty"].lower()
        assert "Box records:" in case["prefix"]
        assert "Box records:" not in case["suffix"]
        assert "Box records:" not in case["empty"]
        assert tokenizer.encode(
            case["prefix"] + case["suffix"], add_special_tokens=False
        ) == tokenizer.encode(case["prefix"], add_special_tokens=False) + tokenizer.encode(
            case["suffix"], add_special_tokens=False
        )
