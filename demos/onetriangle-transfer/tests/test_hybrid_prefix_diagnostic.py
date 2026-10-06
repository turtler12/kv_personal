from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


PATH = Path(__file__).parents[1] / "hybrid_prefix_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("onetriangle_hybrid_diagnostic", PATH)
assert SPEC and SPEC.loader
hybrid = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = hybrid
SPEC.loader.exec_module(hybrid)
from engine import _cache_pairs  # noqa: E402


def _target(layers: int = 3) -> Qwen3ForCausalLM:
    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    return Qwen3ForCausalLM(config).eval()


def test_partial_prefix_executes_only_requested_layers_and_matches_native() -> None:
    target = _target(3)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode():
        full = _cache_pairs(
            target(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        )
    mapped = tuple((torch.zeros_like(key), torch.zeros_like(value)) for key, value in full)
    hook_counts = [
        (len(layer._forward_pre_hooks), len(layer._forward_hooks))
        for layer in target.model.layers
    ]

    prefix, trace = hybrid.native_prefix_layers(target, ids, 1)
    repaired = hybrid.splice_native_prefix(mapped, prefix)

    assert trace == {
        "executed_layers": [0],
        "target_forward_lengths": [5],
        "layer_token_work": 5,
        "prefix_tokens": 5,
    }
    assert torch.equal(repaired[0][0], full[0][0])
    assert torch.equal(repaired[0][1], full[0][1])
    assert torch.equal(repaired[1][0], mapped[1][0])
    assert torch.equal(repaired[2][1], mapped[2][1])
    assert [
        (len(layer._forward_pre_hooks), len(layer._forward_hooks))
        for layer in target.model.layers
    ] == hook_counts
    # A normal full forward after the scoped stop proves no stop hook leaked.
    target(input_ids=ids, use_cache=True, logits_to_keep=1)


def test_zero_and_full_layer_boundaries() -> None:
    target = _target(3)
    ids = torch.tensor([[7, 8, 9]])
    empty, zero_trace = hybrid.native_prefix_layers(target, ids, 0)
    assert empty == ()
    assert zero_trace["executed_layers"] == []

    prefix, trace = hybrid.native_prefix_layers(target, ids, 3)
    with torch.inference_mode():
        full = _cache_pairs(
            target(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        )
    assert trace["executed_layers"] == [0, 1, 2]
    assert trace["target_forward_lengths"] == [3, 3, 3]
    assert all(
        torch.equal(actual, expected)
        for actual_pair, expected_pair in zip(prefix, full, strict=True)
        for actual, expected in zip(actual_pair, expected_pair, strict=True)
    )


def test_layer_validation_and_splice_guards() -> None:
    target = _target(2)
    ids = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        hybrid.native_prefix_layers(target, ids, 3)
    pair = (torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8))
    with pytest.raises(ValueError, match="more layers"):
        hybrid.splice_native_prefix((pair,), (pair, pair))
    assert hybrid._repair_layers("0,1,4") == (0, 1, 4)
    with pytest.raises(Exception, match="unique"):
        hybrid._repair_layers("1,1")
