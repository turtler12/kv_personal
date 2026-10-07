"""Focused CPU contracts for the Qwen to Ministral modeling primitives."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import weakref

import pytest
import torch


SPEC = importlib.util.spec_from_file_location(
    "qwen_ministral_modeling_test_module",
    Path(__file__).with_name("modeling.py"),
)
assert SPEC and SPEC.loader
modeling = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(modeling)


def test_depth_neighbors_clamps_source_endpoints() -> None:
    neighbors = modeling.depth_neighbors(3, 5, offsets=(-4, 0, 4))
    assert neighbors[0] == [0, 0, 2]
    assert neighbors[-1] == [0, 2, 2]
    assert all(0 <= index < 3 for row in neighbors for index in row)


def test_ridge_fit_reproduces_linear_fixture_and_zeroes_residual() -> None:
    torch.manual_seed(7)
    x = torch.randn(32, 4, dtype=torch.float64)
    truth = torch.tensor([[1.0, -2.0], [0.5, 0.25], [-1.0, 0.75], [2.0, 1.5]], dtype=torch.float64)
    y = x @ truth + torch.tensor([0.3, -0.7], dtype=torch.float64)
    mapper = modeling.ResidualMap(4, 2, rank=3).double()
    mapper.fit(x, y, regularization=1e-8)
    prediction = mapper(x.float()).double()
    assert torch.max(torch.abs(prediction - y)) < 1e-4
    assert torch.count_nonzero(mapper.up.weight).item() == 0


def test_silu_residual_is_zero_initially_then_receives_gradient() -> None:
    mapper = modeling.ResidualMap(3, 2, rank=2)
    x = torch.randn(5, 3)
    before = mapper(x)
    assert torch.allclose(before, mapper.linear(x), atol=1e-6)
    mapper.up.weight.data.fill_(0.25)
    loss = mapper(x).square().mean()
    loss.backward()
    assert mapper.down.weight.grad is not None
    assert mapper.up.weight.grad is not None


def test_cache_mapper_chunking_matches_single_chunk_and_source_zero_changes_output() -> None:
    torch.manual_seed(3)
    mapper = modeling.CacheMapper(2, 3, 4, 3, rank=2)
    raw = {kind: [torch.randn(11, 4) for _ in range(2)] for kind in ("k", "v")}
    indices = list(range(11))
    full = mapper.translate(raw, indices, chunk_size=64)
    chunked = mapper.translate(raw, indices, chunk_size=3)
    for kind in ("k", "v"):
        for a, b in zip(full[kind], chunked[kind], strict=True):
            assert torch.equal(a, b)
    zero = {kind: [torch.zeros_like(value) for value in values] for kind, values in raw.items()}
    zero_output = mapper.translate(zero, indices, chunk_size=3)
    assert any(not torch.equal(a, b) for a, b in zip(full["k"], zero_output["k"], strict=True))


def test_supervised_objective_backpropagates_student_only() -> None:
    student = torch.randn(4, 7, requires_grad=True)
    teacher = torch.randn(4, 7, requires_grad=True)
    objective, metrics = modeling.supervised_objective(student, teacher, [1, 2, 3, 4])
    objective.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert teacher.grad is None
    assert set(metrics) == {"ce", "kl"}


def test_serving_calls_release_cyclic_caches_and_preserve_first_token() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(13)
    config = transformers.Qwen3Config(
        vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=128,
    )
    frozen = modeling.FrozenLM(transformers.Qwen3ForCausalLM(config))
    prefix, suffix = [3, 7, 12], [5, 11]
    raw = frozen.capture(prefix)
    expected, previous = frozen.forward(prefix + suffix)
    expected_id = int(expected[0, -1].argmax())
    del expected, previous
    references = []
    original = frozen.forward

    def cyclic_forward(*args, **kwargs):
        logits, cache = original(*args, **kwargs)
        cache.test_cycle = cache
        references.append(weakref.ref(cache))
        return logits, cache

    frozen.forward = cyclic_forward
    for _ in range(3):
        assert frozen.first_token(raw, suffix) == expected_id
        assert all(ref() is None for ref in references)
    answer, ended, first = frozen.decode(raw, suffix, eos_ids=[], max_new_tokens=2)
    assert answer[0] == expected_id and int(first.argmax()) == expected_id
    assert ended is False
    assert all(ref() is None for ref in references)
    assert raw['k'][0].shape[0] == len(prefix)


@pytest.mark.parametrize("family", ["qwen", "llama"])
def test_tiny_random_native_cache_reinjection_matches_full_forward(family: str) -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(11)
    if family == "qwen":
        config = transformers.Qwen3Config(
            vocab_size=97, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=128,
        )
        model = transformers.Qwen3ForCausalLM(config)
    else:
        config = transformers.LlamaConfig(
            vocab_size=97, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128,
        )
        model = transformers.LlamaForCausalLM(config)
    model.eval().to(dtype=torch.float32)
    frozen = modeling.FrozenLM(model)
    prefix = torch.tensor([3, 7, 12, 19, 23, 31])
    suffix = torch.tensor([5, 11, 17])
    full_logits, _ = frozen.forward(torch.cat((prefix, suffix)), logits_last=len(suffix))
    raw = frozen.capture(prefix)
    split_logits, _ = frozen.forward(suffix, frozen.cache(raw), logits_last=len(suffix))
    assert torch.allclose(split_logits, full_logits, atol=2e-5, rtol=2e-5)


def test_mapper_gradients_reach_raw_features_but_not_frozen_random_qwen() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(13)
    config = transformers.Qwen3Config(
        vocab_size=97, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128,
    )
    model = transformers.Qwen3ForCausalLM(config).eval()
    frozen = modeling.FrozenLM(model)
    raw = {kind: [torch.randn(6, 32, requires_grad=True) for _ in range(2)] for kind in ("k", "v")}
    mapper = modeling.CacheMapper(2, 2, 32, 32, rank=4)
    mapped = mapper.translate(raw, list(range(6)), chunk_size=2)
    cache = frozen.cache(mapped)
    logits, _ = frozen.forward([5, 9], cache, logits_last=1)
    logits.float().square().mean().backward()
    assert any(parameter.grad is not None for parameter in mapper.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_ministral_fixture_is_optional_until_transformers5_remote() -> None:
    transformers = pytest.importorskip("transformers")
    config_type = getattr(transformers, "Ministral3Config", None)
    model_type = getattr(transformers, "Ministral3ForCausalLM", None)
    if config_type is None or model_type is None:
        pytest.skip("Ministral3 classes are provided only by the Transformers 5 runtime")
    torch.manual_seed(17)
    config = config_type(
        vocab_size=97, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=256,
        rope_parameters={"type": "yarn", "rope_theta": 1_000_000.0,
                         "factor": 2.0, "original_max_position_embeddings": 128,
                         "max_position_embeddings": 256, "beta_fast": 32.0,
                         "beta_slow": 1.0, "mscale_all_dim": 1.0,
                         "mscale": 1.0, "llama_4_scaling_beta": 1.0},
    )
    model = model_type(config).eval().to(dtype=torch.float32)
    frozen = modeling.FrozenLM(model)
    # Cross the original YaRN threshold so the position-dependent query scaling
    # is exercised rather than merely present in the configuration.
    prefix = torch.arange(150) % 97
    suffix = torch.tensor([5, 11, 17])
    full_logits, _ = frozen.forward(torch.cat((prefix, suffix)), logits_last=len(suffix))
    raw = frozen.capture(prefix)
    split_logits, _ = frozen.forward(suffix, frozen.cache(raw), logits_last=len(suffix))
    assert torch.allclose(split_logits, full_logits, atol=3e-5, rtol=3e-5)
