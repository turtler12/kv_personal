from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    CacheTranslator,
    pairs,
)

import canonical_mapper  # noqa: E402
import long_context_runtime_v6  # noqa: E402
import long_context_runtime_v7 as runtime  # noqa: E402
from attention_recompute_v1 import (  # noqa: E402
    ATTENTION_ALIAS,
    register_attention_recompute,
)


class ToyRotary(nn.Module):
    def forward(self, _dummy: torch.Tensor, positions: torch.Tensor):
        frequencies = positions.float()[..., None] * positions.new_tensor(
            [0.2, 0.7], dtype=torch.float32
        )
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return 1.25 * angles.cos(), 1.25 * angles.sin()


class ToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.register_parameter(
            "anchor", nn.Parameter(torch.ones(()), requires_grad=False)
        )


class ToyBackbone(nn.Module):
    def __init__(self, layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 4)
        self.layers = nn.ModuleList(ToyLayer() for _ in range(layers))
        self.rotary_emb = ToyRotary()


class ToyReceiver(nn.Module):
    coefficients: torch.Tensor

    def __init__(self, layers: int = 2, vocab: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=1,
            num_attention_heads=1,
            hidden_size=4,
            head_dim=4,
        )
        self.model = ToyBackbone(layers)
        self.generation_config = SimpleNamespace(eos_token_id=1)
        self.register_buffer("coefficients", torch.linspace(-0.8, 0.9, vocab))
        self.requires_grad_(False)

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values,
        use_cache: bool,
        logits_to_keep: int,
        **_kwargs,
    ) -> SimpleNamespace:
        assert use_cache is False
        scalar = sum(
            key.float().mean() + value.float().mean()
            for key, value in pairs(past_key_values)
        )
        kept = input_ids[:, -logits_to_keep:]
        token_term = kept.float()[..., None] * torch.linspace(
            -0.02, 0.03, self.coefficients.numel()
        )
        logits = scalar * self.coefficients.view(1, 1, -1) + token_term
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def _mapper() -> CacheTranslator:
    torch.manual_seed(1901)
    mapper = CacheTranslator(2, 8, 2, 8, rank=3)
    with torch.no_grad():
        mapper.x_mean.normal_(std=0.1)
        mapper.x_scale.uniform_(0.7, 1.4)
        mapper.y_mean.normal_(std=0.1)
        mapper.y_scale.copy_(
            torch.linspace(0.6, 1.5, mapper.y_scale.numel()).reshape_as(
                mapper.y_scale
            )
        )
        mapper.weight.normal_(std=0.2)
        mapper.bias.normal_(std=0.1)
        mapper.down.normal_(std=0.15)
        mapper.up.normal_(std=0.15)
    canonical_mapper.configure_residual_only(mapper)
    return mapper


def _capture(tokens: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return canonical_mapper.detached_cpu_bf16_capture(
        torch.randn(2, tokens, 8, generator=generator),
        torch.randn(2, tokens, 8, generator=generator),
    )


def _questions(context: int) -> list[runtime.QuestionBatch]:
    questions = []
    for index in range(8):
        gold = 2 + (index + context) % 8
        questions.append(
            runtime.QuestionBatch(
                input_ids=torch.tensor([[10 + index, gold]]),
                attention_mask=torch.ones(1, 2, dtype=torch.long),
                labels=torch.tensor([[gold, 1]]),
                gold_token=gold,
                negative_tokens=tuple(token for token in range(2, 10) if token != gold),
            )
        )
    return questions


@pytest.mark.parametrize("tokens", [1023, 1024, 1025, 2053])
def test_detached_cache_vjp_matches_attached_canonical_tail_gradients(tokens: int) -> None:
    source = _capture(tokens, 2200 + tokens)["source"]
    attached = _mapper()
    detached = copy.deepcopy(attached)
    attached_target = ToyReceiver()
    detached_target = copy.deepcopy(attached_target)

    attached_cache = long_context_runtime_v6.build_mapped_cache_chunked(
        attached,
        source,
        attached_target,
        token_chunk_size=1024,
        use_checkpoint=True,
    )
    attached_output = attached_target(
        input_ids=torch.tensor([[3, 4]]),
        attention_mask=torch.ones(1, tokens + 2, dtype=torch.long),
        past_key_values=attached_cache,
        use_cache=False,
        logits_to_keep=2,
    )
    attached_loss = attached_output.logits.float().square().mean()
    attached_loss.backward()

    runtime.reset_vjp_counters()
    detached_cache, leaves = runtime._fresh_detached_cache(
        detached, source, detached_target, token_chunk_size=1024
    )
    assert all(leaf.is_leaf and leaf.grad_fn is None for leaf in leaves)
    for (expected_key, expected_value), (actual_key, actual_value) in zip(
        pairs(attached_cache), pairs(detached_cache), strict=True
    ):
        torch.testing.assert_close(actual_key, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=0)
    detached_output = detached_target(
        input_ids=torch.tensor([[3, 4]]),
        attention_mask=torch.ones(1, tokens + 2, dtype=torch.long),
        past_key_values=detached_cache,
        use_cache=False,
        logits_to_keep=2,
    )
    torch.testing.assert_close(
        detached_output.logits, attached_output.logits, rtol=0, atol=0
    )
    detached_loss = detached_output.logits.float().square().mean()
    cotangents = runtime._receiver_cache_cotangents_cpu(detached_loss, leaves)
    del detached_output, detached_cache, detached_loss, leaves
    runtime._replay_mapper_cache_vjp(
        detached,
        source,
        detached_target,
        cotangents,
        token_chunk_size=1024,
        use_checkpoint=True,
    )

    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(detached, name).grad,
            getattr(attached, name).grad,
            rtol=3e-4,
            atol=2e-6,
        )
    counters = runtime.vjp_counters()
    expected_chunks = 2 * math.ceil(tokens / 1024)
    assert counters == {
        "receiver_backward_calls": 1,
        "receiver_leaf_groups": 2,
        "receiver_leaf_tensors": 4,
        "cotangent_tensors_cpu": 4,
        "mapper_replay_chunks": expected_chunks,
        "mapper_vjp_calls": expected_chunks,
        "live_mapper_chunks": 0,
        "max_live_mapper_chunks": 1,
    }


def test_full_objective_metrics_gradients_and_adamw_match_attached_path() -> None:
    captures = [_capture(tokens, 2300 + index) for index, tokens in enumerate((3, 4, 5, 6))]
    groups = [_questions(index) for index in range(4)]
    attached = _mapper()
    detached = copy.deepcopy(attached)
    attached_target = ToyReceiver()
    detached_target = copy.deepcopy(attached_target)
    attached_optimizer = torch.optim.AdamW(
        [attached.down, attached.up], lr=0.005, weight_decay=0.001, foreach=False
    )
    detached_optimizer = torch.optim.AdamW(
        [detached.down, detached.up], lr=0.005, weight_decay=0.001, foreach=False
    )

    attached_result = long_context_runtime_v6.streamed_four_context_update(
        attached,
        attached_target,
        captures,
        groups,
        attached_optimizer,
        token_chunk_size=1024,
        use_checkpoint=True,
    )
    runtime.reset_vjp_counters()
    detached_result = runtime.streamed_four_context_update(
        detached,
        detached_target,
        captures,
        groups,
        detached_optimizer,
        token_chunk_size=1024,
        use_checkpoint=True,
    )

    for field in ("ce", "mse", "hinge", "loss", "gradient_norm"):
        assert getattr(detached_result, field) == pytest.approx(
            getattr(attached_result, field), rel=4e-5, abs=3e-6
        )
    assert detached_result.contexts == 4
    assert detached_result.questions == 32
    assert detached_result.supervised_tokens == 64
    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(detached, name),
            getattr(attached, name),
            rtol=5e-5,
            atol=3e-7,
        )
        torch.testing.assert_close(
            getattr(detached, name).grad,
            getattr(attached, name).grad,
            rtol=4e-4,
            atol=3e-6,
        )
    assert all(parameter.grad is None for parameter in detached_target.parameters())
    counters = runtime.vjp_counters()
    assert counters["receiver_backward_calls"] == 32
    assert counters["receiver_leaf_groups"] == 64
    assert counters["receiver_leaf_tensors"] == 128
    assert counters["cotangent_tensors_cpu"] == 128
    assert counters["mapper_replay_chunks"] == 64
    assert counters["mapper_vjp_calls"] == 64
    assert counters["max_live_mapper_chunks"] == 1
    assert counters["live_mapper_chunks"] == 0


def test_policy_declares_canonical_bounded_replay() -> None:
    assert runtime.vjp_policy()["max_live_mapper_chunk_graphs"] == 1
    assert runtime.vjp_policy()["token_chunk_size"] == 1024


def test_real_qwen_cache_update_concatenates_without_mutating_prefix_leaves() -> None:
    register_attention_recompute()
    config = Qwen2Config(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
    )
    config._attn_implementation = ATTENTION_ALIAS
    target = Qwen2ForCausalLM(config).eval().requires_grad_(False)
    mapper = _mapper()
    source = _capture(5, 2501)["source"]
    cache, leaves = runtime._fresh_detached_cache(
        mapper, source, target, token_chunk_size=1024
    )
    before = tuple(leaf.detach().clone() for leaf in leaves)
    pointers = tuple(leaf.data_ptr() for leaf in leaves)
    output = target(
        input_ids=torch.tensor([[3, 4]]),
        attention_mask=torch.ones(1, 7, dtype=torch.long),
        past_key_values=cache,
        use_cache=False,
        logits_to_keep=2,
    )
    for leaf, expected, pointer in zip(leaves, before, pointers, strict=True):
        assert leaf.shape[-2] == 5 and leaf.data_ptr() == pointer
        torch.testing.assert_close(leaf, expected, rtol=0, atol=0)
    for layer, key_leaf, value_leaf in zip(
        cache.layers, leaves[::2], leaves[1::2], strict=True
    ):
        assert layer.keys.shape[-2] == 7 and layer.values.shape[-2] == 7
        assert layer.keys.data_ptr() != key_leaf.data_ptr()
        assert layer.values.data_ptr() != value_leaf.data_ptr()

    loss = output.logits.float().square().mean()
    cotangents = runtime._receiver_cache_cotangents_cpu(loss, leaves)
    assert all(value.device.type == "cpu" for value in cotangents)
    runtime._replay_mapper_cache_vjp(
        mapper,
        source,
        target,
        cotangents,
        token_chunk_size=1024,
        use_checkpoint=True,
    )
    assert mapper.down.grad is not None and torch.isfinite(mapper.down.grad).all()
    assert mapper.up.grad is not None and torch.isfinite(mapper.up.grad).all()


def test_replay_validates_full_source_once_not_once_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapper = _mapper()
    target = ToyReceiver()
    source = _capture(2053, 2601)["source"]
    runtime.reset_vjp_counters()
    cache, leaves = runtime._fresh_detached_cache(
        mapper, source, target, token_chunk_size=3
    )
    output = target(
        input_ids=torch.tensor([[3, 4]]),
        attention_mask=torch.ones(1, 2055, dtype=torch.long),
        past_key_values=cache,
        use_cache=False,
        logits_to_keep=2,
    )
    cotangents = runtime._receiver_cache_cotangents_cpu(
        output.logits.float().square().mean(), leaves
    )
    calls = {"structure": 0, "values": 0}
    original_structure = canonical_mapper._validate_source_structure
    original_values = canonical_mapper._validate_source_values

    def structure(*args, **kwargs):
        calls["structure"] += 1
        return original_structure(*args, **kwargs)

    def values(*args, **kwargs):
        calls["values"] += 1
        return original_values(*args, **kwargs)

    monkeypatch.setattr(canonical_mapper, "_validate_source_structure", structure)
    monkeypatch.setattr(canonical_mapper, "_validate_source_values", values)
    runtime._replay_mapper_cache_vjp(
        mapper,
        source,
        target,
        cotangents,
        token_chunk_size=1024,
        use_checkpoint=True,
    )
    assert calls == {"structure": 1, "values": 1}
    assert runtime.vjp_counters()["mapper_replay_chunks"] == 6
