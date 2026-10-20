from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from kvt.qwen35 import Qwen35Cache
from kvt.qwen35_continue import (
    compare_continuations,
    mapped_boundary,
    validate_artifact_pair,
)
from kvt.qwen35_map import ATTENTION, LINEAR, Qwen35Map, weight_name


class _FullLayer:
    def __init__(self) -> None:
        self.keys = None
        self.values = None
        self.is_initialized = False
        self.device = None
        self.dtype = None

    def lazy_initialization(self, keys, values) -> None:
        self.keys = torch.empty(0, dtype=keys.dtype, device=keys.device)
        self.values = torch.empty(0, dtype=values.dtype, device=values.device)
        self.device = keys.device
        self.dtype = keys.dtype
        self.is_initialized = True


class _LinearLayer:
    def __init__(self) -> None:
        self.conv_states = {0: None}
        self.recurrent_states = {0: None}
        self.is_conv_states_initialized = {0: False}
        self.is_recurrent_states_initialized = {0: False}
        self.has_previous_state = {0: False}
        self.conv_kernel_size = {0: None}
        self.device = None
        self.dtype = None


class _DynamicCache:
    def __init__(self, config) -> None:
        self.layers = [
            _LinearLayer() if kind == "linear_attention" else _FullLayer()
            for kind in config.layer_types
        ]

    def get_seq_length(self) -> int:
        full = self.layers[1]
        return 0 if full.keys is None else int(full.keys.shape[-2])


class _FakeModel:
    def __init__(self, bias: int) -> None:
        self.bias = bias
        self.config = SimpleNamespace(layer_types=["linear_attention", "full_attention"])
        self._embedding = SimpleNamespace(weight=torch.empty(32, 1))
        self.calls: list[tuple[list[int], list[int]]] = []

    def get_input_embeddings(self):
        return self._embedding

    def __call__(
        self,
        *,
        input_ids,
        past_key_values,
        position_ids,
        **_kwargs,
    ):
        self.calls.append((input_ids[0].tolist(), position_ids[0].tolist()))
        linear, full = past_key_values.layers
        signal = input_ids.to(torch.float32).sum()
        if linear.conv_states[0] is None:
            linear.conv_states[0] = torch.zeros(1, 3, 2)
            linear.recurrent_states[0] = torch.zeros(1, 1, 1, 1)
        linear.conv_states[0].add_(signal)
        linear.recurrent_states[0].add_(signal)
        linear.is_conv_states_initialized[0] = True
        linear.is_recurrent_states_initialized[0] = True
        linear.has_previous_state[0] = True
        linear.conv_kernel_size[0] = 2
        linear.device = linear.conv_states[0].device
        linear.dtype = linear.conv_states[0].dtype

        keys = input_ids.to(torch.float32).reshape(1, 1, -1, 1)
        values = keys + 100
        if full.keys is None:
            full.lazy_initialization(keys, values)
            full.keys, full.values = keys, values
        else:
            full.keys = torch.cat((full.keys, keys), dim=-2)
            full.values = torch.cat((full.values, values), dim=-2)

        predicted = (input_ids + self.bias) % 32
        logits = torch.nn.functional.one_hot(predicted, num_classes=32).to(torch.float32)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class _Tokenizer:
    eos_token_id = None

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.calls = 0

    def __call__(self, text: str, *, return_tensors: str):
        assert text == "prompt"
        assert return_tensors == "pt"
        self.calls += 1
        return {"input_ids": torch.tensor([self.ids])}


def _artifact() -> Qwen35Map:
    one = torch.ones(1, 1)
    return Qwen35Map(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        source_layer_types=[LINEAR, ATTENTION],
        target_layer_types=[LINEAR, ATTENTION],
        source_layers=[(0,), (1,)],
        weights={
            weight_name(0, "linear_conv_q"): one,
            weight_name(0, "linear_conv_k"): one,
            weight_name(0, "linear_conv_v"): one,
            weight_name(0, "linear_recurrent"): one,
            weight_name(1, "attn_key"): one,
            weight_name(1, "attn_value"): one,
        },
        source_attention_heads=1,
        target_attention_heads=1,
        attention_head_dim=1,
        source_linear_qk_heads=1,
        target_linear_qk_heads=1,
        source_linear_value_heads=1,
        target_linear_value_heads=1,
        linear_head_dim=1,
        conv_kernel_size=2,
    )


def _install_fake_transformers(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(DynamicCache=_DynamicCache))


def test_mapped_boundary_builds_dynamic_cache_and_replays_suffix(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch)
    source = _FakeModel(bias=1)
    target = _FakeModel(bias=2)

    result = mapped_boundary(
        source,
        target,
        _artifact(),
        [2, 3],
        [6],
        native_suffix_ids=[4, 5],
        source_chunk=1,
        target_chunk=1,
    )

    assert isinstance(result.source_cache, Qwen35Cache)
    assert isinstance(result.target_cache, _DynamicCache)
    assert result.source_prefix_tokens == 2
    assert result.target_replay_tokens == 3
    assert source.calls == [([2], [0]), ([3], [1])]
    assert target.calls == [([4], [2]), ([5], [3]), ([6], [4])]
    assert int(result.logits.argmax()) == 8
    assert result.target_cache.get_seq_length() == 5


def test_compare_tokenizes_once_and_runs_all_four_arms(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch)
    tokenizer = _Tokenizer([2, 3, 4, 5])
    source = _FakeModel(bias=1)
    target = _FakeModel(bias=2)

    ids, arms = compare_continuations(
        tokenizer,
        source,
        target,
        _artifact(),
        "prompt",
        native_tail_tokens=3,
        max_new_tokens=3,
    )

    assert tokenizer.calls == 1
    assert ids.tolist() == [[2, 3, 4, 5]]
    assert set(arms) == {"native_target", "source", "mapped_m0", "mapped_native_tail"}
    assert arms["native_target"].token_ids == (7, 9, 11)
    assert arms["source"].token_ids == (6, 7, 8)
    assert arms["mapped_m0"].token_ids == arms["native_target"].token_ids
    assert arms["mapped_native_tail"].token_ids == arms["native_target"].token_ids
    assert arms["native_target"].prompt_tokens == 4
    assert arms["source"].prompt_tokens == 4
    assert arms["mapped_m0"].prompt_tokens == 1
    assert arms["mapped_native_tail"].prompt_tokens == 3


def test_compare_rejects_tail_that_would_leave_no_source_prefix(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch)
    tokenizer = _Tokenizer([2, 3, 4])
    try:
        compare_continuations(
            tokenizer,
            _FakeModel(1),
            _FakeModel(2),
            _artifact(),
            "prompt",
            native_tail_tokens=3,
            max_new_tokens=1,
        )
    except ValueError as exc:
        assert "native_tail_tokens" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected invalid native tail to fail")


def test_validate_artifact_pair_checks_all_checkpoint_pins() -> None:
    source = SimpleNamespace(spec=SimpleNamespace(model_id="source", revision="source-rev"))
    target = SimpleNamespace(spec=SimpleNamespace(model_id="target", revision="target-rev"))
    validate_artifact_pair(_artifact(), source, target)

    target.spec.revision = "wrong"
    try:
        validate_artifact_pair(_artifact(), source, target)
    except ValueError as exc:
        assert "do not match" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected pin mismatch to fail")
