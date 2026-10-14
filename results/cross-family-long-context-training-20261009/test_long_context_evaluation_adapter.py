from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

from router.research.real_kv_transfer.cross_family_alignment_fast import (  # noqa: E402
    SparseTokenAlignment,
)
from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
    dynamic,
    pairs,
    rotate_half,
)

from long_context_evaluation_adapter import (  # noqa: E402
    ARMS,
    LongContextEvaluationAdapter,
)
from long_context_runtime import LongContextRuntime  # noqa: E402


class ToyTokenizer:
    def __init__(self) -> None:
        self.vocabulary = {
            "<eos>": 2,
            "a": 3,
            "b": 4,
            "c": 5,
            "q": 6,
            "blue": 7,
            "red": 8,
            "x": 9,
            "y": 10,
            "z": 11,
        }
        self.inverse = {value: key for key, value in self.vocabulary.items()}
        self.encoded_texts: list[str] = []

    def _tokens(self, text: str) -> list[tuple[str, tuple[int, int]]]:
        return [(match.group(), match.span()) for match in re.finditer(r"\S+", text)]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        self.encoded_texts.append(text)
        return [self.vocabulary[token] for token, _span in self._tokens(text)]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, object]:
        assert not add_special_tokens and return_offsets_mapping
        self.encoded_texts.append(text)
        tokens = self._tokens(text)
        return {
            "input_ids": [self.vocabulary[token] for token, _span in tokens],
            "offset_mapping": [span for _token, span in tokens],
        }

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        values = [self.inverse[value] for value in ids]
        if skip_special_tokens:
            values = [value for value in values if value != "<eos>"]
        return " ".join(values)


class ToyRotary(nn.Module):
    def forward(self, _dummy: torch.Tensor, positions: torch.Tensor):
        frequencies = positions.float()[..., None] * positions.new_tensor(
            [0.2, 0.7], dtype=torch.float32
        )
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return angles.cos(), angles.sin()


class ToyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_parameter(
            "anchor", nn.Parameter(torch.ones(()), requires_grad=False)
        )


class ToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = ToyAttention()


class ToyBackbone(nn.Module):
    def __init__(self, layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 4)
        self.layers = nn.ModuleList(ToyLayer() for _ in range(layers))
        self.rotary_emb = ToyRotary()


class ToySource(nn.Module):
    def __init__(self, layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=1,
            num_attention_heads=1,
            hidden_size=4,
            head_dim=4,
            max_position_embeddings=64,
        )
        self.model = ToyBackbone(layers)
        self.calls = 0

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool, logits_to_keep: int):
        assert use_cache and logits_to_keep == 1
        self.calls += 1
        length = input_ids.shape[-1]
        positions = torch.arange(length)[None]
        cos, sin = self.model.rotary_emb(torch.zeros(1, length, 1), positions)
        cos, sin = cos[:, None], sin[:, None]
        layers = []
        for layer in range(self.config.num_hidden_layers):
            content = (
                input_ids[0].float()[:, None] * 0.03
                + torch.arange(8).float()[None] * 0.01
                + layer * 0.07
            )
            key, value = content.chunk(2, dim=-1)
            key = key.reshape(length, 1, 4).transpose(0, 1)[None]
            value = value.reshape(length, 1, 4).transpose(0, 1)[None]
            layers.append((key * cos + rotate_half(key) * sin, value))
        return SimpleNamespace(
            logits=torch.zeros(1, 1, 16), past_key_values=dynamic(layers)
        )


class ToyTarget(ToySource):
    def __init__(self, layers: int = 2) -> None:
        super().__init__(layers)
        self.generation_config = SimpleNamespace(eos_token_id=[2])
        self.forward_inputs: list[list[int]] = []
        self.hf_device_map = {
            "model.embed_tokens": "cpu",
            "model.layers.0": "cpu",
            "model.layers.1": "cpu",
            "model.norm": "cpu",
            "lm_head": "cpu",
        }

    def _new_layers(self, input_ids: torch.Tensor, start: int):
        length = input_ids.shape[-1]
        positions = torch.arange(start, start + length)[None]
        cos, sin = self.model.rotary_emb(torch.zeros(1, length, 1), positions)
        cos, sin = cos[:, None], sin[:, None]
        result = []
        for layer in range(self.config.num_hidden_layers):
            content = (
                input_ids[0].float()[:, None] * 0.02
                + torch.arange(8).float()[None] * 0.005
                + layer * 0.04
            )
            key, value = content.chunk(2, dim=-1)
            key = key.reshape(length, 1, 4).transpose(0, 1)[None]
            value = value.reshape(length, 1, 4).transpose(0, 1)[None]
            result.append((key * cos + rotate_half(key) * sin, value))
        return result

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool,
        logits_to_keep: int,
    ):
        assert use_cache and logits_to_keep == 1
        self.calls += 1
        self.forward_inputs.append(input_ids[0].tolist())
        prior = [] if past_key_values is None else pairs(past_key_values)
        start = 0 if not prior else prior[0][0].shape[-2]
        current = self._new_layers(input_ids, start)
        layers = (
            current
            if not prior
            else [
                (
                    torch.cat((old_key, key), dim=-2),
                    torch.cat((old_value, value), dim=-2),
                )
                for (old_key, old_value), (key, value) in zip(
                    prior, current, strict=True
                )
            ]
        )
        next_token = 2 if input_ids.shape[-1] == 1 and int(input_ids[0, 0]) == 7 else 7
        logits = torch.full((1, 1, 16), -9.0)
        logits[0, 0, next_token] = 9.0
        return SimpleNamespace(logits=logits, past_key_values=dynamic(layers))


class TickClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.001
        return self.value


def make_runtime() -> tuple[LongContextRuntime, ToyTokenizer, ToyTokenizer]:
    torch.manual_seed(42)
    source = ToySource()
    target = ToyTarget()
    mapper = CacheTranslator(2, 8, 2, 8, rank=3)
    runtime = LongContextRuntime(source, target, mapper)
    return runtime, ToyTokenizer(), ToyTokenizer()


def case() -> dict[str, str]:
    return {
        "id": "public-toy-case",
        "prefix": "a b c ",
        "wrong_prefix": "x y z ",
        "suffix": "q",
        "empty": "q",
        "answer": "blue",
        "wrong_answer": "red",
    }


def adapter(
    mode: str,
    *,
    events: list[str] | None = None,
) -> tuple[
    LongContextEvaluationAdapter, LongContextRuntime, ToyTokenizer, ToyTokenizer
]:
    runtime, source_tokenizer, target_tokenizer = make_runtime()
    result = LongContextEvaluationAdapter(
        runtime,
        source_tokenizer,
        target_tokenizer,
        alignment_mode=mode,
        token_chunk_size=2,
        dense_target_chunk_size=2,
        clock=TickClock(),
        event_hook=None if events is None else events.append,
    )
    return result, runtime, source_tokenizer, target_tokenizer


@pytest.mark.parametrize("arm", ARMS)
def test_all_branches_route_and_report_exact_eos_and_geometry(arm: str) -> None:
    mode = "dense" if arm == "dense" else "sparse"
    evaluation, runtime, source_tokenizer, _target_tokenizer = adapter(mode)
    row = evaluation.evaluate_case(
        case(), arm, instrument=arm not in {"native", "dense", "sparse"}
    )

    assert row["generated_ids"] == [7]
    assert row["generated_ids_with_terminal"] == [7, 2]
    assert row["terminal_token_id"] == 2
    assert row["eos_token_ids"] == [2]
    assert row["answer"] == "blue"
    assert row["correct"] is True
    assert row["terminated"] is True
    assert row["cold_metadata"] is True
    assert row["receiver_placement"] == runtime.target_device_map
    assert row["target_prefix_tokens"] == 3
    assert row["suffix_tokens"] == 1
    assert row["first_result_cache_tokens"] == (1 if arm == "no_context" else 4)
    assert row["final_cache_tokens"] == (2 if arm == "no_context" else 5)

    if arm in {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}:
        assert runtime.source.calls == 1
        assert row["source_prefill_performed"] is True
        assert row["fresh_source_prefill"] is True
        assert row["prefix_cache_tokens"] == 3
        assert row["target_forward_lengths"] == [1, 1]
    else:
        assert runtime.source.calls == 0
        assert row["source_prefill_performed"] is False
        assert row["fresh_source_prefill"] is None
    if arm == "wrong_source":
        assert "x y z " in source_tokenizer.encoded_texts
    if arm == "wrong_native":
        assert runtime.target.forward_inputs[0] == [9, 10, 11, 6]
    if arm == "split_native":
        assert row["prefix_cache_tokens"] == 3
        assert row["target_forward_lengths"] == [3, 1, 1]
    if arm == "native":
        assert row["target_forward_lengths"] == [4, 1]
    if arm == "no_context":
        assert row["target_forward_lengths"] == [1, 1]
    assert all(parameter.grad is None for parameter in runtime.mapper.parameters())


def test_dense_path_never_materializes_full_dense_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation, _runtime, _source, _target = adapter("dense")

    def forbidden(_self: SparseTokenAlignment):
        raise AssertionError("full dense alignment must not be materialized")

    monkeypatch.setattr(SparseTokenAlignment, "to_dense", forbidden)
    row = evaluation.evaluate_case(case(), "dense")
    assert row["generated_ids_with_terminal"] == [7, 2]


def test_cold_reset_precedes_timer_and_fresh_source_prefill() -> None:
    events: list[str] = []
    evaluation, _runtime, _source, _target = adapter("sparse", events=events)
    first = evaluation.evaluate_case(case(), "sparse")
    second = evaluation.evaluate_case(case(), "sparse")

    assert events[:4] == [
        "cold_metadata_reset",
        "first_logit_timer_start",
        "source_capture_start",
        "source_capture_end",
    ]
    assert events.index("source_capture_end") < events.index("first_logit_ready")
    assert first["total_first_logit_ms"] > 0
    assert first["metadata_built_after_timer_start"] is True
    assert first["cold_metadata_receipt"]["generation"] == 1
    assert second["cold_metadata_receipt"]["generation"] == 2
    assert second["cold_metadata_receipt"]["previous_case_metadata_cleared"] is True


def test_receiver_placement_is_frozen_before_forward() -> None:
    evaluation, runtime, _source, _target = adapter("sparse")
    runtime.target.hf_device_map["model.layers.0"] = "cuda:7"
    with pytest.raises(RuntimeError, match="placement changed"):
        evaluation.evaluate_case(case(), "sparse")
    assert runtime.source.calls == 0
    assert runtime.target.calls == 0


def test_alignment_arm_must_match_adapter_and_malformed_eos_is_rejected() -> None:
    evaluation, runtime, _source, _target = adapter("sparse")
    with pytest.raises(ValueError, match="alignment mode"):
        evaluation.evaluate_case(case(), "dense")
    runtime.target.generation_config.eos_token_id = None
    with pytest.raises(ValueError, match="EOS"):
        evaluation.evaluate_case(case(), "sparse")
    assert runtime.source.calls == 0
    assert runtime.target.calls == 0
