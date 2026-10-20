from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache
from kvt.qwen35_diagnostics import (
    ArtifactInput,
    PromptCase,
    boundary_metrics,
    canonical_json,
    collapse_metrics,
    evaluate_prompt,
    load_heldout_prompt_cases,
    prompt_manifest_digest,
    state_metrics,
    summarize_results,
)
from kvt.qwen35_map import ATTENTION, LINEAR, Qwen35Map, weight_name
from tools.qwen35_mapper_diagnostics import _parse_maps, _validate_args, build_parser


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
        self.config = SimpleNamespace(
            layer_types=["linear_attention", "full_attention"]
        )
        self._embedding = SimpleNamespace(weight=torch.empty(32, 1))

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
        logits = torch.nn.functional.one_hot(predicted, num_classes=32).to(
            torch.float32
        )
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class _Tokenizer:
    eos_token_id = None


class _EncodingTokenizer(_Tokenizer):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) % 31 + 1 for character in text]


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


def _cache(scale: float) -> Qwen35Cache:
    conv = scale * torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    recurrent = scale * torch.tensor([[[[2.0]]]])
    keys = scale * torch.tensor([[[[1.0], [2.0]]]])
    values = scale * torch.tensor([[[[3.0], [4.0]]]])
    return Qwen35Cache(
        (
            LinearAttentionState(conv, recurrent, True, True, True),
            FullAttentionState(keys, values, True),
        ),
        sequence_length=2,
    )


def test_boundary_metrics_and_collapse_are_finite_and_transparent() -> None:
    receiver = torch.tensor([[2.0, 0.0, -1.0]])
    same = boundary_metrics(receiver, receiver.clone())
    shifted = boundary_metrics(receiver, torch.tensor([[0.0, 2.0, -1.0]]))

    assert same["receiver_to_candidate_kl"] == 0.0
    assert same["top1_agreement"] is True
    assert shifted["receiver_to_candidate_kl"] > 0
    assert shifted["top1_agreement"] is False

    healthy = collapse_metrics([1, 2, 3, 4, 5, 6, 7, 8])
    collapsed = collapse_metrics([9] * 8)
    assert healthy["collapsed"] is False
    assert collapsed["collapsed"] is True
    assert collapsed["longest_identical_run"] == 8


def test_state_metrics_report_slots_groups_and_controls() -> None:
    artifact = _artifact()
    native = _cache(1.0)
    mapped = _cache(0.5)
    result = state_metrics(
        mapped, native, artifact, source_state=native, chunk_elements=2
    )

    slots = result["mapped_vs_native"]["slots"]
    assert set(slots) == {
        "attn_key",
        "attn_value",
        "linear_conv_q",
        "linear_conv_k",
        "linear_conv_v",
        "linear_recurrent",
    }
    for metric in slots.values():
        assert metric["nrmse"] == pytest.approx(0.5)
        assert metric["cosine"] == pytest.approx(1.0)
    assert set(result["mapped_vs_native"]["groups"]) == {
        "attention",
        "linear_conv",
        "linear_recurrent",
    }
    assert all(row["available"] for row in result["source_nearest_vs_native"].values())
    assert all(row["nrmse"] == 1.0 for row in result["zero_vs_native"].values())


def test_evaluate_prompt_runs_controls_artifact_and_native_tail_variants(
    monkeypatch,
) -> None:
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(DynamicCache=_DynamicCache)
    )
    artifact = _artifact()
    item = ArtifactInput(
        label="candidate",
        path=Path("candidate.safetensors"),
        artifact=artifact,
        digest=artifact.digest(),
        file_sha256="f" * 64,
    )
    case = PromptCase("generic-mix", 0, "case-0", (2, 3, 4, 5), {"family": "test"})

    result = evaluate_prompt(
        _FakeModel(1),
        _FakeModel(2),
        _Tokenizer(),
        [item],
        case,
        native_tail_tokens=[1, 3, 8],
        max_new_tokens=3,
        state_chunk_elements=2,
    )

    assert result["requested_native_tail_tokens"] == [1, 3, 8]
    assert result["skipped_native_tail_tokens"] == [8]
    assert set(result["controls"]) == {"native_target", "source", "zero_state"}
    assert result["controls"]["zero_state"]["available"] is True
    assert (
        result["controls"]["native_target"]["boundary"]["receiver_to_candidate_kl"]
        == 0.0
    )
    row = result["artifacts"][0]
    assert row["artifact_digest"] == artifact.digest()
    assert [
        variant["native_tail_tokens"] for variant in row["native_tail_variants"]
    ] == [1, 3]
    assert all(
        "linear_recurrent"
        in variant["state_at_mapping_boundary"]["mapped_vs_native"]["slots"]
        for variant in row["native_tail_variants"]
    )
    assert all(
        len(variant["greedy"]["token_ids"]) == 3
        for variant in row["native_tail_variants"]
    )


def test_heldout_prompt_loader_uses_canonical_split_order_and_receiver_tokenizer(
    monkeypatch,
) -> None:
    from kvt import calibration, domain, reasoning_corpus
    from kvt.registry import DatasetPin

    dataset = DatasetPin(
        "kvt-domain/generic-mix-v1", None, "train", "d" * 64, id_key="id"
    )
    monkeypatch.setattr(domain, "pin", lambda name: dataset)
    token = _EncodingTokenizer()

    def select(spec, tokenizer):
        assert spec.train_sequences == 200
        assert spec.selection_prompts == 2
        assert spec.sequence_length == 8
        assert tokenizer is token
        return [[99] * 8], [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [8, 7, 6, 5, 4, 3, 2, 1],
        ]

    monkeypatch.setattr(calibration, "select_calibration_tokens", select)
    monkeypatch.setattr(
        reasoning_corpus,
        "selfstudy_rows",
        lambda name, count, cap: [
            {"id": "self-0", "prefix": "abc", "family": "code", "source": "repo"}
        ],
    )
    cases = load_heldout_prompt_cases(
        token,
        generic_prompts=2,
        generic_prefix_tokens=[4, 6],
        generic_draw_tokens=8,
        selfstudy_prompts=1,
    )

    assert [case.prompt_id for case in cases[:4]] == [
        "generic-mix:heldout-000:L4",
        "generic-mix:heldout-000:L6",
        "generic-mix:heldout-001:L4",
        "generic-mix:heldout-001:L6",
    ]
    assert cases[0].token_ids == (1, 2, 3, 4)
    assert cases[-1].corpus == "generic-selfstudy"
    expected = token.encode("abc", add_special_tokens=False) + token.encode(
        reasoning_corpus.TAIL, add_special_tokens=False
    )
    assert cases[-1].token_ids == tuple(expected)


def test_summary_and_canonical_json_are_deterministic(monkeypatch) -> None:
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(DynamicCache=_DynamicCache)
    )
    artifact = _artifact()
    item = ArtifactInput("map", Path("map"), artifact, artifact.digest(), "0" * 64)
    case = PromptCase("generic-selfstudy", 0, "row", (1, 2, 3), {})
    row = evaluate_prompt(
        _FakeModel(1),
        _FakeModel(2),
        _Tokenizer(),
        [item],
        case,
        native_tail_tokens=[1],
        max_new_tokens=2,
    )
    report = {
        "artifact_digest": artifact.digest(),
        "prompt_manifest": prompt_manifest_digest([case]),
        "summary": summarize_results([row]),
        "results": [row],
    }

    first = canonical_json(report)
    second = canonical_json(json.loads(first))
    assert first == second
    assert first.endswith("\n")
    assert artifact.digest() in first
    summary = report["summary"]["artifacts"][0]
    assert summary["label"] == "map"
    assert "linear_recurrent" in summary["state_slots"]


def test_cli_parser_validates_defaults_and_mapper_labels(tmp_path) -> None:
    first = tmp_path / "a.safetensors"
    second = tmp_path / "b.safetensors"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    parsed = _parse_maps([f"stage2={second}", f"stage1={first}"])
    assert [label for label, _path in parsed] == ["stage1", "stage2"]

    args = build_parser().parse_args(
        [
            "--map",
            str(first),
            "--output",
            "-",
            "--generic-prompts",
            "0",
            "--selfstudy-prompts",
            "1",
        ]
    )
    _validate_args(args)
    assert args.native_tails is None
    assert args.generic_prefix_tokens is None

    duplicate = [f"same={first}", f"same={second}"]
    with pytest.raises(ValueError, match="duplicate mapper label"):
        _parse_maps(duplicate)
