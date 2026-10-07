"""CPU contracts for the isolated boundary-v1 versus overlap-v1 candidate."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "research"))
sys.path.insert(0, str(HERE))

import transformers  # noqa: E402

if not hasattr(transformers, "MistralCommonBackend"):
    transformers.MistralCommonBackend = object
if not hasattr(transformers, "AutoModelForImageTextToText"):
    transformers.AutoModelForImageTextToText = object

import experiment  # noqa: E402
import modeling  # noqa: E402
import tokenization  # noqa: E402
import alignment_lab  # noqa: E402
from alignment_lab import build_alignment  # noqa: E402
from tokenization import boundary_alignment  # noqa: E402


assert Path(experiment.__file__).resolve().parent == HERE
assert Path(modeling.__file__).resolve().parent == HERE
assert Path(tokenization.__file__).resolve().parent == HERE
assert Path(alignment_lab.__file__).resolve().parent == HERE


def _dense(source, target):
    result = torch.zeros(len(target), len(source), dtype=torch.float32)
    duplicate_count = {span: source.count(span) for span in set(source)}
    for target_row, (target_start, target_end) in enumerate(target):
        weights = torch.tensor([
            max(0, min(target_end, source_end) - max(target_start, source_start))
            / duplicate_count[(source_start, source_end)]
            for source_start, source_end in source
        ], dtype=torch.float32)
        result[target_row] = weights / weights.sum()
    return result


def _raw(layers=2, tokens=11, width=4, *, requires_grad=False):
    return {kind: [torch.randn(tokens, width, requires_grad=requires_grad)
                   for _ in range(layers)] for kind in ("k", "v")}


def test_boundary_v1_preserves_original_gather_and_chunk_behavior() -> None:
    torch.manual_seed(3)
    mapper = modeling.CacheMapper(2, 3, 4, 3, rank=2)
    raw = _raw()
    source_offsets = [(0, 3), (3, 6), (6, 8), (8, 11)]
    target_offsets = [(0, 1), (1, 3), (3, 7), (7, 11)]
    indices = boundary_alignment(source_offsets, target_offsets)

    expected = {kind: [] for kind in ("k", "v")}
    for kind in expected:
        selected = torch.tensor(indices)
        for layer, mapping in enumerate(mapper.maps[kind]):
            features = torch.cat([
                raw[kind][source_layer].index_select(0, selected)
                for source_layer in mapper.neighbors[layer]
            ], dim=-1)
            expected[kind].append(mapping(features).to(torch.bfloat16))

    full = mapper.translate(raw, indices, chunk_size=64)
    chunked = mapper.translate(raw, indices, chunk_size=2)
    for kind in expected:
        for baseline, actual, split in zip(
            expected[kind], full[kind], chunked[kind], strict=True
        ):
            assert torch.equal(actual, baseline)
            assert torch.equal(split, baseline)


def test_overlap_full_and_chunk_outputs_and_gradients_match_dense_oracle() -> None:
    torch.manual_seed(19)
    source = [(0, 2), (2, 5), (5, 7), (7, 11)]
    target = [(0, 4), (4, 6), (6, 11)]
    plan = build_alignment(source, target, text_length=11)
    dense = _dense(source, target)
    baseline_mapper = modeling.CacheMapper(2, 2, 4, 3, rank=2)
    baseline_mapper.training_policy("joint")
    with torch.no_grad():
        for maps in baseline_mapper.maps.values():
            for mapping in maps:
                mapping.up.weight.fill_(0.125)
    full_mapper = copy.deepcopy(baseline_mapper)
    chunk_mapper = copy.deepcopy(baseline_mapper)
    dense_mapper = copy.deepcopy(baseline_mapper)
    fixture = _raw(tokens=4)

    def clone_raw():
        return {kind: [value.detach().clone().requires_grad_(True) for value in values]
                for kind, values in fixture.items()}

    full_raw, chunk_raw, dense_raw = clone_raw(), clone_raw(), clone_raw()
    sparse_full = full_mapper.translate(full_raw, plan, chunk_size=64)
    sparse_chunked = chunk_mapper.translate(chunk_raw, plan, chunk_size=1)
    dense_aligned = {kind: [dense @ value for value in values]
                     for kind, values in dense_raw.items()}
    dense_output = dense_mapper.translate(
        dense_aligned, list(range(len(target))), chunk_size=64
    )
    for kind in sparse_full:
        for full, chunked, oracle in zip(
            sparse_full[kind], sparse_chunked[kind], dense_output[kind], strict=True
        ):
            torch.testing.assert_close(full, chunked, rtol=0, atol=0)
            torch.testing.assert_close(full, oracle, rtol=0, atol=0)

    outputs = (sparse_full, sparse_chunked, dense_output)
    for output in outputs:
        sum(value.float().square().sum()
            for values in output.values() for value in values).backward()
    for kind in full_raw:
        for full_value, chunk_value, dense_value in zip(
            full_raw[kind], chunk_raw[kind], dense_raw[kind], strict=True
        ):
            torch.testing.assert_close(
                full_value.grad, chunk_value.grad, rtol=2e-3, atol=2e-3
            )
            torch.testing.assert_close(
                full_value.grad, dense_value.grad, rtol=2e-3, atol=2e-3
            )
    full_parameters = dict(full_mapper.named_parameters())
    chunk_parameters = dict(chunk_mapper.named_parameters())
    dense_parameters = dict(dense_mapper.named_parameters())
    assert any(name.endswith("down.weight") for name in full_parameters)
    for name, parameter in full_parameters.items():
        assert parameter.grad is not None, name
        if name.endswith("down.weight"):
            assert torch.count_nonzero(parameter.grad).item() > 0
        torch.testing.assert_close(
            parameter.grad, chunk_parameters[name].grad, rtol=2e-3, atol=2e-3
        )
        torch.testing.assert_close(
            parameter.grad, dense_parameters[name].grad, rtol=2e-3, atol=2e-3
        )


@pytest.mark.parametrize("policy", ["boundary-v1", "overlap-v1"])
def test_calibration_rows_and_mapper_features_share_the_selected_policy(policy) -> None:
    source = [(0, 2), (2, 5), (5, 8)]
    target = [(0, 1), (1, 4), (4, 8)]
    alignment = (boundary_alignment(source, target) if policy == "boundary-v1"
                 else build_alignment(source, target, text_length=8))
    raw = _raw(tokens=3)
    selected = [2, 0, 2]
    candidate = experiment.Experiment.__new__(experiment.Experiment)
    captured = candidate.calibration_source_rows(raw, alignment, selected)

    selected_alignment = modeling.select_token_alignment_rows(alignment, selected)
    mapper = modeling.CacheMapper(2, 1, 4, 3, rank=2)
    expected_features = torch.cat([
        captured["k"][layer] for layer in mapper.neighbors[0]
    ], dim=-1)
    actual_features = mapper.features(raw, "k", 0, selected_alignment)
    torch.testing.assert_close(actual_features, expected_features)


def test_checkpoint_alignment_identity_is_required_and_must_match() -> None:
    boundary = experiment.alignment_identity("boundary-v1")
    overlap = experiment.alignment_identity("overlap-v1")
    experiment.require_checkpoint_alignment({"alignment": boundary}, boundary)
    with pytest.raises(RuntimeError, match="alignment identity mismatch"):
        experiment.require_checkpoint_alignment({}, boundary)
    with pytest.raises(RuntimeError, match="alignment identity mismatch"):
        experiment.require_checkpoint_alignment({"alignment": boundary}, overlap)
    changed = copy.deepcopy(overlap)
    changed["semantics"]["version"] = 999
    with pytest.raises(RuntimeError, match="alignment identity mismatch"):
        experiment.require_checkpoint_alignment({"alignment": changed}, overlap)
    assert "cross_family_alignment_fast.py" in overlap["implementation_sha256"]
    assert "cross_family_alignment_fast.py" not in boundary["implementation_sha256"]


def test_saved_checkpoint_contains_exact_alignment_identity(tmp_path) -> None:
    candidate = experiment.Experiment.__new__(experiment.Experiment)
    candidate.out = tmp_path
    candidate.mapper = modeling.CacheMapper(1, 1, 2, 2, rank=1)
    candidate.args = SimpleNamespace(mode="affine")
    candidate.alignment_identity = experiment.alignment_identity("overlap-v1")

    candidate.save_checkpoint("fixture.pt", step=0)

    checkpoint = torch.load(tmp_path / "fixture.pt", weights_only=True)
    assert checkpoint["alignment"] == candidate.alignment_identity
    experiment.require_checkpoint_alignment(checkpoint, candidate.alignment_identity)


def test_token_alignment_is_constructed_from_prefix_before_suffix(monkeypatch) -> None:
    calls = []

    def offsets(_tokenizer, text):
        calls.append(text)
        return [1, 2], [(0, 2), (2, len(text))]

    class Protocol:
        front = [10]

        @staticmethod
        def prefix(ids):
            return [10, *ids]

        @staticmethod
        def suffix(ids):
            return [*ids, 11]

    class TargetTokenizer:
        def __init__(self):
            self.encoded = []

        def encode(self, text, add_special_tokens=False):
            self.encoded.append(text)
            return [7, 8]

    monkeypatch.setattr(experiment, "encode_with_offsets", offsets)
    candidate = experiment.Experiment.__new__(experiment.Experiment)
    candidate.args = SimpleNamespace(alignment="overlap-v1")
    candidate.source_tokenizer = object()
    candidate.target_tokenizer = TargetTokenizer()
    candidate.source_protocol = Protocol()
    candidate.target_protocol = Protocol()
    candidate.source = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))
    case = {"prefix": "ABCD", "wrong_prefix": "WXYZ", "suffix": "QUESTION",
            "task": "lookup", "budget": 128}

    tokens = candidate.tokens(case)

    assert calls == ["ABCD", "ABCD"]
    assert all("QUESTION" not in text for text in calls)
    assert candidate.target_tokenizer.encoded == [
        "\n\nQUESTION\nGive only the exact answer, with no explanation."
    ]
    assert modeling.alignment_target_tokens(tokens["alignment"]) == 2


def test_boundary_diagnostics_report_fallback_crossing_and_zero_width_rows() -> None:
    source = [(0, 3)]
    target = [(0, 1), (1, 3)]
    alignment = boundary_alignment(source, target)
    assert alignment == [0, 0]
    diagnostics = experiment.boundary_alignment_diagnostics(source, target, alignment)
    assert diagnostics["crossing_right_boundary_rows"] == [0]
    assert diagnostics["zero_width_fallback_rows"] == []

    zero_target = [(0, 0), (0, 3)]
    zero_alignment = boundary_alignment(source, zero_target)
    diagnostics = experiment.boundary_alignment_diagnostics(
        source, zero_target, zero_alignment
    )
    assert diagnostics["zero_width_fallback_rows"] == [0]
    assert diagnostics["crossing_right_boundary_rows"] == []


def test_tiny_frozen_source_translates_overlap_cache_and_target_only_forwards_suffix() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(31)
    config = transformers.Qwen3Config(
        vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=128,
    )
    source = modeling.FrozenLM(transformers.Qwen3ForCausalLM(config))
    target = modeling.FrozenLM(transformers.Qwen3ForCausalLM(config))
    mapper = modeling.CacheMapper(
        len(source.layers), len(target.layers), source.width, target.width, rank=4
    )
    mapper.training_policy("joint")
    with torch.no_grad():
        for maps in mapper.maps.values():
            for mapping in maps:
                mapping.up.weight.fill_(0.125)
    source_prefix = [3, 7, 12, 19]
    source_offsets = [(0, 1), (1, 3), (3, 4), (4, 6)]
    target_offsets = [(0, 2), (2, 5), (5, 6)]
    plan = build_alignment(source_offsets, target_offsets, text_length=6)
    source_raw = source.capture(source_prefix)
    mapped = mapper.translate(source_raw, plan, chunk_size=2)
    suffix, answer = [5, 11], [17, 23, 29]
    target.forward_lengths.clear()

    logits = target.token_loss_logits(mapped, suffix, answer)
    logits.square().mean().backward()

    training_lengths = list(target.forward_lengths)
    assert training_lengths == [len(suffix) + len(answer) - 1]
    assert any(parameter.grad is not None for parameter in mapper.parameters())
    assert all(parameter.grad is None for parameter in source.wrapper.parameters())
    assert all(parameter.grad is None for parameter in target.wrapper.parameters())
    target.forward_lengths.clear()
    target.decode(mapped, suffix, eos_ids=[], max_new_tokens=1)
    assert target.forward_lengths == [len(suffix), 1]
    assert len(target_offsets) not in training_lengths + target.forward_lengths
    assert source_raw["k"][0].shape[0] == len(source_prefix)
    assert mapped["k"][0].shape[0] == len(target_offsets)
