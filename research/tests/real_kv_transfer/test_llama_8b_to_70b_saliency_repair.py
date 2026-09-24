from __future__ import annotations

from types import SimpleNamespace

import pytest

from research.router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair import (
    _score_rows,
    build_parser,
    expand_selected_positions,
    forward_with_decoupled_positions,
    prefill_selected_at_original_positions,
    scatter_replace_cache_positions,
    validate_sparse_exact_selection,
)


def test_partial_prefill_separates_compact_cache_and_original_rope_positions() -> None:
    torch = pytest.importorskip("torch")

    class Backbone:
        def __call__(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(past_key_values="cache")

    backbone = Backbone()
    model = SimpleNamespace(
        model=backbone,
        hf_device_map={"model.embed_tokens": "cpu"},
    )
    output = prefill_selected_at_original_positions(
        model,
        torch.tensor([[11, 22, 33]]),
        torch.tensor([4, 19, 80]),
    )
    assert output.past_key_values == "cache"
    assert backbone.kwargs["cache_position"].tolist() == [0, 1, 2]
    assert backbone.kwargs["position_ids"].tolist() == [[4, 19, 80]]
    assert backbone.kwargs["input_ids"].tolist() == [[11, 22, 33]]


def test_sparse_query_and_generation_use_compact_cache_but_original_rope() -> None:
    torch = pytest.importorskip("torch")

    class Model:
        hf_device_map = {"model.embed_tokens": "cpu"}

        def __init__(self) -> None:
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(logits=torch.zeros(1, 1, 3), past_key_values="next")

    model = Model()
    query = forward_with_decoupled_positions(
        model,
        torch.tensor([[7, 8]]),
        "selected-cache",
        cache_start=3,
        rope_start=10,
    )
    assert query.past_key_values == "next"
    assert model.calls[-1]["cache_position"].tolist() == [3, 4]
    assert model.calls[-1]["position_ids"].tolist() == [[10, 11]]

    forward_with_decoupled_positions(
        model,
        torch.tensor([[9]]),
        query.past_key_values,
        cache_start=5,
        rope_start=12,
    )
    assert model.calls[-1]["cache_position"].tolist() == [5]
    assert model.calls[-1]["position_ids"].tolist() == [[12]]


def test_decoupled_forward_rejects_invalid_positions() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="non-negative"):
        forward_with_decoupled_positions(
            object(), torch.tensor([[1]]), object(), cache_start=-1, rope_start=0
        )


def test_sparse_exact_selection_cannot_degenerate_to_full_prefill() -> None:
    validate_sparse_exact_selection(selected_token_count=3, prefix_token_count=4)
    with pytest.raises(ValueError, match="fewer tokens"):
        validate_sparse_exact_selection(selected_token_count=4, prefix_token_count=4)


def test_block_halo_expands_regions_clips_and_deduplicates() -> None:
    assert expand_selected_positions(
        [0, 1, 4, 7], token_count=8, block_halo=1
    ) == (0, 1, 2, 3, 4, 5, 6, 7)
    assert expand_selected_positions(
        [2, 3, 8, 9], token_count=12, block_halo=2
    ) == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
    assert expand_selected_positions(
        [2, 3, 8, 9], token_count=12, block_halo=0
    ) == (2, 3, 8, 9)


def test_block_halo_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        expand_selected_positions([1], token_count=3, block_halo=-1)


def test_scatter_replaces_only_selected_kv_positions(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    mapped = (
        (
            torch.arange(6, dtype=torch.float32).reshape(1, 1, 6, 1),
            torch.arange(10, 16, dtype=torch.float32).reshape(1, 1, 6, 1),
        ),
    )
    exact = (
        (
            torch.tensor([[[[100.0], [200.0]]]]),
            torch.tensor([[[[300.0], [400.0]]]]),
        ),
    )
    monkeypatch.setattr(
        "research.router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair.create_dynamic_cache",
        lambda pairs: tuple(pairs),
    )
    patched = scatter_replace_cache_positions(mapped, exact, [1, 4])
    assert patched[0][0].flatten().tolist() == [0.0, 100.0, 2.0, 3.0, 200.0, 5.0]
    assert patched[0][1].flatten().tolist() == [10.0, 300.0, 12.0, 13.0, 400.0, 15.0]


@pytest.mark.parametrize(
    ("scale", "expected_values"),
    [
        (0.0, [0.0, 300.0, 0.0, 0.0, 400.0, 0.0]),
        (0.25, [2.5, 300.0, 3.0, 3.25, 400.0, 3.75]),
    ],
)
def test_scatter_scales_only_background_values_before_exact_overwrite(
    monkeypatch, scale: float, expected_values: list[float]
) -> None:
    torch = pytest.importorskip("torch")
    mapped = (
        (
            torch.arange(6, dtype=torch.float32).reshape(1, 1, 6, 1),
            torch.arange(10, 16, dtype=torch.float32).reshape(1, 1, 6, 1),
        ),
    )
    exact = (
        (
            torch.tensor([[[[100.0], [200.0]]]]),
            torch.tensor([[[[300.0], [400.0]]]]),
        ),
    )
    monkeypatch.setattr(
        "research.router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair.create_dynamic_cache",
        lambda pairs: tuple(pairs),
    )
    patched = scatter_replace_cache_positions(
        mapped, exact, [1, 4], background_value_scale=scale
    )
    assert patched[0][0].flatten().tolist() == [0.0, 100.0, 2.0, 3.0, 200.0, 5.0]
    assert patched[0][1].flatten().tolist() == expected_values


@pytest.mark.parametrize("scale", [-0.01, 1.01, float("nan"), float("inf")])
def test_scatter_rejects_invalid_background_value_scale(scale: float) -> None:
    torch = pytest.importorskip("torch")
    cache = ((torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1)),)
    with pytest.raises(ValueError, match="finite and between 0 and 1"):
        scatter_replace_cache_positions(
            cache, cache, [0], background_value_scale=scale
        )


def test_scatter_validates_layer_shape_device_and_position_contract(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        "research.router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair.create_dynamic_cache",
        lambda pairs: tuple(pairs),
    )
    mapped = ((torch.zeros(1, 1, 4, 2), torch.zeros(1, 1, 4, 2)),)
    short = ((torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2)),)
    with pytest.raises(ValueError, match="sequence length"):
        scatter_replace_cache_positions(mapped, short, [1, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        scatter_replace_cache_positions(mapped, short, [1, 1])
    with pytest.raises(ValueError, match="out of range"):
        scatter_replace_cache_positions(mapped, short, [4])


def test_cli_exposes_mapper_saliency_and_memory_controls(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(tmp_path / "out.json"),
            "--source-nf4",
            "--source-max-memory",
            '{"0":"20GiB","cpu":"64GiB"}',
            "--block-size",
            "32",
            "--selected-token-budget",
            "1024",
            "--raw-head",
            "64",
            "--raw-tail",
            "96",
            "--attention-layer-count",
            "6",
            "--selection-mode",
            "query_coverage",
            "--background-value-scale",
            "0.25",
            "--cache-mode",
            "sparse_exact",
            "--block-halo",
            "16",
            "--target-max-memory",
            '{"0":"10GiB","1":"70GiB","cpu":"128GiB"}',
        ]
    )
    assert args.mapper.name == "mapper.safetensors"
    assert args.source_nf4 is True
    assert args.source_max_memory == {0: "20GiB", "cpu": "64GiB"}
    assert args.block_size == 32
    assert args.selected_token_budget == 1024
    assert args.raw_head == 64
    assert args.raw_tail == 96
    assert args.attention_layer_count == 6
    assert args.selection_mode == "query_coverage"
    assert args.background_value_scale == 0.25
    assert args.cache_mode == "sparse_exact"
    assert args.block_halo == 16
    assert args.target_max_memory[0] == "10GiB"


def test_source_nf4_cli_defaults_off(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert args.source_nf4 is False
    assert args.source_max_memory is None
    assert args.cache_mode == "mapped_repair"
    assert args.block_halo == 0


def test_scoring_preserves_saliency_repaired_variant_name() -> None:
    cases = [
        {
            "id": "case",
            "task": "niah_single_2",
            "context_length": 8192,
            "expected_answer_atoms": ["1234567"],
        }
    ]
    rows = [
        {
            "case_id": "case",
            "variant": "target_native",
            "response": "1234567",
            "ttft_ms": 100.0,
        },
        {
            "case_id": "case",
            "variant": "saliency_repaired_kv",
            "response": "1234567",
            "ttft_ms": 45.0,
        },
    ]
    report = _score_rows(cases, rows)
    assert "saliency_repaired_kv" in report["aggregates"]
    assert "mapped" not in report["aggregates"]
    assert report["ttft"]["saliency_repaired_kv_mean_ms"] == 45.0
