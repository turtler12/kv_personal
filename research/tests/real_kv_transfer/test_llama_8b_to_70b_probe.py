from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from research.router.research.real_kv_transfer.llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _cpu_content_cache,
    _teacher_forced_against_fresh_native,
    _validate_mapper,
    build_parser,
    first_token_metrics,
    forced_token_agreement,
    greedy_common_prefix,
    normalized_nearest_layer_indices,
    route_mapped_cache,
    route_trained_cache,
    split_tail,
    target_loader_kwargs,
    target_layer_device,
)


class FakeShardedModel:
    hf_device_map = {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "meta",
        "model.layers.2": "cpu",
    }

    def parameters(self):
        yield torch.nn.Parameter(torch.zeros(()), requires_grad=False)


def _source_cache(layers: int = 2):
    return tuple(
        (
            torch.full((1, 1, 4, 1), float(index)),
            torch.full((1, 1, 4, 1), float(index + 10)),
        )
        for index in range(layers)
    )


def test_normalized_nearest_layer_mapping_expands_unequal_depth() -> None:
    assert normalized_nearest_layer_indices(2, 5) == (0, 0, 1, 1, 1)
    mapping = normalized_nearest_layer_indices(32, 80)
    assert len(mapping) == 80
    assert mapping[0] == 0
    assert mapping[-1] == 31
    assert all(left <= right for left, right in zip(mapping, mapping[1:]))


def test_layer_device_routing_uses_corresponding_sharded_layer() -> None:
    model = FakeShardedModel()
    assert target_layer_device(model, 0) == "cpu"
    assert target_layer_device(model, 1) == "meta"
    routed = route_mapped_cache(_source_cache(), model, target_layers=3)
    assert [pair[0].device.type for pair in routed] == ["cpu", "meta", "cpu"]
    assert routed[0][0][0, 0, 0, 0].item() == 0.0
    assert routed[2][0][0, 0, 0, 0].item() == 1.0


def test_trained_cache_routing_preserves_layer_order() -> None:
    model = FakeShardedModel()
    mapped = tuple(
        SimpleNamespace(
            keys=torch.full((1, 1, 4, 1), float(index)),
            values=torch.full((1, 1, 4, 1), float(index + 10)),
        )
        for index in range(3)
    )
    routed = route_trained_cache(mapped, model, target_layers=3)
    assert [pair[0].device.type for pair in routed] == ["cpu", "meta", "cpu"]
    assert routed[2][0][0, 0, 0, 0].item() == 2.0
    with pytest.raises(ValueError, match="produced 3 layers"):
        route_trained_cache(mapped, model, target_layers=4)


def test_content_cache_is_stripped_before_cpu_detach() -> None:
    class FakeRotary:
        def strip_keys(self, keys, positions, layer_index):
            assert positions.tolist() == [0, 1, 2, 3]
            return keys - (layer_index + 1)

    content = _cpu_content_cache(
        _source_cache(), FakeRotary(), torch.arange(4)
    )
    assert content[0][0].device.type == "cpu"
    assert content[0][0][0, 0, 0, 0].item() == -1.0
    assert content[1][0][0, 0, 0, 0].item() == -1.0
    assert content[1][1][0, 0, 0, 0].item() == 11.0


def test_mapper_validation_requires_complete_pinned_pair() -> None:
    mapper = SimpleNamespace(
        source_model_id=SOURCE_MODEL_ID,
        source_revision=SOURCE_REVISION,
        target_model_id=TARGET_MODEL_ID,
        target_revision=TARGET_REVISION,
        layer_maps=tuple(SimpleNamespace(target_layer=index) for index in range(3)),
    )
    _validate_mapper(mapper, target_layers=3)
    mapper.layer_maps = mapper.layer_maps[:-1]
    with pytest.raises(ValueError, match="every target layer"):
        _validate_mapper(mapper, target_layers=3)


def test_mapper_cli_path_is_optional(tmp_path) -> None:
    direct = build_parser().parse_args(["--prompt", "x", "--output", str(tmp_path / "x")])
    assert direct.mapper is None
    trained = build_parser().parse_args(
        [
            "--prompt",
            "x",
            "--output",
            str(tmp_path / "x"),
            "--mapper",
            str(tmp_path / "map.safetensors"),
        ]
    )
    assert trained.mapper == tmp_path / "map.safetensors"


def test_tail_split_reserves_repair_and_boundary_tokens() -> None:
    ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
    prefix, repair, boundary = split_tail(ids, 2)
    assert prefix.tolist() == [[0, 1, 2]]
    assert repair.tolist() == [[3, 4]]
    assert boundary.tolist() == [[5]]
    prefix, repair, boundary = split_tail(ids, 0)
    assert prefix.tolist() == [[0, 1, 2, 3, 4]]
    assert repair.shape == (1, 0)
    assert boundary.tolist() == [[5]]
    with pytest.raises(ValueError, match="mapped prefix"):
        split_tail(ids, 5)


def test_quality_metrics_cover_logits_forced_and_greedy_behavior() -> None:
    native = torch.tensor([[3.0, 1.0, -2.0]])
    same = first_token_metrics(native, native.clone())
    assert same["kl_native_candidate"] == pytest.approx(0.0, abs=1e-7)
    assert same["top1_agreement"] is True
    different = first_token_metrics(native, torch.tensor([[0.0, 4.0, -1.0]]))
    assert different["kl_native_candidate"] > 0.0
    assert different["top1_agreement"] is False
    assert forced_token_agreement([1, 2, 3, 4], [1, 9, 3, 8]) == 0.5
    assert greedy_common_prefix([1, 2, 3], [1, 2, 9, 4]) == 2


def test_teacher_forced_comparison_recreates_native_cache(monkeypatch) -> None:
    created: list[object] = []
    consumed: list[object] = []

    def fake_native_state(model, ids):
        cache = object()
        created.append(cache)
        return "native-logits", cache

    def fake_metrics(model, native_logits, native_cache, *args, **kwargs):
        assert native_logits == "native-logits"
        consumed.append(native_cache)
        return 1.0, [1]

    monkeypatch.setattr(
        "research.router.research.real_kv_transfer.llama_8b_to_70b_probe._native_state",
        fake_native_state,
    )
    monkeypatch.setattr(
        "research.router.research.real_kv_transfer.llama_8b_to_70b_probe._teacher_forced_metrics",
        fake_metrics,
    )
    for _ in range(2):
        _teacher_forced_against_fresh_native(
            object(),
            object(),
            object(),
            object(),
            start_position=8,
            steps=1,
        )
    assert consumed == created
    assert created[0] is not created[1]


def test_nf4_loader_kwargs_do_not_require_bitsandbytes_import() -> None:
    captured = {}

    def fake_config(**kwargs):
        captured.update(kwargs)
        return "nf4-config"

    kwargs = target_loader_kwargs(
        torch,
        load_in_4bit=True,
        max_memory={0: "40GiB", 1: "39GiB", "cpu": "128GiB"},
        quantization_config_factory=fake_config,
    )
    assert kwargs["device_map"] == "auto"
    assert kwargs["max_memory"][1] == "39GiB"
    assert kwargs["quantization_config"] == "nf4-config"
    assert captured == {
        "load_in_4bit": True,
        "bnb_4bit_compute_dtype": torch.bfloat16,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
    }
