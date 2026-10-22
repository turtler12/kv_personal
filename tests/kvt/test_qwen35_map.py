from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import kvt.qwen35_map as qwen35_map
from kvt.qwen35_map import (
    ATTENTION,
    LINEAR,
    LOCAL_MONOTONE_TOPK_ALIGNMENT,
    Qwen35Map,
    Qwen35MappedState,
    SAME_PHASE_ALIGNMENT,
    load,
    map_state,
    rotate_attention_keys,
    same_type_proportional_bands,
    stage1_layer_bands,
    weight_name,
)


def _mixer(rows: list[tuple[int, int]], input_heads: int, output_heads: int) -> torch.Tensor:
    weight = torch.zeros(input_heads, output_heads)
    for source, target in rows:
        weight[source, target] = 1.0
    return weight


def _artifact() -> Qwen35Map:
    eye = torch.eye(2)
    weights = {
        weight_name(0, "attn_key"): torch.cat([eye, 2 * eye], dim=0),
        weight_name(0, "attn_value"): torch.cat([0.5 * eye, -eye], dim=0),
        weight_name(1, "linear_conv_q"): _mixer([(0, 0), (3, 1)], 4, 2),
        weight_name(1, "linear_conv_k"): _mixer([(1, 0), (2, 1)], 4, 2),
        weight_name(1, "linear_conv_v"): _mixer([(0, 0), (3, 1), (1, 2)], 4, 3),
        weight_name(1, "linear_recurrent"): _mixer([(2, 0), (1, 1), (3, 2)], 4, 3),
    }
    return Qwen35Map(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        source_layer_types=[LINEAR, LINEAR, ATTENTION, ATTENTION],
        target_layer_types=[ATTENTION, LINEAR],
        source_layers=[(2, 3), (0, 1)],
        weights=weights,
        source_attention_heads=2,
        target_attention_heads=2,
        attention_head_dim=2,
        source_linear_qk_heads=2,
        target_linear_qk_heads=2,
        source_linear_value_heads=2,
        target_linear_value_heads=3,
        linear_head_dim=2,
        conv_kernel_size=2,
        metadata={"tokenizer_sha256": "abc", "selected_step": 7},
    )


def _linear_layer(offset: float, *, singular: bool = False) -> SimpleNamespace:
    q = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) + offset
    k = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) + offset + 20
    v = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) + offset + 40
    conv = torch.cat([q.flatten(1, 2), k.flatten(1, 2), v.flatten(1, 2)], dim=1)
    recurrent = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) + offset + 60
    if singular:
        return SimpleNamespace(conv_state=conv, recurrent_state=recurrent)
    return SimpleNamespace(conv_states={0: conv}, recurrent_states={0: recurrent})


def _attention_layer(offset: float) -> SimpleNamespace:
    keys = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2) + offset
    values = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2) + offset + 50
    return SimpleNamespace(keys=keys, values=values)


def _source_cache() -> SimpleNamespace:
    return SimpleNamespace(
        layers=[
            _linear_layer(0),
            _linear_layer(100, singular=True),
            _attention_layer(0),
            _attention_layer(10),
        ],
        sequence_length=3,
        _seen_tokens=3,
    )


def _mix(states: list[torch.Tensor], weight: torch.Tensor) -> torch.Tensor:
    flat = torch.stack(states, dim=1).flatten(1, 2)
    return torch.einsum("bi...,io->bo...", flat, weight)


def test_same_type_proportional_bands_preserve_delta_phase() -> None:
    source = [LINEAR, LINEAR, LINEAR, ATTENTION] * 3
    target = ["linear_attention", "gated_deltanet", LINEAR, "full_attention"] * 6
    bands = same_type_proportional_bands(source, target, width=2)

    source_linear = [index for index, kind in enumerate(source) if kind == LINEAR]
    target_linear = [index for index, kind in enumerate(target) if kind != "full_attention"]
    source_rank = {layer: rank for rank, layer in enumerate(source_linear)}
    target_rank = {layer: rank for rank, layer in enumerate(target_linear)}
    for target_layer in target_linear:
        assert all(source[index] == LINEAR for index in bands[target_layer])
        assert all(
            source_rank[index] % 3 == target_rank[target_layer] % 3
            for index in bands[target_layer]
        )

    assert bands[0] == (0, 4)
    assert bands[20] == (4, 8)
    assert bands[3] == (3, 7)
    assert bands[23] == (7, 11)


def test_local_monotone_topk_bands_are_local_and_monotone_for_qwen_pair() -> None:
    source = [LINEAR, LINEAR, LINEAR, ATTENTION] * 8
    target = [LINEAR, LINEAR, LINEAR, ATTENTION] * 16

    legacy = stage1_layer_bands(source, target, width=4)
    local = stage1_layer_bands(
        source,
        target,
        width=4,
        alignment=LOCAL_MONOTONE_TOPK_ALIGNMENT,
    )

    assert legacy == same_type_proportional_bands(source, target, width=4)
    assert legacy[0] == (0, 4, 8, 12)
    assert local[0] == (0, 1, 2, 4)
    assert local[20] == (8, 9, 10, 12)
    assert local != legacy

    for kind in (LINEAR, ATTENTION):
        source_indices = [index for index, value in enumerate(source) if value == kind]
        target_indices = [index for index, value in enumerate(target) if value == kind]
        source_rank = {layer: rank for rank, layer in enumerate(source_indices)}
        rank_bands = [
            tuple(source_rank[layer] for layer in local[target_layer])
            for target_layer in target_indices
        ]

        assert all(len(band) == 4 for band in rank_bands)
        assert all(band == tuple(range(band[0], band[0] + 4)) for band in rank_bands)
        assert [band[0] for band in rank_bands] == sorted(band[0] for band in rank_bands)
        assert [band[-1] for band in rank_bands] == sorted(band[-1] for band in rank_bands)
        assert all(
            all(source[layer] == kind for layer in local[target_layer])
            for target_layer in target_indices
        )

    assert (
        stage1_layer_bands(source, target, width=4, alignment=SAME_PHASE_ALIGNMENT) == legacy
    )
    with pytest.raises(ValueError, match="unknown layer alignment"):
        stage1_layer_bands(source, target, width=4, alignment="not-an-alignment")


def test_artifact_save_load_and_digest(tmp_path) -> None:
    artifact = _artifact()
    first = artifact.digest()
    assert first == artifact.digest()

    path = tmp_path / "qwen35-map.safetensors"
    artifact.save(path)
    restored = load(path)

    assert restored.digest() == first
    assert restored.metadata == artifact.metadata
    assert restored.source_layers == artifact.source_layers
    assert restored.target_layer_types == artifact.target_layer_types
    for name in artifact.weights:
        torch.testing.assert_close(restored.weights[name], artifact.weights[name])

    changed = artifact.to("cpu")
    changed.weights[weight_name(0, "attn_key")][0, 0] += 1
    assert changed.digest() != first


def test_rotate_attention_keys_round_trips_partial_rope() -> None:
    generator = torch.Generator().manual_seed(17)
    keys = torch.randn(2, 3, 7, 8, generator=generator, dtype=torch.float64)

    rotated = rotate_attention_keys(keys, theta=10_000_000.0, rotary_dim=4)
    restored = rotate_attention_keys(
        rotated, theta=10_000_000.0, rotary_dim=4, inverse=True
    )

    torch.testing.assert_close(restored, keys, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rotated[..., 4:], keys[..., 4:])


def test_map_state_can_transform_keys_in_content_space_between_rope_coordinates(
    monkeypatch,
) -> None:
    monkeypatch.setattr("kvt.qwen35_map._ATTENTION_SEQUENCE_CHUNK", 2)
    content = torch.tensor(
        [[[[1.0, 2.0, 3.0, 4.0], [2.0, -1.0, 0.5, 3.0], [4.0, 1.0, -2.0, 0.0]]]],
        dtype=torch.float64,
    )
    weight = torch.tensor(
        [
            [1.0, 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -0.25],
            [0.0, 0.0, 0.75, 1.0],
        ],
        dtype=torch.float64,
    )
    source_theta = 10_000.0
    target_theta = 10_000_000.0
    source_keys = rotate_attention_keys(content, theta=source_theta, rotary_dim=4)
    values = torch.arange(12, dtype=torch.float64).reshape(1, 1, 3, 4)
    artifact = Qwen35Map(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        source_layer_types=(ATTENTION,),
        target_layer_types=(ATTENTION,),
        source_layers=((0,),),
        weights={
            weight_name(0, "attn_key"): weight,
            weight_name(0, "attn_value"): torch.eye(4, dtype=torch.float64),
        },
        source_attention_heads=1,
        target_attention_heads=1,
        attention_head_dim=4,
        source_linear_qk_heads=1,
        target_linear_qk_heads=1,
        source_linear_value_heads=1,
        target_linear_value_heads=1,
        linear_head_dim=2,
        conv_kernel_size=2,
        metadata={
            "attention_key_space": "content",
            "source_attention_rope": {"theta": source_theta, "rotary_dim": 4},
            "target_attention_rope": {"theta": target_theta, "rotary_dim": 4},
        },
    )
    source = SimpleNamespace(
        layers=[SimpleNamespace(keys=source_keys, values=values)], sequence_length=3
    )

    mapped = map_state(artifact, source, compute_dtype=torch.float64)
    expected_content = content @ weight
    expected_keys = rotate_attention_keys(
        expected_content, theta=target_theta, rotary_dim=4
    )

    torch.testing.assert_close(mapped.layers[0].keys, expected_keys, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(mapped.layers[0].values, values)
    assert not torch.allclose(mapped.layers[0].keys, source_keys @ weight)


def test_map_state_maps_all_slot_families() -> None:
    artifact = _artifact()
    source = _source_cache()
    mapped = map_state(artifact, source)

    assert isinstance(mapped, Qwen35MappedState)
    assert mapped.layer_types == (ATTENTION, LINEAR)
    assert mapped.get_seq_length() == 3

    expected_key = source.layers[2].keys + 2 * source.layers[3].keys
    expected_value = 0.5 * source.layers[2].values - source.layers[3].values
    torch.testing.assert_close(mapped.layers[0].keys, expected_key)
    torch.testing.assert_close(mapped.layers[0].values, expected_value)

    source_conv = [source.layers[0].conv_states[0], source.layers[1].conv_state]
    q = [tensor[:, :4].reshape(1, 2, 2, 2) for tensor in source_conv]
    k = [tensor[:, 4:8].reshape(1, 2, 2, 2) for tensor in source_conv]
    v = [tensor[:, 8:].reshape(1, 2, 2, 2) for tensor in source_conv]
    expected_conv = torch.cat(
        [
            _mix(q, artifact.weights[weight_name(1, "linear_conv_q")]).flatten(1, 2),
            _mix(k, artifact.weights[weight_name(1, "linear_conv_k")]).flatten(1, 2),
            _mix(v, artifact.weights[weight_name(1, "linear_conv_v")]).flatten(1, 2),
        ],
        dim=1,
    )
    recurrent = [source.layers[0].recurrent_states[0], source.layers[1].recurrent_state]
    expected_recurrent = _mix(
        recurrent, artifact.weights[weight_name(1, "linear_recurrent")]
    )
    torch.testing.assert_close(mapped.layers[1].conv_states[0], expected_conv)
    torch.testing.assert_close(mapped.layers[1].recurrent_states[0], expected_recurrent)
    assert mapped.layers[1].conv_states[0].shape == (1, 14, 2)
    assert mapped.layers[1].recurrent_states[0].shape == (1, 3, 2, 2)


def test_map_state_chunked_attention_matches_unchunked(monkeypatch) -> None:
    artifact = _artifact()
    source = _source_cache()

    monkeypatch.setattr(qwen35_map, "_ATTENTION_SEQUENCE_CHUNK", 100)
    expected = map_state(artifact, source)
    monkeypatch.setattr(qwen35_map, "_ATTENTION_SEQUENCE_CHUNK", 2)
    actual = map_state(artifact, source)

    torch.testing.assert_close(actual.layers[0].keys, expected.layers[0].keys)
    torch.testing.assert_close(actual.layers[0].values, expected.layers[0].values)


def test_map_state_populates_duck_typed_target_cache() -> None:
    artifact = _artifact()
    source = _source_cache()
    attention_target = SimpleNamespace(
        keys=torch.empty(0, dtype=torch.float64),
        values=torch.empty(0, dtype=torch.float64),
        is_initialized=False,
        device=None,
        dtype=None,
    )
    linear_target = SimpleNamespace(
        conv_states={0: None},
        recurrent_states={0: None},
        is_conv_states_initialized={0: False},
        is_recurrent_states_initialized={0: False},
        has_previous_state={0: False},
        conv_kernel_size={0: None},
        device=None,
        dtype=None,
    )
    target = SimpleNamespace(
        layers=[attention_target, linear_target], sequence_length=0, _seen_tokens=0
    )

    result = map_state(artifact, source, target)

    assert result is target
    assert target.sequence_length == 3
    assert target._seen_tokens == 3
    assert target.layers[0].keys.dtype == torch.float64
    assert target.layers[0].values.dtype == torch.float64
    assert target.layers[0].is_initialized
    assert target.layers[0].device == target.layers[0].keys.device
    assert target.layers[0].dtype == target.layers[0].keys.dtype
    assert target.layers[1].conv_states[0].shape == (1, 14, 2)
    assert target.layers[1].recurrent_states[0].shape == (1, 3, 2, 2)
    assert target.layers[1].is_conv_states_initialized[0]
    assert target.layers[1].is_recurrent_states_initialized[0]
    assert target.layers[1].has_previous_state[0]
    assert target.layers[1].conv_kernel_size[0] == 2
    assert target.layers[1].device == target.layers[1].conv_states[0].device
    assert target.layers[1].dtype == target.layers[1].conv_states[0].dtype
