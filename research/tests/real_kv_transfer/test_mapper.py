"""Tests for paper-faithful real KV-transfer mapper runtime behavior."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from router.research.real_kv_transfer.layer_selection import (
    score_source_target_layer_matrix,
)
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    _all_finite_chunked,
    _build_float32_design,
    apply_negative_control,
    fit_transfer_map,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    map_source_cache_to_target_cache_packed,
    nearest_layer_copy,
    pack_linear_mapper,
    save_mapper_artifact,
)


def test_all_finite_chunked_checks_every_chunk() -> None:
    torch = pytest.importorskip("torch")
    tensor = torch.arange(10, dtype=torch.float32)
    assert _all_finite_chunked(tensor, chunk_elements=3)
    tensor[7] = float("nan")
    assert not _all_finite_chunked(tensor, chunk_elements=3)


def test_all_finite_chunked_rejects_nonpositive_chunk_size() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="chunk_elements must be positive"):
        _all_finite_chunked(torch.zeros(1), chunk_elements=0)


class OffsetRope:
    def __init__(self, offset: float) -> None:
        self.offset = offset
        self.calls: list[tuple[str, int]] = []

    def strip_keys(
        self, keys: np.ndarray, *, positions: np.ndarray, layer_index: int
    ) -> np.ndarray:
        assert positions.tolist() == [0, 1, 2]
        self.calls.append(("strip", layer_index))
        return keys - self.offset

    def apply_keys(
        self, keys: np.ndarray, *, positions: np.ndarray, layer_index: int
    ) -> np.ndarray:
        assert positions.tolist() == [0, 1, 2]
        self.calls.append(("apply", layer_index))
        return keys + self.offset


def test_runtime_mapping_strips_source_rope_and_reapplies_target_rope() -> None:
    source_cache = _source_cache()
    source_rope = OffsetRope(100.0)
    target_rope = OffsetRope(1000.0)

    mapped = map_source_cache_to_target_cache(
        source_cache,
        _artifact(),
        positions=np.arange(3),
        source_rope=source_rope,
        target_rope=target_rope,
    )

    assert len(mapped) == 2
    np.testing.assert_allclose(
        mapped[0].keys[:, 0, :, 0], np.array([[0.0, 1.0, 2.0]]) + 1000.0
    )
    np.testing.assert_allclose(
        mapped[0].keys[:, 1, :, 0], np.array([[120.0, 121.0, 122.0]]) + 1000.0
    )
    np.testing.assert_allclose(
        mapped[0].values[:, 0, :, 0], np.array([[200.0, 201.0, 202.0]])
    )
    np.testing.assert_allclose(
        mapped[0].values[:, 1, :, 0], np.array([[320.0, 321.0, 322.0]])
    )
    assert source_rope.calls == [("strip", 0), ("strip", 1), ("strip", 0), ("strip", 1)]
    assert target_rope.calls == [("apply", 0), ("apply", 1)]


def test_artifact_digest_is_deterministic_and_tensor_sensitive() -> None:
    artifact = _artifact()
    same = _artifact()
    changed = _artifact(weight_delta=1.0)

    assert artifact.digest() == same.digest()
    assert artifact.digest() != changed.digest()


def test_negative_controls_permute_expected_axes() -> None:
    mapped = map_source_cache_to_target_cache(_source_cache(), _artifact())

    head = apply_negative_control(mapped, "head")
    position = apply_negative_control(mapped, "position")
    layer = apply_negative_control(mapped, "layer")

    np.testing.assert_allclose(head[0].keys[:, 0], mapped[0].keys[:, 1])
    np.testing.assert_allclose(position[0].keys[:, :, 0], mapped[0].keys[:, :, -1])
    np.testing.assert_allclose(position[0].values, mapped[0].values)
    np.testing.assert_allclose(layer[0].keys, mapped[-1].keys)


def test_mapper_rejects_shape_mismatch() -> None:
    bad_cache = (
        CacheLayer(keys=np.zeros((1, 1, 3, 1)), values=np.zeros((1, 1, 3, 1))),
    )

    with pytest.raises(ValueError, match="cache tensor shape mismatch"):
        map_source_cache_to_target_cache(bad_cache, _artifact())


def test_nearest_layer_copy_preserves_endpoints_and_normalized_depth() -> None:
    source = tuple(
        CacheLayer(keys=np.array([index]), values=np.array([-index]))
        for index in range(4)
    )

    copied = nearest_layer_copy(source, 7)

    assert [int(layer.keys[0]) for layer in copied] == [0, 0, 1, 2, 2, 2, 3]
    assert copied[0] is source[0]
    assert copied[-1] is source[-1]
    assert nearest_layer_copy(source, 4) == source


@pytest.mark.parametrize("target_layers", [0, -1])
def test_nearest_layer_copy_rejects_nonpositive_target_depth(
    target_layers: int,
) -> None:
    with pytest.raises(ValueError, match="target_layer_count must be positive"):
        nearest_layer_copy(_source_cache(), target_layers)


def test_fit_and_serialization_recover_cross_layer_mapping(tmp_path: object) -> None:
    torch = pytest.importorskip("torch")
    from pathlib import Path

    generator = torch.Generator().manual_seed(7)
    source = torch.randn((2, 1, 2, 32, 2), generator=generator)
    target = torch.stack((2.0 * source[0] + 0.5, -1.5 * source[1] - 0.25))
    scores = score_source_target_layer_matrix(source, source, target, target)
    artifact = fit_transfer_map(
        source,
        source,
        target,
        target,
        layer_scores=scores,
        k=1,
        ridge_lambda=1e-6,
        solve_dtype="float64",
        standardize=True,
        source_model_id="source",
        source_revision="a" * 40,
        target_model_id="target",
        target_revision="b" * 40,
    )

    assert artifact.layer_by_target(0).source_layers == (0,)
    assert artifact.layer_by_target(1).source_layers == (1,)
    assert artifact.metadata["solve_dtype"] == "float64"
    assert artifact.metadata["standardize"] == "true"
    source_cache = tuple(CacheLayer(keys=layer, values=layer) for layer in source)
    mapped = map_source_cache_to_target_cache(source_cache, artifact)
    torch.testing.assert_close(mapped[0].keys, target[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(mapped[1].values, target[1], rtol=1e-4, atol=1e-4)

    path = Path(str(tmp_path)) / "mapper.safetensors"
    repeat_path = Path(str(tmp_path)) / "mapper-repeat.safetensors"
    save_mapper_artifact(artifact, path)
    save_mapper_artifact(artifact, repeat_path)
    assert path.read_bytes() == repeat_path.read_bytes()
    loaded = load_mapper_artifact(path)
    remapped = map_source_cache_to_target_cache(source_cache, loaded)
    torch.testing.assert_close(remapped[0].keys, mapped[0].keys)
    assert loaded.digest() == artifact.digest()
    assert loaded.metadata["solve_dtype"] == "float64"
    assert loaded.metadata["standardize"] == "true"


def test_float32_design_preserves_selected_layer_head_feature_order() -> None:
    torch = pytest.importorskip("torch")
    source = torch.arange(3 * 2 * 2 * 4 * 3, dtype=torch.bfloat16).reshape(
        3, 2, 2, 4, 3
    )
    selected_layers = (2, 0)

    actual = _build_float32_design(source, selected_layers)
    selected = source[list(selected_layers)]
    expected = selected.permute(1, 3, 0, 2, 4).reshape(8, 12).float()

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)


def test_packed_mapper_matches_centered_bfloat16_runtime_and_reuses_parameters() -> (
    None
):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(23)
    source = torch.randn((2, 1, 2, 7, 3), generator=generator, dtype=torch.bfloat16)
    source_cache = tuple(
        CacheLayer(keys=layer, values=0.75 * layer) for layer in source
    )
    artifact = _random_artifact(torch, generator)

    reference = map_source_cache_to_target_cache(source_cache, artifact)
    packed = pack_linear_mapper(artifact, device="cpu", dtype=torch.bfloat16)
    parameter_pointers = tuple(
        tensor.data_ptr()
        for layer in packed.layer_maps
        for tensor in (
            layer.key_weights,
            layer.key_bias,
            layer.key_head_weights,
            layer.key_x_means,
            layer.key_y_means,
            layer.value_weights,
            layer.value_bias,
            layer.value_head_weights,
            layer.value_x_means,
            layer.value_y_means,
        )
    )
    actual = map_source_cache_to_target_cache_packed(source_cache, packed)
    repeated = packed.map(source_cache)

    assert packed.device.type == "cpu"
    assert packed.dtype == torch.bfloat16
    assert packed.resident_bytes > 0
    assert parameter_pointers == tuple(
        tensor.data_ptr()
        for layer in packed.layer_maps
        for tensor in (
            layer.key_weights,
            layer.key_bias,
            layer.key_head_weights,
            layer.key_x_means,
            layer.key_y_means,
            layer.value_weights,
            layer.value_bias,
            layer.value_head_weights,
            layer.value_x_means,
            layer.value_y_means,
        )
    )
    for expected_layer, actual_layer, repeated_layer in zip(
        reference, actual, repeated, strict=True
    ):
        torch.testing.assert_close(
            actual_layer.keys, expected_layer.keys, rtol=0, atol=0
        )
        torch.testing.assert_close(
            actual_layer.values, expected_layer.values, rtol=0, atol=0
        )
        torch.testing.assert_close(
            repeated_layer.keys, actual_layer.keys, rtol=0, atol=0
        )
        torch.testing.assert_close(
            repeated_layer.values, actual_layer.values, rtol=0, atol=0
        )


def test_packed_mapper_rejects_numpy_cache() -> None:
    torch = pytest.importorskip("torch")
    packed = pack_linear_mapper(_artifact(), device="cpu", dtype=torch.float32)

    with pytest.raises(TypeError, match="requires torch cache tensors"):
        packed.map(_source_cache())


def _source_cache() -> tuple[CacheLayer, CacheLayer]:
    canonical_layer0 = np.array([[[[0.0], [1.0], [2.0]], [[10.0], [11.0], [12.0]]]])
    canonical_layer1 = np.array(
        [[[[110.0], [111.0], [112.0]], [[120.0], [121.0], [122.0]]]]
    )
    values_layer0 = np.array(
        [[[[200.0], [201.0], [202.0]], [[210.0], [211.0], [212.0]]]]
    )
    values_layer1 = np.array(
        [[[[310.0], [311.0], [312.0]], [[320.0], [321.0], [322.0]]]]
    )
    return (
        CacheLayer(keys=canonical_layer0 + 100.0, values=values_layer0),
        CacheLayer(keys=canonical_layer1 + 100.0, values=values_layer1),
    )


def _artifact(*, weight_delta: float = 0.0) -> TransferMapArtifact:
    source_layers = (0, 1)
    feature_count = 4

    def map_for(feature_index: int, target_head: int, kind: str) -> LinearHeadMap:
        weights = np.zeros((feature_count, 1), dtype=np.float64)
        weights[feature_index, 0] = 1.0 + weight_delta
        return LinearHeadMap(
            weights=weights,
            x_mean=np.zeros(feature_count, dtype=np.float64),
            y_mean=np.zeros(1, dtype=np.float64),
            source_layers=source_layers,
            target_layer=0,
            target_head=target_head,
            kind=kind,  # type: ignore[arg-type]
        )

    layer0 = TargetLayerMap(
        target_layer=0,
        source_layers=source_layers,
        key_maps=(map_for(0, 0, "key"), map_for(3, 1, "key")),
        value_maps=(map_for(0, 0, "value"), map_for(3, 1, "value")),
    )
    layer1 = TargetLayerMap(
        target_layer=1,
        source_layers=source_layers,
        key_maps=(map_for(1, 0, "key"), map_for(2, 1, "key")),
        value_maps=(map_for(1, 0, "value"), map_for(2, 1, "value")),
    )
    return TransferMapArtifact(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        layer_maps=(layer1, layer0),
        source_kv_heads=2,
        head_dim=1,
        metadata={"k": "2"},
    )


def _random_artifact(torch: Any, generator: Any) -> TransferMapArtifact:
    source_layers = (0, 1)
    source_kv_heads = 2
    head_dim = 3
    feature_count = len(source_layers) * source_kv_heads * head_dim

    def layer(target_layer: int) -> TargetLayerMap:
        def maps(kind: str) -> tuple[LinearHeadMap, ...]:
            result = []
            for head in range(source_kv_heads):
                result.append(
                    LinearHeadMap(
                        weights=torch.randn(
                            (feature_count, head_dim), generator=generator
                        ).mul_(0.125),
                        x_mean=torch.randn(feature_count, generator=generator).mul_(
                            0.25
                        ),
                        y_mean=torch.randn(head_dim, generator=generator).mul_(0.25),
                        source_layers=source_layers,
                        target_layer=target_layer,
                        target_head=head,
                        kind=kind,  # type: ignore[arg-type]
                    )
                )
            return tuple(result)

        return TargetLayerMap(
            target_layer=target_layer,
            source_layers=source_layers,
            key_maps=maps("key"),
            value_maps=maps("value"),
        )

    return TransferMapArtifact(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        layer_maps=(layer(1), layer(0)),
        source_kv_heads=source_kv_heads,
        head_dim=head_dim,
        metadata={"k": "2"},
    )
