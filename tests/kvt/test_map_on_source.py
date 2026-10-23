from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kvt.device import (  # noqa: E402
    DeviceBridgedRopeAdapter,
    _rope_geometry_compatible,
    _sibling_rope_compatible,
    target_cache_rope_for_device,
)
from kvt.mapper import (  # noqa: E402
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    map_source_cache_to_target_cache,
)


def _model(**overrides):
    fields = dict(
        rope_theta=1_000_000.0,
        rope_scaling={"rope_type": "yarn", "factor": 4.0},
        rope_parameters=None,
        max_position_embeddings=1_048_576,
        original_max_position_embeddings=32_768,
        partial_rotary_factor=1.0,
        rotary_pct=None,
        rotary_dim=None,
        hidden_size=2048,
        num_attention_heads=16,
        head_dim=None,
    )
    fields.update(overrides)
    return SimpleNamespace(config=SimpleNamespace(**fields))


def test_rope_compatibility_uses_geometry_not_model_width():
    source = _model(hidden_size=2048, num_attention_heads=16)
    target = _model(hidden_size=8192, num_attention_heads=64)
    assert _rope_geometry_compatible(source, target)
    assert not _sibling_rope_compatible(source, target)  # legacy/default routing remains unchanged


@pytest.mark.parametrize(
    "field,value",
    [
        ("rope_theta", 10_000.0),
        ("rope_scaling", {"rope_type": "yarn", "factor": 8.0}),
        ("max_position_embeddings", 131_072),
        ("partial_rotary_factor", 0.5),
        ("head_dim", 256),
    ],
)
def test_rope_compatibility_rejects_geometry_mismatch(field, value):
    assert not _rope_geometry_compatible(_model(), _model(**{field: value}))


def test_rope_compatibility_does_not_guess_for_unknown_configs():
    unknown = SimpleNamespace(config=SimpleNamespace())
    assert not _rope_geometry_compatible(unknown, unknown)


def test_target_rope_reuses_source_only_for_validated_siblings():
    source_rope, target_rope = object(), object()
    compatible = target_cache_rope_for_device(
        source_model=_model(), target_model=_model(hidden_size=8192, num_attention_heads=64),
        source_rope=source_rope, target_rope=target_rope,
        source_device="cuda:0", target_device="cuda:1",
    )
    assert compatible is source_rope

    incompatible = target_cache_rope_for_device(
        source_model=_model(), target_model=_model(rope_theta=10_000.0),
        source_rope=source_rope, target_rope=target_rope,
        source_device="cuda:0", target_device="cuda:1",
    )
    assert isinstance(incompatible, DeviceBridgedRopeAdapter)
    assert incompatible.rope is target_rope
    assert incompatible.rope_device == "cuda:1"


class _RecordingRope:
    def __init__(self):
        self.devices = []

    def apply_keys(self, keys, positions, layer_index=None):
        self.devices.append((keys.device.type, positions.device.type, layer_index))
        return keys + 1


def _identity_artifact():
    def head(kind):
        return LinearHeadMap(
            weights=torch.eye(2), x_mean=torch.zeros(2), y_mean=torch.zeros(2),
            source_layers=(0,), target_layer=0, target_head=0, kind=kind,
        )

    return TransferMapArtifact(
        source_model_id="s", source_revision="r", target_model_id="t", target_revision="r",
        layer_maps=(TargetLayerMap(0, (0,), (head("key"),), (head("value"),)),),
        source_kv_heads=1, head_dim=2,
    )


def _two_layer_identity_artifact():
    def target(layer):
        def head(kind):
            return LinearHeadMap(
                weights=torch.eye(2), x_mean=torch.zeros(2), y_mean=torch.zeros(2),
                source_layers=(layer,), target_layer=layer, target_head=0, kind=kind,
            )
        return TargetLayerMap(layer, (layer,), (head("key"),), (head("value"),))

    return TransferMapArtifact(
        source_model_id="s", source_revision="r", target_model_id="t", target_revision="r",
        layer_maps=(target(0), target(1)), source_kv_heads=1, head_dim=2,
    )


class _IdentityCosSinRope:
    def _cos_sin(self, keys, positions):
        shape = (1, 1, positions.numel(), keys.shape[-1])
        return torch.ones(shape, device=keys.device, dtype=keys.dtype), torch.zeros(
            shape, device=keys.device, dtype=keys.dtype
        )


def test_bounded_packed_streaming_matches_full_packed_map():
    from kvt.arm import _mapped_packed, _mapped_packed_streaming

    source = tuple(
        (torch.randn(1, 1, 4, 2), torch.randn(1, 1, 4, 2)) for _ in range(2)
    )
    decode = SimpleNamespace(model=SimpleNamespace(layers=[torch.nn.Linear(1, 1) for _ in range(2)]))
    artifact = _two_layer_identity_artifact()
    positions = torch.arange(4)
    rope = _IdentityCosSinRope()
    full = _mapped_packed(
        decode, artifact, source, positions, mapping_rope=rope, target_rope=rope,
        timer=None, out_dtype=torch.float32,
    )
    bounded = _mapped_packed_streaming(
        decode, artifact, source, positions, mapping_rope=rope, target_rope=rope,
        timer=None, map_dtype=torch.float32, out_dtype=torch.float32,
    )
    for (full_k, full_v), (bounded_k, bounded_v) in zip(full, bounded, strict=True):
        assert torch.equal(full_k, bounded_k)
        assert torch.equal(full_v, bounded_v)


def test_mapper_applies_target_rope_before_layer_routing():
    rope = _RecordingRope()
    keys = torch.arange(6, dtype=torch.float32).reshape(1, 1, 3, 2)
    values = keys + 10
    mapped = map_source_cache_to_target_cache(
        ((keys, values),), _identity_artifact(), target_rope=rope,
        layer_devices=(torch.device("meta"),),
    )
    assert rope.devices == [("cpu", "cpu", 0)]
    assert mapped[0].keys.device.type == "meta"
    assert mapped[0].values.device.type == "meta"
