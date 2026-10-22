from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvt.qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache
from kvt.qwen35_fit import (
    HybridGeometry,
    Qwen35Stage1Fitter,
    RidgeAccumulator,
    cache_from_payload,
    cache_payload,
    cache_snapshots_from_payload,
    cache_snapshots_payload,
    cache_to,
    token_ids_digest,
    write_json_atomic,
)
from kvt.qwen35_map import (
    ATTENTION,
    LINEAR,
    LOCAL_MONOTONE_TOPK_ALIGNMENT,
    Qwen35Map,
    SAME_PHASE_ALIGNMENT,
    map_state,
    rotate_attention_keys,
    weight_name,
)
from tools.fit_qwen35_stage1 import _capture_snapshots, _parser, _snapshot_lengths, _validate_args


def test_fp64_sufficient_statistics_equal_one_shot_ridge() -> None:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(47, 5, generator=generator, dtype=torch.float32)
    truth = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    y = x.double() @ truth

    streamed = RidgeAccumulator(5, 3)
    streamed.update(x[:11], y[:11].float())
    streamed.update(x[11:29], y[11:29].float())
    streamed.update(x[29:], y[29:].float())
    weight, diagnostics = streamed.solve(2e-4, output_dtype=torch.float64)

    x64 = x.double()
    y64 = y.float().double()
    penalty = 2e-4 * float(torch.trace(x64.T @ x64)) / x.shape[1]
    expected = torch.linalg.solve(x64.T @ x64 + penalty * torch.eye(5), x64.T @ y64)
    torch.testing.assert_close(weight, expected, rtol=1e-10, atol=1e-10)
    assert streamed.xx.dtype == torch.float64
    assert streamed.xy.dtype == torch.float64
    assert diagnostics["rows"] == 47
    assert diagnostics["statistics_dtype"] == "float64"


def _geometry(*, value_heads: int) -> HybridGeometry:
    return HybridGeometry(
        attention_heads=2,
        attention_head_dim=2,
        linear_qk_heads=2,
        linear_value_heads=value_heads,
        linear_head_dim=2,
        conv_kernel_size=2,
    )


def _true_artifact() -> Qwen35Map:
    generator = torch.Generator().manual_seed(11)
    weights = {
        weight_name(0, "attn_key"): torch.randn(4, 2, generator=generator, dtype=torch.float64),
        weight_name(0, "attn_value"): torch.randn(4, 2, generator=generator, dtype=torch.float64),
        weight_name(1, "linear_conv_q"): torch.randn(4, 2, generator=generator, dtype=torch.float64),
        weight_name(1, "linear_conv_k"): torch.randn(4, 2, generator=generator, dtype=torch.float64),
        weight_name(1, "linear_conv_v"): torch.randn(4, 3, generator=generator, dtype=torch.float64),
        weight_name(1, "linear_recurrent"): torch.randn(4, 3, generator=generator, dtype=torch.float64),
    }
    return Qwen35Map(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        source_layer_types=(LINEAR, LINEAR, ATTENTION, ATTENTION),
        target_layer_types=(ATTENTION, LINEAR),
        source_layers=((2, 3), (0, 1)),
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
    )


def _source_cache(seed: int, *, sequence_length: int = 5) -> Qwen35Cache:
    generator = torch.Generator().manual_seed(seed)
    layers = []
    for _ in range(2):
        layers.append(
            LinearAttentionState(
                conv_state=torch.randn(1, 12, 2, generator=generator, dtype=torch.float64),
                recurrent_state=torch.randn(1, 2, 2, 2, generator=generator, dtype=torch.float64),
                is_conv_state_initialized=True,
                is_recurrent_state_initialized=True,
                has_previous_state=True,
            )
        )
    for _ in range(2):
        layers.append(
            FullAttentionState(
                keys=torch.randn(
                    1, 2, sequence_length, 2, generator=generator, dtype=torch.float64
                ),
                values=torch.randn(
                    1, 2, sequence_length, 2, generator=generator, dtype=torch.float64
                ),
                is_initialized=True,
            )
        )
    return Qwen35Cache(layers, sequence_length=sequence_length)


def _typed_target(artifact: Qwen35Map, source: Qwen35Cache) -> Qwen35Cache:
    mapped = map_state(artifact, source, compute_dtype=torch.float64)
    return Qwen35Cache(
        [
            FullAttentionState(
                mapped.layers[0].keys,
                mapped.layers[0].values,
                is_initialized=True,
            ),
            LinearAttentionState(
                mapped.layers[1].conv_state,
                mapped.layers[1].recurrent_state,
                is_conv_state_initialized=True,
                is_recurrent_state_initialized=True,
                has_previous_state=True,
            ),
        ],
        sequence_length=source.sequence_length,
    )


def test_hybrid_fitter_recovers_separate_attention_conv_and_recurrent_maps() -> None:
    truth = _true_artifact()
    fitter = Qwen35Stage1Fitter(
        source_layer_types=truth.source_layer_types,
        target_layer_types=truth.target_layer_types,
        source_layers=truth.source_layers,
        source_geometry=_geometry(value_heads=2),
        target_geometry=_geometry(value_heads=3),
    )
    for seed in range(20, 26):
        source = _source_cache(seed)
        fitter.update(source, _typed_target(truth, source))

    fitted = fitter.solve(
        alpha=0.0,
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        metadata={"token_ids_sha256": "abc"},
        output_dtype=torch.float64,
    )

    assert fitted.source_layers == ((2, 3), (0, 1))
    assert fitted.metadata["documents"] == 6
    assert fitted.metadata["ridge_scheme"].startswith("fp64-")
    assert "attention_fit_mode" not in fitted.metadata
    assert "attention_key_space" not in fitted.metadata
    for name, expected in truth.weights.items():
        torch.testing.assert_close(fitted.weights[name], expected, rtol=1e-9, atol=1e-9)

    heldout = _source_cache(99)
    expected_state = map_state(truth, heldout, compute_dtype=torch.float64)
    actual_state = map_state(fitted, heldout, compute_dtype=torch.float64)
    torch.testing.assert_close(actual_state.layers[0].keys, expected_state.layers[0].keys)
    torch.testing.assert_close(actual_state.layers[0].values, expected_state.layers[0].values)
    torch.testing.assert_close(actual_state.layers[1].conv_state, expected_state.layers[1].conv_state)
    torch.testing.assert_close(
        actual_state.layers[1].recurrent_state, expected_state.layers[1].recurrent_state
    )

    assert not torch.equal(
        fitted.weights[weight_name(1, "linear_conv_q")],
        fitted.weights[weight_name(1, "linear_conv_k")],
    )
    assert fitted.weights[weight_name(1, "linear_conv_v")].shape == (4, 3)
    assert fitted.weights[weight_name(1, "linear_recurrent")].shape == (4, 3)


def test_joint_content_space_attention_fit_recovers_cross_head_map() -> None:
    source_geometry = HybridGeometry(
        attention_heads=2,
        attention_head_dim=4,
        linear_qk_heads=1,
        linear_value_heads=1,
        linear_head_dim=2,
        conv_kernel_size=2,
        rope_theta=10_000.0,
        rotary_dim=4,
    )
    target_geometry = HybridGeometry(
        attention_heads=3,
        attention_head_dim=4,
        linear_qk_heads=1,
        linear_value_heads=1,
        linear_head_dim=2,
        conv_kernel_size=2,
        rope_theta=10_000_000.0,
        rotary_dim=4,
    )
    generator = torch.Generator().manual_seed(73)
    key_weight = torch.randn(8, 12, generator=generator, dtype=torch.float64)
    value_weight = torch.randn(8, 12, generator=generator, dtype=torch.float64)
    fitter = Qwen35Stage1Fitter(
        source_layer_types=(ATTENTION,),
        target_layer_types=(ATTENTION,),
        source_layers=((0,),),
        source_geometry=source_geometry,
        target_geometry=target_geometry,
        attention_fit_mode="joint",
        attention_key_space="content",
    )

    def pair(seed: int) -> tuple[Qwen35Cache, Qwen35Cache]:
        local = torch.Generator().manual_seed(seed)
        source_content = torch.randn(1, 2, 5, 4, generator=local, dtype=torch.float64)
        source_values = torch.randn(1, 2, 5, 4, generator=local, dtype=torch.float64)

        def joint_map(tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            rows = tensor.permute(0, 2, 1, 3).reshape(-1, 8)
            return (rows @ weight).reshape(1, 5, 3, 4).permute(0, 2, 1, 3).contiguous()

        target_content = joint_map(source_content, key_weight)
        target_values = joint_map(source_values, value_weight)
        source_keys = rotate_attention_keys(
            source_content, theta=source_geometry.rope_theta, rotary_dim=source_geometry.rotary_dim
        )
        target_keys = rotate_attention_keys(
            target_content, theta=target_geometry.rope_theta, rotary_dim=target_geometry.rotary_dim
        )
        return (
            Qwen35Cache([FullAttentionState(source_keys, source_values, True)], sequence_length=5),
            Qwen35Cache([FullAttentionState(target_keys, target_values, True)], sequence_length=5),
        )

    for seed in range(80, 88):
        fitter.update(*pair(seed))
    fitted = fitter.solve(
        alpha=0.0,
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        output_dtype=torch.float64,
    )

    torch.testing.assert_close(
        fitted.weights[weight_name(0, "attn_key")], key_weight, rtol=1e-9, atol=1e-9
    )
    torch.testing.assert_close(
        fitted.weights[weight_name(0, "attn_value")], value_weight, rtol=1e-9, atol=1e-9
    )
    assert fitted.metadata["attention_fit_mode"] == "joint"
    assert fitted.metadata["attention_key_space"] == "content"
    assert fitted.metadata["source_attention_rope"] == {"theta": 10_000.0, "rotary_dim": 4}
    assert fitted.metadata["target_attention_rope"] == {
        "theta": 10_000_000.0,
        "rotary_dim": 4,
    }

    heldout_source, heldout_target = pair(99)
    mapped = map_state(fitted, heldout_source, compute_dtype=torch.float64)
    torch.testing.assert_close(mapped.layers[0].keys, heldout_target.layers[0].keys)
    torch.testing.assert_close(mapped.layers[0].values, heldout_target.layers[0].values)


def test_snapshot_fitting_adds_linear_boundaries_but_keeps_final_attention_only() -> None:
    truth = _true_artifact()
    fitter = Qwen35Stage1Fitter(
        source_layer_types=truth.source_layer_types,
        target_layer_types=truth.target_layer_types,
        source_layers=truth.source_layers,
        source_geometry=_geometry(value_heads=2),
        target_geometry=_geometry(value_heads=3),
    )
    early_full = _source_cache(31, sequence_length=2)
    final_source = _source_cache(32, sequence_length=5)
    early_source = cache_to(early_full, "cpu", include_attention=False)
    early_target = cache_to(_typed_target(truth, early_full), "cpu", include_attention=False)
    final_target = _typed_target(truth, final_source)

    fitter.update_snapshots((early_source, final_source), (early_target, final_target))

    assert fitter.documents == 1
    assert fitter.accumulators[weight_name(0, "attn_key")].rows == 10
    assert fitter.accumulators[weight_name(0, "attn_value")].rows == 10
    assert fitter.accumulators[weight_name(1, "linear_conv_q")].rows == 8
    assert fitter.accumulators[weight_name(1, "linear_conv_k")].rows == 8
    assert fitter.accumulators[weight_name(1, "linear_conv_v")].rows == 8
    assert fitter.accumulators[weight_name(1, "linear_recurrent")].rows == 8


def test_singleton_snapshot_update_preserves_legacy_update_statistics() -> None:
    truth = _true_artifact()

    def new_fitter() -> Qwen35Stage1Fitter:
        return Qwen35Stage1Fitter(
            source_layer_types=truth.source_layer_types,
            target_layer_types=truth.target_layer_types,
            source_layers=truth.source_layers,
            source_geometry=_geometry(value_heads=2),
            target_geometry=_geometry(value_heads=3),
        )

    source = _source_cache(41)
    target = _typed_target(truth, source)
    legacy = new_fitter()
    snapshot = new_fitter()
    legacy.update(source, target)
    snapshot.update_snapshots((source,), (target,))

    assert legacy.documents == snapshot.documents == 1
    for name in legacy.accumulators:
        before = legacy.accumulators[name]
        after = snapshot.accumulators[name]
        assert before.rows == after.rows
        torch.testing.assert_close(before.xx, after.xx)
        torch.testing.assert_close(before.xy, after.xy)
        torch.testing.assert_close(before.yy, after.yy)


def test_cache_payload_and_provenance_are_deterministic(tmp_path: Path) -> None:
    cache = _source_cache(123)
    restored = cache_from_payload(cache_payload(cache))
    assert restored.sequence_length == cache.sequence_length
    for before, after in zip(cache.layers, restored.layers, strict=True):
        if isinstance(before, FullAttentionState):
            torch.testing.assert_close(after.keys, before.keys)
            torch.testing.assert_close(after.values, before.values)
        else:
            torch.testing.assert_close(after.conv_state, before.conv_state)
            torch.testing.assert_close(after.recurrent_state, before.recurrent_state)

    documents = [[1, 2, 3], [4, 5]]
    assert token_ids_digest(documents) == token_ids_digest(tuple(tuple(row) for row in documents))
    assert token_ids_digest(documents) != token_ids_digest([[1, 2], [3, 4, 5]])

    path = tmp_path / "manifest.json"
    write_json_atomic(path, {"z": 1, "a": {"b": 2}})
    assert path.read_text() == json.dumps({"z": 1, "a": {"b": 2}}, indent=2, sort_keys=True) + "\n"


def test_snapshot_payload_round_trips_metadata_and_accepts_legacy_payload() -> None:
    early = cache_to(_source_cache(51, sequence_length=2), "cpu", include_attention=False)
    final = _source_cache(52, sequence_length=5)

    payload = cache_snapshots_payload((early, final))
    assert payload["sequence_lengths"] == [2, 5]
    restored = cache_snapshots_from_payload(payload)
    assert tuple(cache.sequence_length for cache in restored) == (2, 5)
    assert restored[0].layers[2].keys is None
    torch.testing.assert_close(restored[1].layers[2].keys, final.layers[2].keys)

    legacy_payload = cache_snapshots_payload((final,))
    assert "snapshots" not in legacy_payload
    legacy = cache_snapshots_from_payload(legacy_payload)
    assert len(legacy) == 1
    torch.testing.assert_close(legacy[0].layers[2].keys, final.layers[2].keys)


def test_stage1_snapshot_stride_defaults_to_final_only_and_validates() -> None:
    args = _parser().parse_args(["--output", "fit.safetensors"])
    assert args.snapshot_stride == 0
    assert args.layer_alignment == SAME_PHASE_ALIGNMENT
    assert args.attention_fit_mode == "head_preserving"
    assert args.attention_key_space == "cache"
    _validate_args(args)

    local = _parser().parse_args(
        [
            "--output",
            "fit.safetensors",
            "--layer-alignment",
            LOCAL_MONOTONE_TOPK_ALIGNMENT,
        ]
    )
    assert local.layer_alignment == LOCAL_MONOTONE_TOPK_ALIGNMENT

    args.documents = 200
    _validate_args(args)
    assert _snapshot_lengths(10, 0) == (10,)
    assert _snapshot_lengths(10, 10) == (10,)
    assert _snapshot_lengths(10, 4) == (4, 8, 10)

    args.snapshot_stride = -1
    with pytest.raises(ValueError, match="snapshot stride"):
        _validate_args(args)

    args.snapshot_stride = 0
    args.documents = 201
    with pytest.raises(ValueError, match="between 16 and 200"):
        _validate_args(args)


def test_stage1_capture_uses_incremental_boundaries_and_compact_intermediates(monkeypatch) -> None:
    calls = []

    def fake_prefill(model, ids, cache=None, *, chunk=None):
        del model
        start = 0 if cache is None else cache.sequence_length
        calls.append((start, tuple(ids), chunk))
        length = start + len(ids)
        return None, _source_cache(60 + length, sequence_length=length)

    monkeypatch.setattr("kvt.qwen35.prefill", fake_prefill)
    snapshots = _capture_snapshots(
        object(), list(range(10)), stride=4, chunk=3, device="cpu"
    )

    assert calls == [(0, (0, 1, 2, 3), 3), (4, (4, 5, 6, 7), 3), (8, (8, 9), 3)]
    assert tuple(cache.sequence_length for cache in snapshots) == (4, 8, 10)
    assert snapshots[0].layers[2].keys is None
    assert snapshots[1].layers[2].keys is None
    assert snapshots[2].layers[2].keys is not None
