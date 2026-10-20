from __future__ import annotations

import json
from pathlib import Path

import torch

from kvt.qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache
from kvt.qwen35_fit import (
    HybridGeometry,
    Qwen35Stage1Fitter,
    RidgeAccumulator,
    cache_from_payload,
    cache_payload,
    token_ids_digest,
    write_json_atomic,
)
from kvt.qwen35_map import ATTENTION, LINEAR, Qwen35Map, map_state, weight_name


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


def _source_cache(seed: int) -> Qwen35Cache:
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
                keys=torch.randn(1, 2, 5, 2, generator=generator, dtype=torch.float64),
                values=torch.randn(1, 2, 5, 2, generator=generator, dtype=torch.float64),
                is_initialized=True,
            )
        )
    return Qwen35Cache(layers, sequence_length=5)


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
