from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def load_analysis() -> Any:
    path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "toy_layer_divergence_analysis"
        / "generate.py"
    )
    spec = importlib.util.spec_from_file_location("toy_layer_divergence_analysis", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_trace_matches_toy_decoder_public_forward() -> None:
    analysis = load_analysis()
    model = analysis.ToyDecoder.random(analysis.ToyConfig(), seed=17)
    prompt = [1, 5, 9, 2, 4, 8]

    _traces, observed = analysis.trace_forward(model, prompt)
    _logits, expected = model.forward(prompt)

    for actual_layer, expected_layer in zip(observed, expected, strict=True):
        np.testing.assert_allclose(
            actual_layer.keys, expected_layer.keys, atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            actual_layer.values, expected_layer.values, atol=1e-12, rtol=0
        )


def test_partial_target_recompute_constructs_exact_anchor_and_preserves_deeper_cache() -> (
    None
):
    analysis = load_analysis()
    config = analysis.ToyConfig()
    source = analysis.ToyDecoder.random(config, seed=17)
    target = source.perturbed(seed=18, scale=0.12, shared_layers=1)
    prefix = [1, 5, 9, 2, 4]
    source_traces, source_cache = analysis.trace_forward(source, prefix)
    _target_traces, target_cache = analysis.trace_forward(target, prefix)

    observed = analysis.recompute_target_cache_through(
        target,
        source_traces[0].output,
        source_cache,
        start_layer=1,
        through_cache_layer=2,
    )

    np.testing.assert_allclose(observed[0].keys, source_cache[0].keys, atol=0, rtol=0)
    np.testing.assert_allclose(
        observed[1].keys, target_cache[1].keys, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        observed[2].keys, target_cache[2].keys, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        observed[2].values, target_cache[2].values, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(observed[3].keys, source_cache[3].keys, atol=0, rtol=0)


def test_partial_target_recompute_rejects_invalid_integration_inputs() -> None:
    analysis = load_analysis()
    model = analysis.ToyDecoder.random(analysis.ToyConfig(), seed=17)
    traces, cache = analysis.trace_forward(model, [1, 2, 3])
    boundary = traces[0].output

    with pytest.raises(ValueError, match="layer count"):
        analysis.recompute_target_cache_through(
            model, boundary, cache[:-1], start_layer=1, through_cache_layer=2
        )
    with pytest.raises(ValueError, match="layer range"):
        analysis.recompute_target_cache_through(
            model, boundary, cache, start_layer=3, through_cache_layer=2
        )
    with pytest.raises(ValueError, match="boundary hidden"):
        analysis.recompute_target_cache_through(
            model, boundary[:, :-1], cache, start_layer=1, through_cache_layer=2
        )
    with pytest.raises(ValueError, match="base cache shape"):
        analysis.recompute_target_cache_through(
            model, boundary[:-1], cache, start_layer=1, through_cache_layer=2
        )


def test_public_generator_emits_complete_acceptance_artifacts(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "toy_layer_divergence_analysis"
        / "generate.py"
    )
    completed = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    expected = {
        "analysis.json",
        "layer_diagnostics.csv",
        "cache_interventions.csv",
        "ridge_sweep.csv",
        "suffix_recomputation.csv",
        "layer_divergence_analysis.png",
        "layer_divergence_analysis.svg",
    }
    assert expected <= {path.name for path in tmp_path.iterdir()}
    result = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    assert len(result["layers"]) == 4
    assert len(result["ridge_sweep"]) == 8
    assert {row["variant"] for row in result["suffix_recomputation"]} == {
        "recompute through L2",
        "recompute through L3",
    }
    recompute = {row["variant"]: row for row in result["suffix_recomputation"]}
    assert recompute["recompute through L2"]["anchor_cache_error"] == 0
    assert recompute["recompute through L3"]["anchor_cache_error"] == 0
    assert recompute["recompute through L3"]["logit_error"] < 1e-8
    assert (
        (tmp_path / "layer_divergence_analysis.png")
        .read_bytes()
        .startswith(b"\x89PNG\r\n\x1a\n")
    )
    assert (
        "<svg"
        in (tmp_path / "layer_divergence_analysis.svg").read_text(encoding="utf-8")[
            :1000
        ]
    )
