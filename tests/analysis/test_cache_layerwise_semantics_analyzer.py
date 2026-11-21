from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.cache_layerwise_semantics_analyzer import analyze_scan, main, render_markdown


def _layer(layer: int, logits: list[float], margins: list[float]):
    return {
        "layer": layer,
        "target_token_ids": [10, 20],
        "target_token_texts": ["yes", "no"],
        "target_logits": logits,
        "target_probabilities": [0.5, 0.5],
        "semantic_margins": margins,
        "pairwise_target_margins": {},
        "top_token_ids": [],
        "top_token_texts": [],
        "top_logits": [],
        "top_probabilities": [],
    }


def _condition(name: str, logits: list[list[float]], margins: list[list[float]], patch=None):
    return {
        "name": name,
        "patch": patch,
        "layers": [_layer(layer, row, margins[layer]) for layer, row in enumerate(logits)],
    }


def _scan():
    native_logits = [[0.0, 0.0]] * 4
    mapped_logits = [[1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [8.0, 0.0]]
    half_logits = [[0.5, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0]]
    late_logits = [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [8.0, 0.0]]
    native_margins = [[-1.0, -2.0]] * 4
    mapped_margins = [[-1.0, -2.0], [-0.5, -2.0], [0.5, -2.0], [2.0, -2.0]]
    return {
        "pair": "source-receiver",
        "map_name": "linear",
        "map_run_key": "run",
        "eval_id": "eval@off",
        "approximation_notice": "approximate",
        "items": [{
            "item_id": "item-1",
            "conditions": [
                _condition("native", native_logits, native_margins),
                _condition("mapped", mapped_logits, mapped_margins),
                _condition("half", half_logits, native_margins, patch={"name": "half"}),
                _condition("late", late_logits, native_margins, patch={"name": "late"}),
            ],
            "mapped_minus_native": [],
        }],
    }


def test_margin_emergence_and_mapped_minus_native_summaries() -> None:
    analysis = analyze_scan(_scan())
    margin = next(
        row for row in analysis["target_margin_trajectories"]
        if row["condition"] == "mapped" and row["target_token_id"] == 10
    )
    assert margin["first_positive_layer"] == 2
    assert margin["peak_margin_layer"] == 3
    assert margin["change_point_layer"] == 3
    assert margin["margin_auc"] == pytest.approx(0.5)

    delta = next(
        row for row in analysis["mapped_minus_native_trajectories"]
        if row["target_token_id"] == 10 and row["metric"] == "logit"
    )
    assert delta["peak_layer"] == 3
    assert delta["change_point_layer"] == 3
    assert delta["auc"] == pytest.approx(10.5)
    assert delta["absolute_auc"] == pytest.approx(10.5)
    assert delta["late_layer_absolute_share"] == pytest.approx(8 / 15)
    json.dumps(analysis, allow_nan=False)


def test_patch_recapitulation_and_condition_ranking() -> None:
    analysis = analyze_scan(_scan())
    half = next(row for row in analysis["condition_summaries"] if row["condition"] == "half")

    assert half["final_projection_fraction"] == pytest.approx(0.5)
    assert half["mean_projection_fraction"] == pytest.approx(0.5)
    assert half["projection_auc"] == pytest.approx(1.5)
    assert half["final_endpoint_alignment"] == pytest.approx(1.0)
    assert half["final_orthogonal_residual"] == pytest.approx(0.0)
    assert analysis["condition_rankings"][0]["condition"] == "half"
    assert analysis["condition_rankings"][1]["condition"] == "late"

    markdown = render_markdown(analysis, top_n=2)
    assert "Target margin emergence" in markdown
    assert "Mapped-minus-native trajectories" in markdown
    assert "Patch recapitulation ranking" in markdown


def test_degenerate_endpoint_layers_are_null_not_nan() -> None:
    scan = _scan()
    scan["items"][0]["conditions"][1] = scan["items"][0]["conditions"][0] | {"name": "mapped"}
    analysis = analyze_scan(scan)

    assert all(row["projection_fraction"] is None for row in analysis["patch_recapitulation"])
    assert all(row["mean_projection_fraction"] is None for row in analysis["condition_summaries"])
    json.dumps(analysis, allow_nan=False)


def test_rejects_misaligned_layers_and_invalid_late_fraction() -> None:
    scan = _scan()
    scan["items"][0]["conditions"][2]["layers"][1]["layer"] = 7
    with pytest.raises(ValueError, match="unique and sorted|not aligned"):
        analyze_scan(scan)
    with pytest.raises(ValueError, match="late_fraction"):
        analyze_scan(_scan(), late_fraction=0.0)


def test_cli_writes_json_csvs_and_markdown(tmp_path) -> None:
    input_path = tmp_path / "scan.json"
    input_path.write_text(json.dumps(_scan()), encoding="utf-8")
    output = tmp_path / "out"

    assert main([str(input_path), "--output-dir", str(output), "--top-n", "2"]) == 0

    payload = json.loads((output / "analysis.json").read_text())
    assert payload["condition_rankings"][0]["condition"] == "half"
    with (output / "mapped_minus_native_trajectories.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 16
    assert (output / "target_margin_trajectories.csv").exists()
    assert (output / "patch_recapitulation.csv").exists()
    assert "approximate logit-lens" in (output / "findings.md").read_text()
