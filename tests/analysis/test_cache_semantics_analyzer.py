from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.cache_semantics_analyzer import analyze_scan, main, render_markdown


def _condition(name: str, logits: list[float], *, base: str = "native", patch=None, ids=(10, 20)):
    return {
        "name": name,
        "base": base,
        "patch": patch,
        "top_token_ids": [],
        "top_token_texts": [],
        "top_logits": [],
        "target_token_ids": list(ids),
        "target_token_texts": ["a", "b"],
        "target_logits": logits,
        "target_probabilities": [0.5, 0.5],
    }


def _patch(name: str, *, slots=("k",), layers=(0, 2), positions=(0, 4), base="native"):
    return {
        "name": name,
        "slots": list(slots),
        "layer_start": layers[0],
        "layer_stop": layers[1],
        "position_start": positions[0],
        "position_stop": positions[1],
        "base": base,
    }


def _summary(mean: float | None, median: float | None):
    return {
        "count": 8,
        "finite_fraction": 1.0,
        "mean": mean,
        "q05": mean,
        "q50": median,
        "q95": mean,
        "minimum": mean,
        "maximum": mean,
    }


def _metric(native: float, mapped: float, shift: float, *, median: float | None = None):
    return {
        "native": _summary(native, native if median is not None else None),
        "mapped": _summary(mapped, mapped if median is not None else None),
        "mapped_minus_native": _summary(shift, median),
    }


def _dynamics(layer: int, beta: float, retention: float, half_life: float, *, medians: bool = True):
    median = (lambda value: value) if medians else (lambda _value: None)
    return {
        "layer": layer,
        "tokens": 4,
        "heads": 2,
        "beta": _metric(0.2, 0.2 + beta, beta, median=median(beta)),
        "retention": _metric(0.9, 0.9 + retention, retention, median=median(retention)),
        "half_life_tokens": _metric(10.0, 10.0 + half_life, half_life, median=median(half_life)),
    }


def _scan():
    slot_patch = _patch("native<-mapped:slots=k")
    layer_patch = _patch("native<-mapped:slots=all,layer=0", slots=("k", "v"), layers=(0, 1))
    block_patch = _patch("native<-mapped:all_layers=[0,2)", slots=("k", "v"))
    position_patch = _patch("mapped<-native:context_positions=[0,2)", slots=("k", "v"), positions=(0, 2), base="mapped")
    return {
        "pair": "source-receiver",
        "map_name": "linear",
        "map_run_key": "run",
        "eval_id": "eval@off",
        "items": [{
            "item_id": "item-1",
            "prompt": "prompt",
            "prompt_token_ids": [1, 2, 3, 4, 5],
            "context_len": 3,
            "cache_len": 4,
            "slot_names": ["k", "v"],
            "geometry": [
                {"slot": "k", "layer": 0, "tokens": 4, "width": 2, "native_rms": 1.0,
                 "mapped_rms": 2.0, "delta_rms": 1.0, "relative_delta": 1.0, "cosine": 0.9},
                {"slot": "k", "layer": 1, "tokens": 4, "width": 2, "native_rms": 1.0,
                 "mapped_rms": 3.0, "delta_rms": 2.0, "relative_delta": 2.0, "cosine": 0.7},
                {"slot": "v", "layer": 0, "tokens": 4, "width": 2, "native_rms": 1.0,
                 "mapped_rms": 4.0, "delta_rms": 3.0, "relative_delta": 3.0, "cosine": 0.5},
                {"slot": "v", "layer": 1, "tokens": 4, "width": 2, "native_rms": 1.0,
                 "mapped_rms": 5.0, "delta_rms": 4.0, "relative_delta": 4.0, "cosine": 0.3},
            ],
            "conditions": [
                _condition("native", [0.0, 0.0]),
                _condition("mapped", [0.0, 2.0], base="mapped", ids=(20, 10)),
                _condition("direction:scale=0", [0.0, 0.0]),
                _condition("direction:scale=0.5", [1.0, 0.0]),
                _condition("direction:scale=1", [2.0, 0.0]),
                _condition(slot_patch["name"], [1.0, 1.0], patch=slot_patch),
                _condition(layer_patch["name"], [1.5, 0.0], patch=layer_patch),
                _condition(block_patch["name"], [0.5, 0.0], patch=block_patch),
                _condition(position_patch["name"], [1.5, 0.5], base="mapped", patch=position_patch),
            ],
        }],
    }


def test_analyze_scan_projects_conditions_and_normalizes_by_base() -> None:
    analysis = analyze_scan(_scan())
    rows = {row["condition"]: row for row in analysis["conditions"]}

    slot = rows["native<-mapped:slots=k"]
    assert slot["native_to_mapped_projection"] == pytest.approx(0.5)
    assert slot["donor_fraction"] == pytest.approx(0.5)
    assert slot["endpoint_alignment"] == pytest.approx(2**-0.5)
    assert slot["residual_orthogonal_magnitude"] == pytest.approx(1.0)

    reverse = rows["mapped<-native:context_positions=[0,2)"]
    assert reverse["native_to_mapped_projection"] == pytest.approx(0.75)
    assert reverse["donor_fraction"] == pytest.approx(0.25)
    assert reverse["kind"] == "position"


def test_rankings_correlations_and_dose_summary_are_deterministic() -> None:
    analysis = analyze_scan(_scan())
    by_ranking = {kind: [row for row in analysis["rankings"] if row["ranking"] == kind]
                  for kind in ("single_layer", "block", "slot", "position")}

    assert by_ranking["single_layer"][0]["condition"].endswith("layer=0")
    assert by_ranking["slot"][0]["condition"] == "native<-mapped:slots=k"
    assert by_ranking["position"][0]["donor_fraction"] == pytest.approx(0.25)
    assert len(analysis["geometry_effect_correlations"]) == 6
    assert all(row["n"] == 3 for row in analysis["geometry_effect_correlations"])

    dose = analysis["dose_response_summaries"][0]
    assert dose["projection_slope"] == pytest.approx(1.0)
    assert dose["projection_intercept"] == pytest.approx(0.0, abs=1e-12)
    assert dose["mean_absolute_projection_error"] == pytest.approx(0.0)
    assert dose["monotonic_non_decreasing"] is True


def test_degenerate_endpoint_is_represented_without_nan() -> None:
    scan = _scan()
    scan["items"][0]["conditions"][1]["target_logits"] = [0.0, 0.0]

    analysis = analyze_scan(scan)

    assert analysis["item_summaries"][0]["degenerate_endpoint_direction"] is True
    assert all(row["native_to_mapped_projection"] is None for row in analysis["conditions"])
    json.dumps(analysis, allow_nan=False)


def test_deltanet_dynamics_are_flattened_and_ranked_by_robust_shift() -> None:
    scan = _scan()
    scan["items"][0]["deltanet_dynamics"] = [
        _dynamics(0, beta=0.1, retention=-0.02, half_life=3.0),
        _dynamics(1, beta=-0.4, retention=0.01, half_life=-1.0, medians=False),
    ]

    analysis = analyze_scan(scan)

    assert len(analysis["deltanet_dynamics"]) == 6
    rankings = analysis["deltanet_dynamics_rankings"]
    beta = [row for row in rankings if row["ranking"] == "beta"]
    assert [(row["layer"], row["ranking_statistic"]) for row in beta] == [(1, "mean"), (0, "median")]
    assert beta[0]["native_value"] == pytest.approx(0.2)
    assert beta[0]["mapped_value"] == pytest.approx(-0.2)
    assert beta[0]["mapped_minus_native_value"] == pytest.approx(-0.4)
    assert [row["layer"] for row in rankings if row["ranking"] == "half_life_tokens"] == [0, 1]

    markdown = render_markdown(analysis, top_n=1)
    assert "### Beta / write strength" in markdown
    assert "write/update strength" in markdown
    assert "preserved across one token" in markdown
    assert "persistence timescale in tokens" in markdown
    assert "layer 1: mean 0.2 native, -0.2 mapped, shift -0.4" in markdown


def test_scan_without_dynamics_remains_supported() -> None:
    analysis = analyze_scan(_scan())

    assert analysis["deltanet_dynamics"] == []
    assert analysis["deltanet_dynamics_rankings"] == []
    assert "No DeltaNet dynamics were present" in render_markdown(analysis)


def test_cli_writes_json_csv_and_concise_markdown(tmp_path) -> None:
    input_path = tmp_path / "scan.json"
    output_dir = tmp_path / "analysis"
    input_path.write_text(json.dumps(_scan()), encoding="utf-8")

    assert main([str(input_path), "--output-dir", str(output_dir), "--top-n", "1"]) == 0

    expected = {
        "analysis.json", "conditions.csv", "rankings.csv", "geometry_effect_correlations.csv",
        "dose_response.csv", "dose_response_summaries.csv", "deltanet_dynamics.csv",
        "deltanet_dynamics_rankings.csv", "findings.md",
    }
    assert {path.name for path in output_dir.iterdir()} == expected
    parsed = json.loads((output_dir / "analysis.json").read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 1
    with (output_dir / "conditions.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 9
    markdown = (output_dir / "findings.md").read_text(encoding="utf-8")
    assert "# Cache semantics scan analysis" in markdown
    assert "## Dose response" in markdown
    assert markdown == render_markdown(parsed, top_n=1)


def test_analyzer_rejects_inconsistent_targets_and_duplicate_items() -> None:
    scan = _scan()
    scan["items"][0]["conditions"][2]["target_token_ids"] = [10, 30]
    with pytest.raises(ValueError, match="missing target token ids"):
        analyze_scan(scan)

    scan = _scan()
    scan["items"].append(dict(scan["items"][0]))
    with pytest.raises(ValueError, match="duplicate item_id"):
        analyze_scan(scan)
