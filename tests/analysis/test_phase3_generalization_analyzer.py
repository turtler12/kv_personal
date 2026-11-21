from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.phase3_generalization_analyzer import (
    analyze_phase3_generalization,
    main,
    render_markdown,
)

_ENDPOINTS = {
    "native-identity": ("receiver-native", "identity-stage-1"),
    "identity-final": ("identity-stage-1", "final-learned-stage-2"),
    "native-final": ("receiver-native", "final-learned-stage-2"),
}


def _condition(name, logits, *, base=None, slots=None):
    row = {"name": name, "target_token_ids": [10, 20], "target_logits": logits}
    if slots is not None:
        row["base"] = base
        row["patch"] = {
            "name": f"whole:{base}:slots={name}",
            "slots": slots,
            "layer_start": 0,
            "layer_stop": 4,
            "position_start": 0,
            "position_stop": 3,
            "base": base,
        }
    return row


def _content_scan(direction: str):
    items = []
    for index in range(12):
        conditions = [_condition("native", [0.0, 0.0]), _condition("mapped", [1.0, 0.0])]
        for base in ("native", "mapped"):
            content_effect = [1.2, 0.0] if index == 0 else [0.8, 0.0]
            dynamics_effect = [-0.1, 0.0] if index == 1 else [0.2, 0.0]
            for name, slots, effect in (
                ("content", ["q_pre", "k_pre", "v_pre"], content_effect),
                ("dynamics", ["a", "b"], dynamics_effect),
            ):
                logits = effect if base == "native" else [1.0 - effect[0], -effect[1]]
                conditions.append(_condition(name, logits, base=base, slots=slots))
        items.append({
            "item_id": f"I{index:02d}",
            "category": "alpha" if index < 6 else "beta",
            "geometry": [{"layer": layer} for layer in range(4)],
            "conditions": conditions,
        })
    return {"pair": direction, "map_name": "map", "eval_id": "eval", "items": items}


def _stage_scans(direction: str):
    scans = {}
    for selection, (left, right) in _ENDPOINTS.items():
        items = []
        for index in range(12):
            native = [0.0, 0.0]
            identity = [1.2, 0.0] if index == 0 else [0.75, 0.0]
            final = [1.0, 0.0]
            values = {
                "receiver-native": native,
                "identity-stage-1": identity,
                "final-learned-stage-2": final,
            }
            items.append({
                "item_id": f"I{index:02d}",
                "conditions": [_condition("native", values[left]), _condition("mapped", values[right])],
            })
        scans[selection] = {
            "endpoint_selection": selection,
            "native_endpoint": left,
            "mapped_endpoint": right,
            "items": items,
        }
    return scans


def _inputs():
    directions = ("forward", "reverse")
    return (
        {direction: _content_scan(direction) for direction in directions},
        {direction: _stage_scans(direction) for direction in directions},
    )


def test_reports_per_item_aggregates_signs_outliers_and_coverage():
    content, stages = _inputs()
    analysis = analyze_phase3_generalization(content, stages)

    assert len(analysis["item_ids"]) == 12
    assert len(analysis["content_dynamics"]) == 48
    assert len(analysis["stage_projections"]) == 24
    assert analysis["aggregate"]["content_dominant_direction_item_count"] == 24
    assert analysis["aggregate"]["stage1_dominant_direction_item_count"] == 24
    assert analysis["aggregate"]["content_donor_fraction"]["outlier_above_one_count"] == 4
    assert analysis["aggregate"]["dynamics_donor_fraction"]["negative_count"] == 4
    assert analysis["aggregate"]["stage2_projection_fraction"]["negative_count"] == 2
    assert {(row["direction"], row["category"], row["item_count"]) for row in analysis["coverage"]} == {
        ("forward", "alpha", 6),
        ("forward", "beta", 6),
        ("reverse", "alpha", 6),
        ("reverse", "beta", 6),
    }
    assert "Content dominance: **24 / 24**" in render_markdown(analysis)
    json.dumps(analysis, allow_nan=False)


def test_requires_matching_items_and_complete_stage_triplets():
    content, stages = _inputs()
    stages["forward"]["native-final"]["items"].pop()
    with pytest.raises(ValueError, match="identical item IDs"):
        analyze_phase3_generalization(content, stages)

    content, stages = _inputs()
    del stages["reverse"]["identity-final"]
    with pytest.raises(ValueError, match="exactly"):
        analyze_phase3_generalization(content, stages)


def test_cli_writes_json_concise_csvs_and_markdown(tmp_path):
    content, stages = _inputs()
    args = []
    for direction, scan in content.items():
        path = tmp_path / f"{direction}-content.json"
        path.write_text(json.dumps(scan), encoding="utf-8")
        args += ["--content", f"{direction}={path}"]
    for direction, selections in stages.items():
        for selection, scan in selections.items():
            path = tmp_path / f"{direction}-{selection}.json"
            path.write_text(json.dumps(scan), encoding="utf-8")
            args += ["--stage", f"{direction}:{selection}={path}"]
    output = tmp_path / "out"
    args += ["--category", "I00=override", "--output-dir", str(output)]

    assert main(args) == 0
    assert json.loads((output / "analysis.json").read_text())["coverage"][0]["category"] == "alpha"
    with (output / "content_dynamics.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 48
    with (output / "stage_projections.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
        assert len(rows) == 24
        assert next(row for row in rows if row["item_id"] == "I00")["category"] == "override"
    assert "## Aggregate ranges" in (output / "findings.md").read_text()
