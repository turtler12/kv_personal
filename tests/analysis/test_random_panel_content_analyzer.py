from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.random_panel_content_analyzer import analyze_random_panel, main


def _condition(name, value, *, base=None, slots=None):
    row = {"name": name, "target_token_ids": [1], "target_logits": [value]}
    if slots is not None:
        row["base"] = base
        row["patch"] = {
            "name": name,
            "base": base,
            "slots": slots,
            "layer_start": 0,
            "layer_stop": 2,
            "position_start": 0,
            "position_stop": 1,
        }
    return row


def _item(item_id, *, content=(6.0, 7.0), dynamics=(2.0, -1.0), category=None):
    conditions = [_condition("native", 0.0), _condition("mapped", 10.0)]
    slots = {"content": ["q_pre", "k_pre", "v_pre"], "dynamics": ["a", "b"]}
    for index, base in enumerate(("native", "mapped")):
        for role, values in (("content", content), ("dynamics", dynamics)):
            effect = values[index]
            value = effect if base == "native" else 10.0 - effect
            conditions.append(_condition(f"{base}-{role}", value, base=base, slots=slots[role]))
    row = {
        "item_id": item_id,
        "geometry": [{"slot": "v_pre", "layer": 0}, {"slot": "v_pre", "layer": 1}],
        "conditions": conditions,
    }
    if category is not None:
        row["metadata"] = {"category": category}
    return row


def _scan(*items):
    return {"pair": "toy", "map_name": "ridge", "eval_id": "eval", "items": list(items)}


def test_analyzes_arbitrary_shared_items_both_patch_directions_and_coverage():
    scans = {
        "a_to_b": _scan(_item("custom-9", category="reasoning"), _item("alpha", content=(1, 8), dynamics=(2, 3))),
        "b_to_a": _scan(_item("alpha", content=(9, 9), dynamics=(1, 1)), _item("custom-9", category="reasoning")),
    }
    analysis = analyze_random_panel(scans, categories={"alpha": "knowledge"})

    assert analysis["item_ids"] == ["alpha", "custom-9"]
    assert len(analysis["per_measurement"]) == 8
    assert len(analysis["per_item"]) == 4
    assert analysis["aggregate"]["direction_item_count"] == 4
    assert analysis["aggregate"]["content_dominant_every_available_patch_direction_count"] == 3
    assert analysis["aggregate"]["content_fraction"]["count"] == 8
    assert analysis["aggregate"]["dynamics_fraction"]["negative_count"] == 2
    assert analysis["aggregate"]["negative_dynamics_count"] == 2
    assert analysis["aggregate"]["item_count"] == 2
    assert analysis["aggregate"]["category_count"] == 2
    assert {(row["direction"], row["category"], row["item_count"]) for row in analysis["coverage"]} == {
        ("a_to_b", "knowledge", 1), ("a_to_b", "reasoning", 1),
        ("b_to_a", "knowledge", 1), ("b_to_a", "reasoning", 1),
    }
    json.dumps(analysis, allow_nan=False)


def test_rejects_wrong_direction_count_and_mismatched_item_sets():
    one = _scan(_item("x"))
    with pytest.raises(ValueError, match="exactly two directions"):
        analyze_random_panel({"only": one})
    with pytest.raises(ValueError, match="identical item IDs"):
        analyze_random_panel({"left": one, "right": _scan(_item("y"))})


def test_cli_writes_all_outputs(tmp_path):
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(_scan(_item("unusual-id"))), encoding="utf-8")
    right.write_text(json.dumps(_scan(_item("unusual-id"))), encoding="utf-8")
    output = tmp_path / "out"

    assert main([
        "--scan", f"left={left}", "--scan", f"right={right}",
        "--category", "unusual-id=custom", "--output-dir", str(output),
    ]) == 0
    assert {path.name for path in output.iterdir()} == {
        "analysis.json", "per_measurement.csv", "per_item.csv", "coverage.csv", "findings.md"
    }
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["aggregate"]["direction_item_count"] == 2
    with (output / "per_measurement.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    assert "Item/category coverage" in (output / "findings.md").read_text(encoding="utf-8")
