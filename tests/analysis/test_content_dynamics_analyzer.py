from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.content_dynamics_analyzer import analyze_content_dynamics, main, render_markdown

IDS = [20, 10]


def _condition(name, logits, *, base=None, slots=None, start=0, stop=4, kind=None):
    row = {
        "name": name,
        "target_token_ids": IDS,
        "target_token_texts": ["twenty", "ten"],
        "target_logits": logits,
    }
    if slots is not None:
        row["base"] = base
        row["patch"] = {
            "name": name,
            "slots": slots,
            "layer_start": start,
            "layer_stop": stop,
            "position_start": 0,
            "position_stop": 3,
            "base": base,
            "kind": kind,
        }
    return row


def _factorial(base, granularity, start, stop):
    # Native=[0,0], mapped=[4,2]. Content=[1,0], dynamics=[0,1],
    # combined=[2,2], hence interaction=[1,1]. Reverse patches use
    # condition=mapped-effect so they produce the same oriented effects.
    prefix = f"{base}-{granularity}"
    values = {
        "content": [1.0, 0.0],
        "dynamics": [0.0, 1.0],
        "combined": [2.0, 2.0],
    }
    slots = {
        "content": ["q_pre", "k_pre", "v_pre"],
        "dynamics": ["a", "b"],
        "combined": ["q_pre", "k_pre", "v_pre", "a", "b"],
    }
    kind = "block" if granularity == "block" else None
    rows = []
    for role in ("content", "dynamics", "combined"):
        effect = values[role]
        logits = effect if base == "native" else [4.0 - effect[0], 2.0 - effect[1]]
        rows.append(_condition(f"{prefix}-{role}", logits, base=base, slots=slots[role], start=start, stop=stop, kind=kind))
    return rows


def _scan():
    conditions = [
        _condition("native", [0.0, 0.0]),
        _condition("mapped", [4.0, 2.0]),
    ]
    for base in ("native", "mapped"):
        conditions += _factorial(base, "whole", 0, 4)
        conditions += _factorial(base, "block", 0, 2)
        conditions += _factorial(base, "layer", 2, 3)
    return {
        "pair": "toy",
        "map_name": "ridge",
        "eval_id": "eval",
        "endpoint_selection": "native-final",
        "items": [{
            "item_id": "C002",
            "geometry": [{"slot": "v_pre", "layer": layer} for layer in range(4)],
            "conditions": conditions,
        }],
    }


def test_analyzes_both_directions_all_granularities_and_interactions():
    analysis = analyze_content_dynamics(_scan())
    rows = analysis["interactions"]
    assert len(rows) == 6
    assert analysis["interaction_counts_by_granularity"] == {"block": 2, "layer": 2, "whole_cache": 2}
    assert {row["direction"] for row in rows} == {"native_base", "mapped_base"}
    assert {row["granularity"] for row in rows} == {"whole_cache", "block", "layer"}
    for row in rows:
        assert row["interaction_norm"] == pytest.approx(2**0.5)
        assert row["combined_projection_fraction_on_full"] == pytest.approx(0.6)
        assert row["interaction_projection_fraction_on_full"] == pytest.approx(0.3)
        assert row["interaction_fraction_of_combined"] == pytest.approx(0.5)
    json.dumps(analysis, allow_nan=False)


def test_core_content_factorial_is_reported_separately():
    scan = _scan()
    item = scan["items"][0]
    item["conditions"] += [
        _condition("core", [1, 0], base="native", slots=["v_pre"]),
        _condition("core+dynamics", [2, 2], base="native", slots=["v_pre", "a", "b"]),
    ]
    analysis = analyze_content_dynamics(scan)
    core = [row for row in analysis["interactions"] if row["family"] == "core_content_dynamics"]
    assert len(core) == 1
    assert core[0]["granularity"] == "whole_cache"


def test_rejects_missing_targets_and_duplicate_items():
    scan = _scan()
    scan["items"][0]["conditions"][2]["target_token_ids"] = [20]
    scan["items"][0]["conditions"][2]["target_logits"] = [1.0]
    with pytest.raises(ValueError, match="misses target IDs"):
        analyze_content_dynamics(scan)

    scan = _scan()
    scan["items"].append(scan["items"][0])
    with pytest.raises(ValueError, match="duplicate item ID"):
        analyze_content_dynamics(scan)


def test_cli_writes_json_csv_and_markdown(tmp_path):
    source = tmp_path / "scan.json"
    source.write_text(json.dumps(_scan()), encoding="utf-8")
    output = tmp_path / "out"
    assert main([str(source), "--output-dir", str(output)]) == 0
    assert json.loads((output / "analysis.json").read_text())["interaction_counts_by_granularity"]["layer"] == 2
    with (output / "interactions.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 6
    assert "Content/dynamics causal interactions" in (output / "findings.md").read_text()
    assert "whole_cache" in render_markdown(analyze_content_dynamics(_scan()))
