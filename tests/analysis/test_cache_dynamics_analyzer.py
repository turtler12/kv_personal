from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.cache_dynamics_analyzer import (
    analyze_dynamics_interactions,
    main,
    render_markdown,
)

SLOTS = {
    "content": ("q_pre", "k_pre", "v_pre"),
    "dynamics": ("a", "b"),
    "core_content": ("v_pre",),
    "core_content_plus_dynamics": ("v_pre", "a", "b"),
    "delta": ("q_pre", "k_pre", "v_pre", "a", "b"),
}


def _condition(name: str, logits: tuple[float, float], *, base: str = "native", patch=None):
    return {
        "name": name,
        "base": base,
        "patch": patch,
        "target_token_ids": [20, 10],
        "target_token_texts": ["b", "a"],
        "target_logits": list(logits),
    }


def _patch(group: str, *, base: str = "native", layers=(0, 4), kind=None, positions=(0, 8)):
    patch = {
        "name": f"{base}:{group}:{layers}:{kind}:{positions}",
        "slots": list(SLOTS[group]),
        "layer_start": layers[0],
        "layer_stop": layers[1],
        "position_start": positions[0],
        "position_stop": positions[1],
        "base": base,
    }
    if kind is not None:
        patch["kind"] = kind
    return patch


def _scan():
    conditions = [
        _condition("native", (0.0, 0.0)),
        _condition("mapped", (0.0, 2.0), base="mapped"),
    ]
    # target IDs are reordered into [10, 20], so these become vectors [y, x].
    whole = {
        "content": (0.0, 0.6),
        "dynamics": (0.0, 0.4),
        "delta": (0.2, 1.2),
        "core_content": (0.0, 0.2),
        "core_content_plus_dynamics": (0.1, 0.7),
    }
    for group, logits in whole.items():
        patch = _patch(group)
        conditions.append(_condition(patch["name"], logits, patch=patch))
    # A matched block triple with exact additivity.
    for group, logits in {"content": (0.0, 0.2), "dynamics": (0.0, 0.3), "delta": (0.0, 0.5)}.items():
        patch = _patch(group, layers=(0, 2), kind="block")
        conditions.append(_condition(patch["name"], logits, patch=patch))
    # Reverse direction donor fractions should still be donor-oriented and positive.
    for group, logits in {"content": (0.0, 1.6), "dynamics": (0.0, 1.8), "delta": (0.0, 1.4)}.items():
        patch = _patch(group, base="mapped", layers=(2, 4), kind="block")
        conditions.append(_condition(patch["name"], logits, base="mapped", patch=patch))
    # Promoted dynamics single-layer plus a position condition that must be excluded.
    patch = _patch("dynamics", layers=(3, 4))
    conditions.append(_condition(patch["name"], (0.0, 0.9), patch=patch))
    patch = _patch("dynamics", positions=(0, 3))
    conditions.append(_condition(patch["name"], (0.0, 0.9), patch=patch))
    return {
        "pair": "source-receiver",
        "map_name": "linear",
        "map_run_key": "run",
        "eval_id": "eval@off",
        "items": [{"item_id": "C002", "cache_len": 8, "conditions": conditions}],
    }


def test_focuses_groups_and_computes_donor_oriented_fractions() -> None:
    analysis = analyze_dynamics_interactions(_scan())
    rows = {(row["base"], row["kind"], row["group"], row["layer_start"]): row for row in analysis["conditions"]}

    assert len(rows) == 12
    assert rows[("native", "whole_cache", "content", 0)]["donor_fraction"] == pytest.approx(0.3)
    assert rows[("mapped", "block", "content", 2)]["donor_fraction"] == pytest.approx(0.2)
    assert rows[("native", "single_layer", "dynamics", 3)]["donor_fraction"] == pytest.approx(0.45)
    assert all(row["kind"] != "position" for row in analysis["conditions"])


def test_matched_interactions_report_non_additivity_in_both_directions() -> None:
    analysis = analyze_dynamics_interactions(_scan())
    rows = {(row["base"], row["kind"], row["interaction"]): row for row in analysis["interactions"]}

    whole = rows[("native", "whole_cache", "content_plus_dynamics")]
    assert whole["interaction_donor_fraction"] == pytest.approx(0.1)
    assert whole["interaction_magnitude"] == pytest.approx(0.2 * 2**0.5)
    core = rows[("native", "whole_cache", "core_content_plus_dynamics")]
    assert core["interaction_donor_fraction"] == pytest.approx(0.05)
    assert core["interaction_magnitude"] == pytest.approx(0.1 * 2**0.5)

    forward_block = rows[("native", "block", "content_plus_dynamics")]
    reverse_block = rows[("mapped", "block", "content_plus_dynamics")]
    assert forward_block["interaction_donor_fraction"] == pytest.approx(0.0)
    assert forward_block["interaction_magnitude"] == pytest.approx(0.0)
    assert reverse_block["interaction_donor_fraction"] == pytest.approx(0.0)
    assert reverse_block["combined_donor_fraction"] == pytest.approx(0.3)


def test_rankings_are_deterministic_and_degenerate_endpoints_use_null() -> None:
    analysis = analyze_dynamics_interactions(_scan())
    donor = [row for row in analysis["rankings"] if row["ranking"] == "donor_fraction"]
    assert donor[0]["condition"] == "native:delta:(0, 4):None:(0, 8)"

    scan = _scan()
    scan["items"][0]["conditions"][1]["target_logits"] = [0.0, 0.0]
    degenerate = analyze_dynamics_interactions(scan)
    assert all(row["donor_fraction"] is None for row in degenerate["conditions"])
    assert all(row["interaction_donor_fraction"] is None for row in degenerate["interactions"])
    json.dumps(degenerate, allow_nan=False)


def test_probe_alias_names_disambiguate_promoted_groups_from_raw_slots() -> None:
    scan = _scan()
    raw_v_pre = _patch("core_content")
    raw_v_pre["name"] = "native<-mapped:slots=v_pre"
    scan["items"][0]["conditions"].append(
        _condition(raw_v_pre["name"], (0.0, 0.2), patch=raw_v_pre)
    )

    analysis = analyze_dynamics_interactions(scan)

    assert len(analysis["conditions"]) == 12
    assert all(row["condition"] != raw_v_pre["name"] for row in analysis["conditions"])


def test_cli_writes_json_csvs_and_concise_markdown(tmp_path) -> None:
    source = tmp_path / "scan.json"
    output = tmp_path / "analysis"
    source.write_text(json.dumps(_scan()), encoding="utf-8")

    assert main([str(source), "--output-dir", str(output), "--top-n", "1"]) == 0
    assert {path.name for path in output.iterdir()} == {
        "analysis.json", "conditions.csv", "interactions.csv", "rankings.csv", "item_summaries.csv", "findings.md"
    }
    parsed = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    with (output / "interactions.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    markdown = (output / "findings.md").read_text(encoding="utf-8")
    assert markdown == render_markdown(parsed, top_n=1)
    assert "## Strongest non-additivity" in markdown
    assert len(markdown.splitlines()) < 30


def test_rejects_malformed_targets_duplicate_items_and_duplicate_locations() -> None:
    scan = _scan()
    scan["items"][0]["conditions"][2]["target_token_ids"] = [20, 30]
    with pytest.raises(ValueError, match="missing target token ids"):
        analyze_dynamics_interactions(scan)

    scan = _scan()
    scan["items"].append(dict(scan["items"][0]))
    with pytest.raises(ValueError, match="duplicate item_id"):
        analyze_dynamics_interactions(scan)

    scan = _scan()
    scan["items"][0]["conditions"].append(dict(scan["items"][0]["conditions"][2], name="duplicate-content"))
    with pytest.raises(ValueError, match="duplicate content intervention"):
        analyze_dynamics_interactions(scan)
