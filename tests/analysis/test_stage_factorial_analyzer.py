from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.stage_factorial_analyzer import analyze_stage_factorial, main, render_markdown

_ENDPOINTS = {
    "native-identity": ("receiver-native", "identity-stage-1"),
    "identity-final": ("identity-stage-1", "final-learned-stage-2"),
    "native-final": ("receiver-native", "final-learned-stage-2"),
}


def _condition(name: str, ids: list[int], logits: list[float]):
    return {
        "name": name,
        "target_token_ids": list(ids),
        "target_token_texts": [f"t{token_id}" for token_id in ids],
        "target_logits": list(logits),
    }


def _item(item_id: str, native: list[float], identity: list[float], final: list[float], selection: str):
    ids = [30, 10, 20, 99]
    values = {"receiver-native": native, "identity-stage-1": identity, "final-learned-stage-2": final}
    left, right = _ENDPOINTS[selection]
    return {
        "item_id": item_id,
        "conditions": [
            _condition("native", ids, values[left]),
            _condition("mapped", ids, values[right]),
        ],
    }


def _scans(two_items: bool = False):
    # In ID order [30, 10, 20, 99], the shared three-dimensional endpoints are
    # native=[4,0,1], identity=[3,2,1], final=[3,2,3].
    native = [4.0, 0.0, 1.0, 100.0]
    identity = [3.0, 2.0, 1.0, 101.0]
    final = [3.0, 2.0, 3.0, 102.0]
    scans = {}
    for selection, (left, right) in _ENDPOINTS.items():
        items = [_item("C002", native, identity, final, selection)]
        if two_items:
            items.append(_item("C006", native, identity, final, selection))
        # Remove a different irrelevant token from each document so the exact
        # all-endpoint intersection is [10, 20, 30].
        remove = {"native-identity": 99, "identity-final": 99, "native-final": 99}[selection]
        for item in items:
            for condition in item["conditions"]:
                index = condition["target_token_ids"].index(remove)
                for key in ("target_token_ids", "target_token_texts", "target_logits"):
                    condition[key].pop(index)
        scans[selection] = {
            "endpoint_selection": selection,
            "native_endpoint": left,
            "mapped_endpoint": right,
            "items": items,
        }
    return scans


def test_exact_shared_space_decomposition_contributions_and_margin() -> None:
    analysis = analyze_stage_factorial(_scans(), margins={"refusal": (10, [20, 30])})
    item = analysis["items"][0]

    assert item["shared_target_token_ids"] == [10, 20, 30]
    assert item["stage1_norm"] == pytest.approx(5**0.5)
    assert item["stage2_norm"] == pytest.approx(2.0)
    assert item["full_norm"] == pytest.approx(3.0)
    assert item["stage1_projection_fraction_on_full"] == pytest.approx(5 / 9)
    assert item["stage2_projection_fraction_on_full"] == pytest.approx(4 / 9)
    assert item["projection_fraction_sum"] == pytest.approx(1.0)
    assert item["stage1_stage2_cosine"] == pytest.approx(0.0)

    contributions = {row["token_id"]: row for row in analysis["token_contributions"]}
    assert sum(row["stage1_projection_contribution"] for row in contributions.values()) == pytest.approx(5 / 9)
    assert sum(row["stage2_projection_contribution"] for row in contributions.values()) == pytest.approx(4 / 9)
    assert sum(row["full_squared_norm_fraction"] for row in contributions.values()) == pytest.approx(1.0)

    margin = analysis["semantic_margins"][0]
    assert (margin["native"], margin["identity_stage1"], margin["final_stage2"]) == pytest.approx((-4, -1, -1))
    assert margin["stage1_change"] == pytest.approx(3.0)
    assert margin["stage2_change"] == pytest.approx(0.0)
    json.dumps(analysis, allow_nan=False)


def test_multiple_shared_items_are_sorted_and_markdown_is_concise() -> None:
    analysis = analyze_stage_factorial(_scans(two_items=True))

    assert analysis["shared_item_ids"] == ["C002", "C006"]
    assert len(analysis["items"]) == 2
    assert len(analysis["token_contributions"]) == 6
    markdown = render_markdown(analysis)
    assert "## `C002`" in markdown
    assert "Stage 1-stage 2 cosine" in markdown


def test_rejects_endpoint_label_and_identity_disagreement() -> None:
    scans = _scans()
    scans["native-identity"]["mapped_endpoint"] = "wrong"
    with pytest.raises(ValueError, match="expected"):
        analyze_stage_factorial(scans)

    scans = _scans()
    scans["identity-final"]["items"][0]["conditions"][0]["target_logits"][0] += 0.25
    with pytest.raises(ValueError, match="identity.*disagree"):
        analyze_stage_factorial(scans)
    analyze_stage_factorial(scans, agreement_atol=0.25)


def test_margin_must_use_exact_shared_target_ids() -> None:
    with pytest.raises(ValueError, match="non-shared target token IDs"):
        analyze_stage_factorial(_scans(), margins={"bad": (10, [99])})


def test_cli_writes_json_csv_and_markdown(tmp_path) -> None:
    scans = _scans()
    paths = {}
    for selection, scan in scans.items():
        path = tmp_path / f"{selection}.json"
        path.write_text(json.dumps(scan), encoding="utf-8")
        paths[selection] = path
    output = tmp_path / "out"

    assert main([
        "--native-identity", str(paths["native-identity"]),
        "--identity-final", str(paths["identity-final"]),
        "--native-final", str(paths["native-final"]),
        "--margin", "refusal=10:20,30",
        "--output-dir", str(output),
    ]) == 0

    assert json.loads((output / "analysis.json").read_text())["items"][0]["full_norm"] == pytest.approx(3.0)
    with (output / "token_contributions.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    assert "Semantic margin" in (output / "findings.md").read_text()
