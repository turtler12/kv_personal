from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
SPEC = importlib.util.spec_from_file_location("ablation_prepare", HERE / "prepare_data.py")
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def payload() -> dict[str, Any]:
    return json.loads((HERE / "cases-v1.json").read_text())


def rehash(value: dict[str, Any]) -> None:
    value["payload_sha256"] = prepare.canonical(
        {key: item for key, item in value.items() if key != "payload_sha256"}
    )


def test_frozen_cohort_is_unique_balanced_and_render_bound() -> None:
    value = payload()
    prepare.validate_payload(value)
    assert len(value["cases"]) == 576
    assert Counter((row["study_split"], row["prefix_bucket"], row["phi_prefix_half"])
                   for row in value["cases"]) == {
        ("training", "approximately-256", 1): 128,
        ("training", "approximately-256", 2): 128,
        ("training", "approximately-512", 1): 128,
        ("training", "approximately-512", 2): 128,
        ("validation", "approximately-256", 1): 16,
        ("validation", "approximately-256", 2): 16,
        ("validation", "approximately-512", 1): 16,
        ("validation", "approximately-512", 2): 16,
    }
    assert all(row["split"] == "train" for row in value["cases"])
    assert all(row["render_checks"]["phi3"]["target_ids"]["count"] == 64
               for row in value["cases"])
    assert [row["study_split"] for row in value["cases"][:512]] == ["training"] * 512
    assert [row["study_split"] for row in value["cases"][512:]] == ["validation"] * 64


def test_all_explicit_prior_cohorts_are_disjoint() -> None:
    selected = {row["article_sha256"] for row in payload()["cases"]}
    for relative in ("natural-scale-pilot-v1/cases-v1.json",
                     "natural-objective-gradient-audit-v1/cases-v1.json",
                     "phi-granite-natural-pilot-v1/cases-v1.json"):
        previous = json.loads((RESULTS / relative).read_text())
        assert not selected & {row["article_sha256"] for row in previous["cases"]}


def test_wrong_source_is_a_within_split_bucket_derangement() -> None:
    value = payload()
    indexed = {row["id"]: row for row in value["cases"]}
    assert set(value["wrong_source_ids"]) == set(indexed)
    for case_id, donor_id in value["wrong_source_ids"].items():
        row, donor = indexed[case_id], indexed[donor_id]
        assert donor_id != case_id
        assert donor["article_sha256"] != row["article_sha256"]
        assert donor["study_split"] == row["study_split"]
        assert donor["prefix_bucket"] == row["prefix_bucket"]


def test_payload_rejects_split_leakage_and_target_drift() -> None:
    value = payload()
    value["cases"][512]["study_split"] = "training"
    rehash(value)
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(value)
    value = payload()
    value["cases"][0]["render_checks"]["phi3"]["target_ids"]["count"] = 63
    rehash(value)
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(value)


def test_draft_predeclares_single_contrast_and_strict_relative_gate() -> None:
    text = (HERE / "PLAN-DRAFT.md").read_text()
    assert "pending the completed gradient-audit evidence and root review" in text
    assert "CE(reference,Q) + KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE" in text
    assert "KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE" in text
    assert "at least 0.10" in text and "At least 20 of 32" in text
    assert "mean `nll_delta` at most 0.02" in text
    assert "no coefficient sweep" in text.lower()


def test_provenance_is_self_hashed_and_binds_local_freeze() -> None:
    value = json.loads((HERE / "provenance-v1.json").read_text())
    body = dict(value)
    observed = body.pop("provenance_sha256")
    assert observed == prepare.canonical(body)
    for key, name in (("cases", "cases-v1.json"), ("code", "prepare_data.py"),
                      ("tests", "test_prepare_data.py"), ("plan", "PLAN-DRAFT.md")):
        path = HERE / name
        assert value[key] == prepare.binding(path)
    assert value["gpu_used"] is False
    assert value["model_inference_performed"] is False
    assert value["checkpoint_inspection_performed"] is False
    assert value["outcomes_inspected"] is False
    assert value["job_launched"] is False
