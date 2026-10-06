from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("clarify_quartiles", HERE / "clarify_quartiles.py")
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)
AUDIT_PATH = HERE / "data-audit-v1/candidate-selection-audit-v1.json"


def binding(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def actual() -> dict:
    return json.loads(AUDIT_PATH.read_bytes())


def test_actual_audit_derives_truthful_counts_without_selection() -> None:
    audit, observed = subject.read_audit(AUDIT_PATH)
    result = subject.derive(audit, observed)
    assert result["selected_counts"] == {
        "training": {bucket: {label: 120 for label in subject.STRATA} for bucket in subject.BUCKETS},
        "validation": {bucket: {label: 8 for label in subject.STRATA} for bucket in subject.BUCKETS},
    }
    assert result["historical_reference_helper_metadata"] == audit["granite_prefix_quartile_matching"]
    assert result["selection_reperformed"] is result["cohort_changed"] is False
    assert all(result[key] is False for key in subject.FLAGS)


def test_tie_behavior_matches_accepted_stratum_rule() -> None:
    cut = [100, "b" * 64]
    cuts = [cut, [200, "c" * 64], [300, "d" * 64]]
    row = {"article_sha256": "b" * 64, "render_checks": {"granite": {"prefix_tokens": 100}}}
    assert subject.assigned_stratum(row, cuts) == "q1"
    row["article_sha256"] = "c" * 64
    assert subject.assigned_stratum(row, cuts) == "q2"


@pytest.mark.parametrize("split", ["candidate_training_cases", "candidate_validation_cases"])
def test_rejects_changed_stored_stratum(split: str) -> None:
    audit = actual()
    audit[split][0]["granite_prefix_quantile_stratum"] = "q4"
    with pytest.raises(subject.ClarificationError, match="quartile label"):
        subject.derive(audit, binding(AUDIT_PATH))


def test_rejects_wrong_selected_count_without_reselection() -> None:
    audit = actual()
    audit["candidate_training_cases"] = audit["candidate_training_cases"][:-1]
    with pytest.raises(subject.ClarificationError, match="cohort contract"):
        subject.derive(audit, binding(AUDIT_PATH))


def test_reference_output_has_only_definition_keys() -> None:
    audit = actual()
    result = subject.derive(audit, binding(AUDIT_PATH))
    assert all(
        set(value) == {"cut_prefix_token_article_tuples", "reference_order_sha256", "reference_train_cases"}
        for value in result["reference_quartile_definitions"].values()
    )


def test_hash_and_symlink_are_fail_closed(tmp_path: Path) -> None:
    copied = tmp_path / "audit.json"
    copied.write_bytes(AUDIT_PATH.read_bytes())
    with pytest.raises(subject.ClarificationError, match="hash"):
        subject.read_audit(copied, "0" * 64)
    link = tmp_path / "link.json"
    link.symlink_to(copied)
    with pytest.raises(subject.ClarificationError, match="non-symlink"):
        subject.read_audit(link, subject.AUDIT_SHA256)


def test_publish_is_exclusive_and_preserves_existing(tmp_path: Path) -> None:
    output = tmp_path / "quartile-clarification-v1.json"
    subject.publish(output, {"schema": subject.SCHEMA})
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        subject.publish(output, {"schema": "changed"})
    assert output.read_bytes() == original


def test_case_order_digest_covers_train_then_dev() -> None:
    audit = actual()
    result = subject.derive(audit, binding(AUDIT_PATH))
    ids = [row["id"] for row in audit["candidate_training_cases"] + audit["candidate_validation_cases"]]
    assert result["case_ids_sha256"] == subject.canonical(ids)
    changed = copy.deepcopy(audit)
    changed["candidate_validation_cases"][0], changed["candidate_validation_cases"][1] = (
        changed["candidate_validation_cases"][1],
        changed["candidate_validation_cases"][0],
    )
    with pytest.raises(subject.ClarificationError, match="identity order"):
        subject.derive(changed, binding(AUDIT_PATH))
