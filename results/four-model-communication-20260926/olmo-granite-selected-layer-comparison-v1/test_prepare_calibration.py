"""CPU-only tests for deterministic calibration metadata freezing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
SPEC = importlib.util.spec_from_file_location(
    "prepare_calibration", HERE / "prepare_calibration.py"
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


@pytest.fixture(scope="module")
def accepted() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    cases = json.loads(
        (RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json").read_text()
    )
    source = json.loads(
        (
            RESULTS
            / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
        ).read_text()
    )
    physical = json.loads(
        (
            RESULTS
            / "olmo-granite-route-v1/training-admission-retry-v1/training-physical-closure-v1.json"
        ).read_text()
    )
    bindings = {
        "cases": {"sha256": "97720ede"},
        "source_manifest": {"sha256": "bb1b92f9"},
        "training_physical_closure": {"sha256": "27d522d5"},
    }
    return cases, source, physical, bindings


@pytest.fixture(scope="module")
def frozen(
    accepted: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    return subject.build(*accepted)


def replace_selected_case(
    cases: dict[str, Any], case_id: str, **changes: Any
) -> dict[str, Any]:
    value = dict(cases)
    rows = list(cases["training_cases"])
    index = next(i for i, row in enumerate(rows) if row["id"] == case_id)
    rows[index] = {**rows[index], **changes}
    value["training_cases"] = rows
    return value


def replace_source_record(
    source: dict[str, Any], case_id: str, **changes: Any
) -> dict[str, Any]:
    value = dict(source)
    rows = list(source["records"])
    index = next(i for i, row in enumerate(rows) if row["case_id"] == case_id)
    rows[index] = {**rows[index], **changes}
    value["records"] = rows
    return value


def test_actual_accepted_metadata_freezes_exact_balanced_disjoint_split(
    accepted: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    frozen: dict[str, Any],
) -> None:
    assert frozen == subject.build(*accepted)
    assert frozen["counts"] == {
        "total": 128,
        "fit": 32,
        "selection": 32,
        "outer_diagnostic": 64,
        "per_bucket": 64,
    }
    assert len(set(frozen["case_ids"])) == 128
    assert not set(frozen["case_ids"]) & set(accepted[0]["validation_ids"])
    assert all(
        sum(
            row["prefix_bucket"] == bucket
            and row["calibration_split"] == split
            for row in frozen["records"]
        )
        == count
        for bucket in subject.BUCKETS
        for split, count in subject.SPLITS
    )
    assert frozen["source_tensor_values_read"] is False
    assert frozen["model_forward_performed"] is False


def test_default_files_match_all_approved_byte_hash_bindings() -> None:
    approval = json.loads(subject.APPROVAL.read_text())
    prospective = json.loads(subject.PROSPECTIVE.read_text())
    protocol_ref = prospective["local_evidence_bindings"][
        "original_training_protocol"
    ]
    protocol_path = (subject.HERE / protocol_ref["path"]).resolve()
    protocol = json.loads(protocol_path.read_text())
    expected = (
        (subject.APPROVAL, subject.APPROVAL_EXPECTED),
        (subject.PROSPECTIVE, approval["prospective_inputs"]),
        (subject.PLAN, approval["plan"]),
        (protocol_path, protocol_ref),
        (subject.CASES, protocol["data"]),
        (subject.SOURCE, protocol["source_manifest"]),
        (
            subject.PHYSICAL,
            prospective["local_evidence_bindings"][
                "original_training_physical_closure"
            ],
        ),
    )
    for path, reference in expected:
        observed = subject.binding(path)
        assert observed["bytes"] == reference["bytes"]
        assert observed["sha256"] == reference["sha256"]


def test_actual_inventory_rejects_wrong_split_and_same_schema_hash_mutation(
    accepted: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    frozen: dict[str, Any],
) -> None:
    case_id = frozen["case_ids"][0]
    bad_cases = replace_selected_case(accepted[0], case_id, study_split="validation")
    with pytest.raises(ValueError, match="source binding"):
        subject.build(bad_cases, accepted[1], accepted[2], accepted[3])

@pytest.mark.parametrize("mutation", ["width", "tokens", "target_count"])
def test_actual_selected_domain_rejects_geometry_and_target_prefix_drift(
    accepted: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    frozen: dict[str, Any],
    mutation: str,
) -> None:
    case_id = frozen["case_ids"][0]
    source_row = next(x for x in accepted[1]["records"] if x["case_id"] == case_id)
    cases, source = accepted[0], accepted[1]
    if mutation == "width":
        source = replace_source_record(
            source, case_id, shape=[32, source_row["shape"][1], 8191]
        )
    elif mutation == "tokens":
        geometry = {**source_row["source_geometry"], "token_count": 1}
        source = replace_source_record(source, case_id, source_geometry=geometry)
    else:
        case = next(x for x in cases["training_cases"] if x["id"] == case_id)
        checks = dict(case["render_checks"])
        granite = dict(checks["granite"])
        prefix = dict(granite["prefix_ids"])
        prefix["count"] += 1
        granite["prefix_ids"] = prefix
        checks["granite"] = granite
        cases = replace_selected_case(cases, case_id, render_checks=checks)
    with pytest.raises(ValueError, match="source binding"):
        subject.build(cases, source, accepted[2], accepted[3])


def test_actual_stat_identity_replacement_is_rejected(
    accepted: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    frozen: dict[str, Any],
) -> None:
    case_id = frozen["case_ids"][0]
    path = next(
        x["file"]["path"] for x in accepted[1]["records"] if x["case_id"] == case_id
    )
    physical = dict(accepted[2])
    stats = list(physical["source_stat_identities"])
    index = next(i for i, row in enumerate(stats) if row["path"] == path)
    stats[index] = {**stats[index], "inode": stats[index]["inode"] + 1}
    physical["source_stat_identities"] = stats
    with pytest.raises(ValueError, match="source binding"):
        subject.build(accepted[0], accepted[1], physical, accepted[3])


def test_exact_position_and_batch_flat_digest_contract(frozen: dict[str, Any]) -> None:
    assert frozen["response_contract"] == {
        "regular_positions_function": "prepare_audit._positions(target_geometry,128)",
        "zero_based_indices": [7, 23, 39, 55, 71, 87, 103, 119],
        "source_alignment": "alignment_plan(source_geometry,target_geometry)",
        "target_response_aligned": False,
    }
    module_file = subject.__file__
    assert isinstance(module_file, str)
    module_text = Path(module_file).read_text()
    assert "canonical([consumed])" in module_text
    assert "import torch" not in module_text


def test_regular_bound_rejects_symlink_and_same_schema_content_change(
    tmp_path: Path,
) -> None:
    original = tmp_path / "original.json"
    original.write_text('{"schema":"accepted/v1","value":1}\n')
    expected = subject.binding(original)
    link = tmp_path / "link.json"
    link.symlink_to(original)
    with pytest.raises(ValueError, match="regular nonsymlink"):
        subject.read_regular_bound(link, expected)
    original.write_text('{"schema":"accepted/v1","value":2}\n')
    with pytest.raises(ValueError, match="bytes or SHA"):
        subject.read_regular_bound(original, expected)


def test_actual_cases_binding_rejects_same_schema_target_digest_mutation(
    accepted: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    tmp_path: Path,
) -> None:
    actual = RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json"
    changed = dict(accepted[0])
    rows = list(changed["training_cases"])
    row = dict(rows[0])
    checks = dict(row["render_checks"])
    granite = dict(checks["granite"])
    granite["prefix_ids"] = {**granite["prefix_ids"], "sha256": "f" * 64}
    checks["granite"] = granite
    row["render_checks"] = checks
    rows[0] = row
    changed["training_cases"] = rows
    changed_path = tmp_path / "cases-v1.json"
    changed_path.write_text(json.dumps(changed, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="bytes or SHA"):
        subject.read_regular_bound(changed_path, subject.binding(actual))


def test_main_rejects_changed_prospective_inputs_before_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    changed = tmp_path / "prospective-inputs-v1.json"
    value = json.loads(subject.PROSPECTIVE.read_text())
    value["state"] = "CHANGED"
    changed.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    monkeypatch.setattr(subject, "PROSPECTIVE", changed)
    monkeypatch.setattr(sys, "argv", ["prepare_calibration.py"])
    with pytest.raises(ValueError, match="bytes or SHA"):
        subject.main()


def test_main_reads_markdown_plan_and_writes_actual_bound_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "calibration-data-v1.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_calibration.py",
            "--cases",
            str(subject.CASES),
            "--source",
            str(subject.SOURCE),
            "--physical",
            str(subject.PHYSICAL),
            "--output",
            str(output),
        ],
    )
    subject.main()
    payload = json.loads(output.read_text())
    assert payload["schema"] == "olmo-granite-selected-layer-calibration-data/v1"
    assert payload["counts"]["total"] == 128
    assert payload["bindings"]["plan"] == subject.binding(subject.PLAN)
    assert payload["bindings"]["prospective_inputs"] == subject.binding(
        subject.PROSPECTIVE
    )
    assert payload["bindings"]["prospective_approval"] == subject.binding(
        subject.APPROVAL
    )
