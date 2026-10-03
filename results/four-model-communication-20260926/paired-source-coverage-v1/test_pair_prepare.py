from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("coverage_pair_prepare", HERE / "pair_prepare.py")
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def _prepare(tmp_path: Path) -> tuple[dict, Path, Path, Path]:
    output = tmp_path / "prepared.json"
    selection = tmp_path / "selection.json"
    schedules = tmp_path / "schedules.json"
    value = prepare.prepare_pairs(
        geometry_audit_path=prepare.DEFAULT_AUDIT,
        train_cases_path=prepare.DEFAULT_CASES,
        output_path=output,
        selection_output_path=selection,
        schedules_output_path=schedules,
    )
    return value, output, selection, schedules


def test_actual_preparation_binds_all_eligible_cases_and_matched_schedules(tmp_path: Path) -> None:
    value, output, selection_path, schedules_path = _prepare(tmp_path)
    selection = value["selection"]
    schedules = value["schedules"]
    assert value["schema"] == prepare.SCHEMA
    assert selection["broad_case_count"] == 29
    assert selection["repetition_case_count"] == 16
    assert set(selection["repetition_case_ids"]) < set(selection["broad_case_ids"])
    assert selection["category_counts"]["broad"] == prepare.EXPECTED_CATEGORY_COUNTS
    assert len(value["pairs"]) == 29
    assert len(schedules["broad"]) == len(schedules["repetition"]) == 116
    categories = {pair["case_id"]: pair["category"] for pair in value["pairs"]}
    assert all(categories[left] == categories[right] for left, right in zip(
        schedules["broad"], schedules["repetition"], strict=True
    ))
    assert Counter(categories[item] for item in schedules["broad"]) == Counter(
        prepare.EXPECTED_SCHEDULE_CATEGORY_COUNTS
    )
    repetitions = Counter(schedules["repetition"])
    assert sorted(repetitions.values()) == [4] * 4 + [7] * 8 + [11] * 4
    assert value["resource_bounds"]["raw_source_content_bytes"] == 8_977_121_280
    assert prepare.validate_prepared(output) == value
    assert json.loads(selection_path.read_text())["broad_case_ids"] == selection["broad_case_ids"]
    assert json.loads(schedules_path.read_text())["broad"] == schedules["broad"]


def test_preparation_rejects_stale_audit_schedule_drift_and_any_existing_output(tmp_path: Path) -> None:
    audit = json.loads(prepare.DEFAULT_AUDIT.read_text())
    audit["candidates"][0]["eligible"] = False
    mutated = tmp_path / "audit.json"
    mutated.write_text(json.dumps(audit))
    with pytest.raises(prepare.PreparationError, match="geometry-audit file changed"):
        prepare.prepare_pairs(
            geometry_audit_path=mutated,
            train_cases_path=prepare.DEFAULT_CASES,
            output_path=tmp_path / "unused.json",
            selection_output_path=tmp_path / "unused-selection.json",
            schedules_output_path=tmp_path / "unused-schedules.json",
        )

    value, output, selection, schedules = _prepare(tmp_path / "valid")
    changed = json.loads(output.read_text())
    changed["schedules"]["repetition"][0] = changed["selection"]["repetition_case_ids"][1]
    body = {key: item for key, item in changed.items() if key != "prepared_sha256"}
    changed["prepared_sha256"] = prepare.canonical_sha256(body)
    drift = tmp_path / "drift.json"
    drift.write_text(json.dumps(changed))
    with pytest.raises(prepare.PreparationError, match="schedules changed"):
        prepare.validate_prepared(drift, verify_bindings=False)

    untouched = tmp_path / "existing-selection.json"
    untouched.write_text("preserve")
    with pytest.raises(prepare.PreparationError, match="overwrite"):
        prepare.prepare_pairs(
            geometry_audit_path=prepare.DEFAULT_AUDIT,
            train_cases_path=prepare.DEFAULT_CASES,
            output_path=tmp_path / "new-prepared.json",
            selection_output_path=untouched,
            schedules_output_path=tmp_path / "new-schedules.json",
        )
    assert untouched.read_text() == "preserve"
    assert not (tmp_path / "new-prepared.json").exists()
    assert value and selection.exists() and schedules.exists()
