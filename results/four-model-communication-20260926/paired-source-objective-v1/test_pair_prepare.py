from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paired_pair_prepare", HERE / "pair_prepare.py")
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def test_actual_preparation_is_exact_balanced_and_relocatable(tmp_path: Path) -> None:
    output = tmp_path / "prepared.json"
    value = prepare.prepare_pairs(
        geometry_audit_path=prepare.DEFAULT_AUDIT,
        train_cases_path=prepare.DEFAULT_CASES,
        output_path=output,
    )

    assert value["selection"]["case_count"] == 16
    assert value["selection"]["capture_count"] == 32
    assert value["selection"]["case_ids_sha256"] == "c45cd16d5f22f8b84e16779f119d0ce47be6c960b566542f451362229d640ce0"
    assert {pair["category"] for pair in value["pairs"]} == set(prepare.CATEGORIES)
    assert all(
        pair["variants"]["original"]["source_geometry"]["content_shape"]
        == pair["variants"]["counterfactual"]["source_geometry"]["content_shape"]
        for pair in value["pairs"]
    )
    assert prepare.validate_prepared(output) == value
    assert prepare.validate_prepared(output, verify_bindings=False) == value

    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}")
    with pytest.raises(prepare.PreparationError, match="train_cases"):
        prepare.validate_prepared(
            output,
            verify_bindings=False,
            binding_overrides={"train_cases": wrong},
        )


def test_preparation_rejects_mutated_audit_and_existing_output(tmp_path: Path) -> None:
    audit = json.loads(prepare.DEFAULT_AUDIT.read_text())
    audit["selected_case_ids"] = list(reversed(audit["selected_case_ids"]))
    mutated = tmp_path / "audit.json"
    mutated.write_text(json.dumps(audit))
    with pytest.raises(prepare.PreparationError, match="internal hash"):
        prepare.prepare_pairs(
            geometry_audit_path=mutated,
            train_cases_path=prepare.DEFAULT_CASES,
            output_path=tmp_path / "unused.json",
        )

    existing = tmp_path / "existing.json"
    existing.write_text("preserve")
    with pytest.raises(prepare.PreparationError, match="overwrite"):
        prepare.prepare_pairs(
            geometry_audit_path=prepare.DEFAULT_AUDIT,
            train_cases_path=prepare.DEFAULT_CASES,
            output_path=existing,
        )
    assert existing.read_text() == "preserve"

