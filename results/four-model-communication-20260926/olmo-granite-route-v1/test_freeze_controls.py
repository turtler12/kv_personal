import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("route_control_freeze", ROOT / "freeze_controls.py")
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def cases() -> list[dict]:
    return json.loads((ROOT / "data-v1/cases-v1.json").read_text())["validation_cases"]


def test_actual_cohort_forms_deterministic_derangement_within_buckets() -> None:
    rows = cases()
    result = MODULE.permutation(rows)
    assert result == MODULE.permutation(copy.deepcopy(rows))
    assert [r["case_id"] for r in result] == [r["id"] for r in rows]
    assert {r["donor_id"] for r in result} == {r["id"] for r in rows}
    indexed = {r["id"]: r for r in rows}
    for row in result:
        assert row["case_id"] != row["donor_id"]
        assert indexed[row["donor_id"]]["prefix_bucket"] == row["prefix_bucket"]
        assert row["case_article_sha256"] != row["donor_article_sha256"]


def test_duplicate_case_is_rejected() -> None:
    rows = cases()
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="unique"):
        MODULE.permutation(rows)


def test_same_article_donor_is_rejected() -> None:
    rows = cases()
    rows[1]["article_sha256"] = rows[0]["article_sha256"]
    with pytest.raises(ValueError, match="different article"):
        MODULE.permutation(rows)
