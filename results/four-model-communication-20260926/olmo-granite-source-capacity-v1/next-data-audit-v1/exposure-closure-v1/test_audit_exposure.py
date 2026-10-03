from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("exposure_closure", HERE / "audit_exposure.py")
assert SPEC and SPEC.loader
audit_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit_module
SPEC.loader.exec_module(audit_module)


def test_identity_extractor_handles_singular_plural_and_direct_identity_rows() -> None:
    values = {
        "cases": [
            {"article_sha256": "a" * 64},
            {"case_article_sha256": "b" * 64},
            {"donor_article_sha256": "c" * 64},
        ],
        "article_sha256s": ["d" * 64, "not-a-hash"],
        "candidate_article_sha256s": ["e" * 64],
        "unrelated_sha256": "f" * 64,
    }
    assert audit_module.article_identities(values) == {
        character * 64 for character in "abcde"
    }


def test_jsonl_is_streamed_and_invalid_rows_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    path.write_text(
        json.dumps({"article_sha256": "a" * 64})
        + "\n"
        + json.dumps({"article_sha256s": ["b" * 64]})
        + "\n"
    )
    assert audit_module.identities_from_path(path) == {"a" * 64, "b" * 64}
    path.write_text('{"article_sha256":"' + "a" * 64 + '"}\n{')
    with pytest.raises(ValueError, match="invalid JSONL"):
        audit_module.identities_from_path(path)


def _selection(article: str, exposure: Path) -> dict[str, Any]:
    cases = [{"id": f"case-{index}", "article_sha256": f"{index:064x}"} for index in range(64)]
    cases[0]["article_sha256"] = article
    articles = [row["article_sha256"] for row in cases]
    return {
        "schema": "olmo-granite-next-dev-candidate-selection-audit/v1",
        "audit_seed": audit_module.AUDIT_SEED,
        "selection_outcome_blind": True,
        "candidate_cases": cases,
        "candidate_article_sha256s": articles,
        "candidate_case_ids_sha256": audit_module.canonical([row["id"] for row in cases]),
        "candidate_article_list_sha256": audit_module.canonical(articles),
        "exposure_manifest_inputs": [
            {**audit_module.binding(exposure), "article_count": 1}
        ],
        **audit_module.FLAGS,
    }


def test_audit_preserves_frozen_rows_and_detects_plural_only_exposure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    historical = tmp_path / "history.json"
    historical.write_text(json.dumps({"article_sha256s": ["f" * 64]}))
    selection_path = tmp_path / "candidate-selection-audit-v1.json"
    selection = _selection("a" * 64, historical)
    selection_path.write_text(json.dumps(selection))
    monkeypatch.setattr(audit_module, "RESULTS", tmp_path / "empty-results")
    result = audit_module.audit(selection_path)
    assert result["candidate_case_ids"] == [row["id"] for row in selection["candidate_cases"]]
    assert result["candidate_cases_preserved_in_exact_order"] is True
    assert result["selection_reperformed"] is False
    assert result["historical_article_identities"] == 1
    assert result["candidate_historical_overlap_count"] == 0
    selection = _selection("f" * 64, historical)
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="historically exposed"):
        audit_module.audit(selection_path)


def test_changed_bound_history_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    historical = tmp_path / "history.json"
    historical.write_text(json.dumps({"article_sha256": "f" * 64}))
    selection_path = tmp_path / "candidate-selection-audit-v1.json"
    selection = _selection("a" * 64, historical)
    selection_path.write_text(json.dumps(selection))
    historical.write_text(json.dumps({"article_sha256": "e" * 64}))
    monkeypatch.setattr(audit_module, "RESULTS", tmp_path / "empty-results")
    with pytest.raises(ValueError, match="changed after selection"):
        audit_module.audit(selection_path)
