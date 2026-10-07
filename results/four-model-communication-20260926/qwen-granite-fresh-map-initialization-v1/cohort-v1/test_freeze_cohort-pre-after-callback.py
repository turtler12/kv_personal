from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import stat
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "freeze_cohort.py"
BASE_TESTS = (
    HERE.parents[1]
    / "qwen-granite-cache-supervision-v1/cohort-v1/test_select_frozen_cohort.py"
)


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_audit(
    freezer: Any, inventory: dict[str, Any]
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    inputs = [
        {
            "path": "/metadata.json",
            "bytes": 1,
            "sha256": "a" * 64,
            "parse_status": "parsed",
        }
    ]
    exposure = (set(), set(), inputs, [])
    audit = {
        "schema": "qwen-granite-fresh-map-initialization-availability-audit/v1",
        "inventory": inventory,
        "counts": {"approximately-256": {}, "approximately-512": {}},
        "feasibility": {
            "globally_article_disjoint_assignment_exists": True,
            "required_cases": 64,
            "required_per_bucket": 32,
            "required_per_bucket_quartile": 8,
            "selection_performed": False,
        },
        "exposure_closure": {
            "article_count": 0,
            "case_count": 0,
            "inputs": inputs,
            "inputs_sha256": freezer.canonical(inputs),
            "future_selector_requires_exact_current_closure": True,
            "outcome_fields_used": False,
        },
        "selection_performed": False,
        **freezer.FLAGS,
    }
    return audit, exposure


def test_new_audit_acceptance_binds_dynamic_row_count() -> None:
    freezer = load(DRIVER, "fresh_map_freezer_acceptance")
    fixtures = load(BASE_TESTS, "fresh_map_freezer_acceptance_fixtures")
    audit, _ = synthetic_audit(freezer, fixtures.inventory())
    binding = {"path": "/audit.json", "bytes": 1, "sha256": "0" * 64}
    acceptance = {
        "schema": "qwen-granite-fresh-map-initialization-availability-independent-acceptance/v1",
        "verdict": "ACCEPT_SUFFICIENT_OUTCOME_BLIND_AVAILABILITY",
        "approved": True,
        "audit": binding,
        "eligible_rows": len(audit["inventory"]["eligible_candidates"]),
        "counts": audit["counts"],
        "feasibility": audit["feasibility"],
        "exposed_article_count": 0,
        "exposed_case_count": 0,
        "exposure_inputs_sha256": audit["exposure_closure"]["inputs_sha256"],
        "selection_performed": False,
        **freezer.FLAGS,
    }
    freezer.validate_audit_acceptance(audit, acceptance, audit_binding=binding)
    acceptance["eligible_rows"] -= 1
    with pytest.raises(freezer.FreezeError, match="acceptance changed"):
        freezer.validate_audit_acceptance(audit, acceptance, audit_binding=binding)


def test_existing_finalizer_preserves_dev64_donors_audit_rows_and_storage() -> None:
    freezer = load(DRIVER, "fresh_map_freezer_finalize")
    fixtures = load(BASE_TESTS, "fresh_map_freezer_finalize_fixtures")
    selector, base, fixed = freezer.load_pure_dependencies()
    inventory = fixtures.inventory()
    for row in inventory["eligible_candidates"]:
        row["render_checks"]["qwen3"] = dict(row["render_checks"]["granite"])
    inventory = fixtures.rehash(inventory["eligible_candidates"])
    audit, exposure = synthetic_audit(freezer, inventory)
    names = {
        "audit",
        "audit_acceptance",
        "contract_review",
        "auditor_review",
        "selector_review",
        "freezer_review",
        "freezer",
        "freezer_tests",
    }
    bindings = {
        **fixed,
        **{
            name: {"path": f"/{name}", "bytes": 1, "sha256": "0" * 64} for name in names
        },
    }
    payload = freezer.finalize(
        {
            "audit": audit,
            "exposure": exposure,
            "selector": selector,
            "base_freezer": base,
            "bindings": bindings,
        }
    )
    assert payload["schema"] == "qwen-granite-fresh-map-initialization-cases/v1"
    assert len(payload["validation_ids"]) == 64
    assert len(payload["wrong_source_evidence"]) == 64
    assert payload["storage_projection"]["source_capture_files"] == 64
    assert payload["storage_projection"]["training_source_capture_files"] == 0


def test_exposure_drift_stops_before_selection() -> None:
    freezer = load(DRIVER, "fresh_map_freezer_exposure")
    fixtures = load(BASE_TESTS, "fresh_map_freezer_exposure_fixtures")
    audit, exposure = synthetic_audit(freezer, fixtures.inventory())
    changed = (set(), {"new-case"}, exposure[2], [])
    with pytest.raises(freezer.FreezeError, match="exposure closure"):
        freezer.validate_current_exposure(audit, changed)


def test_exclusive_publication_preserves_competitor(
    tmp_path: Path, monkeypatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_publish")
    output = tmp_path / "cases.json"

    def competing_link(_source: Any, destination: Any) -> None:
        Path(destination).write_text("competitor\n")
        raise FileExistsError(destination)

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(FileExistsError):
        freezer.publish_exclusive(output, {"schema": "test/v1"})
    assert output.read_text() == "competitor\n"


def test_publication_cleans_owned_link_on_directory_fsync_failure(
    tmp_path: Path, monkeypatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_fsync")
    output = tmp_path / "cases.json"
    original_fsync = os.fsync

    def failing_fsync(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError("directory fsync failed")
        original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="directory fsync failed"):
        freezer.publish_exclusive(output, {"schema": "test/v1"})
    assert not output.exists()


def test_claim_is_exclusive_and_durable(tmp_path: Path) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_claim")
    claim = tmp_path / "data/claim.json"
    output = tmp_path / "data/cases.json"
    failure = tmp_path / "data/failure.json"
    freezer.acquire_claim(claim, output=output, failure=failure)
    assert claim.exists()
    with pytest.raises(freezer.FreezeError, match="claim already exists"):
        freezer.acquire_claim(claim, output=output, failure=failure)
