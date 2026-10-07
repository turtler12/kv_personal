from __future__ import annotations

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "freeze_cohort.py"
HARNESS = HERE / "prepare_freeze_prerequisites.py"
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
        "dependency_receipt": {
            "current_runtime_dependency_closure": {"runtime": "fixed"}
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


def test_owned_rollback_restores_competitor_swapped_at_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_rollback_race")
    output = tmp_path / "cases.json"
    output.write_text("owned\n")
    owned = freezer._identity(output.lstat())
    displaced_owned = tmp_path / "owned-displaced.json"
    original_rename = freezer._rename_noreplace
    raced = False

    def racing_rename(source: Path, destination: Path) -> None:
        nonlocal raced
        if source == output and not raced:
            raced = True
            source.rename(displaced_owned)
            source.write_text("competitor\n")
        original_rename(source, destination)

    monkeypatch.setattr(freezer, "_rename_noreplace", racing_rename)
    with pytest.raises(
        freezer.FreezeError, match="refusing to remove raced replacement"
    ):
        freezer.rollback_owned_file(output, owned)
    assert output.read_text() == "competitor\n"
    assert displaced_owned.read_text() == "owned\n"


def test_claim_is_exclusive_and_durable(tmp_path: Path) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_claim")
    claim = tmp_path / "data/claim.json"
    output = tmp_path / "data/cases.json"
    failure = tmp_path / "data/failure.json"
    freezer.acquire_claim(claim, output=output, failure=failure)
    assert claim.exists()
    with pytest.raises(freezer.FreezeError, match="claim already exists"):
        freezer.acquire_claim(claim, output=output, failure=failure)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _file_review(
    freezer: Any,
    *,
    schema: str,
    verdict: str,
    files: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": schema,
        "verdict": verdict,
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": files,
        **freezer.FLAGS,
    }


def test_prerequisite_harness_validates_receipts_and_actual_closures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_prerequisites")
    harness = load(HARNESS, "fresh_map_freezer_prerequisite_harness")
    fixtures = load(BASE_TESTS, "fresh_map_freezer_prerequisite_fixtures")
    audit, exposure = synthetic_audit(freezer, fixtures.inventory())
    dependency = {"runtime": "fixed"}

    fixed_bindings = {
        name: {"path": f"/fixed/{name}", "bytes": 1, "sha256": "a" * 64}
        for name in freezer.FIXED
    }
    proposal_review = {
        "schema": "fresh-map-initialization-proposal-independent-review/v1",
        "verdict": "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL",
        "approved": True,
        "proposal": fixed_bindings["proposal"],
        "gpu_launched": False,
        "payload_created": False,
    }
    contract = {
        "schema": "qwen-granite-fresh-map-initialization-prospective-selection-contract/v1",
        "proposal": fixed_bindings["proposal"],
        "proposal_review": fixed_bindings["proposal_review"],
        "selection_performed": False,
        "data_selected": False,
        **freezer.FLAGS,
    }
    seeds = {
        "schema": "qwen-granite-fresh-map-initialization-prospective-selection-seeds/v1",
        "selection_performed": False,
        **freezer.FLAGS,
    }
    fixed_raws = {
        **{name: b"source" for name in freezer.FIXED},
        "proposal_review": json.dumps(proposal_review).encode(),
        "contract": json.dumps(contract).encode(),
        "seeds": json.dumps(seeds).encode(),
    }
    monkeypatch.setattr(
        freezer,
        "snapshot_fixed",
        lambda: (fixed_raws, fixed_bindings, {}),
    )

    paths = {
        name: tmp_path / f"{name}.json"
        for name in (
            "audit",
            "audit_acceptance",
            "contract_review",
            "auditor_review",
            "selector_review",
            "freezer_review",
        )
    }
    paths.update(
        {
            "freezer": tmp_path / "freeze_cohort.py",
            "freezer_tests": tmp_path / "test_freeze_cohort.py",
            "prerequisite_harness": tmp_path / "prepare_freeze_prerequisites.py",
        }
    )
    for name in ("freezer", "freezer_tests", "prerequisite_harness"):
        paths[name].write_text(name + "\n")
    _write(paths["audit"], audit)
    audit_binding = freezer.read_regular(paths["audit"])[1]
    acceptance = {
        "schema": "qwen-granite-fresh-map-initialization-availability-independent-acceptance/v1",
        "verdict": "ACCEPT_SUFFICIENT_OUTCOME_BLIND_AVAILABILITY",
        "approved": True,
        "audit": audit_binding,
        "eligible_rows": len(audit["inventory"]["eligible_candidates"]),
        "counts": audit["counts"],
        "feasibility": audit["feasibility"],
        "exposed_article_count": 0,
        "exposed_case_count": 0,
        "exposure_inputs_sha256": audit["exposure_closure"]["inputs_sha256"],
        "selection_performed": False,
        **freezer.FLAGS,
    }
    _write(paths["audit_acceptance"], acceptance)
    acceptance_binding = freezer.read_regular(paths["audit_acceptance"])[1]
    _write(
        paths["contract_review"],
        {
            "schema": harness.CONTRACT_REVIEW_SCHEMA,
            "verdict": harness.CONTRACT_REVIEW_VERDICT,
            "approved": True,
            "reviewed_by": "/root/local_probe_review",
            "contract": fixed_bindings["contract"],
            "seeds": fixed_bindings["seeds"],
            "selection_performed": False,
            **freezer.FLAGS,
        },
    )
    _write(
        paths["auditor_review"],
        _file_review(
            freezer,
            schema="qwen-granite-fresh-map-initialization-audit-code-review/v1",
            verdict="APPROVE_ONE_CPU_OUTCOME_BLIND_AVAILABILITY_AUDIT",
            files={
                "prepare_availability.py": fixed_bindings["auditor"],
                "test_prepare_availability.py": fixed_bindings["auditor_tests"],
            },
        ),
    )
    _write(
        paths["selector_review"],
        _file_review(
            freezer,
            schema=harness.SELECTOR_REVIEW_SCHEMA,
            verdict=harness.SELECTOR_REVIEW_VERDICT,
            files={
                "select_frozen_cohort.py": fixed_bindings["selector"],
                "test_select_frozen_cohort.py": fixed_bindings["selector_tests"],
            },
        ),
    )
    freezer_files = {
        "freeze_cohort.py": freezer.read_regular(paths["freezer"])[1],
        "test_freeze_cohort.py": freezer.read_regular(paths["freezer_tests"])[1],
        "prepare_freeze_prerequisites.py": freezer.read_regular(
            paths["prerequisite_harness"]
        )[1],
    }
    _write(
        paths["freezer_review"],
        _file_review(
            freezer,
            schema=harness.FREEZER_REVIEW_SCHEMA,
            verdict=harness.FREEZER_REVIEW_VERDICT,
            files=freezer_files,
        ),
    )

    class Selector:
        @staticmethod
        def validate_inventory(_inventory: Any) -> None:
            return None

    monkeypatch.setattr(
        freezer,
        "_compile",
        lambda _path, _raw, name: Selector() if "selector" in name else object(),
    )
    calls: list[str] = []
    current_exposure = (
        exposure[0],
        exposure[1],
        exposure[2],
        [
            {**audit_binding, "parse_status": "audit_only_not_exposure"},
            {**acceptance_binding, "parse_status": "audit_only_not_exposure"},
        ],
    )

    def exposure_scan() -> tuple[Any, ...]:
        calls.append("exposure")
        return current_exposure

    def dependency_scan() -> dict[str, str]:
        calls.append("dependency")
        return dependency

    validated = harness.prepare(
        freezer,
        exposure_scan=exposure_scan,
        dependency_scan=dependency_scan,
        paths=paths,
    )
    assert calls == ["exposure", "dependency"]
    assert validated["prerequisite_validation_schema"] == harness.PREREQUISITE_SCHEMA
    assert validated["exposure"] == current_exposure
    assert validated["dependency_before"] == dependency

    contract_review = json.loads(paths["contract_review"].read_text())
    contract_review["contract"] = {**fixed_bindings["contract"], "sha256": "0" * 64}
    _write(paths["contract_review"], contract_review)
    with pytest.raises(freezer.FreezeError, match="contract review"):
        harness.prepare(
            freezer,
            exposure_scan=exposure_scan,
            dependency_scan=dependency_scan,
            paths=paths,
        )


def test_after_callbacks_run_only_after_selection_and_reject_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_after_callbacks")
    audit, exposure = synthetic_audit(freezer, {"eligible_candidates": []})
    events: list[str] = []
    monkeypatch.setattr(
        freezer, "acquire_claim", lambda *_args, **_kwargs: events.append("claim")
    )
    monkeypatch.setattr(
        freezer,
        "finalize",
        lambda _validated: events.append("selection") or {"schema": "selected/v1"},
    )
    monkeypatch.setattr(
        freezer,
        "publish_exclusive",
        lambda path, _value: events.append(
            "failure" if "failure" in path.name else "output"
        ),
    )
    validated = {
        "prerequisite_validation_schema": (
            "qwen-granite-fresh-map-initialization-cohort-prerequisites/v1"
        ),
        "audit": audit,
        "exposure": exposure,
        "dependency_before": {"runtime": "fixed"},
        "fixed_identities": {},
        "fixed_bindings": {},
    }

    def exposure_after() -> tuple[Any, ...]:
        events.append("exposure-after")
        return (set(), {"new-case"}, exposure[2], [])

    def dependency_after() -> dict[str, str]:
        events.append("dependency-after")
        return {"runtime": "fixed"}

    with pytest.raises(freezer.FreezeError, match="exposure closure changed"):
        freezer.freeze_once(
            validated,
            exposure_after=exposure_after,
            dependency_after=dependency_after,
            output=tmp_path / "output.json",
            failure=tmp_path / "failure.json",
            claim=tmp_path / "claim.json",
        )
    assert events == ["claim", "selection", "exposure-after", "failure"]


def test_precomputed_after_values_stop_before_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_precomputed_after")
    events: list[str] = []
    monkeypatch.setattr(freezer, "acquire_claim", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        freezer, "finalize", lambda _validated: events.append("selection")
    )
    monkeypatch.setattr(
        freezer,
        "publish_exclusive",
        lambda path, _value: events.append(
            "failure" if "failure" in path.name else "output"
        ),
    )
    with pytest.raises(freezer.FreezeError, match="callbacks required"):
        freezer.freeze_once(
            {},
            exposure_after=(set(), set(), [], []),  # type: ignore[arg-type]
            dependency_after={},  # type: ignore[arg-type]
            output=tmp_path / "output.json",
            failure=tmp_path / "failure.json",
            claim=tmp_path / "claim.json",
        )
    assert events == ["failure"]


def test_dependency_callback_runs_after_selection_and_rejects_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_dependency_callback")
    audit, exposure = synthetic_audit(freezer, {"eligible_candidates": []})
    events: list[str] = []
    monkeypatch.setattr(freezer, "acquire_claim", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        freezer,
        "finalize",
        lambda _validated: events.append("selection") or {"schema": "selected/v1"},
    )
    monkeypatch.setattr(
        freezer,
        "publish_exclusive",
        lambda path, _value: events.append(
            "failure" if "failure" in path.name else "output"
        ),
    )
    validated = {
        "prerequisite_validation_schema": (
            "qwen-granite-fresh-map-initialization-cohort-prerequisites/v1"
        ),
        "audit": audit,
        "exposure": exposure,
        "dependency_before": {"runtime": "fixed"},
        "fixed_identities": {},
        "fixed_bindings": {},
    }

    def exposure_after() -> tuple[Any, ...]:
        events.append("exposure-after")
        return exposure

    def dependency_after() -> dict[str, str]:
        events.append("dependency-after")
        return {"runtime": "changed"}

    with pytest.raises(freezer.FreezeError, match="dependency closure changed"):
        freezer.freeze_once(
            validated,
            exposure_after=exposure_after,
            dependency_after=dependency_after,
            output=tmp_path / "output.json",
            failure=tmp_path / "failure.json",
            claim=tmp_path / "claim.json",
        )
    assert events == [
        "selection",
        "exposure-after",
        "dependency-after",
        "failure",
    ]


def test_actual_harness_routes_fresh_callbacks_to_one_shot_freezer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freezer = load(DRIVER, "fresh_map_freezer_actual_harness")
    harness = load(HARNESS, "fresh_map_freezer_actual_harness_module")

    observed: dict[str, Any] = {}
    reviewed_freezer = object()

    class ReviewedHarness:
        @staticmethod
        def _run_actual_with_reviewed(_freezer: Any, **kwargs: Any) -> dict[str, Any]:
            assert _freezer is reviewed_freezer
            observed.update(kwargs)
            return {"schema": "selected/v1"}

    monkeypatch.setattr(
        harness,
        "load_reviewed_modules",
        lambda: (reviewed_freezer, ReviewedHarness),
    )

    def rejected_imported_path(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("already-imported harness executed")

    monkeypatch.setattr(harness, "_run_actual_with_reviewed", rejected_imported_path)
    output, failure, claim = (
        tmp_path / "output.json",
        tmp_path / "failure.json",
        tmp_path / "claim.json",
    )
    assert harness.run_actual(freezer, output=output, failure=failure, claim=claim) == {
        "schema": "selected/v1"
    }
    assert observed == {
        "output": output,
        "failure": failure,
        "claim": claim,
    }


def test_actual_loader_compiles_exact_reviewed_cached_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = load(HARNESS, "fresh_map_freezer_reviewed_loader")
    sources = {
        "freeze_cohort.py": b"MARKER = 'reviewed-freezer'\n",
        "test_freeze_cohort.py": b"MARKER = 'reviewed-tests'\n",
        "prepare_freeze_prerequisites.py": b"MARKER = 'reviewed-harness'\n",
    }
    bindings: dict[str, dict[str, Any]] = {}
    for name, raw in sources.items():
        path = tmp_path / name
        path.write_bytes(raw)
        bindings[name] = {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    review = {
        "schema": harness.FREEZER_REVIEW_SCHEMA,
        "verdict": harness.FREEZER_REVIEW_VERDICT,
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "files": bindings,
        **{key: False for key in harness.BOOTSTRAP_FLAGS},
    }
    (tmp_path / "freezer-code-review-v1.json").write_text(
        json.dumps(review, sort_keys=True) + "\n"
    )
    monkeypatch.setattr(harness, "HERE", tmp_path)
    reviewed_freezer, reviewed_harness = harness.load_reviewed_modules()
    assert reviewed_freezer.MARKER == "reviewed-freezer"
    assert reviewed_harness.MARKER == "reviewed-harness"
