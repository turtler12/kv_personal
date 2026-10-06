from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_freezer():
    return load(
        ROOT / "freeze_data.py",
        "qwen_coverage_960_selected_row_reservation_freezer_tested",
    )


def load_preparer():
    return load(
        ROOT / "prepare_data.py",
        "qwen_coverage_960_selected_row_reservation_preparer_for_freezer",
    )


def load_preparer_tests():
    return load(
        ROOT / "test_prepare_data.py",
        "qwen_coverage_960_selected_row_reservation_preparer_tests_for_freezer",
    )


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True))


def accepted_fixture(tmp_path: Path, freezer: Any) -> dict[str, Path]:
    preparer = load_preparer()
    preparer_tests = load_preparer_tests()
    audit = preparer_tests.minimal_payload(preparer)
    for row in audit["candidate_training_cases"]:
        row["split"] = "train"
    for row in audit["candidate_validation_cases"]:
        row["split"] = "dev"
    h_prerequisite = {
        "acceptance": {"path": "h-acceptance.json", "bytes": 1, "sha256": "1" * 64},
        "candidate": {"path": "h-candidate.json", "bytes": 2, "sha256": "2" * 64},
    }
    predecessor = ROOT.parent / "qwen-granite-coverage-1920-v1"
    retry_lineage = {
        "predecessor_preparer": freezer.binding(predecessor / "prepare_data_reservation_retry.py"),
        "predecessor_tests": freezer.binding(predecessor / "test_prepare_data_reservation_retry.py"),
        "predecessor_review": freezer.binding(predecessor / "data-preparer-reservation-retry-review-v1.json"),
        "predecessor_failure": freezer.binding(predecessor / "data-availability-reservation-retry-failure-v1.json"),
        "original_failure": freezer.binding(predecessor / "data-availability-failure-v1.json"),
        "repair_note": freezer.binding(predecessor / "SELECTION-RESERVATION-REPAIR.md"),
    }
    availability = {
        "schema": "qwen-granite-coverage-960-candidate-pool-availability/v1",
        "selection_seed": freezer.SELECTION_SEED,
        "continuation_chars": 2500,
        "observed": {
            "dev": {"1200": 4126, "2400": 3940},
            "train": {"1200": 19436, "2400": 18604},
        },
        "dev_candidate_count_by_prefix_chars": {"1200": 3900, "2400": 3900},
        "train_candidate_count_by_prefix_chars": {"1200": 19436, "2400": 18604},
        "selection_performed": False,
        **freezer.FLAGS,
    }
    for row in [*audit["candidate_training_cases"], *audit["candidate_validation_cases"]]:
        row["render_checks"]["granite"] = {
            "prefix_tokens": int(row["granite_prefix_quantile_stratum"][1:]) * 10
        }
    audit.update({
        "granite_prefix_quartile_matching": {
            bucket: {
                "cut_prefix_token_article_tuples": [[15, "a" * 64], [25, "b" * 64], [35, "c" * 64]],
                "reference_order_sha256": "d" * 64,
                "reference_train_cases": 64,
                "added_train_per_stratum": 240,
                "total_train_per_stratum": 256,
            } for bucket in preparer.BUCKETS
        },
        "candidate_training_count": freezer.TRAIN_CASES,
        "candidate_validation_count": freezer.DEV_CASES,
        "h_fresh_dev_prerequisite": h_prerequisite,
        "training_candidate_availability": {
            "candidate_count_by_prefix_chars": {"1200": 19436, "2400": 18604},
            "observed_unique_train_articles_by_prefix_chars": {
                "1200": 19436,
                "2400": 18604,
            },
            "predecessor_algorithm_reused": True,
            "selection_algorithm_changed": False,
            "fixed_per_stratum_changed_from_predecessor": True,
            "previous_per_stratum": 240,
            "required_per_stratum": 120,
            "scientific_selection_criteria_changed": True,
            "candidate_reservation_semantics": "reserve_selected_rows_only_after_balanced_bucket_pass",
        },
        "selected_row_reservation_lineage": retry_lineage,
    })
    audit["training_candidate_ids"] = [row["id"] for row in audit["candidate_training_cases"]]
    audit["dev_candidate_ids"] = [row["id"] for row in audit["candidate_validation_cases"]]
    audit["payload_sha256"] = preparer.canonical(
        {key: value for key, value in audit.items() if key != "payload_sha256"}
    )
    audit_path = tmp_path / "candidate-selection-audit-v1.json"
    registry_path = tmp_path / "exclusion-registry-v1.json"
    dependencies_path = tmp_path / "dependency-bindings-v1.json"
    preparer_review_path = tmp_path / "data-preparer-review-v1.json"
    acceptance_path = tmp_path / "data-audit-independent-acceptance-v1.json"
    write(audit_path, audit)
    clarifier = load(ROOT / "clarify_quartiles.py", "fixture_quartile_clarifier")
    clarification_path = tmp_path / "quartile-clarification-v1.json"
    write(clarification_path, clarifier.derive(audit, freezer.binding(audit_path)))
    excluded = ["f" * 64]
    registry = {
        "schema": "qwen-granite-coverage-960-exclusion-registry/v1",
        "selection_seed": freezer.SELECTION_SEED,
        "article_sha256s": excluded,
        "article_count": 1,
        "article_sha256s_digest": freezer.canonical(excluded),
        "identity_input_files": [{"path": "historical.json", "bytes": 1, "sha256": "e" * 64}],
        "identity_input_file_count": 1,
        **freezer.FLAGS,
    }
    write(registry_path, registry)
    plan = freezer.binding(ROOT / "PLAN.md")
    inputs = freezer.binding(ROOT / "prospective-inputs-v1.json")
    plan_review_path = ROOT / "prospective-plan-review-v1.json"
    plan_review = freezer.binding(plan_review_path)
    failure_initial = {"path": "initial-failure.json", "bytes": 3, "sha256": "3" * 64}
    failure_exact = {"path": "exact-failure.json", "bytes": 4, "sha256": "4" * 64}
    dependency_rows = {"coverage_prepare": {"bytes": 1, "sha256": "a" * 64}}
    tokenizers = {alias: {} for alias in ("granite", "olmo2", "phi3", "qwen3")}
    parquet_files = [
        {"bytes": 1, "sha256": "b" * 64},
        {"bytes": 1, "sha256": "c" * 64},
    ]
    dependencies = {
        "schema": "qwen-granite-coverage-960-data-audit-dependencies/v1",
        "selection_seed": freezer.SELECTION_SEED,
        "runtime_seed": freezer.RUNTIME_SEED,
        "prospective_bindings": {
            "plan": plan,
            "prospective_inputs": inputs,
            "prospective_review": plan_review,
            "accepted_initial_availability_failure": failure_initial,
            "accepted_exact_pool_availability_failure": failure_exact,
        },
        "h_fresh_dev_prerequisite": h_prerequisite,
        "selected_row_reservation_lineage": retry_lineage,
        "preparer_review": {"bytes": 5, "sha256": "5" * 64},
        "candidate_pool_availability": availability,
        "dependencies": dependency_rows,
        "tokenizers": tokenizers,
        "parquet_files": parquet_files,
        "exclusion_registry_input_count": 1,
        **freezer.FLAGS,
    }
    write(dependencies_path, dependencies)
    review = {
        "schema": "qwen-granite-coverage-960-data-preparer-review/v1",
        "verdict": "APPROVE_METADATA_ONLY_COVERAGE_960_PREPARER",
        "approved": True,
        "preparer": freezer.binding(ROOT / "prepare_data.py"),
        "tests": freezer.binding(ROOT / "test_prepare_data.py"),
        "plan": plan,
        "prospective_inputs": inputs,
        "prospective_plan_review": plan_review,
        "h_fresh_dev_acceptance": h_prerequisite["acceptance"],
        "h_fresh_dev_candidate": h_prerequisite["candidate"],
        "initial_availability_failure": failure_initial,
        "exact_pool_availability_failure": failure_exact,
        "dependencies": dependency_rows,
        "tokenizers": tokenizers,
        "parquet_files": parquet_files,
        "candidate_pool_availability": availability,
        **retry_lineage,
        **freezer.FLAGS,
    }
    write(preparer_review_path, review)
    dependencies["preparer_review"] = freezer.binding(preparer_review_path)
    write(dependencies_path, dependencies)
    acceptance = {
        "schema": "qwen-granite-coverage-960-data-audit-independent-acceptance/v1",
        "verdict": "ACCEPT_FRESH_BALANCED_960_TRAIN_64_DEV",
        "approved": True,
        "candidate_historical_overlap_count": 0,
        "selection_outcome_blind": True,
        "model_forward_performed": False,
        "tensor_values_read": False,
        "gpu_used": False,
        "network_used": False,
        "data_audit": freezer.binding(audit_path),
        "quartile_clarification": freezer.binding(clarification_path),
        "exclusion_registry": freezer.binding(registry_path),
        "dependency_bindings": freezer.binding(dependencies_path),
        "preparer_review": freezer.binding(preparer_review_path),
        "selected_row_reservation_lineage": retry_lineage,
        **freezer.FLAGS,
    }
    write(acceptance_path, acceptance)
    return {
        "audit_path": audit_path,
        "registry_path": registry_path,
        "dependencies_path": dependencies_path,
        "preparer_review_path": preparer_review_path,
        "audit_acceptance_path": acceptance_path,
        "quartile_clarification_path": clarification_path,
    }


def call_build(freezer: Any, paths: dict[str, Path]):
    return freezer.build(**paths)


def test_build_freezes_exact_reviewed_rows_and_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freezer = load_freezer()
    monkeypatch.setattr(freezer, "PREPARER_SHA256", freezer.binding(ROOT / "prepare_data.py")["sha256"])
    monkeypatch.setattr(freezer, "PREPARER_TEST_SHA256", freezer.binding(ROOT / "test_prepare_data.py")["sha256"])
    paths = accepted_fixture(tmp_path, freezer)
    data, construction, exclusions, readiness = call_build(freezer, paths)
    audit = json.loads(paths["audit_path"].read_text())
    assert data["training_cases"] == audit["candidate_training_cases"]
    assert data["validation_cases"] == audit["candidate_validation_cases"]
    assert data["training_order"] == audit["training_order"]
    assert data["wrong_source_ids"] == audit["wrong_source_ids"]
    assert len(data["operative_training_ids"]) == 960
    assert construction["selection_reperformed"] is False
    assert exclusions["candidate_overlap_count"] == 0
    assert readiness["cases_sha256"] == freezer.canonical(data)
    assert readiness["launch_approved"] is False
    expected_lineage = audit["selected_row_reservation_lineage"]
    for value in (data, construction, exclusions, readiness):
        assert value["selected_row_reservation"]["lineage"] == expected_lineage
        assert value["selected_row_reservation"]["scientific_selection_criteria_changed"] is True
    assert data["schema"] == "qwen-granite-coverage-960-cases/v1"
    assert readiness["schema"] == "qwen-granite-coverage-960-data-readiness/v1"


def test_preparer_review_must_bind_predecessor_failure_and_repair_lineage(
    tmp_path: Path,
) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    review = json.loads(paths["preparer_review_path"].read_text())
    review["predecessor_failure"]["sha256"] = "0" * 64
    write(paths["preparer_review_path"], review)
    with pytest.raises(freezer.FreezeError, match="preparer review"):
        call_build(freezer, paths)


def test_coordinated_forged_retry_lineage_cannot_replace_predecessor(
    tmp_path: Path,
) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    forged = {"path": "forged.json", "bytes": 1, "sha256": "0" * 64}
    for path, field in (
        (paths["preparer_review_path"], "predecessor_failure"),
        (paths["dependencies_path"], "selected_row_reservation_lineage"),
        (paths["audit_path"], "selected_row_reservation_lineage"),
        (paths["audit_acceptance_path"], "selected_row_reservation_lineage"),
    ):
        value = json.loads(path.read_text())
        if field == "predecessor_failure":
            value[field] = forged
        else:
            value[field]["predecessor_failure"] = forged
        if path == paths["audit_path"]:
            value["payload_sha256"] = freezer.canonical(
                {key: item for key, item in value.items() if key != "payload_sha256"}
            )
        write(path, value)
    acceptance = json.loads(paths["audit_acceptance_path"].read_text())
    acceptance["data_audit"] = freezer.binding(paths["audit_path"])
    acceptance["dependency_bindings"] = freezer.binding(paths["dependencies_path"])
    acceptance["preparer_review"] = freezer.binding(paths["preparer_review_path"])
    write(paths["audit_acceptance_path"], acceptance)
    with pytest.raises(freezer.FreezeError, match="preparer review"):
        call_build(freezer, paths)


@pytest.mark.parametrize(
    "mutation",
    ["missing_acceptance", "acceptance_hash", "exposed", "schedule", "storage", "lineage"],
)
def test_build_fails_closed_on_contract_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    freezer = load_freezer()
    monkeypatch.setattr(freezer, "PREPARER_SHA256", freezer.binding(ROOT / "prepare_data.py")["sha256"])
    monkeypatch.setattr(freezer, "PREPARER_TEST_SHA256", freezer.binding(ROOT / "test_prepare_data.py")["sha256"])
    paths = accepted_fixture(tmp_path, freezer)
    if mutation == "missing_acceptance":
        paths["audit_acceptance_path"].unlink()
    elif mutation == "acceptance_hash":
        acceptance = json.loads(paths["audit_acceptance_path"].read_text())
        acceptance["data_audit"]["sha256"] = "0" * 64
        write(paths["audit_acceptance_path"], acceptance)
    else:
        audit = json.loads(paths["audit_path"].read_text())
        if mutation == "exposed":
            registry = json.loads(paths["registry_path"].read_text())
            registry["article_sha256s"] = [audit["candidate_training_cases"][0]["article_sha256"]]
            registry["article_sha256s_digest"] = freezer.canonical(registry["article_sha256s"])
            write(paths["registry_path"], registry)
        elif mutation == "schedule":
            audit["training_order"][0]["step"] = 2
            audit["training_order_sha256"] = freezer.canonical(audit["training_order"])
            audit["payload_sha256"] = freezer.canonical({key: value for key, value in audit.items() if key != "payload_sha256"})
            write(paths["audit_path"], audit)
        elif mutation == "storage":
            audit["storage_projection"]["minimum_free_bytes"] -= 1
            audit["payload_sha256"] = freezer.canonical({key: value for key, value in audit.items() if key != "payload_sha256"})
            write(paths["audit_path"], audit)
        else:
            audit["selected_row_reservation_lineage"]["predecessor_failure"]["sha256"] = "0" * 64
            audit["payload_sha256"] = freezer.canonical(
                {key: value for key, value in audit.items() if key != "payload_sha256"}
            )
            write(paths["audit_path"], audit)
    with pytest.raises((freezer.FreezeError, FileNotFoundError)):
        call_build(freezer, paths)


def test_build_rejects_symlinked_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freezer = load_freezer()
    monkeypatch.setattr(freezer, "PREPARER_SHA256", freezer.binding(ROOT / "prepare_data.py")["sha256"])
    monkeypatch.setattr(freezer, "PREPARER_TEST_SHA256", freezer.binding(ROOT / "test_prepare_data.py")["sha256"])
    paths = accepted_fixture(tmp_path, freezer)
    target = paths["preparer_review_path"]
    link = tmp_path / "review-link.json"
    link.symlink_to(target)
    paths["preparer_review_path"] = link
    with pytest.raises(freezer.FreezeError, match="regular file"):
        call_build(freezer, paths)


def test_build_parses_each_bound_json_from_the_same_single_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    audit_path = paths["audit_path"]
    original = Path.read_bytes
    reads = 0

    def mutate_after_first(self: Path) -> bytes:
        nonlocal reads
        raw = original(self)
        if self == audit_path:
            reads += 1
            if reads > 1:
                changed = json.loads(raw)
                changed["gpu_used"] = True
                return json.dumps(changed).encode()
        return raw

    monkeypatch.setattr(Path, "read_bytes", mutate_after_first)
    call_build(freezer, paths)
    assert reads == 1


def test_build_rejects_preparer_replacement_during_exact_byte_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    preparer_path = ROOT / "prepare_data.py"
    original = freezer.stat_identity
    calls = 0

    def changed_after_read(path: Path):
        nonlocal calls
        identity = original(path)
        if path == preparer_path:
            calls += 1
            if calls >= 3:
                return (identity[0], identity[1] + 1, identity[2], identity[3])
        return identity

    monkeypatch.setattr(freezer, "stat_identity", changed_after_read)
    with pytest.raises(freezer.FreezeError, match="changed during import"):
        call_build(freezer, paths)


def test_publish_is_atomic_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    freezer = load_freezer()
    output = tmp_path / "data-v1"
    original = freezer.write_once
    calls = 0

    def fail_third(path: Path, value: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("forced freeze publication failure")
        original(path, value)

    monkeypatch.setattr(freezer, "write_once", fail_third)
    values = ({"a": 1}, {"b": 2}, {"c": 3}, {"d": 4})
    with pytest.raises(OSError, match="forced"):
        freezer.publish(output, values)
    assert not output.exists()
    assert not list(tmp_path.glob(".data-v1-*"))


def test_main_refuses_missing_acceptance_before_output(tmp_path: Path) -> None:
    freezer = load_freezer()
    output = tmp_path / "data-v1"
    with pytest.raises((freezer.FreezeError, FileNotFoundError)):
        freezer.main([
            "--audit", str(tmp_path / "missing-audit.json"),
            "--registry", str(tmp_path / "missing-registry.json"),
            "--dependencies", str(tmp_path / "missing-dependencies.json"),
            "--preparer-review", str(tmp_path / "missing-review.json"),
            "--audit-acceptance", str(tmp_path / "missing-acceptance.json"),
            "--output-directory", str(output),
        ])
    assert not output.exists()


def test_clarification_preserves_audit_and_separates_current_counts(tmp_path: Path) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    before = paths["audit_path"].read_bytes()
    outputs = call_build(freezer, paths)
    assert paths["audit_path"].read_bytes() == before
    for value in outputs:
        assert value["quartile_clarification"] == freezer.binding(paths["quartile_clarification_path"])
    for proof in outputs[0]["granite_prefix_quartile_matching"].values():
        assert set(proof) == {"cut_prefix_token_article_tuples", "reference_order_sha256", "reference_train_cases", "selected_train_per_stratum", "selected_dev_per_stratum"}
        assert "added_train_per_stratum" not in proof
        assert "total_train_per_stratum" not in proof
        assert set(proof["selected_train_per_stratum"].values()) == {120}
        assert set(proof["selected_dev_per_stratum"].values()) == {8}


@pytest.mark.parametrize("field", ["selected_counts", "case_ids_sha256", "training_order_sha256", "historical_reference_helper_metadata", "selection_reperformed"])
def test_clarification_mutation_rejected_even_if_acceptance_rebound(tmp_path: Path, field: str) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    path = paths["quartile_clarification_path"]
    clarification = json.loads(path.read_text())
    clarification[field] = True if field == "selection_reperformed" else {}
    write(path, clarification)
    acceptance = json.loads(paths["audit_acceptance_path"].read_text())
    acceptance["quartile_clarification"] = freezer.binding(path)
    write(paths["audit_acceptance_path"], acceptance)
    with pytest.raises(freezer.FreezeError, match="quartile clarification"):
        call_build(freezer, paths)


def test_acceptance_must_bind_clarification(tmp_path: Path) -> None:
    freezer = load_freezer()
    paths = accepted_fixture(tmp_path, freezer)
    acceptance = json.loads(paths["audit_acceptance_path"].read_text())
    acceptance.pop("quartile_clarification")
    write(paths["audit_acceptance_path"], acceptance)
    with pytest.raises(freezer.FreezeError, match="data audit acceptance"):
        call_build(freezer, paths)
