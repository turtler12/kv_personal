"""Freeze the accepted cohort with clarified reference and selected counts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
AUDIT_ROOT = HERE / "data-audit-v1"
SELECTION_SEED = 2026100301
RUNTIME_SEED = 2026100222
TRAIN_CASES = 960
DEV_CASES = 64
SOURCE_CASES = TRAIN_CASES + DEV_CASES
PREPARER_SHA256 = "0b20903b5d98301e0018ce48473ff9c4a177c32a51984aa33cf40084f8f93b1e"
PREPARER_TEST_SHA256 = "5ad0bd76d90ba6de56455da39ae9e1380760273a9659e1981c5e271a18aea668"
CLARIFIER_SHA256 = "0e8b90f5ff69cacc20075371232b1b27d6d825e3684e6b0cd5b607e8578eaf8e"
PLAN_SHA256 = "1c7ddbc28a42d4bab1a2b18b7e9552c88b9cbe9f3a79328986c516a8f203c6a4"
INPUTS_SHA256 = "ea61f39c9f9c5aeb5e76fbfbebddbeb66b789294c98327df4ca1353b600f6410"
PLAN_REVIEW_SHA256 = "303fbede35b7c61a445bab3ab3ea7d4f5be51a04e8bb3ef1d3d390d127230d56"
PREDECESSOR_ROOT = HERE.parent / "qwen-granite-coverage-1920-v1"
PREDECESSOR_SHA256S = {
    "predecessor_preparer": "6fc8d3b71f90d7766f2d160d92e85ba1df53b01d556a37c43476ddfc49e2b5e1",
    "predecessor_tests": "d9d6a43283ce0b45c6802ca4ade664fb315a193ad34861d130d91b2e38ab4ee5",
    "predecessor_review": "d9c496e92c321dc2fb65e9cd6aca74dd86255bb208ad02f07a6ef640a2592ffc",
    "predecessor_failure": "83b0b1cc66805e7b2ae5262d85ec064f7f0cb356a14fdd9821c0da3c1481693f",
    "original_failure": "ddedbf6a8e0d161e0d6bba9b7e0f470bc00d91704c363b709b551a1253311dee",
    "repair_note": "a11a67143ba8352a3efaeb6e137adea284aff80c766bc288a4647379b61e2a32",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class FreezeError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    raw, _ = read_regular_bytes(path)
    return binding_from_raw(path, raw)


def binding_from_raw(path: Path, raw: bytes) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def stat_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def read_regular_bytes(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    if path.is_symlink() or not path.is_file():
        raise FreezeError(f"required regular file missing: {path}")
    before = stat_identity(path)
    raw = path.read_bytes()
    if stat_identity(path) != before or len(raw) != before[3]:
        raise FreezeError(f"file changed while reading: {path}")
    return raw, before


def read_regular_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, _ = read_regular_bytes(path)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise FreezeError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise FreezeError(f"expected JSON object: {path}")
    return value, binding_from_raw(path, raw)


def false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def same_binding(observed: Any, expected: Mapping[str, Any]) -> bool:
    return isinstance(observed, Mapping) and all(observed.get(key) == expected[key] for key in ("bytes", "sha256"))


def load_preparer(path: Path, raw: bytes, before: tuple[int, int, int, int]) -> Any:
    name = "qwen_coverage_960_reviewed_preparer"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    if stat_identity(path) != before:
        raise FreezeError("reviewed preparer changed during import")
    return module


def validate_preparer_review(
    review: Mapping[str, Any],
    *,
    preparer: Mapping[str, Any],
    tests: Mapping[str, Any],
    plan: Mapping[str, Any],
    inputs: Mapping[str, Any],
    plan_review: Mapping[str, Any],
    dependency_receipt: Mapping[str, Any],
) -> None:
    expected_keys = {
        "schema", "verdict", "approved", "preparer", "tests",
        "predecessor_preparer", "predecessor_tests", "predecessor_review",
        "predecessor_failure", "original_failure", "repair_note",
        "plan", "prospective_inputs", "prospective_plan_review",
        "h_fresh_dev_acceptance", "h_fresh_dev_candidate",
        "initial_availability_failure", "exact_pool_availability_failure",
        "dependencies", "tokenizers", "parquet_files", "candidate_pool_availability", *FLAGS,
    }
    lineage = dependency_receipt.get("selected_row_reservation_lineage")
    prospective = dependency_receipt.get("prospective_bindings")
    lineage_paths = {
        "predecessor_preparer": PREDECESSOR_ROOT / "prepare_data_reservation_retry.py",
        "predecessor_tests": PREDECESSOR_ROOT / "test_prepare_data_reservation_retry.py",
        "predecessor_review": PREDECESSOR_ROOT / "data-preparer-reservation-retry-review-v1.json",
        "predecessor_failure": PREDECESSOR_ROOT / "data-availability-reservation-retry-failure-v1.json",
        "original_failure": PREDECESSOR_ROOT / "data-availability-failure-v1.json",
        "repair_note": PREDECESSOR_ROOT / "SELECTION-RESERVATION-REPAIR.md",
    }
    observed_lineage = {name: binding(path) for name, path in lineage_paths.items()}
    h_prerequisite = dependency_receipt.get("h_fresh_dev_prerequisite", {})
    review_bindings = {
        "plan": plan, "prospective_inputs": inputs, "prospective_plan_review": plan_review,
        "h_fresh_dev_acceptance": h_prerequisite.get("acceptance"),
        "h_fresh_dev_candidate": h_prerequisite.get("candidate"),
        "initial_availability_failure": (prospective or {}).get("accepted_initial_availability_failure"),
        "exact_pool_availability_failure": (prospective or {}).get("accepted_exact_pool_availability_failure"),
        **{name: dependency_receipt.get(name) for name in ("dependencies", "tokenizers", "parquet_files", "candidate_pool_availability")},
    }
    if (
        set(review) != expected_keys
        or review.get("schema")
        != "qwen-granite-coverage-960-data-preparer-review/v1"
        or review.get("verdict")
        != "APPROVE_METADATA_ONLY_COVERAGE_960_PREPARER"
        or review.get("approved") is not True
        or not same_binding(review.get("preparer"), preparer)
        or not same_binding(review.get("tests"), tests)
        or not isinstance(lineage, Mapping)
        or not isinstance(prospective, Mapping)
        or set(lineage)
        != {
            "predecessor_preparer", "predecessor_tests", "predecessor_review",
            "predecessor_failure", "original_failure", "repair_note",
        }
        or any(
            observed_lineage[name]["sha256"] != PREDECESSOR_SHA256S[name]
            for name in observed_lineage
        )
        or dict(lineage) != observed_lineage
        or any(review.get(name) != row for name, row in lineage.items())
        or not same_binding(
            prospective.get("plan"), plan
        )
        or not same_binding(
            prospective.get("prospective_inputs"),
            inputs,
        )
        or not same_binding(
            prospective.get("prospective_review"),
            plan_review,
        )
        or any(review.get(name) != value for name, value in review_bindings.items())
        or not false_flags(review)
    ):
        raise FreezeError("reservation retry preparer review changed")


def validate_audit_acceptance(
    acceptance: Mapping[str, Any],
    *,
    audit: Mapping[str, Any],
    registry: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    preparer_review: Mapping[str, Any],
    selected_row_reservation_lineage: Mapping[str, Any],
    quartile_clarification: Mapping[str, Any],
) -> None:
    expected_keys = {
        "schema", "verdict", "approved", "candidate_historical_overlap_count",
        "selection_outcome_blind", "model_forward_performed", "tensor_values_read",
        "gpu_used", "network_used", "data_audit", "exclusion_registry",
        "dependency_bindings", "preparer_review", "selected_row_reservation_lineage",
        "quartile_clarification", *FLAGS,
    }
    if (
        set(acceptance) != expected_keys
        or
        acceptance.get("schema")
        != "qwen-granite-coverage-960-data-audit-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FRESH_BALANCED_960_TRAIN_64_DEV"
        or acceptance.get("approved") is not True
        or acceptance.get("candidate_historical_overlap_count") != 0
        or acceptance.get("selection_outcome_blind") is not True
        or acceptance.get("model_forward_performed") is not False
        or acceptance.get("tensor_values_read") is not False
        or acceptance.get("gpu_used") is not False
        or acceptance.get("network_used") is not False
        or not same_binding(acceptance.get("data_audit"), audit)
        or not same_binding(acceptance.get("exclusion_registry"), registry)
        or not same_binding(acceptance.get("dependency_bindings"), dependencies)
        or not same_binding(acceptance.get("preparer_review"), preparer_review)
        or acceptance.get("selected_row_reservation_lineage")
        != selected_row_reservation_lineage
        or not same_binding(acceptance.get("quartile_clarification"), quartile_clarification)
        or not false_flags(acceptance)
    ):
        raise FreezeError("data audit acceptance changed")


def validate_quartile_clarification(
    clarification: Mapping[str, Any], audit: Mapping[str, Any],
    audit_binding: Mapping[str, Any],
) -> dict[str, Any]:
    # Reuse the independently reviewed metadata derivation; never run its CLI.
    path = HERE / "clarify_quartiles.py"
    raw, before = read_regular_bytes(path)
    if hashlib.sha256(raw).hexdigest() != CLARIFIER_SHA256:
        raise FreezeError("reviewed quartile clarifier changed")
    module = types.ModuleType("reviewed_coverage_960_quartile_clarifier")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    if stat_identity(path) != before:
        raise FreezeError("reviewed quartile clarifier changed during import")
    try:
        expected = module.derive(audit, audit_binding)
    except Exception as error:
        raise FreezeError("quartile clarification derivation failed") from error
    if dict(clarification) != expected:
        raise FreezeError("quartile clarification differs from immutable audit")
    return {
        bucket: {
            **definition,
            "selected_train_per_stratum": clarification["selected_counts"]["training"][bucket],
            "selected_dev_per_stratum": clarification["selected_counts"]["validation"][bucket],
        }
        for bucket, definition in clarification["reference_quartile_definitions"].items()
    }


def _validate_registry(registry: Mapping[str, Any]) -> list[str]:
    rows = registry.get("article_sha256s")
    if (
        registry.get("schema")
        != "qwen-granite-coverage-960-exclusion-registry/v1"
        or registry.get("selection_seed") != SELECTION_SEED
        or not isinstance(rows, list)
        or rows != sorted(set(rows))
        or len(rows) != registry.get("article_count")
        or registry.get("article_sha256s_digest") != canonical(rows)
        or registry.get("identity_input_file_count") != len(registry.get("identity_input_files", []))
        or not false_flags(registry)
    ):
        raise FreezeError("exclusion registry changed")
    return [str(row) for row in rows]


def _validate_dependencies(
    dependencies: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    inputs: Mapping[str, Any],
    plan_review: Mapping[str, Any],
) -> None:
    prospective = dependencies.get("prospective_bindings")
    h_prerequisite = dependencies.get("h_fresh_dev_prerequisite")
    availability = dependencies.get("candidate_pool_availability")
    if (
        dependencies.get("schema")
        != "qwen-granite-coverage-960-data-audit-dependencies/v1"
        or dependencies.get("selection_seed") != SELECTION_SEED
        or dependencies.get("runtime_seed") != RUNTIME_SEED
        or not isinstance(prospective, Mapping)
        or not same_binding(prospective.get("plan"), plan)
        or not same_binding(prospective.get("prospective_inputs"), inputs)
        or not same_binding(prospective.get("prospective_review"), plan_review)
        or not isinstance(h_prerequisite, Mapping)
        or set(h_prerequisite) != {"acceptance", "candidate"}
        or not all(isinstance(row, Mapping) for row in h_prerequisite.values())
        or not isinstance(dependencies.get("dependencies"), Mapping)
        or not isinstance(dependencies.get("tokenizers"), Mapping)
        or set(dependencies.get("tokenizers", {})) != {"granite", "olmo2", "phi3", "qwen3"}
        or len(dependencies.get("parquet_files", [])) != 2
        or not isinstance(availability, Mapping)
        or availability.get("schema")
        != "qwen-granite-coverage-960-candidate-pool-availability/v1"
        or availability.get("observed")
        != {
            "dev": {"1200": 4126, "2400": 3940},
            "train": {"1200": 19436, "2400": 18604},
        }
        or availability.get("dev_candidate_count_by_prefix_chars")
        != {"1200": 3900, "2400": 3900}
        or availability.get("train_candidate_count_by_prefix_chars")
        != {"1200": 19436, "2400": 18604}
        or availability.get("selection_performed") is not False
        or not isinstance(dependencies.get("selected_row_reservation_lineage"), Mapping)
        or not false_flags(availability)
        or not false_flags(dependencies)
    ):
        raise FreezeError("audit dependencies changed")


def _validate_rows(audit: Mapping[str, Any], excluded: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    training = audit.get("candidate_training_cases")
    validation = audit.get("candidate_validation_cases")
    if not isinstance(training, list) or not isinstance(validation, list):
        raise FreezeError("candidate rows missing")
    rows = [*training, *validation]
    if (
        len(training) != TRAIN_CASES
        or len(validation) != DEV_CASES
        or len({row.get("id") for row in rows}) != SOURCE_CASES
        or len({row.get("article_sha256") for row in rows}) != SOURCE_CASES
        or any(row.get("article_sha256") in excluded for row in rows)
    ):
        raise FreezeError("candidate identity or exposure changed")
    if any(row.get("split") != "train" or row.get("study_split") != "training" for row in training):
        raise FreezeError("TRAIN domain changed")
    if any(row.get("split") != "dev" or row.get("study_split") != "candidate_validation" for row in validation):
        raise FreezeError("DEV domain changed")
    return [dict(row) for row in training], [dict(row) for row in validation]


def build(
    *,
    audit_path: Path,
    registry_path: Path,
    dependencies_path: Path,
    preparer_review_path: Path,
    audit_acceptance_path: Path,
    quartile_clarification_path: Path = HERE / "quartile-clarification-v1.json",
    preparer_path: Path = HERE / "prepare_data.py",
    preparer_test_path: Path = HERE / "test_prepare_data.py",
    plan_path: Path = HERE / "PLAN.md",
    inputs_path: Path = HERE / "prospective-inputs-v1.json",
    plan_review_path: Path = HERE / "prospective-plan-review-v1.json",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    paths = {
        "audit": audit_path,
        "registry": registry_path,
        "dependencies": dependencies_path,
        "preparer_review": preparer_review_path,
        "audit_acceptance": audit_acceptance_path,
        "quartile_clarification": quartile_clarification_path,
        "preparer": preparer_path,
        "tests": preparer_test_path,
        "plan": plan_path,
        "inputs": inputs_path,
        "plan_review": plan_review_path,
    }
    json_names = {"audit", "registry", "dependencies", "preparer_review", "audit_acceptance", "quartile_clarification"}
    values: dict[str, dict[str, Any]] = {}
    bindings: dict[str, dict[str, Any]] = {}
    for name in json_names:
        values[name], bindings[name] = read_regular_json(paths[name])
    preparer_raw, preparer_stat = read_regular_bytes(preparer_path)
    bindings["preparer"] = binding_from_raw(preparer_path, preparer_raw)
    for name in ("tests", "plan", "inputs", "plan_review"):
        raw, _ = read_regular_bytes(paths[name])
        bindings[name] = binding_from_raw(paths[name], raw)
    if (
        bindings["preparer"]["sha256"] != PREPARER_SHA256
        or bindings["tests"]["sha256"] != PREPARER_TEST_SHA256
        or bindings["plan"]["sha256"] != PLAN_SHA256
        or bindings["inputs"]["sha256"] != INPUTS_SHA256
        or (PLAN_REVIEW_SHA256 and bindings["plan_review"]["sha256"] != PLAN_REVIEW_SHA256)
    ):
        raise FreezeError("frozen preparer or prospective input changed")
    audit = values["audit"]
    registry = values["registry"]
    dependencies = values["dependencies"]
    preparer_review = values["preparer_review"]
    audit_acceptance = values["audit_acceptance"]
    validate_preparer_review(
        preparer_review,
        preparer=bindings["preparer"], tests=bindings["tests"], plan=bindings["plan"],
        inputs=bindings["inputs"], plan_review=bindings["plan_review"],
        dependency_receipt=dependencies,
    )
    if not same_binding(dependencies.get("preparer_review"), bindings["preparer_review"]):
        raise FreezeError("preparer review receipt binding changed")
    validate_audit_acceptance(
        audit_acceptance,
        audit=bindings["audit"], registry=bindings["registry"],
        dependencies=bindings["dependencies"], preparer_review=bindings["preparer_review"],
        selected_row_reservation_lineage=dependencies["selected_row_reservation_lineage"],
        quartile_clarification=bindings["quartile_clarification"],
    )
    normalized_quartiles = validate_quartile_clarification(
        values["quartile_clarification"], audit, bindings["audit"]
    )
    excluded_rows = _validate_registry(registry)
    _validate_dependencies(
        dependencies, plan=bindings["plan"], inputs=bindings["inputs"],
        plan_review=bindings["plan_review"],
    )
    preparer = load_preparer(preparer_path, preparer_raw, preparer_stat)
    try:
        preparer.validate_selection(audit)
    except Exception as error:
        raise FreezeError("reviewed audit validation failed") from error
    retry_lineage = audit.get("selected_row_reservation_lineage")
    availability = audit.get("training_candidate_availability", {})
    if (
        not isinstance(retry_lineage, Mapping)
        or retry_lineage != dependencies.get("selected_row_reservation_lineage")
        or audit.get("h_fresh_dev_prerequisite")
        != dependencies.get("h_fresh_dev_prerequisite")
        or audit.get("candidate_training_count") != TRAIN_CASES
        or audit.get("candidate_validation_count") != DEV_CASES
        or availability.get("candidate_count_by_prefix_chars")
        != {"1200": 19436, "2400": 18604}
        or availability.get("observed_unique_train_articles_by_prefix_chars")
        != {"1200": 19436, "2400": 18604}
        or availability.get("predecessor_algorithm_reused") is not True
        or availability.get("selection_algorithm_changed") is not False
        or availability.get("fixed_per_stratum_changed_from_predecessor") is not True
        or availability.get("previous_per_stratum") != 240
        or availability.get("required_per_stratum") != 120
        or availability.get("scientific_selection_criteria_changed") is not True
        or availability.get("candidate_reservation_semantics")
        != "reserve_selected_rows_only_after_balanced_bucket_pass"
    ):
        raise FreezeError("reservation retry lineage or candidate availability changed")
    training, validation = _validate_rows(audit, set(excluded_rows))
    order = audit.get("training_order")
    donors = audit.get("wrong_source_ids")
    donor_evidence = audit.get("wrong_source_evidence")
    if (
        not isinstance(order, list)
        or len(order) != TRAIN_CASES
        or audit.get("training_order_sha256") != canonical(order)
        or not isinstance(donors, Mapping)
        or not isinstance(donor_evidence, list)
        or len(donor_evidence) != DEV_CASES
    ):
        raise FreezeError("frozen schedule or donor evidence changed")
    storage = audit.get("storage_projection")
    if not isinstance(storage, Mapping):
        raise FreezeError("storage projection missing")
    tokens = sum(int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in [*training, *validation])
    raw_bytes = tokens * 36 * 2048 * 4
    if (
        audit.get("source_prefix_tokens_total") != tokens
        or storage.get("cases") != SOURCE_CASES
        or storage.get("source_capture_files") != SOURCE_CASES
        or storage.get("source_capture_raw_bytes") != raw_bytes
        or storage.get("new_tensor_files") != SOURCE_CASES + DEV_CASES + 1
        or storage.get("disk_reserve_bytes") != 30 << 30
        or storage.get("minimum_free_bytes") != storage.get("serialized_tensor_bytes_upper_bound", 0) + (30 << 30)
    ):
        raise FreezeError("storage or source inventory changed")
    selected_row_reservation = {
        "preparer": bindings["preparer"],
        "tests": bindings["tests"],
        "preparer_review": bindings["preparer_review"],
        "audit": bindings["audit"],
        "dependencies": bindings["dependencies"],
        "exclusion_registry": bindings["registry"],
        "audit_acceptance": bindings["audit_acceptance"],
        "lineage": dict(retry_lineage),
        "reservation_semantics": "reserve_selected_rows_only_after_balanced_bucket_pass",
        "scientific_selection_criteria_changed": True,
        "previous_per_stratum": 240,
        "required_per_stratum": 120,
    }
    data: dict[str, Any] = {
        "schema": "qwen-granite-coverage-960-cases/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "training_cases": training,
        "validation_cases": validation,
        "training_ids": [row["id"] for row in training],
        "validation_ids": [row["id"] for row in validation],
        "training_order": order,
        "training_order_sha256": canonical(order),
        "wrong_source_ids": dict(donors),
        "wrong_source_evidence": donor_evidence,
        "granite_prefix_quartile_matching": normalized_quartiles,
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "storage_projection": dict(storage),
        "operative_training_ids": [row["case_id"] for row in order],
        "dev_source_value_access_before_training_acceptance": False,
        "all_cases_new": True,
        "selection_reperformed": False,
        "selection_outcome_blind": True,
        "h_fresh_dev_prerequisite": dependencies["h_fresh_dev_prerequisite"],
        "selected_row_reservation": selected_row_reservation,
        "quartile_clarification": bindings["quartile_clarification"],
        "data_audit": bindings["audit"],
        "audit_acceptance": bindings["audit_acceptance"],
        "dependency_bindings": bindings["dependencies"],
        **FLAGS,
    }
    data["payload_sha256"] = canonical(data)
    exclusions = {
        "schema": "qwen-granite-coverage-960-exclusions/v1",
        "article_sha256s": excluded_rows,
        "article_count": len(excluded_rows),
        "article_sha256s_digest": canonical(excluded_rows),
        "candidate_overlap_count": 0,
        "audit_exclusion_registry": bindings["registry"],
        "audit_acceptance": bindings["audit_acceptance"],
        "h_fresh_dev_prerequisite": dependencies["h_fresh_dev_prerequisite"],
        "selected_row_reservation": selected_row_reservation,
        "quartile_clarification": bindings["quartile_clarification"],
        **FLAGS,
    }
    construction = {
        "schema": "qwen-granite-coverage-960-data-construction/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "training_cases": TRAIN_CASES,
        "validation_cases": DEV_CASES,
        "training_per_bucket_quartile": 120,
        "validation_per_bucket_quartile": 8,
        "training_order_algorithm": "sha256('2026100301:training-order:'+case_id), then case_id",
        "dev_wrong_source_algorithm": "cyclic_next_within_bucket_in_frozen_candidate_order",
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "new_tensor_files_projected": storage["new_tensor_files"],
        "new_tensor_raw_bytes_projected": storage["new_tensor_raw_bytes"],
        "serialized_tensor_bytes_upper_bound": storage["serialized_tensor_bytes_upper_bound"],
        "disk_reserve_bytes": storage["disk_reserve_bytes"],
        "minimum_free_bytes": storage["minimum_free_bytes"],
        "candidate_pool_availability": dependencies["candidate_pool_availability"],
        "h_fresh_dev_prerequisite": dependencies["h_fresh_dev_prerequisite"],
        "selected_row_reservation": selected_row_reservation,
        "quartile_clarification": bindings["quartile_clarification"],
        "operative_training_cases": TRAIN_CASES,
        "dev_source_value_access_before_training_acceptance": False,
        "data_audit": bindings["audit"],
        "audit_dependencies": bindings["dependencies"],
        "audit_exclusion_registry": bindings["registry"],
        "preparer_review": bindings["preparer_review"],
        "audit_acceptance": bindings["audit_acceptance"],
        "selection_reperformed": False,
        "availability_only_input": True,
        **FLAGS,
    }
    readiness = {
        "schema": "qwen-granite-coverage-960-data-readiness/v1",
        "verdict": "PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA",
        "cases_sha256": canonical(data),
        "construction_sha256": canonical(construction),
        "exclusions_sha256": canonical(exclusions),
        "data_audit": bindings["audit"],
        "audit_acceptance": bindings["audit_acceptance"],
        "preparer_review": bindings["preparer_review"],
        "dependency_bindings": bindings["dependencies"],
        "training_cases": TRAIN_CASES,
        "validation_cases": DEV_CASES,
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "new_tensor_files_projected": storage["new_tensor_files"],
        "new_tensor_raw_bytes_projected": storage["new_tensor_raw_bytes"],
        "serialized_tensor_bytes_upper_bound": storage["serialized_tensor_bytes_upper_bound"],
        "remote_free_disk_required_bytes": storage["minimum_free_bytes"],
        "remote_storage_admission_pending": True,
        "launch_approved": False,
        "candidate_pool_availability": dependencies["candidate_pool_availability"],
        "h_fresh_dev_prerequisite": dependencies["h_fresh_dev_prerequisite"],
        "selected_row_reservation": selected_row_reservation,
        "quartile_clarification": bindings["quartile_clarification"],
        **FLAGS,
    }
    return data, construction, exclusions, readiness


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def publish(output: Path, values: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.publish.lock"
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    stage: Path | None = None
    try:
        if output.exists():
            raise FileExistsError(output)
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
        for name, value in zip(
            ("cases-v1.json", "data-construction-v1.json", "exclusions-v1.json", "data-readiness-v1.json"),
            values,
            strict=True,
        ):
            write_once(stage / name, value)
        directory_fd = os.open(stage, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        if output.exists():
            raise FileExistsError(output)
        stage.replace(output)
        parent_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except BaseException:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        os.close(lock_fd)
        lock.unlink(missing_ok=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=AUDIT_ROOT / "candidate-selection-audit-v1.json")
    parser.add_argument("--registry", type=Path, default=AUDIT_ROOT / "exclusion-registry-v1.json")
    parser.add_argument("--dependencies", type=Path, default=AUDIT_ROOT / "dependency-bindings-v1.json")
    parser.add_argument(
        "--preparer-review",
        type=Path,
        default=HERE / "data-preparer-review-v1.json",
    )
    parser.add_argument(
        "--audit-acceptance",
        type=Path,
        default=HERE / "data-audit-independent-acceptance-v1.json",
    )
    parser.add_argument("--quartile-clarification", type=Path, default=HERE / "quartile-clarification-v1.json")
    parser.add_argument(
        "--output-directory", type=Path, default=HERE / "data-v1"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    values = build(
        audit_path=args.audit,
        registry_path=args.registry,
        dependencies_path=args.dependencies,
        preparer_review_path=args.preparer_review,
        audit_acceptance_path=args.audit_acceptance,
        quartile_clarification_path=args.quartile_clarification,
    )
    publish(args.output_directory, values)
    print(json.dumps({"training": TRAIN_CASES, "validation": DEV_CASES, "launch_approved": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
