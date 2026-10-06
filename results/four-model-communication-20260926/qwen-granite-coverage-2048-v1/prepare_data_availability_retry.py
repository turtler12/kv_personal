"""Retry the fixed availability audit with the exact observed TRAIN pool bound."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
WORKSPACE = RESULTS.parent.parent
SELECTION_SEED = 2026100301
RUNTIME_SEED = 2026100222
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
TRAIN_PER_STRATUM = 256
DEV_PER_STRATUM = 8
TRAIN_CASES = 2048
DEV_CASES = 64
SOURCE_CASES = TRAIN_CASES + DEV_CASES
NEW_TENSOR_FILES = SOURCE_CASES + DEV_CASES + 1
DISK_RESERVE_BYTES = 30 << 30
PLAN_SHA256 = "5961903ccf61d6bb4b59ecb3054b319137fdfd329aa61589fefa33f51f799915"
INPUTS_SHA256 = "a7a568bd3978a9a6458f27b1da046beb992b7c418962fe708d22d3d22d740da0"
REVIEW_SHA256 = "c705d7830827f22470552f8ea6e5d5c67c324d34218ed73d1cf28192c233c7f8"
PREDECESSOR_PREPARER_SHA256 = "a0f7f52e0f93b4a54ee3b8d0b5225ace8d676800b3c5ae22e8b45fc170edfa7f"
PREDECESSOR_TEST_SHA256 = "6f038d5dd0ea75b345108590b9e76041a18a76a2433133885043d38840a98f4d"
PREDECESSOR_FAILURE_SHA256 = "29c016ed025dc60119291145a3922b8d4e694221603d1b7fc965fbe8a4f0dbfd"
PREDECESSOR_REVIEW_SHA256 = "c39aa6d36a4affb5793bd64051ac48d9096a89b0db017e0a8224dfebd4c5d0e4"
TRAIN_CANDIDATE_POOL = 19436
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
PINS = {
    "coverage_prepare": "dc75205258feade1dbaa38da88d297ab616c83a7f06cd65d89ac2feae4dc3a8e",
    "original_prepare": "f349d948d0446856be096b4f1aab774c5933efbe75d62ad6b9832cfc7e13ec42",
    "rendering": "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded",
    "mesh_data": "3894321461ef97b6febf3d3046a5c0beb3d5563f5bfbbf5a57dbec3c5cbb5c40",
}
SINGULAR_KEYS = {
    "article_sha256", "case_article_sha256", "donor_article_sha256",
    "wrong_source_article_sha256", "source_article_sha256",
}
PLURAL_KEYS = {
    "article_sha256s", "candidate_article_sha256s", "historical_article_sha256s",
    "exposed_article_sha256s", "article_identities",
}


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise AuditError(f"not a regular file: {path}")
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def binding_from_raw(path: Path, raw: bytes) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def read_regular_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise AuditError(f"not a regular file: {path}")
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise AuditError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise AuditError(f"expected JSON object: {path}")
    return value, binding_from_raw(path, raw)


def content_binding(path: Path) -> dict[str, Any]:
    """Hash a pinned asset while permitting a normal Hugging Face blob symlink."""
    if not path.is_file():
        raise AuditError(f"not a readable file: {path}")
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuditError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def article(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
        return value
    return None


def exact_int(value: Mapping[str, Any], key: str) -> int:
    observed = value.get(key)
    if type(observed) is not int:
        raise AuditError(f"integer field changed: {key}")
    return observed


def article_identities(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in SINGULAR_KEYS:
                item = article(child)
                if item is not None:
                    found.add(item)
            elif (key in PLURAL_KEYS or key.endswith("article_sha256s")) and isinstance(child, list):
                found.update(item for raw in child if (item := article(raw)) is not None)
            elif isinstance(child, (Mapping, list)):
                found.update(article_identities(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                found.update(article_identities(child))
    return found


def identities_from_raw(path: Path, raw: bytes) -> set[str]:
    if path.suffix == ".jsonl":
        found: set[str] = set()
        for number, line in enumerate(raw.decode().splitlines(), 1):
            if not line.strip():
                continue
            try:
                found.update(article_identities(json.loads(line)))
            except json.JSONDecodeError as error:
                raise AuditError(f"invalid JSONL {path}:{number}") from error
        return found
    return article_identities(json.loads(raw))


def identities_from_path(path: Path) -> set[str]:
    return identities_from_raw(path, path.read_bytes())


def exposure_registry() -> tuple[set[str], list[dict[str, Any]]]:
    exposed: set[str] = set()
    dependencies: list[dict[str, Any]] = []
    for path in sorted((*RESULTS.rglob("*.json"), *RESULTS.rglob("*.jsonl"))):
        resolved = path.resolve()
        if not path.is_file() or path.is_symlink() or HERE in resolved.parents:
            continue
        raw = path.read_bytes()
        if b"article_" not in raw:
            continue
        found = identities_from_raw(path, raw)
        if found:
            exposed.update(found)
            dependencies.append({**binding_from_raw(path, raw), "article_identities": len(found)})
    if not exposed or not dependencies:
        raise AuditError("historical exposure registry is empty")
    return exposed, dependencies


def _false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def _same_binding(observed: Any, expected: Mapping[str, Any]) -> bool:
    return isinstance(observed, Mapping) and all(observed.get(key) == expected[key] for key in ("bytes", "sha256"))


def validate_accepted_evidence(inputs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    declared = inputs.get("accepted_evidence_bindings")
    if not isinstance(declared, Mapping):
        raise AuditError("accepted evidence inventory changed")
    observed: dict[str, dict[str, Any]] = {}
    values: dict[str, Any] = {}
    for name, raw_binding in declared.items():
        if not isinstance(name, str) or not isinstance(raw_binding, Mapping):
            raise AuditError("accepted evidence binding changed")
        path = Path(str(raw_binding.get("path")))
        if path.suffix == ".json":
            value, row = read_regular_json(path)
            values[name] = value
        else:
            row = binding(path)
        if row != dict(raw_binding):
            raise AuditError(f"accepted evidence changed: {name}")
        observed[name] = row
    required = {
        "accepted_extension_plan", "comparison", "endpoint_freeze", "endpoint_metadata",
        "evaluation_acceptance", "evaluation_physical_closure", "evaluation_result", "plan",
        "training_acceptance", "training_physical_closure", "training_result",
    }
    if set(observed) != required:
        raise AuditError("accepted evidence inventory changed")
    expected_schemas = {
        "comparison": "qwen-granite-coverage-extension-gate-summary/v1",
        "endpoint_freeze": "qwen-granite-coverage-extension-training-endpoint-frozen/v1",
        "endpoint_metadata": "qwen-granite-coverage-extension-training-checkpoint/v1",
        "evaluation_acceptance": "qwen-granite-coverage-extension-evaluation-independent-acceptance/v1",
        "evaluation_physical_closure": "qwen-granite-coverage-extension-evaluation-physical-closure/v1",
        "evaluation_result": "qwen-granite-coverage-extension-evaluation-result/v1",
        "training_acceptance": "qwen-granite-coverage-extension-training-independent-acceptance/v1",
        "training_physical_closure": "qwen-granite-coverage-extension-training-physical-closure/v1",
        "training_result": "qwen-granite-coverage-extension-training-result/v1",
    }
    if any(values[name].get("schema") != schema for name, schema in expected_schemas.items()):
        raise AuditError("accepted evidence schema changed")
    if (
        values["training_acceptance"].get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE"
        or values["evaluation_acceptance"].get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE"
        or values["training_acceptance"].get("approved") is not True
        or values["evaluation_acceptance"].get("approved") is not True
        or values["training_physical_closure"].get("verdict") != "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE"
        or values["evaluation_physical_closure"].get("verdict") != "PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE"
        or values["training_physical_closure"].get("contains_tensors") is not False
        or values["evaluation_physical_closure"].get("contains_tensors") is not False
        or values["comparison"].get("classification") != "QWEN_GRANITE_COVERAGE_EXTENSION_SUPPORTED"
        or not all(_false_flags(values[name]) for name in expected_schemas)
    ):
        raise AuditError("accepted evidence verdict or flags changed")
    if (
        not _same_binding(values["training_acceptance"].get("result"), observed["training_result"])
        or not _same_binding(values["training_acceptance"].get("physical_closure"), observed["training_physical_closure"])
        or not _same_binding(values["evaluation_acceptance"].get("result"), observed["evaluation_result"])
        or not _same_binding(values["evaluation_acceptance"].get("physical_closure"), observed["evaluation_physical_closure"])
        or not _same_binding(values["comparison"].get("result"), observed["evaluation_result"])
        or not _same_binding(values["comparison"].get("physical_closure"), observed["evaluation_physical_closure"])
        or not _same_binding(values["comparison"].get("execution_acceptance"), observed["evaluation_acceptance"])
        or not _same_binding(values["training_result"].get("endpoint"), observed["endpoint_metadata"])
        or not _same_binding(values["endpoint_freeze"].get("endpoint"), observed["endpoint_metadata"])
        or values["endpoint_metadata"].get("checkpoint") != inputs.get("accepted_endpoint_checkpoint")
        or not _same_binding(values["training_physical_closure"].get("endpoint"), inputs["accepted_endpoint_checkpoint"])
        or not _same_binding(values["training_physical_closure"].get("result"), observed["training_result"])
        or not _same_binding(values["evaluation_physical_closure"].get("result"), observed["evaluation_result"])
        or values["training_result"].get("training_performed") is not True
        or values["training_result"].get("dev_evaluation_performed") is not False
        or values["evaluation_result"].get("training_performed") is not False
        or values["evaluation_result"].get("dev_evaluation_performed") is not True
        or values["training_physical_closure"].get("strict_zero_cleanup") is not True
        or values["evaluation_physical_closure"].get("strict_zero_cleanup") is not True
    ):
        raise AuditError("accepted evidence crosslink changed")
    return observed


def validate_preparer_review(
    review_path: Path,
    *,
    plan: Mapping[str, Any],
    inputs: Mapping[str, Any],
    plan_review: Mapping[str, Any],
) -> dict[str, Any]:
    review, review_binding = read_regular_json(review_path)
    expected_keys = {
        "schema", "verdict", "approved", "preparer", "tests", "plan",
        "prospective_inputs", "prospective_plan_review", *FLAGS,
    }
    preparer = binding(HERE / "prepare_data.py")
    tests = binding(HERE / "test_prepare_data.py")
    if (
        not isinstance(review, Mapping)
        or set(review) != expected_keys
        or review.get("schema") != "qwen-granite-coverage-2048-data-preparer-review/v1"
        or review.get("verdict") != "APPROVE_METADATA_ONLY_DATA_PREPARER"
        or review.get("approved") is not True
        or review.get("preparer") != preparer
        or review.get("tests") != tests
        or review.get("plan") != plan
        or review.get("prospective_inputs") != inputs
        or review.get("prospective_plan_review") != plan_review
        or not _false_flags(review)
    ):
        raise AuditError("data preparer review changed")
    return review_binding


def validate_retry_review(
    review_path: Path,
    *,
    predecessor: Mapping[str, Any],
    predecessor_test: Mapping[str, Any],
    predecessor_failure: Mapping[str, Any],
    plan: Mapping[str, Any],
    inputs: Mapping[str, Any],
    plan_review: Mapping[str, Any],
) -> dict[str, Any]:
    review, review_binding = read_regular_json(review_path)
    expected_keys = {
        "schema", "verdict", "approved", "retry_preparer", "retry_tests",
        "predecessor_preparer", "predecessor_tests", "predecessor_failure",
        "plan", "prospective_inputs", "prospective_plan_review", *FLAGS,
    }
    if (
        set(review) != expected_keys
        or review.get("schema") != "qwen-granite-coverage-2048-data-availability-retry-review/v1"
        or review.get("verdict") != "APPROVE_EXACT_TRAIN_POOL_AVAILABILITY_RETRY"
        or review.get("approved") is not True
        or review.get("retry_preparer") != binding(HERE / "prepare_data_availability_retry.py")
        or review.get("retry_tests") != binding(HERE / "test_prepare_data_availability_retry.py")
        or review.get("predecessor_preparer") != predecessor
        or review.get("predecessor_tests") != predecessor_test
        or review.get("predecessor_failure") != predecessor_failure
        or review.get("plan") != plan
        or review.get("prospective_inputs") != inputs
        or review.get("prospective_plan_review") != plan_review
        or not _false_flags(review)
    ):
        raise AuditError("availability retry review changed")
    return review_binding


def validate_retry_prerequisites(
    *,
    plan: Mapping[str, Any],
    inputs: Mapping[str, Any],
    plan_review: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    predecessor = binding(HERE / "prepare_data.py")
    predecessor_test = binding(HERE / "test_prepare_data.py")
    failure, failure_binding = read_regular_json(HERE / "data-availability-failure-v1.json")
    failure_keys = {
        "command", "error", "error_type", "exit_code", "failure_site", "gpu_used",
        "model_forward_performed", "network_used", "observed_at_utc",
        "output_directory_exists", "preparer", "preparer_review", "process_pid",
        "promotion_allowed", "published_selection", "qualification_allowed",
        "quality_certified", "reported_available_unique_train_articles",
        "requested_candidate_articles", "required_selected_training_cases",
        "required_selected_validation_cases", "route_qualified", "schema",
        "tensor_values_read", "winner_selected",
    }
    if (
        set(failure) != failure_keys
        or
        predecessor["sha256"] != PREDECESSOR_PREPARER_SHA256
        or predecessor_test["sha256"] != PREDECESSOR_TEST_SHA256
        or failure_binding["sha256"] != PREDECESSOR_FAILURE_SHA256
        or failure.get("schema") != "qwen-granite-coverage-2048-data-availability-failure/v1"
        or failure.get("exit_code") != 1
        or failure.get("error_type") != "ValueError"
        or failure.get("error") != "requested 75000 unique train articles, found 19436"
        or failure.get("requested_candidate_articles") != 75000
        or failure.get("reported_available_unique_train_articles") != TRAIN_CANDIDATE_POOL
        or failure.get("required_selected_training_cases") != TRAIN_CASES
        or failure.get("required_selected_validation_cases") != DEV_CASES
        or failure.get("output_directory_exists") is not False
        or failure.get("published_selection") is not False
        or failure.get("tensor_values_read") is not False
        or failure.get("model_forward_performed") is not False
        or failure.get("gpu_used") is not False
        or failure.get("network_used") is not False
        or not _same_binding(failure.get("preparer"), predecessor)
        or not isinstance(failure.get("preparer_review"), Mapping)
        or failure["preparer_review"].get("bytes") != 1620
        or failure["preparer_review"].get("sha256") != PREDECESSOR_REVIEW_SHA256
        or not _false_flags(failure)
    ):
        raise AuditError("predecessor availability failure changed")
    retry_review = validate_retry_review(
        HERE / "data-preparer-availability-retry-review-v1.json",
        predecessor=predecessor, predecessor_test=predecessor_test,
        predecessor_failure=failure_binding, plan=plan, inputs=inputs,
        plan_review=plan_review,
    )
    return {
        "predecessor_preparer": predecessor,
        "predecessor_tests": predecessor_test,
        "predecessor_failure": failure_binding,
        "retry_review": retry_review,
    }


def validate_prospective_inputs() -> dict[str, dict[str, Any]]:
    paths = {
        "plan": HERE / "PLAN.md",
        "prospective_inputs": HERE / "prospective-inputs-v1.json",
        "prospective_review": HERE / "prospective-plan-review-v1.json",
    }
    inputs, inputs_binding = read_regular_json(paths["prospective_inputs"])
    review, review_binding = read_regular_json(paths["prospective_review"])
    observed = {
        "plan": binding(paths["plan"]),
        "prospective_inputs": inputs_binding,
        "prospective_review": review_binding,
    }
    if (
        observed["plan"]["sha256"] != PLAN_SHA256
        or observed["prospective_inputs"]["sha256"] != INPUTS_SHA256
        or observed["prospective_review"]["sha256"] != REVIEW_SHA256
    ):
        raise AuditError("prospective study binding changed")
    if (
        inputs.get("schema") != "qwen-granite-coverage-2048-prospective-inputs/v1"
        or inputs.get("state") != "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED"
        or inputs.get("selection_seed") != SELECTION_SEED
        or inputs.get("runtime_seed") != RUNTIME_SEED
        or inputs.get("fixed_counts") != {
            "added_updates": 2048, "cumulative_updates": 2624, "epochs": 1,
            "prior_updates": 576, "scored_tokens": 64,
            "training_cases": TRAIN_CASES, "validation_cases": DEV_CASES,
        }
        or inputs.get("data_selected") is not False
        or inputs.get("tensor_values_read") is not False
        or inputs.get("model_forward_performed") is not False
        or inputs.get("gpu_used") is not False
        or inputs.get("network_used") is not False
        or not _false_flags(inputs)
    ):
        raise AuditError("prospective inputs changed")
    if (
        review.get("schema") != "qwen-granite-coverage-2048-prospective-plan-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_COVERAGE_2048_PLAN"
        or review.get("approved") is not True
        or review.get("scope") != "prospective_plan_only"
        or review.get("data_selection_approved") is not False
        or review.get("implementation_approved") is not False
        or review.get("gpu_execution_approved") is not False
        or review.get("inputs", {}).get("plan") != observed["plan"]
        or review.get("inputs", {}).get("prospective_inputs") != observed["prospective_inputs"]
        or not _false_flags(review)
    ):
        raise AuditError("prospective review changed")
    if inputs.get("accepted_evidence_bindings", {}).get("plan") != observed["plan"]:
        raise AuditError("prospective plan crosslink changed")
    observed["data_preparer_review"] = validate_preparer_review(
        HERE / "data-preparer-review-v1.json",
        plan=observed["plan"], inputs=observed["prospective_inputs"],
        plan_review=observed["prospective_review"],
    )
    observed.update(validate_retry_prerequisites(
        plan=observed["plan"], inputs=observed["prospective_inputs"],
        plan_review=observed["prospective_review"],
    ))
    observed.update({f"accepted_{key}": value for key, value in validate_accepted_evidence(inputs).items()})
    return observed


def dependency_paths() -> dict[str, Path]:
    natural = RESULTS / "phi-granite-natural-pilot-v1"
    return {
        "coverage_prepare": RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py",
        "original_prepare": natural / "prepare_data.py",
        "rendering": natural / "mesh_rendering.py",
        "mesh_data": WORKSPACE / "research/router/research/real_kv_transfer/mesh_data.py",
    }


def verify_dependencies() -> dict[str, dict[str, Any]]:
    observed: dict[str, dict[str, Any]] = {}
    for name, path in dependency_paths().items():
        row = binding(path)
        if row["sha256"] != PINS[name]:
            raise AuditError(f"dependency changed: {name}")
        observed[name] = row
    return observed


def verify_tokenizers(original: Mapping[str, Any]) -> dict[str, Any]:
    verified: dict[str, Any] = {}
    tokenizers = original.get("tokenizers")
    if not isinstance(tokenizers, Mapping):
        raise AuditError("tokenizer inventory changed")
    for alias, raw_record in tokenizers.items():
        if not isinstance(alias, str) or not isinstance(raw_record, Mapping):
            raise AuditError("tokenizer inventory changed")
        root = Path(str(raw_record["path"]))
        rows = []
        for raw_expected in raw_record["files"]:
            if not isinstance(raw_expected, Mapping):
                raise AuditError("tokenizer file inventory changed")
            expected = dict(raw_expected)
            path = root / str(expected["name"])
            row = content_binding(path)
            if row["bytes"] != expected["bytes"] or row["sha256"] != expected["sha256"]:
                raise AuditError(f"tokenizer pin changed: {alias}/{path.name}")
            rows.append({"name": path.name, "bytes": row["bytes"], "sha256": row["sha256"]})
        verified[alias] = {"path": str(root.resolve()), "files": rows}
    return verified


def verify_parquet(original: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for raw_expected in original["corpus"]["pin"]["files"]:
        expected = dict(raw_expected)
        observed = content_binding(Path(str(expected["path"])))
        if observed["bytes"] != expected["bytes"] or observed["sha256"] != expected["sha256"]:
            raise AuditError("corpus parquet pin changed")
        rows.append(observed)
    return rows


def _balanced(rows: list[Mapping[str, Any]], split: str, per_stratum: int) -> None:
    if any(row.get("study_split") != split for row in rows):
        raise AuditError("study split changed")
    for bucket in BUCKETS:
        for label in STRATA:
            count = sum(
                row.get("prefix_bucket") == bucket
                and row.get("granite_prefix_quantile_stratum") == label
                for row in rows
            )
            if count != per_stratum:
                raise AuditError(f"unbalanced {split}/{bucket}/{label}: {count}")


def validate_selection(payload: Mapping[str, Any]) -> None:
    train = payload.get("candidate_training_cases")
    dev = payload.get("candidate_validation_cases")
    if (
        payload.get("schema") != "qwen-granite-coverage-2048-data-availability-audit/v1"
        or payload.get("selection_seed") != SELECTION_SEED
        or payload.get("runtime_seed") != RUNTIME_SEED
    ):
        raise AuditError("audit identity changed")
    if not isinstance(train, list) or len(train) != TRAIN_CASES or not isinstance(dev, list) or len(dev) != DEV_CASES:
        raise AuditError("candidate inventory changed")
    all_rows = [*train, *dev]
    if (
        len({row.get("id") for row in all_rows}) != SOURCE_CASES
        or len({row.get("article_sha256") for row in all_rows}) != SOURCE_CASES
    ):
        raise AuditError("candidate identity overlap")
    _balanced(train, "training", TRAIN_PER_STRATUM)
    _balanced(dev, "candidate_validation", DEV_PER_STRATUM)
    order = payload.get("training_order")
    expected_ids = sorted(
        (str(row["id"]) for row in train),
        key=lambda case_id: (
            hashlib.sha256(f"{SELECTION_SEED}:training-order:{case_id}".encode()).hexdigest(),
            case_id,
        ),
    )
    if (
        not isinstance(order, list)
        or len(order) != TRAIN_CASES
        or [row.get("step") for row in order] != list(range(1, TRAIN_CASES + 1))
        or [row.get("case_id") for row in order] != expected_ids
        or any(row.get("epoch") != 1 for row in order)
        or payload.get("training_order_sha256") != canonical(order)
    ):
        raise AuditError("training order changed")
    wrong = payload.get("wrong_source_ids")
    evidence = payload.get("wrong_source_evidence")
    if (
        not isinstance(wrong, Mapping)
        or set(wrong) != {row["id"] for row in dev}
        or set(wrong.values()) != set(wrong)
        or any(case_id == donor_id for case_id, donor_id in wrong.items())
        or not isinstance(evidence, list)
        or len(evidence) != DEV_CASES
    ):
        raise AuditError("wrong-source plan changed")
    dev_by_id = {row["id"]: row for row in dev}
    for row in evidence:
        case = dev_by_id[row["case_id"]]
        donor = dev_by_id[row["donor_case_id"]]
        if (
            wrong[case["id"]] != donor["id"]
            or case["prefix_bucket"] != donor["prefix_bucket"]
            or case["article_sha256"] == donor["article_sha256"]
            or row.get("case_article_sha256") != case["article_sha256"]
            or row.get("donor_article_sha256") != donor["article_sha256"]
            or row.get("prefix_bucket") != case["prefix_bucket"]
            or row.get("method") != "cyclic_next_within_bucket"
        ):
            raise AuditError("wrong-source evidence changed")
    if not _false_flags(payload):
        raise AuditError("audit flags changed")
    if (
        payload.get("availability_only") is not True
        or payload.get("selection_outcome_blind") is not True
        or payload.get("outcome_fields_read_for_selection") is not False
        or payload.get("model_forward_performed") is not False
        or payload.get("dev_evaluation_performed") is not False
        or payload.get("tensor_cache_read") is not False
        or payload.get("gpu_used") is not False
        or payload.get("network_used") is not False
    ):
        raise AuditError("audit scope changed")
    expected_exposure = {
        "accepted_fit_articles": 20,
        "accepted_fit_overlap": 0,
        "prior_generalization_articles": 64,
        "prior_generalization_overlap": 0,
        "accepted_extension_articles": 576,
        "accepted_extension_overlap": 0,
        "all_recorded_studies_excluded": True,
    }
    projection = payload.get("storage_projection")
    if not isinstance(projection, Mapping):
        raise AuditError("storage projection changed")
    raw_prefixes = [row.get("render_checks", {}).get("qwen3", {}).get("prefix_tokens") for row in all_rows]
    if any(type(value) is not int or value <= 0 for value in raw_prefixes):
        raise AuditError("Qwen prefix inventory changed")
    prefixes = [int(value) for value in raw_prefixes]
    qwen_tokens = exact_int(projection, "qwen_source_prefix_tokens")
    source_raw = exact_int(projection, "source_capture_raw_bytes")
    native_raw = exact_int(projection, "native_reference_raw_bytes")
    endpoint_raw = exact_int(projection, "endpoint_checkpoint_raw_bytes")
    new_raw = exact_int(projection, "new_tensor_raw_bytes")
    serialized = math.ceil(new_raw * 1.10) + NEW_TENSOR_FILES * (2 << 20)
    if (
        payload.get("selection_chronology") != ["candidate_validation", "training"]
        or payload.get("explicit_exposure_checks") != expected_exposure
        or qwen_tokens != sum(prefixes)
        or payload.get("source_prefix_tokens_total") != qwen_tokens
        or projection.get("cases") != SOURCE_CASES
        or projection.get("minimum_prefix_tokens") != min(prefixes)
        or projection.get("maximum_prefix_tokens") != max(prefixes)
        or projection.get("source_capture_files") != SOURCE_CASES
        or projection.get("source_layers") != 36
        or projection.get("source_width") != 2048
        or projection.get("bytes_per_value") != 4
        or source_raw != qwen_tokens * 36 * 2048 * 4
        or projection.get("native_reference_files") != DEV_CASES
        or projection.get("native_reference_shape") != [1, 64, 49159]
        or native_raw != DEV_CASES * 64 * 49159 * 4
        or projection.get("endpoint_checkpoint_files") != 1
        or projection.get("endpoint_parameters") != 69_079_040
        or endpoint_raw != 278_282_560
        or projection.get("new_tensor_files") != NEW_TENSOR_FILES
        or new_raw != source_raw + native_raw + endpoint_raw
        or projection.get("serialized_tensor_bytes_upper_bound") != serialized
        or projection.get("disk_reserve_bytes") != DISK_RESERVE_BYTES
        or projection.get("minimum_free_bytes") != serialized + DISK_RESERVE_BYTES
        or projection.get("optimizer_checkpoint_files") != 0
        or projection.get("runtime_adamw_parameter_gradient_two_moment_bytes") != 1_105_264_640
        or payload.get("projected_new_tensor_raw_bytes") != new_raw
    ):
        raise AuditError("storage projection changed")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise AuditError("audit payload digest changed")


def select_candidates(
    coverage: Any,
    *,
    proof: Any,
    parquet: list[Path],
    pin_path: Path,
    mesh_data: Any,
    rendering: Any,
    tokenizers: Mapping[str, Any],
    original_prepare: Any,
    unavailable: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dev = coverage.select_matched(
        split="dev", study_split="candidate_validation", per_stratum=DEV_PER_STRATUM,
        candidate_count=3900, proof=proof, parquet_paths=parquet, pin_path=pin_path,
        mesh_data=mesh_data, rendering=rendering, tokenizers=tokenizers,
        original_prepare=original_prepare, unavailable=unavailable,
    )
    training = coverage.select_matched(
        split="train", study_split="training", per_stratum=TRAIN_PER_STRATUM,
        candidate_count=TRAIN_CANDIDATE_POOL, proof=proof, parquet_paths=parquet, pin_path=pin_path,
        mesh_data=mesh_data, rendering=rendering, tokenizers=tokenizers,
        original_prepare=original_prepare, unavailable=unavailable,
    )
    return training, dev


def audit() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prospective = validate_prospective_inputs()
    dependencies = verify_dependencies()
    natural = RESULTS / "phi-granite-natural-pilot-v1"
    original_path = natural / "cases-v1.json"
    original = json.loads(original_path.read_text())
    dependencies["original_cases"] = binding(original_path)
    fit_path = RESULTS / "qwen-granite-adapter-fit-v1/cases-v1.json"
    generalization_path = RESULTS / "qwen-granite-generalization-v1/upload-v1/cases-v1.json"
    extension_path = RESULTS / "qwen-granite-coverage-extension-v1/data-v1/cases-v1.json"
    dependencies["accepted_qwen_granite_fit_cases"] = binding(fit_path)
    dependencies["accepted_qwen_granite_generalization_cases"] = binding(generalization_path)
    dependencies["accepted_qwen_granite_coverage_extension_cases"] = binding(extension_path)
    fit_articles = article_identities(json.loads(fit_path.read_text()))
    generalization = json.loads(generalization_path.read_text())
    generalization_articles = {row["article_sha256"] for row in generalization["validation_cases"]}
    extension_articles = article_identities(json.loads(extension_path.read_text()))
    if len(fit_articles) != 20 or len(generalization_articles) != 64 or len(extension_articles) != 576:
        raise AuditError("accepted Qwen-to-Granite exposure inventory changed")
    tokenizers_proof = verify_tokenizers(original)
    parquet_proof = verify_parquet(original)
    exposed, exposure_inputs = exposure_registry()
    exposure_before = set(exposed)
    if (
        not fit_articles <= exposure_before
        or not generalization_articles <= exposure_before
        or not extension_articles <= exposure_before
    ):
        raise AuditError("explicit Qwen-to-Granite exposure missing from registry")

    paths = dependency_paths()
    coverage = load(paths["coverage_prepare"], "coverage_2048_prepare")
    original_prepare = load(paths["original_prepare"], "coverage_2048_original_prepare")
    mesh_data = load(paths["mesh_data"], "coverage_2048_mesh_data")
    rendering = load(paths["rendering"], "coverage_2048_rendering")
    coverage.SEED = SELECTION_SEED
    proof = coverage.reference_quartiles(original)
    from transformers import AutoTokenizer
    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            Path(record["path"]), local_files_only=True, use_fast=True
        )
        for alias, record in original["tokenizers"].items()
    }
    parquet = [Path(record["path"]) for record in original["corpus"]["pin"]["files"]]
    pin_path = RESULTS / "data-scale-v1/corpus-pin.json"
    dependencies["corpus_pin"] = binding(pin_path)
    training, dev = select_candidates(
        coverage, proof=proof, parquet=parquet, pin_path=pin_path, mesh_data=mesh_data,
        rendering=rendering, tokenizers=tokenizers, original_prepare=original_prepare,
        unavailable=exposed,
    )
    selected_articles = {row["article_sha256"] for row in (*training, *dev)}
    if selected_articles & exposure_before:
        raise AuditError("selected article was historically exposed")
    prefixes = [int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in (*training, *dev)]
    ordered_ids = sorted(
        (row["id"] for row in training),
        key=lambda case_id: (
            hashlib.sha256(f"{SELECTION_SEED}:training-order:{case_id}".encode()).hexdigest(),
            case_id,
        ),
    )
    training_order = [
        {"step": index, "epoch": 1, "case_id": case_id}
        for index, case_id in enumerate(ordered_ids, 1)
    ]
    wrong_source_ids: dict[str, str] = {}
    wrong_source_evidence = []
    for bucket in BUCKETS:
        bucket_rows = [row for row in dev if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            wrong_source_ids[row["id"]] = donor["id"]
            wrong_source_evidence.append({
                "case_id": row["id"], "case_article_sha256": row["article_sha256"],
                "donor_case_id": donor["id"], "donor_article_sha256": donor["article_sha256"],
                "prefix_bucket": bucket, "method": "cyclic_next_within_bucket",
            })
    source_raw = sum(prefixes) * 36 * 2048 * 4
    native_raw = DEV_CASES * 64 * 49159 * 4
    endpoint_raw = 278_282_560
    new_raw = source_raw + native_raw + endpoint_raw
    serialized = math.ceil(new_raw * 1.10) + NEW_TENSOR_FILES * (2 << 20)
    payload: dict[str, Any] = {
        "schema": "qwen-granite-coverage-2048-data-availability-audit/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "availability_retry": prospective["retry_review"],
        "predecessor_failure": prospective["predecessor_failure"],
        "training_candidate_availability": {
            "observed_unique_train_articles": TRAIN_CANDIDATE_POOL,
            "bound_role": "exhaustive_observed_train_article_availability",
            "scientific_cohort_change": False,
            "selection_algorithm_changed": False,
        },
        "candidate_training_cases": training,
        "candidate_training_count": TRAIN_CASES,
        "training_candidate_ids": [row["id"] for row in training],
        "training_candidate_ids_sha256": canonical([row["id"] for row in training]),
        "training_order": training_order,
        "training_order_sha256": canonical(training_order),
        "candidate_validation_cases": dev,
        "candidate_validation_count": DEV_CASES,
        "dev_candidate_ids": [row["id"] for row in dev],
        "dev_candidate_ids_sha256": canonical([row["id"] for row in dev]),
        "wrong_source_ids": wrong_source_ids,
        "wrong_source_evidence": wrong_source_evidence,
        "granite_prefix_quartile_matching": proof,
        "exposed_article_count_before_selection": len(exposure_before),
        "exposed_article_identities_sha256": canonical(sorted(exposure_before)),
        "candidate_article_overlap_with_exposures": 0,
        "explicit_exposure_checks": {
            "accepted_fit_articles": 20, "accepted_fit_overlap": 0,
            "prior_generalization_articles": 64, "prior_generalization_overlap": 0,
            "accepted_extension_articles": 576, "accepted_extension_overlap": 0,
            "all_recorded_studies_excluded": True,
        },
        "selection_chronology": ["candidate_validation", "training"],
        "storage_projection": {
            "cases": SOURCE_CASES,
            "source_capture_files": SOURCE_CASES,
            "source_layers": 36,
            "source_width": 2048,
            "bytes_per_value": 4,
            "minimum_prefix_tokens": min(prefixes),
            "maximum_prefix_tokens": max(prefixes),
            "qwen_source_prefix_tokens": sum(prefixes),
            "source_capture_raw_bytes": source_raw,
            "native_reference_files": DEV_CASES,
            "native_reference_shape": [1, 64, 49159],
            "native_reference_raw_bytes": native_raw,
            "endpoint_checkpoint_files": 1,
            "endpoint_parameters": 69_079_040,
            "endpoint_checkpoint_raw_bytes": endpoint_raw,
            "new_tensor_files": NEW_TENSOR_FILES,
            "new_tensor_raw_bytes": new_raw,
            "serialized_tensor_bytes_upper_bound": serialized,
            "serialization_formula": "ceil(raw_bytes*1.10)+new_tensor_files*2MiB",
            "disk_reserve_bytes": DISK_RESERVE_BYTES,
            "minimum_free_bytes": serialized + DISK_RESERVE_BYTES,
            "optimizer_checkpoint_files": 0,
            "runtime_adamw_parameter_gradient_two_moment_bytes": 1_105_264_640,
        },
        "source_prefix_tokens_total": sum(prefixes),
        "projected_new_tensor_raw_bytes": new_raw,
        "candidate_order_deterministic": True,
        "selection_outcome_blind": True,
        "outcome_fields_read_for_selection": False,
        "availability_only": True,
        "model_forward_performed": False,
        "dev_evaluation_performed": False,
        "tensor_cache_read": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    validate_selection(payload)
    registry = {
        "schema": "qwen-granite-coverage-2048-exclusion-registry/v1",
        "selection_seed": SELECTION_SEED,
        "article_sha256s": sorted(exposure_before),
        "article_count": len(exposure_before),
        "article_sha256s_digest": canonical(sorted(exposure_before)),
        "identity_input_files": exposure_inputs,
        "identity_input_file_count": len(exposure_inputs),
        "singular_identity_keys": sorted(SINGULAR_KEYS),
        "plural_identity_keys": sorted(PLURAL_KEYS),
        **FLAGS,
    }
    dependency_receipt = {
        "schema": "qwen-granite-coverage-2048-data-audit-dependencies/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "prospective_bindings": prospective,
        "dependencies": dependencies,
        "tokenizers": tokenizers_proof,
        "parquet_files": parquet_proof,
        "exclusion_registry_input_count": len(exposure_inputs),
        **FLAGS,
    }
    return payload, registry, dependency_receipt


def validate_only() -> dict[str, Any]:
    prospective = validate_prospective_inputs()
    dependencies = verify_dependencies()
    original = json.loads((RESULTS / "phi-granite-natural-pilot-v1/cases-v1.json").read_text())
    tokenizers = verify_tokenizers(original)
    parquet = verify_parquet(original)
    return {
        "schema": "qwen-granite-coverage-2048-data-preparer-validation/v1",
        "cpu_validation_passed": True,
        "selection_performed": False,
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "prospective_bindings": prospective,
        "dependency_bindings": dependencies,
        "tokenizers_verified": sorted(tokenizers),
        "parquet_files_verified": len(parquet),
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def publish_outputs(
    output: Path,
    payload: Mapping[str, Any],
    registry: Mapping[str, Any],
    dependencies: Mapping[str, Any],
) -> None:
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
        for name, value in (
            ("candidate-selection-audit-v1.json", payload),
            ("exclusion-registry-v1.json", registry),
            ("dependency-bindings-v1.json", dependencies),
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
    parser.add_argument("--output-directory", type=Path, default=HERE / "data-audit-availability-retry-v1")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.validate_only:
        print(json.dumps(validate_only(), sort_keys=True))
        return 0
    payload, registry, dependencies = audit()
    publish_outputs(args.output_directory, payload, registry, dependencies)
    print(json.dumps({"training": TRAIN_CASES, "dev": DEV_CASES, "excluded": registry["article_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
