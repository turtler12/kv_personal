"""Prepare the fixed 960-case Qwen-to-Granite coverage cohort."""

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
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
WORKSPACE = RESULTS.parent.parent
PREDECESSOR = RESULTS / "qwen-granite-coverage-1920-v1"
SELECTION_SEED = 2026100301
RUNTIME_SEED = 2026100222
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
TOKENIZER_ALIASES = ("granite", "olmo2", "phi3", "qwen3")
TRAIN_PER_STRATUM = 120
DEV_PER_STRATUM = 8
TRAIN_CASES = 960
DEV_CASES = 64
SOURCE_CASES = TRAIN_CASES + DEV_CASES
NEW_TENSOR_FILES = SOURCE_CASES + DEV_CASES + 1
DISK_RESERVE_BYTES = 30 << 30
PLAN_SHA256 = "1c7ddbc28a42d4bab1a2b18b7e9552c88b9cbe9f3a79328986c516a8f203c6a4"
INPUTS_SHA256 = "ea61f39c9f9c5aeb5e76fbfbebddbeb66b789294c98327df4ca1353b600f6410"
REVIEW_SHA256 = "303fbede35b7c61a445bab3ab3ea7d4f5be51a04e8bb3ef1d3d390d127230d56"
PREDECESSOR_PREPARER_SHA256 = (
    "6fc8d3b71f90d7766f2d160d92e85ba1df53b01d556a37c43476ddfc49e2b5e1"
)
PREDECESSOR_TEST_SHA256 = (
    "d9d6a43283ce0b45c6802ca4ade664fb315a193ad34861d130d91b2e38ab4ee5"
)
PREDECESSOR_REVIEW_SHA256 = (
    "d9c496e92c321dc2fb65e9cd6aca74dd86255bb208ad02f07a6ef640a2592ffc"
)
PREDECESSOR_FAILURE_SHA256 = (
    "83b0b1cc66805e7b2ae5262d85ec064f7f0cb356a14fdd9821c0da3c1481693f"
)
ORIGINAL_FAILURE_SHA256 = (
    "ddedbf6a8e0d161e0d6bba9b7e0f470bc00d91704c363b709b551a1253311dee"
)
REPAIR_NOTE_SHA256 = "a11a67143ba8352a3efaeb6e137adea284aff80c766bc288a4647379b61e2a32"
TRAIN_CANDIDATE_POOLS = {1200: 19436, 2400: 18604}
DEV_CANDIDATE_POOL = 3900
AVAILABLE_BY_SPLIT_PREFIX = {
    "dev": {1200: 4126, 2400: 3940},
    "train": {1200: 19436, 2400: 18604},
}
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
    "article_sha256",
    "case_article_sha256",
    "donor_article_sha256",
    "wrong_source_article_sha256",
    "source_article_sha256",
}
PLURAL_KEYS = {
    "article_sha256s",
    "candidate_article_sha256s",
    "historical_article_sha256s",
    "exposed_article_sha256s",
    "article_identities",
}


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise AuditError(f"not a regular file: {path}")
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def binding_from_raw(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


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
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuditError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def article(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    ):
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
            elif (key in PLURAL_KEYS or key.endswith("article_sha256s")) and isinstance(
                child, list
            ):
                found.update(
                    item for raw in child if (item := article(raw)) is not None
                )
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
            dependencies.append(
                {**binding_from_raw(path, raw), "article_identities": len(found)}
            )
    if not exposed or not dependencies:
        raise AuditError("historical exposure registry is empty")
    return exposed, dependencies


def _false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def _same_binding(observed: Any, expected: Mapping[str, Any]) -> bool:
    return isinstance(observed, Mapping) and all(
        observed.get(key) == expected[key] for key in ("bytes", "sha256")
    )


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
        "accepted_extension_plan",
        "comparison",
        "endpoint_freeze",
        "endpoint_metadata",
        "evaluation_acceptance",
        "evaluation_physical_closure",
        "evaluation_result",
        "exact_pool_availability_failure",
        "initial_availability_failure",
        "stopped_2048_plan",
        "training_acceptance",
        "training_physical_closure",
        "training_result",
        "stopped_1920_plan",
        "stopped_1920_prospective_inputs",
        "stopped_1920_plan_review",
        "stopped_1920_original_availability_failure",
        "stopped_1920_reservation_retry_failure",
        "selected_row_reservation_repair",
        "reservation_retry_preparer",
        "reservation_retry_tests",
        "reservation_retry_review",
        "h_fresh_dev_candidate",
        "h_fresh_dev_acceptance",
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
    if any(
        values[name].get("schema") != schema
        for name, schema in expected_schemas.items()
    ):
        raise AuditError("accepted evidence schema changed")
    if (
        values["training_acceptance"].get("verdict")
        != "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE"
        or values["evaluation_acceptance"].get("verdict")
        != "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE"
        or values["training_acceptance"].get("approved") is not True
        or values["evaluation_acceptance"].get("approved") is not True
        or values["training_physical_closure"].get("verdict")
        != "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE"
        or values["evaluation_physical_closure"].get("verdict")
        != "PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE"
        or values["training_physical_closure"].get("contains_tensors") is not False
        or values["evaluation_physical_closure"].get("contains_tensors") is not False
        or values["comparison"].get("classification")
        != "QWEN_GRANITE_COVERAGE_EXTENSION_SUPPORTED"
        or not all(_false_flags(values[name]) for name in expected_schemas)
    ):
        raise AuditError("accepted evidence verdict or flags changed")
    if (
        values["initial_availability_failure"].get("schema")
        != "qwen-granite-coverage-2048-data-availability-failure/v1"
        or values["initial_availability_failure"].get("published_selection")
        is not False
        or values["initial_availability_failure"].get("tensor_values_read") is not False
        or values["initial_availability_failure"].get(
            "reported_available_unique_train_articles"
        )
        != 19436
        or values["exact_pool_availability_failure"].get("schema")
        != "qwen-granite-coverage-2048-data-availability-retry-failure/v1"
        or values["exact_pool_availability_failure"].get("published_selection")
        is not False
        or values["exact_pool_availability_failure"].get("tensor_values_read")
        is not False
        or values["exact_pool_availability_failure"].get(
            "available_short_prefix_quartiles"
        )
        != {"q1": 251, "q2": 638, "q3": 1195, "q4": 827}
        or not _false_flags(values["initial_availability_failure"])
        or not _false_flags(values["exact_pool_availability_failure"])
    ):
        raise AuditError("stopped availability evidence changed")
    if (
        values["stopped_1920_original_availability_failure"].get("schema")
        != "qwen-granite-coverage-1920-data-availability-failure/v1"
        or values["stopped_1920_original_availability_failure"].get(
            "available_per_quartile"
        )
        != {"q1": 19, "q2": 20, "q3": 37, "q4": 119}
        or values["stopped_1920_reservation_retry_failure"].get("schema")
        != "qwen-granite-coverage-1920-reservation-retry-data-availability-failure/v1"
        or values["stopped_1920_reservation_retry_failure"].get(
            "available_per_quartile"
        )
        != {"q1": 125, "q2": 603, "q3": 642, "q4": 415}
        or values["stopped_1920_reservation_retry_failure"].get(
            "required_per_quartile"
        )
        != 240
        or any(
            value.get("output_directory_exists") is not False
            or value.get("tensor_values_read") is not False
            or value.get("model_forward_performed") is not False
            or value.get("gpu_used") is not False
            or value.get("network_used") is not False
            or not _false_flags(value)
            for value in (
                values["stopped_1920_original_availability_failure"],
                values["stopped_1920_reservation_retry_failure"],
            )
        )
    ):
        raise AuditError("stopped 1920 availability evidence changed")
    h_candidate = values["h_fresh_dev_candidate"]
    h_acceptance = values["h_fresh_dev_acceptance"]
    if (
        h_candidate.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-preparation/v1"
        or h_acceptance.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1"
        or h_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or h_acceptance.get("approved") is not True
        or h_acceptance.get("final_dev_frozen") is not True
        or h_acceptance.get("cases") != 64
        or h_acceptance.get("ordered_case_ids_sha256")
        != "68e6aef0370f3187e590998588d2f6f1b5ae64ae499a79f1b287f00259b129ef"
        or h_acceptance.get("candidate") != observed["h_fresh_dev_candidate"]
        or not _false_flags(h_acceptance)
    ):
        raise AuditError("accepted H fresh DEV evidence changed")
    if (
        not _same_binding(
            values["training_acceptance"].get("result"), observed["training_result"]
        )
        or not _same_binding(
            values["training_acceptance"].get("physical_closure"),
            observed["training_physical_closure"],
        )
        or not _same_binding(
            values["evaluation_acceptance"].get("result"), observed["evaluation_result"]
        )
        or not _same_binding(
            values["evaluation_acceptance"].get("physical_closure"),
            observed["evaluation_physical_closure"],
        )
        or not _same_binding(
            values["comparison"].get("result"), observed["evaluation_result"]
        )
        or not _same_binding(
            values["comparison"].get("physical_closure"),
            observed["evaluation_physical_closure"],
        )
        or not _same_binding(
            values["comparison"].get("execution_acceptance"),
            observed["evaluation_acceptance"],
        )
        or not _same_binding(
            values["training_result"].get("endpoint"), observed["endpoint_metadata"]
        )
        or not _same_binding(
            values["endpoint_freeze"].get("endpoint"), observed["endpoint_metadata"]
        )
        or values["endpoint_metadata"].get("checkpoint")
        != inputs.get("accepted_endpoint_checkpoint")
        or not _same_binding(
            values["training_physical_closure"].get("endpoint"),
            inputs["accepted_endpoint_checkpoint"],
        )
        or not _same_binding(
            values["training_physical_closure"].get("result"),
            observed["training_result"],
        )
        or not _same_binding(
            values["evaluation_physical_closure"].get("result"),
            observed["evaluation_result"],
        )
        or values["training_result"].get("training_performed") is not True
        or values["training_result"].get("dev_evaluation_performed") is not False
        or values["evaluation_result"].get("training_performed") is not False
        or values["evaluation_result"].get("dev_evaluation_performed") is not True
        or values["training_physical_closure"].get("strict_zero_cleanup") is not True
        or values["evaluation_physical_closure"].get("strict_zero_cleanup") is not True
    ):
        raise AuditError("accepted evidence crosslink changed")
    return observed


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
        or (REVIEW_SHA256 and observed["prospective_review"]["sha256"] != REVIEW_SHA256)
    ):
        raise AuditError("prospective study binding changed")
    if (
        inputs.get("schema") != "qwen-granite-coverage-960-prospective-inputs/v1"
        or inputs.get("state") != "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED"
        or inputs.get("selection_seed") != SELECTION_SEED
        or inputs.get("runtime_seed") != RUNTIME_SEED
        or inputs.get("fixed_counts")
        != {
            "added_updates": 960,
            "cumulative_updates": 1536,
            "epochs": 1,
            "prior_updates": 576,
            "scored_tokens": 64,
            "training_cases": TRAIN_CASES,
            "training_per_bucket": 480,
            "training_per_bucket_quartile": 120,
            "validation_cases": DEV_CASES,
            "validation_per_bucket_quartile": 8,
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
        review.get("schema") != "qwen-granite-coverage-960-prospective-plan-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_COVERAGE_960_PLAN"
        or review.get("approved") is not True
        or review.get("scope") != "prospective_plan_only"
        or review.get("data_selection_approved") is not False
        or review.get("implementation_approved") is not False
        or review.get("gpu_execution_approved") is not False
        or review.get("inputs", {}).get("plan") != observed["plan"]
        or review.get("inputs", {}).get("prospective_inputs")
        != observed["prospective_inputs"]
        or not _false_flags(review)
    ):
        raise AuditError("prospective review changed")
    observed.update(
        {
            f"accepted_{key}": value
            for key, value in validate_accepted_evidence(inputs).items()
        }
    )
    return observed


def validate_h_fresh_dev_prerequisite(
    acceptance_path: Path, candidate_path: Path
) -> tuple[dict[str, Any], set[str]]:
    acceptance, acceptance_binding = read_regular_json(acceptance_path)
    candidate, candidate_binding = read_regular_json(candidate_path)
    expected_acceptance_keys = {
        "schema",
        "verdict",
        "approved",
        "final_dev_frozen",
        "cases",
        "candidate",
        "ordered_case_ids_sha256",
        *FLAGS,
    }
    if (
        set(acceptance) != expected_acceptance_keys
        or acceptance.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or acceptance.get("approved") is not True
        or acceptance.get("final_dev_frozen") is not True
        or acceptance.get("cases") != 64
        or acceptance.get("candidate") != candidate_binding
        or not _false_flags(acceptance)
    ):
        raise AuditError("H fresh DEV acceptance changed")
    rows = candidate.get("cases")
    case_ids = candidate.get("case_ids")
    article_ids = candidate.get("article_sha256s")
    if (
        candidate.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-preparation/v1"
        or candidate.get("selection_seed") != 2026100304
        or not isinstance(rows, list)
        or len(rows) != 64
        or not isinstance(case_ids, list)
        or case_ids != [row.get("id") for row in rows]
        or len(set(case_ids)) != 64
        or candidate.get("case_ids_sha256") != canonical(case_ids)
        or acceptance.get("ordered_case_ids_sha256") != candidate.get("case_ids_sha256")
        or article_ids != [row.get("article_sha256") for row in rows]
        or candidate.get("article_sha256s_digest") != canonical(article_ids)
        or candidate.get("selection_outcome_blind") is not True
        or candidate.get("availability_only") is not True
        or candidate.get("model_forward_performed") is not False
        or candidate.get("gpu_used") is not False
        or candidate.get("network_used") is not False
        or candidate.get("tensor_file_read") is not False
        or candidate.get("source_or_native_values_loaded") is not False
        or candidate.get("final_dev_frozen") is not False
        or not _false_flags(candidate)
    ):
        raise AuditError("H fresh DEV candidate changed")
    for bucket in BUCKETS:
        for stratum in STRATA:
            if (
                sum(
                    row.get("prefix_bucket") == bucket
                    and row.get("granite_prefix_quantile_stratum") == stratum
                    for row in rows
                )
                != DEV_PER_STRATUM
            ):
                raise AuditError("H fresh DEV balance changed")
    if any(
        row.get("split") != "dev" or row.get("study_split") != "candidate_validation"
        for row in rows
    ):
        raise AuditError("H fresh DEV split changed")
    articles = {row.get("article_sha256") for row in rows}
    if len(articles) != 64 or any(article(item) is None for item in articles):
        raise AuditError("H fresh DEV article identities changed")
    candidate_body = {
        key: value for key, value in candidate.items() if key != "payload_sha256"
    }
    if candidate.get("payload_sha256") != canonical(candidate_body):
        raise AuditError("H fresh DEV payload digest changed")
    return {
        "acceptance": acceptance_binding,
        "candidate": candidate_binding,
    }, {str(item) for item in articles}


def validate_preparer_review(
    review_path: Path,
    *,
    prospective: Mapping[str, Any],
    h_prerequisite: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    tokenizers: Mapping[str, Any],
    parquet_files: Sequence[Mapping[str, Any]],
    availability: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    predecessor_paths = {
        "predecessor_preparer": PREDECESSOR / "prepare_data_reservation_retry.py",
        "predecessor_tests": PREDECESSOR / "test_prepare_data_reservation_retry.py",
        "predecessor_review": PREDECESSOR
        / "data-preparer-reservation-retry-review-v1.json",
        "predecessor_failure": PREDECESSOR
        / "data-availability-reservation-retry-failure-v1.json",
        "original_failure": PREDECESSOR
        / "data-availability-failure-v1.json",
        "repair_note": PREDECESSOR / "SELECTION-RESERVATION-REPAIR.md",
    }
    observed = {name: binding(path) for name, path in predecessor_paths.items()}
    if (
        observed["predecessor_preparer"]["sha256"]
        != PREDECESSOR_PREPARER_SHA256
        or observed["predecessor_tests"]["sha256"] != PREDECESSOR_TEST_SHA256
        or observed["predecessor_review"]["sha256"] != PREDECESSOR_REVIEW_SHA256
        or observed["predecessor_failure"]["sha256"] != PREDECESSOR_FAILURE_SHA256
        or observed["original_failure"]["sha256"]
        != ORIGINAL_FAILURE_SHA256
        or observed["repair_note"]["sha256"] != REPAIR_NOTE_SHA256
    ):
        raise AuditError("960 predecessor lineage changed")
    predecessor_review, _ = read_regular_json(predecessor_paths["predecessor_review"])
    predecessor_failure, _ = read_regular_json(predecessor_paths["predecessor_failure"])
    original_failure, _ = read_regular_json(
        predecessor_paths["original_failure"]
    )
    if (
        predecessor_review.get("schema")
        != "qwen-granite-coverage-1920-reservation-retry-preparer-review/v1"
        or predecessor_review.get("verdict")
        != "APPROVE_METADATA_ONLY_SELECTED_ROW_RESERVATION_RETRY"
        or predecessor_review.get("approved") is not True
        or predecessor_review.get("preparer") != observed["predecessor_preparer"]
        or predecessor_review.get("tests") != observed["predecessor_tests"]
        or predecessor_review.get("predecessor_failure")
        != observed["original_failure"]
        or predecessor_review.get("repair_note") != observed["repair_note"]
        or not _false_flags(predecessor_review)
        or predecessor_failure.get("schema")
        != "qwen-granite-coverage-1920-reservation-retry-data-availability-failure/v1"
        or predecessor_failure.get("available_per_quartile")
        != {"q1": 125, "q2": 603, "q3": 642, "q4": 415}
        or predecessor_failure.get("required_per_quartile") != 240
        or predecessor_failure.get("output_directory_exists") is not False
        or not _false_flags(predecessor_failure)
        or original_failure.get("schema")
        != "qwen-granite-coverage-1920-data-availability-failure/v1"
        or original_failure.get("available_per_quartile")
        != {"q1": 19, "q2": 20, "q3": 37, "q4": 119}
        or original_failure.get("output_directory_exists") is not False
        or not _false_flags(original_failure)
    ):
        raise AuditError("960 predecessor evidence changed")
    review, review_binding = read_regular_json(review_path)
    expected_keys = {
        "schema",
        "verdict",
        "approved",
        "preparer",
        "tests",
        "plan",
        "prospective_inputs",
        "prospective_plan_review",
        "h_fresh_dev_acceptance",
        "h_fresh_dev_candidate",
        "initial_availability_failure",
        "exact_pool_availability_failure",
        "dependencies",
        "tokenizers",
        "parquet_files",
        "candidate_pool_availability",
        *observed,
        *FLAGS,
    }
    if (
        set(review) != expected_keys
        or review.get("schema")
        != "qwen-granite-coverage-960-data-preparer-review/v1"
        or review.get("verdict")
        != "APPROVE_METADATA_ONLY_COVERAGE_960_PREPARER"
        or review.get("approved") is not True
        or review.get("preparer") != binding(HERE / "prepare_data.py")
        or review.get("tests") != binding(HERE / "test_prepare_data.py")
        or review.get("plan") != prospective.get("plan")
        or review.get("prospective_inputs") != prospective.get("prospective_inputs")
        or review.get("prospective_plan_review")
        != prospective.get("prospective_review")
        or review.get("h_fresh_dev_acceptance")
        != h_prerequisite.get("acceptance")
        or review.get("h_fresh_dev_candidate") != h_prerequisite.get("candidate")
        or review.get("initial_availability_failure")
        != prospective.get("accepted_initial_availability_failure")
        or review.get("exact_pool_availability_failure")
        != prospective.get("accepted_exact_pool_availability_failure")
        or review.get("dependencies") != dependencies
        or review.get("tokenizers") != tokenizers
        or review.get("parquet_files") != parquet_files
        or review.get("candidate_pool_availability") != availability
        or any(review.get(name) != row for name, row in observed.items())
        or not _false_flags(review)
    ):
        raise AuditError("960 data preparer review changed")
    return review_binding, observed

def dependency_paths() -> dict[str, Path]:
    natural = RESULTS / "phi-granite-natural-pilot-v1"
    return {
        "coverage_prepare": RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py",
        "original_prepare": natural / "prepare_data.py",
        "rendering": natural / "mesh_rendering.py",
        "mesh_data": WORKSPACE
        / "research/router/research/real_kv_transfer/mesh_data.py",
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
    if not isinstance(tokenizers, Mapping) or set(tokenizers) != set(TOKENIZER_ALIASES):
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
            rows.append(
                {"name": path.name, "bytes": row["bytes"], "sha256": row["sha256"]}
            )
        verified[alias] = {"path": str(root.resolve()), "files": rows}
    return verified


def verify_parquet(original: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for raw_expected in original["corpus"]["pin"]["files"]:
        expected = dict(raw_expected)
        observed = content_binding(Path(str(expected["path"])))
        if (
            observed["bytes"] != expected["bytes"]
            or observed["sha256"] != expected["sha256"]
        ):
            raise AuditError("corpus parquet pin changed")
        rows.append(observed)
    return rows


def verified_data_dependencies() -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, set[str]],
]:
    """Read every selection dependency once and return its reviewed evidence."""
    dependencies = verify_dependencies()
    paths = {
        "original_cases": RESULTS / "phi-granite-natural-pilot-v1/cases-v1.json",
        "accepted_qwen_granite_fit_cases": RESULTS
        / "qwen-granite-adapter-fit-v1/cases-v1.json",
        "accepted_qwen_granite_generalization_cases": RESULTS
        / "qwen-granite-generalization-v1/upload-v1/cases-v1.json",
        "accepted_qwen_granite_coverage_extension_cases": RESULTS
        / "qwen-granite-coverage-extension-v1/data-v1/cases-v1.json",
        "corpus_pin": RESULTS / "data-scale-v1/corpus-pin.json",
    }
    values: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        value, row = read_regular_json(path)
        values[name] = value
        dependencies[name] = row
    original = values["original_cases"]
    if values["corpus_pin"] != original.get("corpus", {}).get("pin"):
        raise AuditError("corpus pin changed")
    tokenizers = verify_tokenizers(original)
    parquet = verify_parquet(original)
    articles = {
        "fit": article_identities(values["accepted_qwen_granite_fit_cases"]),
        "generalization": {
            str(row["article_sha256"])
            for row in values["accepted_qwen_granite_generalization_cases"].get(
                "validation_cases", []
            )
        },
        "extension": article_identities(
            values["accepted_qwen_granite_coverage_extension_cases"]
        ),
    }
    if any(article(item) is None for group in articles.values() for item in group):
        raise AuditError("accepted article identity changed")
    if {name: len(group) for name, group in articles.items()} != {
        "fit": 20,
        "generalization": 64,
        "extension": 576,
    }:
        raise AuditError("accepted Qwen-to-Granite exposure inventory changed")
    return original, dependencies, tokenizers, parquet, articles


def verify_candidate_pool_availability(
    mesh_data: Any, *, parquet: list[Path], pin_path: Path
) -> dict[str, Any]:
    observed: dict[str, dict[str, int]] = {"dev": {}, "train": {}}
    for split, pools in AVAILABLE_BY_SPLIT_PREFIX.items():
        for prefix_chars, expected in pools.items():
            try:
                mesh_data.load_wikitext_cases(
                    parquet,
                    split=split,
                    count=expected + 1,
                    seed=SELECTION_SEED,
                    prefix_chars=prefix_chars,
                    continuation_chars=2500,
                    pin_path=pin_path,
                )
            except ValueError as error:
                if str(error) != (
                    f"requested {expected + 1} unique {split} articles, found {expected}"
                ):
                    raise AuditError(
                        "candidate pool availability preflight changed"
                    ) from error
            else:
                raise AuditError("candidate pool availability unexpectedly increased")
            observed[split][str(prefix_chars)] = expected
    return {
        "schema": "qwen-granite-coverage-960-candidate-pool-availability/v1",
        "selection_seed": SELECTION_SEED,
        "continuation_chars": 2500,
        "observed": observed,
        "dev_candidate_count_by_prefix_chars": {"1200": 3900, "2400": 3900},
        "train_candidate_count_by_prefix_chars": {
            str(key): value for key, value in TRAIN_CANDIDATE_POOLS.items()
        },
        "selection_performed": False,
        **FLAGS,
    }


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
        payload.get("schema")
        != "qwen-granite-coverage-960-data-availability-audit/v1"
        or payload.get("selection_seed") != SELECTION_SEED
        or payload.get("runtime_seed") != RUNTIME_SEED
    ):
        raise AuditError("audit identity changed")
    if (
        not isinstance(train, list)
        or len(train) != TRAIN_CASES
        or not isinstance(dev, list)
        or len(dev) != DEV_CASES
    ):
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
            hashlib.sha256(
                f"{SELECTION_SEED}:training-order:{case_id}".encode()
            ).hexdigest(),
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
        "frozen_h_fresh_dev_articles": 64,
        "frozen_h_fresh_dev_overlap": 0,
        "all_recorded_studies_excluded": True,
    }
    projection = payload.get("storage_projection")
    if not isinstance(projection, Mapping):
        raise AuditError("storage projection changed")
    raw_prefixes = [
        row.get("render_checks", {}).get("qwen3", {}).get("prefix_tokens")
        for row in all_rows
    ]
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
        or projection.get("runtime_adamw_parameter_gradient_two_moment_bytes")
        != 1_105_264_640
        or payload.get("projected_new_tensor_raw_bytes") != new_raw
    ):
        raise AuditError("storage projection changed")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise AuditError("audit payload digest changed")


def select_matched_prefix_pools(
    coverage: Any,
    *,
    split: str,
    study_split: str,
    per_stratum: int,
    candidate_pools: Mapping[int, int],
    proof: Any,
    parquet: list[Path],
    pin_path: Path,
    mesh_data: Any,
    rendering: Any,
    tokenizers: Mapping[str, Any],
    original_prepare: Any,
    unavailable: set[str],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for bucket, prefix_chars, lower, upper in original_prepare.BUCKETS:
        if prefix_chars not in candidate_pools:
            raise AuditError("candidate pool configuration changed")
        groups: dict[str, list[dict[str, Any]]] = {label: [] for label in STRATA}
        bucket_seen: set[str] = set()
        candidates = mesh_data.load_wikitext_cases(
            parquet,
            split=split,
            count=candidate_pools[prefix_chars],
            seed=SELECTION_SEED,
            prefix_chars=prefix_chars,
            continuation_chars=2500,
            pin_path=pin_path,
        )
        for raw in candidates:
            article_sha = str(raw["article_sha256"])
            if article_sha in unavailable or article_sha in bucket_seen:
                continue
            checks = original_prepare._render_checks(
                raw, tokenizers, rendering, lower=lower, upper=upper
            )
            if checks is None:
                continue
            row = dict(raw)
            row.update(
                {
                    "study_split": study_split,
                    "prefix_bucket": bucket,
                    "render_checks": checks,
                }
            )
            label = coverage.stratum(row, proof)
            row["granite_prefix_quantile_stratum"] = label
            groups[label].append(row)
            bucket_seen.add(article_sha)
            if all(len(groups[name]) >= per_stratum for name in STRATA):
                break
        counts = {label: len(groups[label]) for label in STRATA}
        if any(count < per_stratum for count in counts.values()):
            raise AuditError(
                f"insufficient {study_split} candidates in {bucket}: {counts}"
            )
        bucket_selected = [
            row for label in STRATA for row in groups[label][:per_stratum]
        ]
        selected.extend(bucket_selected)
        unavailable.update(str(row["article_sha256"]) for row in bucket_selected)
    return selected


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
    dev = select_matched_prefix_pools(
        coverage,
        split="dev",
        study_split="candidate_validation",
        per_stratum=DEV_PER_STRATUM,
        candidate_pools={1200: DEV_CANDIDATE_POOL, 2400: DEV_CANDIDATE_POOL},
        proof=proof,
        parquet=parquet,
        pin_path=pin_path,
        mesh_data=mesh_data,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=unavailable,
    )
    training = select_matched_prefix_pools(
        coverage,
        split="train",
        study_split="training",
        per_stratum=TRAIN_PER_STRATUM,
        candidate_pools=TRAIN_CANDIDATE_POOLS,
        proof=proof,
        parquet=parquet,
        pin_path=pin_path,
        mesh_data=mesh_data,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=unavailable,
    )
    return training, dev


def audit(
    *,
    h_acceptance_path: Path,
    h_candidate_path: Path,
    preparer_review_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prospective = validate_prospective_inputs()
    h_prerequisite, h_articles = validate_h_fresh_dev_prerequisite(
        h_acceptance_path, h_candidate_path
    )
    original, dependencies, tokenizers_proof, parquet_proof, accepted_articles = (
        verified_data_dependencies()
    )
    paths = dependency_paths()
    coverage = load(paths["coverage_prepare"], "coverage_960_prepare")
    original_prepare = load(paths["original_prepare"], "coverage_960_original_prepare")
    mesh_data = load(paths["mesh_data"], "coverage_960_mesh_data")
    rendering = load(paths["rendering"], "coverage_960_rendering")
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
    availability = verify_candidate_pool_availability(
        mesh_data, parquet=parquet, pin_path=pin_path
    )
    review_binding, predecessor_lineage = validate_preparer_review(
        preparer_review_path,
        prospective=prospective,
        h_prerequisite=h_prerequisite,
        dependencies=dependencies,
        tokenizers=tokenizers_proof,
        parquet_files=parquet_proof,
        availability=availability,
    )
    exposed, exposure_inputs = exposure_registry()
    exposure_before = set(exposed)
    if (
        not accepted_articles["fit"] <= exposure_before
        or not accepted_articles["generalization"] <= exposure_before
        or not accepted_articles["extension"] <= exposure_before
        or not h_articles <= exposure_before
    ):
        raise AuditError("explicit historical exposure missing from registry")
    training, dev = select_candidates(
        coverage,
        proof=proof,
        parquet=parquet,
        pin_path=pin_path,
        mesh_data=mesh_data,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=exposed,
    )
    (
        post_original,
        post_dependencies,
        post_tokenizers,
        post_parquet,
        post_articles,
    ) = verified_data_dependencies()
    if (
        post_original != original
        or post_dependencies != dependencies
        or post_tokenizers != tokenizers_proof
        or post_parquet != parquet_proof
        or post_articles != accepted_articles
    ):
        raise AuditError("selection dependency changed during use")
    selected_articles = {row["article_sha256"] for row in (*training, *dev)}
    if selected_articles & exposure_before:
        raise AuditError("selected article was historically exposed")
    prefixes = [
        int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in (*training, *dev)
    ]
    ordered_ids = sorted(
        (row["id"] for row in training),
        key=lambda case_id: (
            hashlib.sha256(
                f"{SELECTION_SEED}:training-order:{case_id}".encode()
            ).hexdigest(),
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
            wrong_source_evidence.append(
                {
                    "case_id": row["id"],
                    "case_article_sha256": row["article_sha256"],
                    "donor_case_id": donor["id"],
                    "donor_article_sha256": donor["article_sha256"],
                    "prefix_bucket": bucket,
                    "method": "cyclic_next_within_bucket",
                }
            )
    source_raw = sum(prefixes) * 36 * 2048 * 4
    native_raw = DEV_CASES * 64 * 49159 * 4
    endpoint_raw = 278_282_560
    new_raw = source_raw + native_raw + endpoint_raw
    serialized = math.ceil(new_raw * 1.10) + NEW_TENSOR_FILES * (2 << 20)
    payload: dict[str, Any] = {
        "schema": "qwen-granite-coverage-960-data-availability-audit/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "preparer_review": review_binding,
        "selected_row_reservation_lineage": predecessor_lineage,
        "h_fresh_dev_prerequisite": h_prerequisite,
        "stopped_availability_failures": {
            "initial": prospective["accepted_initial_availability_failure"],
            "exact_pool": prospective["accepted_exact_pool_availability_failure"],
            "stopped_1920_original": prospective[
                "accepted_stopped_1920_original_availability_failure"
            ],
            "stopped_1920_selected_row": prospective[
                "accepted_stopped_1920_reservation_retry_failure"
            ],
        },
        "training_candidate_availability": {
            "observed_unique_train_articles_by_prefix_chars": {
                str(key): value
                for key, value in AVAILABLE_BY_SPLIT_PREFIX["train"].items()
            },
            "candidate_count_by_prefix_chars": {
                str(key): value for key, value in TRAIN_CANDIDATE_POOLS.items()
            },
            "bound_role": "prefix_specific_exhaustive_train_article_availability",
            "predecessor_algorithm_reused": True,
            "selection_algorithm_changed": False,
            "fixed_per_stratum_changed_from_predecessor": True,
            "previous_per_stratum": 240,
            "required_per_stratum": TRAIN_PER_STRATUM,
            "scientific_selection_criteria_changed": True,
            "candidate_reservation_semantics": "reserve_selected_rows_only_after_balanced_bucket_pass",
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
            "accepted_fit_articles": 20,
            "accepted_fit_overlap": 0,
            "prior_generalization_articles": 64,
            "prior_generalization_overlap": 0,
            "accepted_extension_articles": 576,
            "accepted_extension_overlap": 0,
            "frozen_h_fresh_dev_articles": 64,
            "frozen_h_fresh_dev_overlap": 0,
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
        "schema": "qwen-granite-coverage-960-exclusion-registry/v1",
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
        "schema": "qwen-granite-coverage-960-data-audit-dependencies/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "prospective_bindings": prospective,
        "h_fresh_dev_prerequisite": h_prerequisite,
        "preparer_review": review_binding,
        "selected_row_reservation_lineage": predecessor_lineage,
        "candidate_pool_availability": availability,
        "dependencies": dependencies,
        "tokenizers": tokenizers_proof,
        "parquet_files": parquet_proof,
        "exclusion_registry_input_count": len(exposure_inputs),
        **FLAGS,
    }
    return payload, registry, dependency_receipt


def validate_only(
    *,
    h_acceptance_path: Path,
    h_candidate_path: Path,
    preparer_review_path: Path,
) -> dict[str, Any]:
    prospective = validate_prospective_inputs()
    h_prerequisite, _ = validate_h_fresh_dev_prerequisite(
        h_acceptance_path, h_candidate_path
    )
    _, dependencies, tokenizers, parquet, _ = verified_data_dependencies()
    pin_path = RESULTS / "data-scale-v1/corpus-pin.json"
    mesh_path = dependency_paths()["mesh_data"]
    mesh_data = load(mesh_path, "coverage_960_validate_mesh")
    availability = verify_candidate_pool_availability(
        mesh_data,
        parquet=[Path(record["path"]) for record in parquet],
        pin_path=pin_path,
    )
    review, predecessor_lineage = validate_preparer_review(
        preparer_review_path,
        prospective=prospective,
        h_prerequisite=h_prerequisite,
        dependencies=dependencies,
        tokenizers=tokenizers,
        parquet_files=parquet,
        availability=availability,
    )
    return {
        "schema": "qwen-granite-coverage-960-data-preparer-validation/v1",
        "cpu_validation_passed": True,
        "selection_performed": False,
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "prospective_bindings": prospective,
        "h_fresh_dev_prerequisite": h_prerequisite,
        "preparer_review": review,
        "selected_row_reservation_lineage": predecessor_lineage,
        "dependency_bindings": dependencies,
        "candidate_pool_availability": availability,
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
    parser.add_argument("--h-fresh-dev-acceptance", type=Path, required=True)
    parser.add_argument("--h-fresh-dev-candidate", type=Path, required=True)
    parser.add_argument("--preparer-review", type=Path, required=True)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=HERE / "data-audit-v1",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.validate_only:
        print(
            json.dumps(
                validate_only(
                    h_acceptance_path=args.h_fresh_dev_acceptance,
                    h_candidate_path=args.h_fresh_dev_candidate,
                    preparer_review_path=args.preparer_review,
                ),
                sort_keys=True,
            )
        )
        return 0
    payload, registry, dependencies = audit(
        h_acceptance_path=args.h_fresh_dev_acceptance,
        h_candidate_path=args.h_fresh_dev_candidate,
        preparer_review_path=args.preparer_review,
    )
    publish_outputs(args.output_directory, payload, registry, dependencies)
    print(
        json.dumps(
            {
                "training": TRAIN_CASES,
                "dev": DEV_CASES,
                "excluded": registry["article_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
