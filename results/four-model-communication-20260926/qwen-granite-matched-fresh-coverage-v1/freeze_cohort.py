"""Publish the once-selected cohort from an independently accepted audit snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent.parent
PLAN = HERE / "PLAN.md"
INPUTS = HERE / "prospective-inputs-v1.json"
PLAN_REVIEW = HERE / "prospective-plan-review-v1.json"
CLARIFICATION = HERE / "IDENTITY-EXTRACTION-CLARIFICATION.md"
BASE_AUDITOR = HERE / "prepare_availability.py"
BASE_AUDITOR_TESTS = HERE / "test_prepare_availability.py"
BASE_AUDITOR_REVIEW = HERE / "availability-code-review-v1.json"
AUDITOR = HERE / "prepare_availability_count_contract.py"
AUDITOR_TESTS = HERE / "test_prepare_availability_count_contract.py"
AMENDMENT = HERE / "COUNT-CONTRACT-AMENDMENT.md"
AUDITOR_REVIEW = HERE / "count-contract-code-review-v1.json"
RETRY_PROTOCOL = HERE / "count-contract-retry-protocol-v1.json"
ORIGINAL_AUDIT_FAILURE = HERE / "data-audit-v1/availability-audit-failure-v1.json"
AUDIT = HERE / "data-audit-count-contract-v1/availability-audit-v1.json"
AUDIT_ACCEPTANCE = (
    HERE
    / "data-audit-count-contract-v1/availability-audit-independent-acceptance-v1.json"
)
SELECTOR = HERE / "select_frozen_cohort.py"
SELECTOR_TESTS = HERE / "test_select_frozen_cohort.py"
FREEZER = HERE / "freeze_cohort.py"
FREEZER_TESTS = HERE / "test_freeze_cohort.py"
FREEZER_REVIEW = HERE / "freezer-code-review-v1.json"
OUTPUT = HERE / "data-v1/cases-v1.json"
FAILURE = HERE / "data-v1/cohort-freeze-failure-v1.json"

AUDITOR_SHA256 = "0541324284463187ec32bc3acb1216ca62a87148f0440541cc0d3b0b2c8de825"
AUDITOR_TESTS_SHA256 = "63bff6fad6062a543d4f759900e996d9d9c05aa7759710b8541263572fa4ec36"
AMENDMENT_SHA256 = "06a23c16a8cd31a0edfdf8bb73c3972eda05e6fe9425af0bd4d5ecfd6f464903"
AUDITOR_REVIEW_SHA256 = "9849fd0a32713ac37cc4a46bb2bcaeeb040dbcfe626c380256e7b7f8d009cba5"
RETRY_PROTOCOL_SHA256 = "e3c7b6da51765095041c3556182fc3cd164a7153f6b5c0b1129a562dbc7b82b1"
BASE_AUDITOR_SHA256 = "cd4b1144559ad8de7fd068b212066ed3beb64d8e7a6aedd08421f178124c75ff"
BASE_AUDITOR_TESTS_SHA256 = "3442597d30ff21a4caf064736bc7943b22bf3393bcc809fbcb4d57c0866b5c6a"
BASE_AUDITOR_REVIEW_SHA256 = "1e69e25175fd6be596fbe6b4f4d6affd16c661db709a0ceef5b09125fe1cfdd1"
ORIGINAL_AUDIT_FAILURE_SHA256 = (
    "388f6fd3224bc6544dd3e2ae8532fbf8d8e2d62635ad7ea562a831cc34495901"
)
SELECTOR_SHA256 = "340ae56bc01589e7201879c88d9ac072a79ff355eddea333b985eb2ce4a49dad"
SELECTOR_TESTS_SHA256 = "4bc9c96c2823b9988e63bfb6ef423bace0b9d5359ddac7427dd6de8069edba6d"
CLARIFICATION_SHA256 = "6f44b3b7f2da8dba1b203a59e792d2c99ad8ae67f834bf7508327b4b2d71cb1f"
PLAN_SHA256 = "a55bd4d7e502d457cc3c2c7d5a01cfad3ca1a4b9d0969af37204ac95f7228901"
INPUTS_SHA256 = "00db67450e8f04b9fadca7de6d0b1774afa29ff2a1eefa76353a8852d40cdb5e"
PLAN_REVIEW_SHA256 = "b0a8ad66008107dd45c708120fc50418a084ead25434a77f185990e3cb3154d5"

TRAIN_CASES = 960
DEV_CASES = 64
SOURCE_CASES = TRAIN_CASES + DEV_CASES
SOURCE_LAYERS = 36
SOURCE_WIDTH = 2048
BYTES_PER_VALUE = 4
NATIVE_RAW_BYTES = 805_421_056
ENDPOINT_RAW_BYTES = 278_282_560
ENDPOINT_PARAMETERS = 69_079_040
RUNTIME_ADAMW_BYTES = 1_105_264_640
NEW_TENSOR_FILES = 1089
SERIALIZED_BYTES_FLOOR = 138_471_398_138
DISK_RESERVE_BYTES = 30 << 30
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class FreezeError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise FreezeError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise FreezeError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or len(raw) != after.st_size
        ):
            raise FreezeError(f"input changed during read: {path}")
    finally:
        os.close(descriptor)
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, observed = read_regular(path)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise FreezeError(f"JSON object required: {path}")
    return value, observed


class Snapshots:
    """One same-file-descriptor snapshot for every unique lexical path."""

    def __init__(self) -> None:
        self._values: dict[str, tuple[bytes, dict[str, Any]]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        lexical = os.path.abspath(os.fspath(path))
        if lexical not in self._values:
            self._values[lexical] = read_regular(Path(lexical))
        return self._values[lexical]


def snapshot_json(
    snapshot: tuple[bytes, dict[str, Any]], path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, observed = snapshot
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise FreezeError(f"JSON object required: {path}")
    return value, observed


def _same(value: Any, observed: Mapping[str, Any]) -> bool:
    return isinstance(value, Mapping) and all(
        value.get(key) == observed[key] for key in ("bytes", "sha256")
    )


def _false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is False for key in FLAGS)


def _compile(
    snapshot: tuple[bytes, dict[str, Any]], path: Path, name: str, expected_sha256: str
) -> tuple[Any, dict[str, Any]]:
    raw, observed = snapshot
    if observed["sha256"] != expected_sha256:
        raise FreezeError(f"reviewed code changed: {path.name}")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module, observed


def _validate_auditor_review(
    review: Mapping[str, Any], observed: Mapping[str, Mapping[str, Any]]
) -> None:
    expected_files = {
        "COUNT-CONTRACT-AMENDMENT.md",
        "prepare_availability_count_contract.py",
        "test_prepare_availability_count_contract.py",
    }
    expected_predecessors = {
        "IDENTITY-EXTRACTION-CLARIFICATION.md",
        "PLAN.md",
        "availability-audit-failure-v1.json",
        "availability-code-review-v1.json",
        "grouped-case-id-provenance-1.json",
        "grouped-case-id-provenance-2.json",
        "prepare_availability.py",
        "test_prepare_availability.py",
    }
    if (
        review.get("schema")
        != "qwen-granite-matched-fresh-coverage-count-contract-code-review/v1"
        or review.get("verdict")
        != "APPROVE_METADATA_ONLY_COUNT_CONTRACT_AUDITOR"
        or review.get("approved") is not True
        or set(review.get("files", {})) != expected_files
        or any(review["files"].get(name) != observed[name] for name in expected_files)
        or set(review.get("predecessors", {})) != expected_predecessors
        or any(
            review["predecessors"].get(name) != observed[name]
            for name in expected_predecessors
        )
        or not _false_flags(review)
    ):
        raise FreezeError("availability auditor review changed")


def _validate_retry_protocol(
    protocol: Mapping[str, Any], observed: Mapping[str, Mapping[str, Any]]
) -> None:
    if (
        protocol.get("schema")
        != "qwen-granite-matched-fresh-coverage-count-contract-retry-protocol/v1"
        or protocol.get("purpose")
        != "One metadata-only availability audit using the independently reviewed additive parser."
        or protocol.get("preserve_original_failed_attempt") is not True
        or protocol.get("require_exact_exposure_before_after") is not True
        or protocol.get("output") != str(AUDIT)
        or protocol.get("failure_output")
        != str(AUDIT.with_name("availability-audit-failure-v1.json"))
        or protocol.get("auditor") != observed["prepare_availability_count_contract.py"]
        or protocol.get("auditor_tests")
        != observed["test_prepare_availability_count_contract.py"]
        or protocol.get("amendment") != observed["COUNT-CONTRACT-AMENDMENT.md"]
        or protocol.get("code_review") != observed["count-contract-code-review-v1.json"]
        or protocol.get("plan") != observed["PLAN.md"]
        or protocol.get("inputs") != observed["prospective-inputs-v1.json"]
        or protocol.get("plan_review") != observed["prospective-plan-review-v1.json"]
        or protocol.get("predecessors")
        != {
            name: observed[name]
            for name in (
                "IDENTITY-EXTRACTION-CLARIFICATION.md",
                "PLAN.md",
                "availability-audit-failure-v1.json",
                "availability-code-review-v1.json",
                "grouped-case-id-provenance-1.json",
                "grouped-case-id-provenance-2.json",
                "prepare_availability.py",
                "test_prepare_availability.py",
            )
        }
        or protocol.get("data_selected") is not False
        or protocol.get("selection_performed") is not False
        or protocol.get("tensor_values_read") is not False
        or protocol.get("model_forward_performed") is not False
        or protocol.get("gpu_used") is not False
        or protocol.get("network_used") is not False
        or not _false_flags(protocol)
    ):
        raise FreezeError("count-contract retry protocol changed")


def _validate_acceptance(
    acceptance: Mapping[str, Any], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    expected = {
        "schema",
        "verdict",
        "approved",
        "reviewed_by",
        "audit",
        "auditor",
        "auditor_tests",
        "auditor_code_review",
        "clarification",
        "scope",
        *FLAGS,
    }
    if (
        set(acceptance) != expected
        or acceptance.get("schema")
        != "qwen-granite-matched-fresh-coverage-availability-audit-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_ELIGIBILITY_INVENTORIES"
        or acceptance.get("approved") is not True
        or acceptance.get("scope")
        != "Metadata availability only; no cases selected or models executed."
        or acceptance.get("audit") != bindings["audit"]
        or acceptance.get("auditor")
        != bindings["prepare_availability_count_contract.py"]
        or acceptance.get("auditor_tests")
        != bindings["test_prepare_availability_count_contract.py"]
        or acceptance.get("auditor_code_review")
        != bindings["count-contract-code-review-v1.json"]
        or acceptance.get("clarification") != bindings["IDENTITY-EXTRACTION-CLARIFICATION.md"]
        or not isinstance(acceptance.get("reviewed_by"), str)
        or not acceptance["reviewed_by"]
        or not _false_flags(acceptance)
    ):
        raise FreezeError("availability audit acceptance changed")


def _validate_freezer_review(
    review: Mapping[str, Any], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    expected_files = {
        "freeze_cohort.py",
        "test_freeze_cohort.py",
        "select_frozen_cohort.py",
        "test_select_frozen_cohort.py",
        "availability-audit-v1.json",
        "availability-audit-independent-acceptance-v1.json",
        "prepare_availability.py",
        "test_prepare_availability.py",
        "availability-code-review-v1.json",
        "prepare_availability_count_contract.py",
        "test_prepare_availability_count_contract.py",
        "COUNT-CONTRACT-AMENDMENT.md",
        "count-contract-code-review-v1.json",
        "count-contract-retry-protocol-v1.json",
        "availability-audit-failure-v1.json",
        "grouped-case-id-provenance-1.json",
        "grouped-case-id-provenance-2.json",
        "IDENTITY-EXTRACTION-CLARIFICATION.md",
        "PLAN.md",
        "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json",
    }
    expected = {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
    if (
        set(review) != expected
        or review.get("schema")
        != "qwen-granite-matched-fresh-coverage-cohort-freezer-code-review/v1"
        or review.get("verdict") != "APPROVE_DETERMINISTIC_COHORT_FREEZER"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or set(review.get("files", {})) != expected_files
        or any(review["files"].get(name) != bindings[name] for name in expected_files)
        or not _false_flags(review)
    ):
        raise FreezeError("cohort freezer review changed")


def validate_prerequisites(
    *,
    paths: Mapping[str, Path] | None = None,
    current_exposure: tuple[
        set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]
    ]
    | None = None,
) -> dict[str, Any]:
    configured = {
        "PLAN.md": PLAN,
        "prospective-inputs-v1.json": INPUTS,
        "prospective-plan-review-v1.json": PLAN_REVIEW,
        "IDENTITY-EXTRACTION-CLARIFICATION.md": CLARIFICATION,
        "prepare_availability.py": BASE_AUDITOR,
        "test_prepare_availability.py": BASE_AUDITOR_TESTS,
        "availability-code-review-v1.json": BASE_AUDITOR_REVIEW,
        "prepare_availability_count_contract.py": AUDITOR,
        "test_prepare_availability_count_contract.py": AUDITOR_TESTS,
        "COUNT-CONTRACT-AMENDMENT.md": AMENDMENT,
        "count-contract-code-review-v1.json": AUDITOR_REVIEW,
        "count-contract-retry-protocol-v1.json": RETRY_PROTOCOL,
        "availability-audit-failure-v1.json": ORIGINAL_AUDIT_FAILURE,
        "grouped-case-id-provenance-1.json": (
            HERE.parent
            / "natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/comparison-v1.json"
        ),
        "grouped-case-id-provenance-2.json": (
            HERE.parent
            / (
                "natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/"
                "descriptive-comparison-v1.json"
            )
        ),
        "audit": AUDIT,
        "availability-audit-v1.json": AUDIT,
        "availability-audit-independent-acceptance-v1.json": AUDIT_ACCEPTANCE,
        "select_frozen_cohort.py": SELECTOR,
        "test_select_frozen_cohort.py": SELECTOR_TESTS,
        "freeze_cohort.py": FREEZER,
        "test_freeze_cohort.py": FREEZER_TESTS,
        "freezer-code-review-v1.json": FREEZER_REVIEW,
    }
    if paths is not None:
        configured.update(paths)
    snapshots = Snapshots()
    configured_snapshots = {
        name: snapshots.get(path) for name, path in configured.items()
    }
    bindings = {
        name: snapshot[1] for name, snapshot in configured_snapshots.items()
    }
    fixed = {
        "PLAN.md": PLAN_SHA256,
        "prospective-inputs-v1.json": INPUTS_SHA256,
        "prospective-plan-review-v1.json": PLAN_REVIEW_SHA256,
        "IDENTITY-EXTRACTION-CLARIFICATION.md": CLARIFICATION_SHA256,
        "prepare_availability.py": BASE_AUDITOR_SHA256,
        "test_prepare_availability.py": BASE_AUDITOR_TESTS_SHA256,
        "availability-code-review-v1.json": BASE_AUDITOR_REVIEW_SHA256,
        "prepare_availability_count_contract.py": AUDITOR_SHA256,
        "test_prepare_availability_count_contract.py": AUDITOR_TESTS_SHA256,
        "COUNT-CONTRACT-AMENDMENT.md": AMENDMENT_SHA256,
        "count-contract-code-review-v1.json": AUDITOR_REVIEW_SHA256,
        "count-contract-retry-protocol-v1.json": RETRY_PROTOCOL_SHA256,
        "availability-audit-failure-v1.json": ORIGINAL_AUDIT_FAILURE_SHA256,
        "grouped-case-id-provenance-1.json": (
            "7a5b840a8a6d14ba7215d2fb7496da958623ae3f87b995a853e9794e66e407f0"
        ),
        "grouped-case-id-provenance-2.json": (
            "7a5b840a8a6d14ba7215d2fb7496da958623ae3f87b995a853e9794e66e407f0"
        ),
        "select_frozen_cohort.py": SELECTOR_SHA256,
        "test_select_frozen_cohort.py": SELECTOR_TESTS_SHA256,
    }
    if any(bindings[name]["sha256"] != digest for name, digest in fixed.items()):
        raise FreezeError("fixed prerequisite changed")
    auditor, _ = _compile(
        configured_snapshots["prepare_availability_count_contract.py"],
        configured["prepare_availability_count_contract.py"],
        "matched_fresh_reviewed_auditor",
        AUDITOR_SHA256,
    )
    selector, _ = _compile(
        configured_snapshots["select_frozen_cohort.py"],
        configured["select_frozen_cohort.py"],
        "matched_fresh_reviewed_selector",
        SELECTOR_SHA256,
    )
    audit, audit_binding = snapshot_json(
        configured_snapshots["audit"], configured["audit"]
    )
    acceptance, _ = snapshot_json(
        configured_snapshots["availability-audit-independent-acceptance-v1.json"],
        configured["availability-audit-independent-acceptance-v1.json"],
    )
    auditor_review, _ = snapshot_json(
        configured_snapshots["count-contract-code-review-v1.json"],
        configured["count-contract-code-review-v1.json"],
    )
    retry_protocol, _ = snapshot_json(
        configured_snapshots["count-contract-retry-protocol-v1.json"],
        configured["count-contract-retry-protocol-v1.json"],
    )
    freezer_review, _ = snapshot_json(
        configured_snapshots["freezer-code-review-v1.json"],
        configured["freezer-code-review-v1.json"],
    )
    if not auditor.validate_audit_only_envelope(audit):
        raise FreezeError("accepted audit envelope changed")
    expected_input_bindings = {
        "plan": bindings["PLAN.md"],
        "prospective_inputs": bindings["prospective-inputs-v1.json"],
        "prospective_plan_review": bindings["prospective-plan-review-v1.json"],
        "identity_extraction_clarification": bindings[
            "IDENTITY-EXTRACTION-CLARIFICATION.md"
        ],
    }
    if audit.get("input_bindings") != expected_input_bindings:
        raise FreezeError("audit input snapshot changed")
    inputs, _ = snapshot_json(
        configured_snapshots["prospective-inputs-v1.json"],
        configured["prospective-inputs-v1.json"],
    )
    declared = inputs.get("accepted_evidence_bindings")
    if not isinstance(declared, Mapping) or len(declared) != 45:
        raise FreezeError("prospective lineage changed")
    lineage: dict[str, dict[str, Any]] = {}
    for name, record in declared.items():
        path = Path(str(record.get("path")))
        if not path.is_absolute():
            path = WORKSPACE / path
        observed = snapshots.get(path)[1]
        if not _same(record, observed):
            raise FreezeError("prospective lineage changed: " + str(name))
        lineage[str(name)] = observed
    if (
        audit.get("accepted_lineage_bindings") != lineage
        or audit.get("accepted_lineage_sha256") != canonical(lineage)
    ):
        raise FreezeError("audit lineage snapshot changed")
    _validate_auditor_review(auditor_review, bindings)
    _validate_retry_protocol(retry_protocol, bindings)
    bindings_with_audit = {**bindings, "audit": audit_binding}
    _validate_acceptance(acceptance, bindings_with_audit)
    _validate_freezer_review(freezer_review, bindings)
    exposure = current_exposure if current_exposure is not None else auditor.exposure_inventory()
    articles, cases, exposure_inputs, audit_only_inputs = exposure
    closure = audit.get("exposure_closure")
    if (
        not isinstance(closure, Mapping)
        or closure.get("article_count") != len(articles)
        or closure.get("case_count") != len(cases)
        or closure.get("inputs") != exposure_inputs
        or closure.get("inputs_sha256") != canonical(exposure_inputs)
        or not any(
            row.get("path") == audit_binding["path"]
            and row.get("parse_status") == "audit_only_not_exposure"
            and _same(row, audit_binding)
            for row in audit_only_inputs
        )
    ):
        raise FreezeError("current exposure closure differs from accepted audit")
    return {
        "audit": audit,
        "acceptance": acceptance,
        "auditor": auditor,
        "selector": selector,
        "bindings": bindings,
        "exposed_articles": articles,
        "exposed_cases": cases,
        "exposure_inputs": exposure_inputs,
        "current_exposure": exposure,
    }


def _token_count(row: Mapping[str, Any]) -> int:
    checks = row.get("render_checks")
    qwen = checks.get("qwen3") if isinstance(checks, Mapping) else None
    value = qwen.get("prefix_tokens") if isinstance(qwen, Mapping) else None
    if type(value) is not int or value <= 0:
        raise FreezeError("exact Qwen source-token proof required")
    return value


def finalize(validated: Mapping[str, Any]) -> dict[str, Any]:
    audit = validated["audit"]
    selector = validated["selector"]
    try:
        selected = selector.select(
            audit["inventories"],
            exposed_articles=set(validated["exposed_articles"]),
            exposed_cases=set(validated["exposed_cases"]),
        )
    except Exception as error:
        raise FreezeError("deterministic cohort selection failed") from error
    validation = selected.get("validation_cases")
    training = selected.get("training_cases")
    if not isinstance(validation, list) or len(validation) != DEV_CASES:
        raise FreezeError("exact DEV64 required")
    if not isinstance(training, list) or len(training) != TRAIN_CASES:
        raise FreezeError("exact TRAIN960 required")
    token_counts = [_token_count(row) for row in validation + training]
    source_tokens = sum(token_counts)
    source_raw = source_tokens * SOURCE_LAYERS * SOURCE_WIDTH * BYTES_PER_VALUE
    new_raw = source_raw + NATIVE_RAW_BYTES + ENDPOINT_RAW_BYTES
    computed_serialized = math.ceil(new_raw * 1.10) + NEW_TENSOR_FILES * (2 << 20)
    serialized = max(SERIALIZED_BYTES_FLOOR, computed_serialized)
    storage = {
        "bytes_per_value": BYTES_PER_VALUE,
        "cases": SOURCE_CASES,
        "source_layers": SOURCE_LAYERS,
        "source_width": SOURCE_WIDTH,
        "qwen_source_prefix_tokens": source_tokens,
        "minimum_prefix_tokens": min(token_counts),
        "maximum_prefix_tokens": max(token_counts),
        "source_capture_files": SOURCE_CASES,
        "source_capture_raw_bytes": source_raw,
        "native_reference_files": DEV_CASES,
        "native_reference_shape": [1, 64, 49159],
        "native_reference_raw_bytes": NATIVE_RAW_BYTES,
        "endpoint_checkpoint_files": 1,
        "endpoint_checkpoint_raw_bytes": ENDPOINT_RAW_BYTES,
        "endpoint_parameters": ENDPOINT_PARAMETERS,
        "optimizer_checkpoint_files": 0,
        "runtime_adamw_parameter_gradient_two_moment_bytes": RUNTIME_ADAMW_BYTES,
        "new_tensor_files": NEW_TENSOR_FILES,
        "new_tensor_raw_bytes": new_raw,
        "serialization_formula": "max(138471398138,ceil(raw_bytes*1.10)+new_tensor_files*2MiB)",
        "serialized_tensor_bytes_upper_bound": serialized,
        "disk_reserve_bytes": DISK_RESERVE_BYTES,
        "minimum_free_bytes": serialized + DISK_RESERVE_BYTES,
    }
    payload = {
        **selected,
        "schema": "qwen-granite-matched-fresh-coverage-cases/v1",
        "data_selected": True,
        "selection_performed": True,
        "selection_reperformed": False,
        "audit_acceptance": validated["bindings"][
            "availability-audit-independent-acceptance-v1.json"
        ],
        "availability_audit": validated["bindings"]["availability-audit-v1.json"],
        "availability_auditor": validated["bindings"][
            "prepare_availability_count_contract.py"
        ],
        "availability_auditor_review": validated["bindings"][
            "count-contract-code-review-v1.json"
        ],
        "availability_count_contract_amendment": validated["bindings"][
            "COUNT-CONTRACT-AMENDMENT.md"
        ],
        "availability_retry_protocol": validated["bindings"][
            "count-contract-retry-protocol-v1.json"
        ],
        "original_availability_audit_failure": validated["bindings"][
            "availability-audit-failure-v1.json"
        ],
        "cohort_freezer_review": validated["bindings"]["freezer-code-review-v1.json"],
        "identity_extraction_clarification": validated["bindings"][
            "IDENTITY-EXTRACTION-CLARIFICATION.md"
        ],
        "source_prefix_tokens_total": source_tokens,
        "projected_source_capture_raw_bytes": source_raw,
        "storage_projection": storage,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def _publish(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_raw = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp-")
    temporary = Path(temporary_raw)
    try:
        try:
            os.fchmod(descriptor, 0o644)
            _write_all(descriptor, raw)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, path)
        os.unlink(temporary)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary.exists():
            temporary.unlink()


def run(*, output: Path = OUTPUT, failure: Path = FAILURE) -> dict[str, Any]:
    if output.exists() or failure.exists():
        raise FreezeError("one-shot cohort freeze output already exists")
    validated: dict[str, Any] | None = None
    try:
        validated = validate_prerequisites()
        payload = finalize(validated)
        current = validated["auditor"].exposure_inventory()
        if not validated["auditor"].exposure_snapshots_equal(
            validated["current_exposure"], current
        ):
            raise FreezeError("current exposure closure changed during cohort freeze")
        _publish(output, payload)
        return payload
    except Exception as error:
        receipt = {
            "schema": "qwen-granite-matched-fresh-coverage-cohort-freeze-failure/v1",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "selection_published": output.exists(),
            "tensor_values_read": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "network_used": False,
            **FLAGS,
        }
        if not output.exists() and not failure.exists():
            _publish(failure, receipt)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--failure-output", type=Path, default=FAILURE)
    args = parser.parse_args(list(argv) if argv is not None else None)
    run(output=args.output, failure=args.failure_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
