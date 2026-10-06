"""Freeze one reviewed, outcome-blind DEV64 from the accepted audit inventory."""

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
STUDY = HERE.parent
ORIGINAL = STUDY / "availability-audit-v1"
REPAIRED = STUDY / "availability-identity-contract-v1"

PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
ORIGINAL_AUDITOR = ORIGINAL / "prepare_availability.py"
ORIGINAL_AUDITOR_TESTS = ORIGINAL / "test_prepare_availability.py"
ORIGINAL_REVIEW = ORIGINAL / "code-review-v1.json"
ORIGINAL_FAILURE = ORIGINAL / "availability-audit-failure-v1.json"
ORIGINAL_FAILURE_EVIDENCE = ORIGINAL / "execution-failure-v1/evidence.json"
AMENDMENT = REPAIRED / "IDENTITY-CONTRACT-AMENDMENT.md"
AMENDMENT_REVIEW = REPAIRED / "amendment-independent-review-v1.json"
AUDITOR = REPAIRED / "prepare_availability.py"
AUDITOR_TESTS = REPAIRED / "test_prepare_availability.py"
AUDITOR_REVIEW = REPAIRED / "code-review-v1.json"
AUDIT = REPAIRED / "availability-audit-v1.json"
AUDIT_ACCEPTANCE = REPAIRED / "availability-audit-independent-acceptance-v1.json"
SELECTOR = HERE / "select_frozen_cohort.py"
SELECTOR_TESTS = HERE / "test_select_frozen_cohort.py"
SELECTOR_REVIEW = HERE / "selector-code-review-v1.json"
FREEZER = HERE / "freeze_cohort.py"
FREEZER_TESTS = HERE / "test_freeze_cohort.py"
FREEZER_REVIEW = HERE / "freezer-code-review-v1.json"
OUTPUT = HERE / "data-v1/cases-v1.json"
FAILURE = HERE / "data-v1/cohort-freeze-failure-v1.json"
CLAIM_NAME = "cohort-freeze-v1.claim"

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
DEV_CASES = 64
SOURCE_LAYERS = 36
SOURCE_WIDTH = 2048
BYTES_PER_VALUE = 4
DISK_RESERVE_BYTES = 30 << 30

FIXED_SHA256 = {
    "PROPOSAL.md": "ae6f8369c08fc357b8ef2da19bf04709b1e6b69cef510d0efdf16633e3e72ec2",
    "proposal-independent-review-v1.json": "e3ae21d715b1a0cf2e52af7bc5a9bd0d7666c598e5042527f22df9aa8ed83816",
    "prepare_availability.py": "eb6a1177c1d092022df6769287de10c5807ab7b0d1f0476cf34f6a364147407c",
    "test_prepare_availability.py": "de0de55ad21861ba1cbb62a713708fbaa22f8bcaae0dfb13f1b7d5928348bed2",
    "code-review-v1.json": "b04a46c2d61cc060ae900db81f14e25604258086a11ef8411c4a9ca6376fa78c",
    "availability-audit-failure-v1.json": "4dc84456b1fbc04a989bf56fa0be7f8c312493a187ae31ba9a55a481eda235b4",
    "original-failure-evidence-v1.json": "fad8f8bdb3c36c1c490752fffdc520f477dace5d5ba4a02b387118492c20af99",
    "IDENTITY-CONTRACT-AMENDMENT.md": "024e74f57aa6d43590382afe3850fdfb2ee55226bba91da0726ca10c731b9d27",
    "amendment-independent-review-v1.json": "1f40310dc03af0928c0a29bfddcc4a20247332fffa179785d229f2f54050aeb1",
    "prepare_availability_identity_contract.py": "dc07c388055ce3462a20ccc9f3d486147ca16397239b5219a478b69983754d3c",
    "test_prepare_availability_identity_contract.py": "fd6946cf3e51715ba27d75cc5a41b0a02b7ec2852deb74e4781db2e4530b60d4",
    "identity-contract-code-review-v1.json": "e8997c5e4160e74fde63118014ff4b3f740b4f4d8d46580e0ece3038c3d4bb38",
    "availability-audit-v1.json": "c9d01cc284d3006dfe4bd1ac804d1cb752d9b3645b8be3d7cdd6a2288da65fec",
    "availability-audit-independent-acceptance-v1.json": "bd7f0a755207b5935f629e43cac38fe651c5e1d075dc37e76eff85d373b7261f",
    "select_frozen_cohort.py": "be3f54a9f255ca6889630f4133e248ff423493e190d46c64dd2f618926b8d5df",
    "test_select_frozen_cohort.py": "64688cc314061bb76cc21b09ed5de57e7d51615acca24230d6582fee4aa1dd09",
}

REVIEWED_FILES = {
    "PROPOSAL.md",
    "proposal-independent-review-v1.json",
    "prepare_availability.py",
    "test_prepare_availability.py",
    "code-review-v1.json",
    "availability-audit-failure-v1.json",
    "original-failure-evidence-v1.json",
    "IDENTITY-CONTRACT-AMENDMENT.md",
    "amendment-independent-review-v1.json",
    "prepare_availability_identity_contract.py",
    "test_prepare_availability_identity_contract.py",
    "identity-contract-code-review-v1.json",
    "availability-audit-v1.json",
    "availability-audit-independent-acceptance-v1.json",
    "select_frozen_cohort.py",
    "test_select_frozen_cohort.py",
    "selector-code-review-v1.json",
    "freeze_cohort.py",
    "test_freeze_cohort.py",
}


class FreezeError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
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


class Snapshots:
    def __init__(self) -> None:
        self.values: dict[str, tuple[bytes, dict[str, Any]]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        lexical = os.path.abspath(os.fspath(path))
        if lexical not in self.values:
            self.values[lexical] = read_regular(Path(lexical))
        return self.values[lexical]


def configured_paths(overrides: Mapping[str, Path] | None = None) -> dict[str, Path]:
    paths = {
        "PROPOSAL.md": PROPOSAL,
        "proposal-independent-review-v1.json": PROPOSAL_REVIEW,
        "prepare_availability.py": ORIGINAL_AUDITOR,
        "test_prepare_availability.py": ORIGINAL_AUDITOR_TESTS,
        "code-review-v1.json": ORIGINAL_REVIEW,
        "availability-audit-failure-v1.json": ORIGINAL_FAILURE,
        "original-failure-evidence-v1.json": ORIGINAL_FAILURE_EVIDENCE,
        "IDENTITY-CONTRACT-AMENDMENT.md": AMENDMENT,
        "amendment-independent-review-v1.json": AMENDMENT_REVIEW,
        "prepare_availability_identity_contract.py": AUDITOR,
        "test_prepare_availability_identity_contract.py": AUDITOR_TESTS,
        "identity-contract-code-review-v1.json": AUDITOR_REVIEW,
        "availability-audit-v1.json": AUDIT,
        "availability-audit-independent-acceptance-v1.json": AUDIT_ACCEPTANCE,
        "select_frozen_cohort.py": SELECTOR,
        "test_select_frozen_cohort.py": SELECTOR_TESTS,
        "selector-code-review-v1.json": SELECTOR_REVIEW,
        "freeze_cohort.py": FREEZER,
        "test_freeze_cohort.py": FREEZER_TESTS,
        "freezer-code-review-v1.json": FREEZER_REVIEW,
    }
    if overrides:
        paths.update(overrides)
    return paths


def review_bindings(
    paths: Mapping[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    configured = configured_paths(paths)
    snapshots = Snapshots()
    return {name: snapshots.get(configured[name])[1] for name in sorted(REVIEWED_FILES)}


def _json(snapshot: tuple[bytes, dict[str, Any]], name: str) -> dict[str, Any]:
    try:
        value = json.loads(snapshot[0])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"invalid JSON prerequisite: {name}") from error
    if not isinstance(value, dict):
        raise FreezeError(f"JSON object prerequisite required: {name}")
    return value


def _compile(
    snapshot: tuple[bytes, dict[str, Any]], path: Path, name: str, digest: str
) -> Any:
    if snapshot[1]["sha256"] != digest:
        raise FreezeError(f"reviewed code changed: {path.name}")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(snapshot[0], str(path), "exec"), module.__dict__)
    return module


def _false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is False for key in FLAGS)


def _same(value: Any, observed: Mapping[str, Any]) -> bool:
    return isinstance(value, Mapping) and all(
        value.get(key) == observed[key] for key in ("path", "bytes", "sha256")
    )


def _validate_proposal_review(
    review: Mapping[str, Any], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    if (
        review.get("schema")
        != "qwen-granite-latent-capacity-proposal-independent-review/v1"
        or review.get("verdict") != "APPROVE_PROSPECTIVE_LATENT_CAPACITY_PROPOSAL_ONLY"
        or review.get("approved") is not True
        or review.get(
            "availability_audit_required_before_selection_implementation_or_gpu"
        )
        is not True
        or review.get("data_selection_approved") is not False
        or review.get("implementation_approved") is not False
        or review.get("gpu_execution_approved") is not False
        or not _same(review.get("proposal"), bindings["PROPOSAL.md"])
        or not _false_flags(review)
    ):
        raise FreezeError("proposal review changed")


def _validate_lineage(
    values: Mapping[str, Mapping[str, Any]], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    original_review = values["code-review-v1.json"]
    failure = values["availability-audit-failure-v1.json"]
    amendment_review = values["amendment-independent-review-v1.json"]
    repaired_review = values["identity-contract-code-review-v1.json"]
    if (
        original_review.get("schema")
        != "qwen-granite-latent-capacity-availability-auditor-code-review/v1"
        or original_review.get("verdict")
        != "APPROVE_OUTCOME_BLIND_CPU_AVAILABILITY_AUDIT_ONLY"
        or original_review.get("approved") is not True
        or original_review.get("files", {}).get("prepare_availability.py")
        != bindings["prepare_availability.py"]
        or original_review.get("files", {}).get("test_prepare_availability.py")
        != bindings["test_prepare_availability.py"]
        or not _false_flags(original_review)
        or failure.get("schema")
        != "qwen-granite-latent-capacity-availability-audit-failure/v1"
        or failure.get("error_message") != "duplicate case/article in DEV inventory"
        or failure.get("output_created") is not False
        or failure.get("selection_performed") is not False
        or not _false_flags(failure)
        or amendment_review.get("schema")
        != "qwen-granite-latent-capacity-availability-identity-contract-review/v1"
        or amendment_review.get("verdict")
        != "APPROVE_PROSPECTIVE_AVAILABILITY_IDENTITY_CONTRACT_REPAIR"
        or amendment_review.get("approved") is not True
        or not _same(
            amendment_review.get("amendment"),
            bindings["IDENTITY-CONTRACT-AMENDMENT.md"],
        )
        or not _false_flags(amendment_review)
        or repaired_review.get("schema")
        != "qwen-granite-latent-capacity-availability-identity-auditor-code-review/v1"
        or repaired_review.get("verdict")
        != "APPROVE_ONE_OUTCOME_BLIND_CPU_AVAILABILITY_RETRY_ONLY"
        or repaired_review.get("approved") is not True
        or repaired_review.get("files", {}).get("prepare_availability.py")
        != bindings["prepare_availability_identity_contract.py"]
        or repaired_review.get("files", {}).get("test_prepare_availability.py")
        != bindings["test_prepare_availability_identity_contract.py"]
        or not _false_flags(repaired_review)
    ):
        raise FreezeError("availability lineage changed")


def _validate_acceptance(
    acceptance: Mapping[str, Any],
    audit: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    inventory = audit["inventory"]
    eligible = inventory["eligible_candidates"]
    closure = audit["exposure_closure"]
    if (
        acceptance.get("schema")
        != "qwen-granite-latent-capacity-availability-audit-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FROZEN_LATENT_CAPACITY_ELIGIBILITY_INVENTORY"
        or acceptance.get("approved") is not True
        or acceptance.get("selection_implementation_approved") is not True
        or acceptance.get("data_selection_approved") is not False
        or acceptance.get("assignment_persisted") is not False
        or acceptance.get("adapter_implementation_approved") is not False
        or acceptance.get("gpu_execution_approved") is not False
        or acceptance.get("global_article_disjoint_64_matching_replayed") is not True
        or not _same(acceptance.get("proposal"), bindings["PROPOSAL.md"])
        or not _same(
            acceptance.get("proposal_review"),
            bindings["proposal-independent-review-v1.json"],
        )
        or not _same(
            acceptance.get("original_failure"),
            bindings["availability-audit-failure-v1.json"],
        )
        or not _same(
            acceptance.get("original_failure_evidence"),
            bindings["original-failure-evidence-v1.json"],
        )
        or not _same(
            acceptance.get("amendment"), bindings["IDENTITY-CONTRACT-AMENDMENT.md"]
        )
        or not _same(
            acceptance.get("amendment_review"),
            bindings["amendment-independent-review-v1.json"],
        )
        or not _same(
            acceptance.get("auditor"),
            bindings["prepare_availability_identity_contract.py"],
        )
        or not _same(
            acceptance.get("auditor_tests"),
            bindings["test_prepare_availability_identity_contract.py"],
        )
        or not _same(
            acceptance.get("auditor_code_review"),
            bindings["identity-contract-code-review-v1.json"],
        )
        or not _same(acceptance.get("audit"), bindings["availability-audit-v1.json"])
        or acceptance.get("audit_payload_sha256") != audit.get("payload_sha256")
        or acceptance.get("audit_input_bindings_sha256")
        != canonical(audit.get("input_bindings"))
        or acceptance.get("dependency_receipt_sha256")
        != canonical(audit.get("dependency_receipt"))
        or acceptance.get("eligible_rows") != len(eligible)
        or acceptance.get("eligible_case_ids_sha256")
        != inventory.get("eligible_case_ids_sha256")
        or acceptance.get("eligible_inventory_sha256")
        != inventory.get("eligible_inventory_sha256")
        or acceptance.get("counts") != audit.get("counts")
        or acceptance.get("exposure_articles") != closure.get("article_count")
        or acceptance.get("exposure_cases") != closure.get("case_count")
        or acceptance.get("exposure_input_files") != len(closure.get("inputs", []))
        or acceptance.get("exposure_inputs_sha256") != closure.get("inputs_sha256")
        or not isinstance(acceptance.get("reviewed_by"), str)
        or not acceptance["reviewed_by"]
        or not _false_flags(acceptance)
    ):
        raise FreezeError("availability audit acceptance changed")


def _validate_review(
    review: Mapping[str, Any],
    *,
    schema: str,
    verdict: str,
    files: set[str],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema") != schema
        or review.get("verdict") != verdict
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or set(review.get("files", {})) != files
        or any(review["files"].get(name) != bindings[name] for name in files)
        or not _false_flags(review)
    ):
        raise FreezeError("cohort code review changed")


def _validate_exposure(
    audit: Mapping[str, Any],
    audit_binding: Mapping[str, Any],
    exposure: tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    articles, cases, inputs, audit_only = exposure
    closure = audit.get("exposure_closure")
    if (
        not isinstance(closure, Mapping)
        or closure.get("article_count") != len(articles)
        or closure.get("case_count") != len(cases)
        or closure.get("inputs") != inputs
        or closure.get("inputs_sha256") != canonical(inputs)
        or closure.get("future_selector_requires_exact_current_closure") is not True
        or closure.get("outcome_fields_used") is not False
        or not any(
            row.get("parse_status") == "audit_only_not_exposure"
            and all(
                row.get(key) == audit_binding[key]
                for key in ("path", "bytes", "sha256")
            )
            for row in audit_only
        )
    ):
        raise FreezeError("current exposure closure differs from accepted audit")


def validate_prerequisites(
    *,
    paths: Mapping[str, Path] | None = None,
    current_exposure: tuple[
        set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]
    ]
    | None = None,
) -> dict[str, Any]:
    configured = configured_paths(paths)
    snapshots = Snapshots()
    captured = {name: snapshots.get(path) for name, path in configured.items()}
    bindings = {name: value[1] for name, value in captured.items()}
    for name, digest in FIXED_SHA256.items():
        if bindings[name]["sha256"] != digest:
            raise FreezeError("fixed prerequisite changed: " + name)

    auditor = _compile(
        captured["prepare_availability_identity_contract.py"],
        configured["prepare_availability_identity_contract.py"],
        "latent_capacity_reviewed_auditor_for_freezer",
        FIXED_SHA256["prepare_availability_identity_contract.py"],
    )
    selector = _compile(
        captured["select_frozen_cohort.py"],
        configured["select_frozen_cohort.py"],
        "latent_capacity_reviewed_selector_for_freezer",
        FIXED_SHA256["select_frozen_cohort.py"],
    )
    json_names = {
        "proposal-independent-review-v1.json",
        "code-review-v1.json",
        "availability-audit-failure-v1.json",
        "amendment-independent-review-v1.json",
        "identity-contract-code-review-v1.json",
        "availability-audit-v1.json",
        "availability-audit-independent-acceptance-v1.json",
        "selector-code-review-v1.json",
        "freezer-code-review-v1.json",
    }
    values = {name: _json(captured[name], name) for name in json_names}
    _validate_proposal_review(values["proposal-independent-review-v1.json"], bindings)
    _validate_lineage(values, bindings)
    audit = values["availability-audit-v1.json"]
    if auditor.validate_audit_only_envelope(audit) is not True:
        raise FreezeError("accepted audit envelope changed")
    selector.validate_inventory(audit["inventory"])
    _validate_acceptance(
        values["availability-audit-independent-acceptance-v1.json"], audit, bindings
    )
    _validate_review(
        values["selector-code-review-v1.json"],
        schema="qwen-granite-latent-capacity-selector-code-review/v1",
        verdict="APPROVE_OUTCOME_BLIND_DEV64_SELECTOR",
        files={"select_frozen_cohort.py", "test_select_frozen_cohort.py"},
        bindings=bindings,
    )
    _validate_review(
        values["freezer-code-review-v1.json"],
        schema="qwen-granite-latent-capacity-cohort-freezer-code-review/v1",
        verdict="APPROVE_ONE_SHOT_DEV64_COHORT_FREEZER",
        files=REVIEWED_FILES,
        bindings=bindings,
    )
    exposure = (
        current_exposure
        if current_exposure is not None
        else auditor.exposure_inventory()
    )
    _validate_exposure(audit, bindings["availability-audit-v1.json"], exposure)
    return {
        "audit": audit,
        "acceptance": values["availability-audit-independent-acceptance-v1.json"],
        "auditor": auditor,
        "selector": selector,
        "bindings": bindings,
        "exposure": exposure,
    }


def _token_count(row: Mapping[str, Any]) -> int:
    checks = row.get("render_checks")
    qwen = checks.get("qwen3") if isinstance(checks, Mapping) else None
    tokens = qwen.get("prefix_tokens") if isinstance(qwen, Mapping) else None
    if type(tokens) is not int or tokens <= 0:
        raise FreezeError("exact Qwen source-token proof required")
    return tokens


def finalize(validated: Mapping[str, Any]) -> dict[str, Any]:
    audit = validated["audit"]
    articles, cases, _, _ = validated["exposure"]
    try:
        selected = validated["selector"].select(
            audit["inventory"],
            exposed_articles=set(articles),
            exposed_cases=set(cases),
        )
    except Exception as error:
        raise FreezeError("deterministic DEV64 selection failed") from error

    expected_keys = {
        "schema",
        "selection_seed",
        "runtime_seed",
        "selection_outcome_blind",
        "validation_cases",
        "validation_ids",
        "validation_order_sha256",
        "wrong_source_ids",
        "wrong_source_evidence",
        *FLAGS,
    }
    validation = selected.get("validation_cases")
    ids = selected.get("validation_ids")
    evidence = selected.get("wrong_source_evidence")
    donor_ids = selected.get("wrong_source_ids")
    if (
        set(selected) != expected_keys
        or selected.get("schema") != "qwen-granite-latent-capacity-selected-cohort/v1"
        or selected.get("selection_seed") != 2026100308
        or selected.get("runtime_seed") != 2026100222
        or selected.get("selection_outcome_blind") is not True
        or not isinstance(validation, list)
        or not isinstance(ids, list)
        or not isinstance(evidence, list)
        or not isinstance(donor_ids, Mapping)
        or len(validation) != DEV_CASES
        or len(ids) != DEV_CASES
        or len(evidence) != DEV_CASES
        or len(set(ids)) != DEV_CASES
        or len({row.get("article_sha256") for row in validation}) != DEV_CASES
        or selected.get("validation_order_sha256") != canonical(ids)
        or not _false_flags(selected)
    ):
        raise FreezeError("selected DEV64 contract changed")

    audit_rows = audit["inventory"]["eligible_candidates"]
    audited = {
        (row["prefix_bucket"], row["id"]): {
            key: value
            for key, value in row.items()
            if key != "audit_only_eligible_candidate"
        }
        for row in audit_rows
    }
    if any(
        audited.get((row.get("prefix_bucket"), row.get("id"))) != row
        for row in validation
    ):
        raise FreezeError("selected row differs from accepted audit inventory")

    for bucket in validated["selector"].BUCKETS:
        bucket_rows = [row for row in validation if row["prefix_bucket"] == bucket]
        if len(bucket_rows) != 32:
            raise FreezeError("exact DEV32 per prefix bucket required")
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            expected = {
                "case_id": row["id"],
                "case_article_sha256": row["article_sha256"],
                "donor_case_id": donor["id"],
                "donor_article_sha256": donor["article_sha256"],
                "prefix_bucket": bucket,
                "method": "cyclic_next_within_bucket",
            }
            if donor_ids.get(row["id"]) != donor["id"] or expected not in evidence:
                raise FreezeError("wrong-source donor contract changed")

    token_counts = [_token_count(row) for row in validation]
    source_tokens = sum(token_counts)
    raw_bytes = source_tokens * SOURCE_LAYERS * SOURCE_WIDTH * BYTES_PER_VALUE
    serialized = math.ceil(raw_bytes * 1.10) + DEV_CASES * (2 << 20)
    storage = {
        "bytes_per_value": BYTES_PER_VALUE,
        "dev_cases": DEV_CASES,
        "training_cases": 0,
        "source_layers": SOURCE_LAYERS,
        "source_width": SOURCE_WIDTH,
        "qwen_source_prefix_tokens": source_tokens,
        "minimum_prefix_tokens": min(token_counts),
        "maximum_prefix_tokens": max(token_counts),
        "source_capture_files": DEV_CASES,
        "source_capture_raw_bytes": raw_bytes,
        "source_serialized_bytes_maximum": serialized,
        "training_source_capture_files": 0,
        "training_source_capture_raw_bytes": 0,
        "training_recollection_performed": False,
        "disk_reserve_bytes": DISK_RESERVE_BYTES,
        "minimum_free_bytes": serialized + DISK_RESERVE_BYTES,
        "serialization_formula": "ceil(source_raw_bytes*1.10)+64*2MiB",
    }
    payload = {
        **selected,
        "schema": "qwen-granite-latent-capacity-cases/v1",
        "data_selected": True,
        "selection_performed": True,
        "selection_reperformed": False,
        "proposal": validated["bindings"]["PROPOSAL.md"],
        "proposal_review": validated["bindings"]["proposal-independent-review-v1.json"],
        "availability_audit": validated["bindings"]["availability-audit-v1.json"],
        "availability_audit_acceptance": validated["bindings"][
            "availability-audit-independent-acceptance-v1.json"
        ],
        "identity_contract_amendment": validated["bindings"][
            "IDENTITY-CONTRACT-AMENDMENT.md"
        ],
        "identity_contract_review": validated["bindings"][
            "amendment-independent-review-v1.json"
        ],
        "availability_auditor": validated["bindings"][
            "prepare_availability_identity_contract.py"
        ],
        "availability_auditor_review": validated["bindings"][
            "identity-contract-code-review-v1.json"
        ],
        "selector": validated["bindings"]["select_frozen_cohort.py"],
        "selector_review": validated["bindings"]["selector-code-review-v1.json"],
        "cohort_freezer_review": validated["bindings"]["freezer-code-review-v1.json"],
        "source_prefix_tokens_total": source_tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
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
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.tmp-"
    )
    temporary = Path(temporary_name)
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
        temporary.unlink(missing_ok=True)


def _acquire_claim(path: Path, *, output: Path, failure: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    producer = read_regular(FREEZER)[1]
    value = {
        "schema": "qwen-granite-latent-capacity-cohort-freeze-claim/v1",
        "pid": os.getpid(),
        "argv": list(sys.argv),
        "output": str(output.absolute()),
        "failure_output": str(failure.absolute()),
        "producer": producer,
        "claim_acquired_before_phase_checks": True,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
    except FileExistsError as error:
        raise FreezeError("one-shot cohort freeze claim already exists") from error
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return value


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path | None = None
) -> dict[str, Any]:
    claim_path = claim if claim is not None else output.parent / CLAIM_NAME
    _acquire_claim(claim_path, output=output, failure=failure)
    try:
        if output.exists() or failure.exists():
            raise FreezeError("one-shot cohort freeze output already exists")
        validated = validate_prerequisites()
        payload = finalize(validated)
        after = validated["auditor"].exposure_inventory()
        if after != validated["exposure"]:
            raise FreezeError("current exposure closure changed during cohort freeze")
        _publish(output, payload)
        return payload
    except BaseException as error:
        receipt = {
            "schema": "qwen-granite-latent-capacity-cohort-freeze-failure/v1",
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
