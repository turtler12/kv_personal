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
RESULTS = STUDY.parent
ORIGINAL = STUDY / "audit-v1"
COUNT = STUDY / "audit-count-contract-v2"
LATENT_SELECTOR = RESULTS / "qwen-granite-latent-capacity-v1/cohort-v1"

PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
ORIGINAL_AUDITOR = ORIGINAL / "prepare_availability.py"
ORIGINAL_AUDITOR_TESTS = ORIGINAL / "test_prepare_availability.py"
ORIGINAL_REVIEW = ORIGINAL / "code-review-v1.json"
ORIGINAL_FAILURE = ORIGINAL / "availability-audit-failure-v1.json"
ORIGINAL_FAILURE_EVIDENCE = ORIGINAL / "execution-failure-v1/evidence.json"
CONTRACT = STUDY / "prospective-selection-contract-v1.json"
CONTRACT_REVIEW = STUDY / "selection-contract-independent-review-v1.json"
KERNEL = LATENT_SELECTOR / "select_frozen_cohort.py"
KERNEL_TESTS = LATENT_SELECTOR / "test_select_frozen_cohort.py"
KERNEL_REVIEW = LATENT_SELECTOR / "selector-code-review-v1.json"
COUNT_WRAPPER = COUNT / "prepare_availability_count_contract_v2.py"
COUNT_TESTS = COUNT / "test_prepare_availability_count_contract_v2.py"
COUNT_REVIEW = COUNT / "code-review-v1.json"
AUDIT = COUNT / "availability-audit-count-contract-v2.json"
AUDIT_ACCEPTANCE = COUNT / "availability-audit-independent-acceptance-v1.json"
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
    "PROPOSAL.md": "95ed51b56cd9c33267a1c9fbfefff1e268e9fe35cea6f48739d20192944e5093",
    "proposal-independent-review-v1.json": "f7cf1dc264afa8a4ba966effbd11a463d98cc8199e03135238dad4ac8dd629ec",
    "prepare_availability.py": "48468514afa735465f6b41b89447cc10571ac53a73bd9dad1d1da1565131d2b4",
    "test_prepare_availability.py": "90d4c4693ad7a10a9dac3511260ae5272eca9b45ebdd247d26475bc94582a56e",
    "code-review-v1.json": "44243f00ed38b747d94c3b0165b98b0f79e487fa6e3877ee1be3bc4ff768547b",
    "availability-audit-failure-v1.json": "f042c825bd01472ff5ce974c707fa1acdeb1e023ddc6474c936852cedc29430f",
    "original-failure-evidence-v1.json": "670c42fbd252bd5fbbe0514b721e10e463b0897a104eec407d45091bbd24dfd8",
    "prospective-selection-contract-v1.json": "45af0e5e8ce7d22a313d65dcffa0bb07a3b170aa69afee3c13a21f845c6e2b99",
    "selection-contract-independent-review-v1.json": "01c88b96fef8cc4f2e11c1b3fc345d720fbb12909139db38bccbf0b64f7ad172",
    "kernel-select_frozen_cohort.py": "be3f54a9f255ca6889630f4133e248ff423493e190d46c64dd2f618926b8d5df",
    "kernel-test_select_frozen_cohort.py": "64688cc314061bb76cc21b09ed5de57e7d51615acca24230d6582fee4aa1dd09",
    "kernel-selector-code-review-v1.json": "f62975c35188f4bb4d05b7cdaa7f769ec95531e940a73c610dc16c7184036c77",
    "prepare_availability_count_contract_v2.py": "0f77030c0bec2ed72c91adea40b7d1e8c9a20176f74d0311de26fad5b64bf556",
    "test_prepare_availability_count_contract_v2.py": "174055a76e6694ece95f4d484b75dc895bb870bd26c4e5bf8522f865251c7abb",
    "count-contract-code-review-v1.json": "3db0c247a4d9cc5917f28dfa04576004ce68d73133efb761aeb9ba267642b69d",
    "availability-audit-v1.json": "a4dc4793dbcab866fd58f383fb97ecfdb2ca3cee22dde1e2e2a99e97899e1bc0",
    "availability-audit-independent-acceptance-v1.json": "e22a5668d15d79ea1976a19feda3808a9e48f8a430a4703d0c87688a85f33909",
    "select_frozen_cohort.py": "7b3baf21e4568dc6f33667352257d34f17e3994fd73b06f671a78c9c20af716c",
    "test_select_frozen_cohort.py": "92f01a4b590b6ab72f71c9ab421a43209f31add976e785b3c5b88dee994503cf",
    "selector-code-review-v1.json": "6d7cdb19281d635535feb7da340a39193323d703bc8e14ceeb39158b2fe297af",
}

REVIEWED_FILES = set(FIXED_SHA256) | {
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


def read_regular(
    path: Path,
) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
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
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


class Snapshots:
    def __init__(self) -> None:
        self.values: dict[str, tuple[bytes, dict[str, Any]]] = {}
        self.identities: dict[str, tuple[int, int, int, int]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        lexical = os.path.abspath(os.fspath(path))
        if lexical not in self.values:
            raw, binding, identity = read_regular(Path(lexical))
            self.values[lexical] = raw, binding
            self.identities[lexical] = identity
        return self.values[lexical]

    def revalidate(self) -> None:
        for lexical, expected in self.identities.items():
            try:
                current = Path(lexical).lstat()
            except OSError as error:
                raise FreezeError(
                    f"snapshotted input disappeared: {lexical}"
                ) from error
            if not stat.S_ISREG(current.st_mode) or _identity(current) != expected:
                raise FreezeError(f"snapshotted input changed: {lexical}")


def configured_paths(overrides: Mapping[str, Path] | None = None) -> dict[str, Path]:
    paths = {
        "PROPOSAL.md": PROPOSAL,
        "proposal-independent-review-v1.json": PROPOSAL_REVIEW,
        "prepare_availability.py": ORIGINAL_AUDITOR,
        "test_prepare_availability.py": ORIGINAL_AUDITOR_TESTS,
        "code-review-v1.json": ORIGINAL_REVIEW,
        "availability-audit-failure-v1.json": ORIGINAL_FAILURE,
        "original-failure-evidence-v1.json": ORIGINAL_FAILURE_EVIDENCE,
        "prospective-selection-contract-v1.json": CONTRACT,
        "selection-contract-independent-review-v1.json": CONTRACT_REVIEW,
        "kernel-select_frozen_cohort.py": KERNEL,
        "kernel-test_select_frozen_cohort.py": KERNEL_TESTS,
        "kernel-selector-code-review-v1.json": KERNEL_REVIEW,
        "prepare_availability_count_contract_v2.py": COUNT_WRAPPER,
        "test_prepare_availability_count_contract_v2.py": COUNT_TESTS,
        "count-contract-code-review-v1.json": COUNT_REVIEW,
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


def _configure_auditor(
    count_module: Any,
    audit_binding: Mapping[str, Any],
    acceptance_binding: Mapping[str, Any],
) -> tuple[Any, Any, bytes, dict[str, Any]]:
    auditor, frozen_bindings, frozen_identities = count_module.load_original()
    additive_bindings, additive_identities = count_module.snapshot_additive_lineage()
    count_module.patch_original(
        auditor,
        frozen_bindings,
        frozen_identities,
        additive_bindings,
        additive_identities,
    )
    raws, bindings, _identities = auditor.snapshot_inputs()
    identity_auditor, validator, compatibility, _grouped, accepted = (
        auditor._validate_lineage(raws, bindings)
    )
    auditor._configure_exposure_parser(
        identity_auditor,
        compatibility,
        Path(str(bindings["accepted_inventory"]["path"])),
        str(bindings["accepted_inventory"]["sha256"]),
    )
    fallback = identity_auditor.identities_from_raw
    exact = {
        str(Path(str(audit_binding["path"])).resolve()): dict(audit_binding),
        str(Path(str(acceptance_binding["path"])).resolve()): dict(acceptance_binding),
    }

    def identities(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
        expected = exact.get(str(path.resolve()))
        if expected is not None:
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise FreezeError("exact accepted audit-only input changed")
            return set(), set(), True
        return fallback(path, raw)

    identity_auditor.identities_from_raw = identities
    dependency = validator.snapshot_runtime_dependencies(
        raws["runtime_dependency_manifest"]
    )
    if dependency != accepted["runtime_dependency_closure"]:
        raise FreezeError("runtime dependency closure changed")
    return identity_auditor, validator, raws["runtime_dependency_manifest"], dependency


def _validate_acceptance(
    acceptance: Mapping[str, Any],
    audit: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    inventory = audit.get("inventory", {})
    closure = audit.get("exposure_closure", {})
    feasibility = audit.get("feasibility")
    if (
        acceptance.get("schema")
        != "qwen-granite-cache-supervision-availability-audit-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FROZEN_CACHE_SUPERVISION_ELIGIBILITY_INVENTORY"
        or acceptance.get("approved") is not True
        or acceptance.get("selection_performed") is not False
        or acceptance.get("data_selected") is not False
        or acceptance.get("outcome_values_used") is not False
        or acceptance.get(
            "selector_execution_permitted_only_under_separately_reviewed_frozen_contract"
        )
        is not True
        or acceptance.get("proposal") != bindings["PROPOSAL.md"]
        or acceptance.get("proposal_review")
        != bindings["proposal-independent-review-v1.json"]
        or acceptance.get("selection_contract_review")
        != bindings["selection-contract-independent-review-v1.json"]
        or acceptance.get("producer")
        != bindings["prepare_availability_count_contract_v2.py"]
        or acceptance.get("tests")
        != bindings["test_prepare_availability_count_contract_v2.py"]
        or acceptance.get("code_review")
        != bindings["count-contract-code-review-v1.json"]
        or acceptance.get("original_failure")
        != bindings["availability-audit-failure-v1.json"]
        or acceptance.get("original_failure_evidence")
        != bindings["original-failure-evidence-v1.json"]
        or acceptance.get("audit") != bindings["availability-audit-v1.json"]
        or acceptance.get("payload_sha256") != audit.get("payload_sha256")
        or acceptance.get("eligible_rows")
        != len(inventory.get("eligible_candidates", []))
        or acceptance.get("counts") != audit.get("counts")
        or acceptance.get("feasibility") != feasibility
        or acceptance.get("exposed_article_count") != closure.get("article_count")
        or acceptance.get("exposed_case_count") != closure.get("case_count")
        or acceptance.get("exposure_bindings_replayed")
        != len(closure.get("inputs", []))
        or acceptance.get("exposure_inputs_sha256") != closure.get("inputs_sha256")
        or not isinstance(acceptance.get("unique_case_count"), int)
        or acceptance.get("unique_case_count") != acceptance.get("unique_article_count")
        or acceptance.get("unique_case_count", 0) < DEV_CASES
        or not _false_flags(acceptance)
    ):
        raise FreezeError("availability audit acceptance changed")


def _validate_exposure(
    audit: Mapping[str, Any],
    audit_binding: Mapping[str, Any],
    acceptance_binding: Mapping[str, Any],
    exposure: tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    articles, cases, inputs, audit_only = exposure
    closure = audit.get("exposure_closure")
    exact_audit_only = {
        (audit_binding["path"], audit_binding["bytes"], audit_binding["sha256"]),
        (
            acceptance_binding["path"],
            acceptance_binding["bytes"],
            acceptance_binding["sha256"],
        ),
    }
    observed = {
        (row.get("path"), row.get("bytes"), row.get("sha256"))
        for row in audit_only
        if row.get("parse_status") == "audit_only_not_exposure"
    }
    if (
        not isinstance(closure, Mapping)
        or closure.get("article_count") != len(articles)
        or closure.get("case_count") != len(cases)
        or closure.get("inputs") != inputs
        or closure.get("inputs_sha256") != canonical(inputs)
        or closure.get("future_selector_requires_exact_current_closure") is not True
        or closure.get("outcome_fields_used") is not False
        or not exact_audit_only <= observed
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
    count_module = _compile(
        captured["prepare_availability_count_contract_v2.py"],
        configured["prepare_availability_count_contract_v2.py"],
        "cache_supervision_count_contract_for_freezer",
        FIXED_SHA256["prepare_availability_count_contract_v2.py"],
    )
    selector = _compile(
        captured["select_frozen_cohort.py"],
        configured["select_frozen_cohort.py"],
        "cache_supervision_reviewed_selector_for_freezer",
        FIXED_SHA256["select_frozen_cohort.py"],
    )
    json_names = {name for name in configured if name.endswith(".json")}
    values = {name: _json(captured[name], name) for name in json_names}
    proposal_review = values["proposal-independent-review-v1.json"]
    contract_review = values["selection-contract-independent-review-v1.json"]
    if (
        proposal_review.get("approved") is not True
        or proposal_review.get("proposal") != bindings["PROPOSAL.md"]
        or contract_review.get("approved") is not True
        or contract_review.get("contract")
        != bindings["prospective-selection-contract-v1.json"]
        or contract_review.get("selection_performed") is not False
        or not _false_flags(proposal_review)
        or not _false_flags(contract_review)
    ):
        raise FreezeError("proposal or selection contract review changed")
    _validate_review(
        values["selector-code-review-v1.json"],
        schema="qwen-granite-cache-supervision-selector-code-review/v1",
        verdict="APPROVE_OUTCOME_BLIND_DEV64_SELECTOR_WRAPPER",
        files={"select_frozen_cohort.py", "test_select_frozen_cohort.py"},
        bindings=bindings,
    )
    _validate_review(
        values["freezer-code-review-v1.json"],
        schema="qwen-granite-cache-supervision-cohort-freezer-code-review/v1",
        verdict="APPROVE_ONE_SHOT_DEV64_COHORT_FREEZER",
        files=REVIEWED_FILES,
        bindings=bindings,
    )
    audit = values["availability-audit-v1.json"]
    acceptance = values["availability-audit-independent-acceptance-v1.json"]
    selector.validate_inventory(audit["inventory"])
    _validate_acceptance(acceptance, audit, bindings)
    auditor, dependency_validator, dependency_raw, dependency = _configure_auditor(
        count_module,
        bindings["availability-audit-v1.json"],
        bindings["availability-audit-independent-acceptance-v1.json"],
    )
    if (
        audit.get("dependency_receipt", {}).get("current_runtime_dependency_closure")
        != dependency
    ):
        raise FreezeError("accepted runtime dependency closure changed")
    exposure = (
        current_exposure
        if current_exposure is not None
        else auditor.exposure_inventory()
    )
    _validate_exposure(
        audit,
        bindings["availability-audit-v1.json"],
        bindings["availability-audit-independent-acceptance-v1.json"],
        exposure,
    )
    return {
        "audit": audit,
        "acceptance": acceptance,
        "auditor": auditor,
        "dependency_validator": dependency_validator,
        "dependency_raw": dependency_raw,
        "dependency": dependency,
        "selector": selector,
        "bindings": bindings,
        "snapshots": snapshots,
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
        or selected.get("schema") != "qwen-granite-cache-supervision-selected-cohort/v1"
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
        "schema": "qwen-granite-cache-supervision-cases/v1",
        "data_selected": True,
        "selection_performed": True,
        "selection_reperformed": False,
        "proposal": validated["bindings"]["PROPOSAL.md"],
        "proposal_review": validated["bindings"]["proposal-independent-review-v1.json"],
        "availability_audit": validated["bindings"]["availability-audit-v1.json"],
        "availability_audit_acceptance": validated["bindings"][
            "availability-audit-independent-acceptance-v1.json"
        ],
        "prospective_selection_contract": validated["bindings"][
            "prospective-selection-contract-v1.json"
        ],
        "selection_contract_review": validated["bindings"][
            "selection-contract-independent-review-v1.json"
        ],
        "availability_auditor": validated["bindings"][
            "prepare_availability_count_contract_v2.py"
        ],
        "availability_auditor_tests": validated["bindings"][
            "test_prepare_availability_count_contract_v2.py"
        ],
        "availability_auditor_review": validated["bindings"][
            "count-contract-code-review-v1.json"
        ],
        "accepted_selector_kernel": validated["bindings"][
            "kernel-select_frozen_cohort.py"
        ],
        "accepted_selector_kernel_review": validated["bindings"][
            "kernel-selector-code-review-v1.json"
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
            temporary_identity = _identity(os.fstat(descriptor))
        finally:
            os.close(descriptor)
        os.link(temporary, path)
        try:
            published_raw, _, _ = read_regular(path)
            published_identity = _identity(path.lstat())
        except BaseException:
            if path.exists() and _identity(path.lstat()) == temporary_identity:
                path.unlink()
            raise
        if published_identity != temporary_identity or published_raw != raw:
            if published_identity == temporary_identity:
                path.unlink(missing_ok=True)
            raise FreezeError("published cohort bytes or identity changed")
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        os.unlink(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def _acquire_claim(path: Path, *, output: Path, failure: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    producer = read_regular(FREEZER)[1]
    value = {
        "schema": "qwen-granite-cache-supervision-cohort-freeze-claim/v1",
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
        dependency_after = validated[
            "dependency_validator"
        ].snapshot_runtime_dependencies(validated["dependency_raw"])
        if dependency_after != validated["dependency"]:
            raise FreezeError("runtime dependency closure changed during cohort freeze")
        validated["snapshots"].revalidate()
        _publish(output, payload)
        return payload
    except BaseException as error:
        receipt = {
            "schema": "qwen-granite-cache-supervision-cohort-freeze-failure/v1",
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
