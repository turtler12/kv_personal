"""One-shot freezer for the reviewed H primary-capacity DEV64 selector."""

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
AUDIT_BASE = STUDY / "availability-audit-v1"
RECOVERY = STUDY / "availability-dependency-recovery-v2"
GH = RESULTS / "qwen-granite-latent-capacity-v1"

PATHS = {
    "proposal": STUDY / "PROPOSAL.md",
    "proposal_review": STUDY / "proposal-independent-review-v1.json",
    "inventory_amendment": AUDIT_BASE / "INVENTORY-REUSE-AMENDMENT.md",
    "inventory_amendment_review": AUDIT_BASE / "amendment-independent-review-v1.json",
    "auditor": AUDIT_BASE / "prepare_availability.py",
    "auditor_tests": AUDIT_BASE / "test_prepare_availability.py",
    "auditor_review": AUDIT_BASE / "code-review-v1.json",
    "audit_failure_evidence": AUDIT_BASE / "execution-failure-v1/evidence.json",
    "dependency_restoration": STUDY / "public-dependency-restoration-v1.json",
    "recovery_wrapper": RECOVERY / "run_audit.py",
    "recovery_wrapper_tests": RECOVERY / "test_run_audit.py",
    "recovery_wrapper_review": RECOVERY / "code-review-v1.json",
    "execution_evidence": RECOVERY / "execution-success-v1/evidence.json",
    "audit": RECOVERY / "availability-audit-v1.json",
    "audit_acceptance": RECOVERY / "availability-audit-independent-acceptance-v1.json",
    "seed_amendment": STUDY / "SELECTOR-SEED-AMENDMENT.md",
    "seed_review": STUDY / "selector-seed-independent-review-v1.json",
    "exposure_auditor": GH
    / "availability-identity-contract-v1/prepare_availability.py",
    "count_compatibility": GH
    / "cohort-count-contract-v1/freeze_cohort_count_contract.py",
    "selector": HERE / "select_frozen_cohort.py",
    "selector_tests": HERE / "test_select_frozen_cohort.py",
    "selector_review": HERE / "selector-code-review-v1.json",
    "freezer": HERE / "freeze_cohort.py",
    "freezer_tests": HERE / "test_freeze_cohort.py",
    "freezer_review": HERE / "freezer-code-review-v1.json",
}

FIXED_SHA256 = {
    "proposal": "eb3b9cd85842b8c4334ac2163952356b661fac5049d9dac0d407787e7d8a798c",
    "proposal_review": "80c7b838fc50711186ef5782c58b90444be9bbaaf372aff365150e36ed43e012",
    "inventory_amendment": "417b2469ae891051d8848364fd5fdbecb451e5114641c45d63d7256ca03f8cf8",
    "inventory_amendment_review": "714ed48e464f9f56d5840432fca91b1b1a446789d84cc563b06fc96300230c3a",
    "auditor": "a63d6a68c185eb4506696a9a071857574da60d4172fa4e59d87b87fc953be666",
    "auditor_tests": "4496f9010e9b217b992662cdada6bb4fca35474a0c21872ec4e1167fbcd71179",
    "auditor_review": "8a788a187541619475a8406ae657aad47866f7a6d99dd7df903eae82e08160b1",
    "audit_failure_evidence": "2e47d6f7c581a24e971008ffd8abbc6094d54cd90898431ec3cf19c136092431",
    "dependency_restoration": "dbe0322e0c4fd2339ee24edb576b437856e0eecc06ccc09ecf72002f148c8d06",
    "recovery_wrapper": "6877f740fbb49e6fe6f9c94c0e66057593573aadbae956fea50e37b81191caf6",
    "recovery_wrapper_tests": "d6cb30b3f7cb5227c2ba2aad8622a04e8c0be7fdee44bb8060a1ff0c74e40280",
    "recovery_wrapper_review": "301c713b1e9578b98a2e8446832d99fd32eb0df675132707ae48404b5949bad6",
    "execution_evidence": "a993e0d3ebd6b83619632b8e6a87e1d89fa6bfc2b2b2d32f75c67edb0dbd730a",
    "audit": "22751c36a9d40df4b69b1dc94170277e71b7e3c75c95148ae4cac972071d4207",
    "audit_acceptance": "b30a934eaedd71044371a631073fa5f4f7c38b49fc832ff097e77c8a9fa1a986",
    "seed_amendment": "9693144a0e2ea2d5b774e4a31c0f2bc6e373262bf5194b969a7cfccf7d1db8b0",
    "seed_review": "b961a677c57e6ed782229abf1d1d3a071215cbe5066061dcf7e138001eaa9e29",
    "exposure_auditor": "dc07c388055ce3462a20ccc9f3d486147ca16397239b5219a478b69983754d3c",
    "count_compatibility": "c569cdbae71458917c6461e31721fe74b940f9162a918709a7d46ad6dd7d5d2d",
}

FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
OUTPUT = HERE / "data-v1/cases-v1.json"
FAILURE = HERE / "data-v1/cohort-freeze-failure-v1.json"
CLAIM = HERE / "data-v1/cohort-freeze-v1.claim"
DEV_CASES = 64
SOURCE_LAYERS = 32
SOURCE_WIDTH = 8192
BYTES_PER_VALUE = 4
DISK_RESERVE_BYTES = 30 << 30


class FreezeError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _read_regular_snapshot(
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
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if (
        stat.S_ISLNK(current.st_mode)
        or _identity(before) != _identity(after)
        or _identity(after) != _identity(current)
        or len(raw) != after.st_size
    ):
        raise FreezeError(f"input changed during read: {path}")
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw, binding, _ = _read_regular_snapshot(path)
    return raw, binding


class Snapshots:
    def __init__(self) -> None:
        self.values: dict[str, tuple[bytes, dict[str, Any]]] = {}
        self.identities: dict[str, tuple[int, int, int, int]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        lexical = os.path.abspath(os.fspath(path))
        if lexical not in self.values:
            raw, binding, identity = _read_regular_snapshot(Path(lexical))
            self.values[lexical] = raw, binding
            self.identities[lexical] = identity
        return self.values[lexical]


def configured_paths(overrides: Mapping[str, Path] | None = None) -> dict[str, Path]:
    paths = dict(PATHS)
    if overrides:
        paths.update(overrides)
    return paths


def _json(value: tuple[bytes, dict[str, Any]], name: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value[0])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FreezeError(f"invalid JSON prerequisite: {name}") from error
    if not isinstance(parsed, dict):
        raise FreezeError(f"JSON object prerequisite required: {name}")
    return parsed


def _compile(value: tuple[bytes, dict[str, Any]], path: Path, name: str) -> Any:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(value[0], str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _same(value: Any, binding: Mapping[str, Any]) -> bool:
    return isinstance(value, Mapping) and all(
        value.get(key) == binding[key] for key in ("path", "bytes", "sha256")
    )


def _false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def validate_audit(
    audit: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    selector: Any,
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    body = {key: value for key, value in audit.items() if key != "payload_sha256"}
    inventory = audit.get("inventory")
    closure = audit.get("exposure_closure")
    rows = (
        inventory.get("eligible_candidates") if isinstance(inventory, Mapping) else None
    )
    if (
        audit.get("schema") != "olmo-granite-primary-capacity-availability-audit/v1"
        or audit.get("state") != "H_DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED"
        or audit.get("data_selected") is not False
        or audit.get("selection_performed") is not False
        or audit.get("tensor_values_read") is not False
        or audit.get("model_forward_performed") is not False
        or audit.get("gpu_used") is not False
        or audit.get("network_used") is not False
        or audit.get("outcome_values_used") is not False
        or not _false_flags(audit)
        or audit.get("payload_sha256") != canonical(body)
        or not isinstance(rows, list)
        or len(rows) != 3632
        or not isinstance(closure, Mapping)
    ):
        raise FreezeError("accepted H availability audit changed")
    assert isinstance(inventory, Mapping)
    assert isinstance(closure, Mapping)
    selector.validate_inventory(inventory)
    if (
        acceptance.get("schema")
        != "olmo-granite-primary-capacity-availability-audit-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FROZEN_PRIMARY_CAPACITY_ELIGIBILITY_INVENTORY"
        or acceptance.get("approved") is not True
        or acceptance.get("selection_implementation_approved") is not True
        or acceptance.get("data_selection_approved") is not False
        or acceptance.get("assignment_persisted") is not False
        or acceptance.get("gpu_execution_approved") is not False
        or not _same(acceptance.get("audit"), bindings["audit"])
        or not _same(acceptance.get("auditor"), bindings["auditor"])
        or not _same(acceptance.get("auditor_tests"), bindings["auditor_tests"])
        or not _same(acceptance.get("auditor_code_review"), bindings["auditor_review"])
        or not _same(acceptance.get("recovery_wrapper"), bindings["recovery_wrapper"])
        or not _same(
            acceptance.get("recovery_wrapper_tests"), bindings["recovery_wrapper_tests"]
        )
        or not _same(
            acceptance.get("recovery_wrapper_review"),
            bindings["recovery_wrapper_review"],
        )
        or not _same(
            acceptance.get("execution_evidence"), bindings["execution_evidence"]
        )
        or not _same(
            acceptance.get("original_failure_evidence"),
            bindings["audit_failure_evidence"],
        )
        or not _same(
            acceptance.get("public_dependency_restoration"),
            bindings["dependency_restoration"],
        )
        or not _same(acceptance.get("proposal"), bindings["proposal"])
        or not _same(acceptance.get("proposal_review"), bindings["proposal_review"])
        or not _same(
            acceptance.get("inventory_reuse_amendment"), bindings["inventory_amendment"]
        )
        or not _same(
            acceptance.get("selection_seed_amendment"), bindings["seed_amendment"]
        )
        or not _same(acceptance.get("selection_seed_review"), bindings["seed_review"])
        or audit.get("input_bindings", {}).get("proposal") != bindings["proposal"]
        or audit.get("input_bindings", {}).get("proposal_review")
        != bindings["proposal_review"]
        or audit.get("input_bindings", {}).get("amendment")
        != bindings["inventory_amendment"]
        or audit.get("input_bindings", {}).get("amendment_review")
        != bindings["inventory_amendment_review"]
        or audit.get("input_bindings", {}).get("count_compatibility")
        != bindings["count_compatibility"]
        or acceptance.get("audit_payload_sha256") != audit.get("payload_sha256")
        or acceptance.get("audit_input_bindings_sha256")
        != canonical(audit.get("input_bindings"))
        or acceptance.get("eligible_rows") != len(rows)
        or acceptance.get("eligible_case_ids_sha256")
        != inventory.get("eligible_case_ids_sha256")
        or acceptance.get("eligible_inventory_sha256")
        != inventory.get("eligible_inventory_sha256")
        or acceptance.get("counts") != audit.get("counts")
        or acceptance.get("exposure_articles") != closure.get("article_count")
        or acceptance.get("exposure_cases") != closure.get("case_count")
        or acceptance.get("exposure_input_files") != len(closure.get("inputs", []))
        or acceptance.get("exposure_inputs_sha256") != closure.get("inputs_sha256")
        or acceptance.get("unique_case_count") != 1956
        or acceptance.get("unique_article_count") != 1956
        or not _false_flags(acceptance)
    ):
        raise FreezeError("H availability acceptance changed")


def _validate_review(
    value: Mapping[str, Any],
    *,
    schema: str,
    verdict: str,
    files: set[str],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    if (
        value.get("schema") != schema
        or value.get("verdict") != verdict
        or value.get("approved") is not True
        or set(value.get("files", {})) != files
        or any(value["files"].get(name) != bindings[name] for name in files)
        or not _false_flags(value)
    ):
        raise FreezeError("cohort code review changed")


def revalidate_snapshot_identities(
    expected: Mapping[str, tuple[int, int, int, int]],
) -> None:
    for lexical, identity in expected.items():
        path = Path(lexical)
        observed = path.lstat()
        if (
            stat.S_ISLNK(observed.st_mode)
            or not stat.S_ISREG(observed.st_mode)
            or _identity(observed) != identity
        ):
            raise FreezeError(f"fixed prerequisite changed after validation: {path}")


def _scan_exposure(
    modules: Mapping[str, Any],
    raws: Mapping[str, bytes],
    bindings: Mapping[str, Mapping[str, Any]],
    values: Mapping[str, Mapping[str, Any]],
) -> tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    auditor = modules["exposure_auditor"]
    compatibility = modules["count_compatibility"]
    fallback = getattr(auditor, "_h_primary_original_identities", None)
    if fallback is None:
        fallback = auditor.identities_from_raw
        auditor._h_primary_original_identities = fallback
    exact_audit = Path(bindings["audit"]["path"]).resolve()
    exact_acceptance = Path(bindings["audit_acceptance"]["path"]).resolve()

    def parse(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
        resolved = path.resolve()
        if resolved == exact_audit:
            if raw != raws["audit"] or json.loads(raw) != values["audit"]:
                raise FreezeError("verified H audit changed during exposure scan")
            return set(), set(), True
        if resolved == exact_acceptance:
            if (
                raw != raws["audit_acceptance"]
                or json.loads(raw) != values["audit_acceptance"]
            ):
                raise FreezeError("verified H acceptance changed during exposure scan")
            return set(), set(), True
        return compatibility.parse_exact_count_receipt(path, raw, fallback)

    auditor.identities_from_raw = parse
    return auditor.exposure_inventory(results_root=RESULTS)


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
    json_names = {
        "proposal_review",
        "inventory_amendment_review",
        "auditor_review",
        "recovery_wrapper_review",
        "execution_evidence",
        "audit",
        "audit_acceptance",
        "seed_review",
        "selector_review",
        "freezer_review",
    }
    values = {name: _json(captured[name], name) for name in json_names}
    if (
        values["proposal_review"].get("verdict")
        != "APPROVE_PROSPECTIVE_PRIMARY_CAPACITY_PROPOSAL_ONLY"
        or not _same(values["proposal_review"].get("proposal"), bindings["proposal"])
        or values["inventory_amendment_review"].get("verdict")
        != "APPROVE_CONSERVATIVE_FROZEN_INVENTORY_AVAILABILITY_METHOD"
        or not _same(
            values["inventory_amendment_review"].get("amendment"),
            bindings["inventory_amendment"],
        )
        or values["auditor_review"].get("verdict")
        != "APPROVE_ONE_CONSERVATIVE_CPU_AVAILABILITY_AUDIT"
        or values["recovery_wrapper_review"].get("verdict")
        != "APPROVE_ONE_ADDITIVE_CPU_AVAILABILITY_RETRY"
        or values["seed_review"].get("verdict")
        != "APPROVE_PROSPECTIVE_SELECTOR_SEED_AND_MATCHING_CONTRACT"
        or values["seed_review"].get("selection_seed") != 2026100501
        or values["seed_review"].get("runtime_seed") != 2026100222
        or not _same(values["seed_review"].get("amendment"), bindings["seed_amendment"])
    ):
        raise FreezeError("reviewed H cohort lineage changed")
    selector_bindings = {
        **bindings,
        "select_frozen_cohort.py": bindings["selector"],
        "test_select_frozen_cohort.py": bindings["selector_tests"],
    }
    _validate_review(
        values["selector_review"],
        schema="olmo-granite-primary-capacity-selector-code-review/v1",
        verdict="APPROVE_OUTCOME_BLIND_PRIMARY_CAPACITY_DEV64_SELECTOR",
        files={"select_frozen_cohort.py", "test_select_frozen_cohort.py"},
        bindings=selector_bindings,
    )
    freezer_files = set(configured) - {"freezer_review"}
    _validate_review(
        values["freezer_review"],
        schema="olmo-granite-primary-capacity-cohort-freezer-code-review/v1",
        verdict="APPROVE_ONE_SHOT_PRIMARY_CAPACITY_DEV64_FREEZER",
        files=freezer_files,
        bindings=bindings,
    )
    modules = {
        name: _compile(captured[name], configured[name], "h_primary_capacity_" + name)
        for name in ("selector", "exposure_auditor", "count_compatibility")
    }
    validate_audit(
        values["audit"], values["audit_acceptance"], modules["selector"], bindings
    )
    exposure = current_exposure or _scan_exposure(
        modules,
        {name: value[0] for name, value in captured.items()},
        bindings,
        values,
    )
    articles, cases, inputs, audit_only = exposure
    closure = values["audit"]["exposure_closure"]
    if (
        len(articles) != closure.get("article_count")
        or len(cases) != closure.get("case_count")
        or inputs != closure.get("inputs")
        or canonical(inputs) != closure.get("inputs_sha256")
        or not any(
            row.get("parse_status") == "audit_only_not_exposure"
            and row.get("sha256") == bindings["audit"]["sha256"]
            for row in audit_only
        )
        or not any(
            row.get("parse_status") == "audit_only_not_exposure"
            and row.get("sha256") == bindings["audit_acceptance"]["sha256"]
            for row in audit_only
        )
    ):
        raise FreezeError("current exposure closure differs from accepted H audit")
    return {
        "audit": values["audit"],
        "acceptance": values["audit_acceptance"],
        "selector": modules["selector"],
        "bindings": bindings,
        "exposure": exposure,
        "scan": lambda: _scan_exposure(
            modules,
            {name: value[0] for name, value in captured.items()},
            bindings,
            values,
        ),
        "snapshot_identities": dict(snapshots.identities),
    }


def _token_count(row: Mapping[str, Any]) -> int:
    checks = row.get("render_checks")
    olmo = checks.get("olmo2") if isinstance(checks, Mapping) else None
    count = olmo.get("prefix_tokens") if isinstance(olmo, Mapping) else None
    if type(count) is not int or count <= 0:
        raise FreezeError("exact OLMo source-token proof required")
    return count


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
        raise FreezeError("deterministic H DEV64 selection failed") from error
    rows = selected.get("validation_cases")
    ids = selected.get("validation_ids")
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
    evidence = selected.get("wrong_source_evidence")
    donor_ids = selected.get("wrong_source_ids")
    if (
        set(selected) != expected_keys
        or selected.get("schema") != "olmo-granite-primary-capacity-selected-cohort/v1"
        or selected.get("selection_seed") != 2026100501
        or selected.get("runtime_seed") != 2026100222
        or selected.get("selection_outcome_blind") is not True
        or not isinstance(rows, list)
        or not isinstance(ids, list)
        or len(rows) != DEV_CASES
        or len(set(ids)) != DEV_CASES
        or len({row.get("article_sha256") for row in rows}) != DEV_CASES
        or not isinstance(evidence, list)
        or len(evidence) != DEV_CASES
        or not isinstance(donor_ids, Mapping)
        or selected.get("validation_order_sha256") != canonical(ids)
        or not _false_flags(selected)
    ):
        raise FreezeError("selected H DEV64 contract changed")
    audited = {
        (row["prefix_bucket"], row["id"]): {
            key: value
            for key, value in row.items()
            if key != "audit_only_eligible_candidate"
        }
        for row in audit["inventory"]["eligible_candidates"]
    }
    if any(
        audited.get((row.get("prefix_bucket"), row.get("id"))) != row for row in rows
    ):
        raise FreezeError("selected row differs from accepted H audit inventory")
    for bucket in validated["selector"].BUCKETS:
        bucket_rows = [row for row in rows if row["prefix_bucket"] == bucket]
        if len(bucket_rows) != 32:
            raise FreezeError("exact H DEV32 per prefix bucket required")
        for stratum in validated["selector"].STRATA:
            if (
                sum(
                    row["granite_prefix_quantile_stratum"] == stratum
                    for row in bucket_rows
                )
                != 8
            ):
                raise FreezeError("exact H DEV8 per bucket/quartile required")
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
                raise FreezeError("H wrong-source donor contract changed")
    token_counts = [_token_count(row) for row in rows]
    source_tokens = sum(token_counts)
    raw_bytes = source_tokens * SOURCE_LAYERS * SOURCE_WIDTH * BYTES_PER_VALUE
    serialized = math.ceil(raw_bytes * 1.10) + DEV_CASES * (2 << 20)
    storage = {
        "bytes_per_value": BYTES_PER_VALUE,
        "dev_cases": DEV_CASES,
        "training_cases": 0,
        "source_layers": SOURCE_LAYERS,
        "source_width": SOURCE_WIDTH,
        "olmo_source_prefix_tokens": source_tokens,
        "minimum_prefix_tokens": min(token_counts),
        "maximum_prefix_tokens": max(token_counts),
        "source_capture_files": DEV_CASES,
        "source_capture_raw_bytes": raw_bytes,
        "source_serialized_bytes_maximum": serialized,
        "disk_reserve_bytes": DISK_RESERVE_BYTES,
        "minimum_free_bytes": serialized + DISK_RESERVE_BYTES,
        "serialization_formula": "ceil(source_raw_bytes*1.10)+64*2MiB",
    }
    payload = {
        **selected,
        "schema": "olmo-granite-primary-capacity-cases/v1",
        "data_selected": True,
        "selection_performed": True,
        "selection_reperformed": False,
        "proposal": validated["bindings"]["proposal"],
        "proposal_review": validated["bindings"]["proposal_review"],
        "availability_audit": validated["bindings"]["audit"],
        "availability_audit_acceptance": validated["bindings"]["audit_acceptance"],
        "inventory_reuse_amendment": validated["bindings"]["inventory_amendment"],
        "selector_seed_amendment": validated["bindings"]["seed_amendment"],
        "selector_seed_review": validated["bindings"]["seed_review"],
        "availability_auditor": validated["bindings"]["auditor"],
        "availability_recovery_wrapper": validated["bindings"]["recovery_wrapper"],
        "selector": validated["bindings"]["selector"],
        "selector_review": validated["bindings"]["selector_review"],
        "cohort_freezer_review": validated["bindings"]["freezer_review"],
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
    remaining = memoryview(raw)
    while remaining:
        written = os.write(descriptor, remaining)
        if written <= 0:
            raise OSError("metadata write made no progress")
        remaining = remaining[written:]


def _publish(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp-")
    temporary = Path(name)
    try:
        try:
            os.fchmod(descriptor, 0o644)
            _write_all(descriptor, raw)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        staged_identity = _identity(temporary.lstat())
        staged_sha256 = hashlib.sha256(raw).hexdigest()
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        destination = path.lstat()
        if (
            stat.S_ISLNK(destination.st_mode)
            or not stat.S_ISREG(destination.st_mode)
            or _identity(destination) != staged_identity
        ):
            raise FreezeError("published destination ownership changed")
        published_raw, published = read_regular(path)
        if (
            published_raw != raw
            or published["bytes"] != len(raw)
            or published["sha256"] != staged_sha256
            or _identity(path.lstat()) != staged_identity
        ):
            raise FreezeError("published destination content changed")
        os.unlink(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def _acquire_claim(path: Path, *, output: Path, failure: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "schema": "olmo-granite-primary-capacity-cohort-freeze-claim/v1",
        "pid": os.getpid(),
        "output": str(output.absolute()),
        "failure_output": str(failure.absolute()),
        "claim_acquired_before_exposure_scans": True,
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


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    _acquire_claim(claim, output=output, failure=failure)
    owned_publication = False
    try:
        if output.exists() or failure.exists():
            raise FreezeError("one-shot cohort freeze output already exists")
        validated = validate_prerequisites()
        payload = finalize(validated)
        if validated["scan"]() != validated["exposure"]:
            raise FreezeError("current exposure closure changed during H cohort freeze")
        revalidate_snapshot_identities(validated["snapshot_identities"])
        _publish(output, payload)
        owned_publication = True
        return payload
    except BaseException as error:
        if not failure.exists():
            _publish(
                failure,
                {
                    "schema": "olmo-granite-primary-capacity-cohort-freeze-failure/v1",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "selection_published": owned_publication,
                    **FLAGS,
                },
            )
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
