"""Outcome-blind DEV availability audit for the fixed direct-map proposal."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
CONFIG = HERE / "audit-config-v1.json"
SELF = HERE / "prepare_availability.py"
TEST = HERE / "test_prepare_availability.py"
CODE_REVIEW = HERE / "audit-code-review-v1.json"
OUTPUT = HERE / "availability-audit-v1.json"
FAILURE = HERE / "availability-audit-failure-v1.json"
CLAIM = HERE / "availability-audit-v1.claim"
CONFIG_SHA256 = "1281310bf8116f3fe4046e418851b6e6731e418d9de21b67db458320e260716f"
SCHEMA = "qwen-granite-direct-map-quality-availability-audit/v1"
FAILURE_SCHEMA = "qwen-granite-direct-map-quality-availability-audit-failure/v1"
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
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
REVIEW_SCHEMA = "qwen-granite-direct-map-quality-availability-audit-code-review/v1"
REVIEW_VERDICT = "APPROVE_ONE_CPU_AVAILABILITY_AUDIT"


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular(path: Path) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise AuditError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AuditError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if (
        _identity(before) != _identity(after)
        or _identity(after) != _identity(current)
        or len(raw) != after.st_size
    ):
        raise AuditError(f"input changed during read: {path}")
    binding = {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return raw, binding, _identity(after)


def _compile(path: Path, name: str, raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise AuditError("cannot create reviewed dependency module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def snapshot_inputs() -> tuple[
    dict[str, bytes], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    config_raw, config_binding, config_identity = read_regular(CONFIG)
    if config_binding["sha256"] != CONFIG_SHA256:
        raise AuditError("audit config changed")
    try:
        config = json.loads(config_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError("invalid audit config") from error
    expected_keys = {
        "schema",
        "proposal",
        "proposal_review",
        "accepted_inventory",
        "accepted_inventory_acceptance",
        "reviewed_identity_auditor",
        "reviewed_inventory_validator",
        "exact_count_compatibility",
        "legacy_count_contract",
        "runtime_dependency_manifest",
        "runtime_dependency_manifest_acceptance",
        "required_cases",
        "required_per_bucket",
        "required_per_bucket_quartile",
        "selection_performed",
        "tensor_values_read",
        "model_forward_performed",
        "gpu_used",
        "network_used",
        *FLAGS,
    }
    if (
        set(config) != expected_keys
        or config.get("schema")
        != "qwen-granite-direct-map-quality-availability-audit-config/v1"
        or config.get("required_cases") != 64
        or config.get("required_per_bucket") != 32
        or config.get("required_per_bucket_quartile") != 8
        or any(
            config.get(key) is not False
            for key in expected_keys
            & {
                "selection_performed",
                "tensor_values_read",
                "model_forward_performed",
                "gpu_used",
                "network_used",
                *FLAGS,
            }
        )
    ):
        raise AuditError("audit config contract changed")
    raws = {"config": config_raw}
    bindings = {"config": config_binding}
    identities = {"config": config_identity}
    for name in (
        "proposal",
        "proposal_review",
        "accepted_inventory",
        "accepted_inventory_acceptance",
        "reviewed_identity_auditor",
        "reviewed_inventory_validator",
        "exact_count_compatibility",
        "legacy_count_contract",
        "runtime_dependency_manifest",
        "runtime_dependency_manifest_acceptance",
    ):
        record = config[name]
        if not isinstance(record, Mapping) or set(record) != {
            "path",
            "bytes",
            "sha256",
        }:
            raise AuditError("input binding changed: " + name)
        path = (HERE / str(record["path"])).resolve()
        raw, binding, identity = read_regular(path)
        if binding["bytes"] != record["bytes"] or binding["sha256"] != record["sha256"]:
            raise AuditError("bound input changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def snapshot_code_lineage() -> tuple[
    dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, path in (("producer", SELF), ("tests", TEST), ("review", CODE_REVIEW)):
        raw, binding, identity = read_regular(path)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    try:
        review = json.loads(raws["review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError("audit code review is invalid JSON") from error
    if (
        set(review) != {"schema", "verdict", "approved", "files", "scope", *FLAGS}
        or review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or review.get("files")
        != {SELF.name: bindings["producer"], TEST.name: bindings["tests"]}
        or not isinstance(review.get("scope"), str)
        or not review["scope"]
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditError("audit code review contract changed")
    return bindings, identities


def _validate_lineage(
    raws: Mapping[str, bytes], bindings: Mapping[str, Mapping[str, Any]]
) -> tuple[Any, Any, Any, Any, dict[str, list[dict[str, Any]]], dict[str, Any]]:
    try:
        review = json.loads(raws["proposal_review"])
        accepted = json.loads(raws["accepted_inventory"])
        acceptance = json.loads(raws["accepted_inventory_acceptance"])
        dependency_acceptance = json.loads(
            raws["runtime_dependency_manifest_acceptance"]
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError("invalid reviewed lineage JSON") from error
    proposal_binding = bindings["proposal"]
    if (
        review.get("schema_version") != 1
        or review.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or review.get("proposal", {}).get("bytes") != proposal_binding["bytes"]
        or review.get("proposal", {}).get("sha256") != proposal_binding["sha256"]
        or review.get("gpu_authorized_by_this_receipt") is not False
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditError("proposal review contract changed")
    body = {key: value for key, value in accepted.items() if key != "payload_sha256"}
    if (
        accepted.get("schema") != "qwen-granite-cache-supervision-availability-audit/v1"
        or accepted.get("selection_performed") is not False
        or accepted.get("data_selected") is not False
        or accepted.get("tensor_values_read") is not False
        or accepted.get("model_forward_performed") is not False
        or accepted.get("gpu_used") is not False
        or accepted.get("network_used") is not False
        or accepted.get("outcome_values_used") is not False
        or any(accepted.get(key) is not False for key in FLAGS)
        or accepted.get("payload_sha256") != canonical(body)
        or accepted.get("dependency_receipt", {})
        .get("accepted_inventory_dependency_equivalence", {})
        .get("four_tokenizers")
        != ["granite", "olmo2", "phi3", "qwen3"]
        or accepted.get("inventory_policy", {}).get(
            "accepted_pool_refiltered_against_current_exposure"
        )
        is not True
    ):
        raise AuditError("accepted inventory contract changed")
    if (
        acceptance.get("schema")
        != "qwen-granite-cache-supervision-availability-audit-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FROZEN_CACHE_SUPERVISION_ELIGIBILITY_INVENTORY"
        or acceptance.get("approved") is not True
        or acceptance.get("audit", {}).get("sha256")
        != bindings["accepted_inventory"]["sha256"]
        or acceptance.get("eligible_rows") != 3513
        or any(acceptance.get(key) is not False for key in FLAGS)
    ):
        raise AuditError("accepted inventory acceptance changed")
    if (
        dependency_acceptance.get("schema")
        != "olmo-granite-cache-supervision-fresh-dev-independent-acceptance/v1"
        or dependency_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or dependency_acceptance.get("approved") is not True
        or dependency_acceptance.get("candidate", {}).get("sha256")
        != bindings["runtime_dependency_manifest"]["sha256"]
        or any(dependency_acceptance.get(key) is not False for key in FLAGS)
    ):
        raise AuditError("runtime dependency manifest acceptance changed")
    auditor = _compile(
        Path(bindings["reviewed_identity_auditor"]["path"]),
        "cache_supervision_reviewed_identity_auditor",
        raws["reviewed_identity_auditor"],
    )
    validator = _compile(
        Path(bindings["reviewed_inventory_validator"]["path"]),
        "cache_supervision_reviewed_inventory_validator",
        raws["reviewed_inventory_validator"],
    )
    compatibility = _compile(
        Path(bindings["exact_count_compatibility"]["path"]),
        "cache_supervision_exact_count_compatibility",
        raws["exact_count_compatibility"],
    )
    legacy_count = _compile(
        Path(bindings["legacy_count_contract"]["path"]),
        "direct_map_legacy_count_contract",
        raws["legacy_count_contract"],
    )
    rows = accepted.get("inventory", {}).get("eligible_candidates")
    if not isinstance(rows, list) or len(rows) != 3513:
        raise AuditError("accepted inventory row count changed")
    raw_grouped = {
        bucket: [row for row in rows if row.get("prefix_bucket") == bucket]
        for bucket in BUCKETS
    }
    validated_inventory, validated_counts, validated_feasibility = (
        auditor.freeze_dev_inventory(
            raw_grouped, exposed_articles=set(), exposed_cases=set()
        )
    )
    if (
        validated_inventory != accepted.get("inventory")
        or validated_counts != accepted.get("counts")
        or validated_feasibility != accepted.get("feasibility")
    ):
        raise AuditError("accepted inventory replay changed")
    grouped = {
        bucket: [
            row
            for row in validated_inventory["eligible_candidates"]
            if row["prefix_bucket"] == bucket
        ]
        for bucket in BUCKETS
    }
    return auditor, validator, compatibility, legacy_count, grouped, accepted


def _configure_exposure_parser(
    auditor: Any,
    compatibility: Any,
    legacy_count: Any,
    accepted_inventory_path: Path,
    accepted_inventory_sha256: str,
) -> None:
    identity_fallback = auditor.identities_from_raw

    def compatibility_fallback(
        path: Path, raw: bytes
    ) -> tuple[set[str], set[str], bool]:
        return compatibility.parse_exact_count_receipt(path, raw, identity_fallback)

    def parse(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
        if path.resolve() == accepted_inventory_path.resolve():
            if hashlib.sha256(raw).hexdigest() != accepted_inventory_sha256:
                raise AuditError("accepted audit-only inventory changed during scan")
            return set(), set(), True
        return legacy_count.parse_exact_count_receipt(
            path, raw, compatibility_fallback, results_root=RESULTS
        )

    auditor.identities_from_raw = parse


def build_payload(
    *,
    bindings: Mapping[str, Mapping[str, Any]],
    accepted: Mapping[str, Any],
    auditor: Any,
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    exposure: tuple[Any, ...],
    runtime_dependency_closure: Mapping[str, Any],
) -> dict[str, Any]:
    articles, cases, exposure_inputs, audit_only_inputs = exposure
    inventory, counts, feasibility = auditor.freeze_dev_inventory(
        grouped, exposed_articles=articles, exposed_cases=cases
    )
    payload = {
        "schema": SCHEMA,
        "state": "DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED",
        "input_bindings": dict(bindings),
        "dependency_receipt": {
            "accepted_inventory_dependency_equivalence": accepted["dependency_receipt"][
                "accepted_inventory_dependency_equivalence"
            ],
            "accepted_inventory_runtime_dependency_closure": accepted[
                "dependency_receipt"
            ]["current_runtime_dependency_closure"],
            "current_runtime_dependency_closure": dict(runtime_dependency_closure),
            "four_frozen_tokenizers_bound": True,
            "no_candidates_introduced": True,
        },
        "source_inventory": {
            "accepted_rows": 3513,
            "accepted_inventory_sha256": accepted["inventory"][
                "eligible_inventory_sha256"
            ],
            "current_eligible_rows": len(inventory["eligible_candidates"]),
            "conservative_refilter_only": True,
        },
        "exposure_closure": {
            "article_count": len(articles),
            "case_count": len(cases),
            "inputs": exposure_inputs,
            "inputs_sha256": canonical(exposure_inputs),
            "audit_only_snapshots_ignored_as_exposure": audit_only_inputs,
            "identity_extraction_only": True,
            "outcome_fields_used": False,
            "complete_current_campaign_required": True,
            "future_selector_requires_exact_current_closure": True,
        },
        "inventory": inventory,
        "counts": counts,
        "feasibility": feasibility,
        "inventory_policy": {
            "audit_only": True,
            "accepted_pool_refiltered_against_current_exposure": True,
            "candidates_are_not_exposures": True,
            "required_per_bucket_quartile": 8,
            "selection_performed": False,
        },
        "data_selected": False,
        "selection_performed": False,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "outcome_values_used": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise AuditError("short write while publishing availability audit")
        offset += written


def publish_json(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o644)
        _write_all(descriptor, raw)
        os.fsync(descriptor)
        staged = os.fstat(descriptor)
        os.close(descriptor)
        descriptor = -1
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        linked_raw, linked_binding, linked_identity = read_regular(path)
        if (
            linked_raw != raw
            or linked_binding["sha256"] != hashlib.sha256(raw).hexdigest()
            or linked_identity != _identity(staged)
        ):
            raise AuditError("published availability audit identity or content changed")
        return linked_binding
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def acquire_claim(path: Path, code_lineage: Mapping[str, Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        _write_all(
            descriptor,
            (
                json.dumps(
                    {
                        "schema": "qwen-granite-direct-map-quality-availability-audit-claim/v1",
                        "code_lineage": dict(code_lineage),
                        **FLAGS,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _revalidate_identities(
    bindings: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    for name, binding in bindings.items():
        path = Path(str(binding["path"]))
        current = path.lstat()
        if _identity(current) != identities[name]:
            raise AuditError("bound input changed before publication: " + name)


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    if output.exists() or failure.exists() or claim.exists():
        raise AuditError("availability audit is one-shot")
    code_bindings, code_identities = snapshot_code_lineage()
    acquire_claim(claim, code_bindings)
    try:
        raws, bindings, identities = snapshot_inputs()
        auditor, _validator, compatibility, legacy_count, grouped, accepted = (
            _validate_lineage(raws, bindings)
        )
        _configure_exposure_parser(
            auditor,
            compatibility,
            legacy_count,
            Path(bindings["accepted_inventory"]["path"]),
            str(bindings["accepted_inventory"]["sha256"]),
        )
        dependency_before = _validator.snapshot_runtime_dependencies(
            raws["runtime_dependency_manifest"]
        )
        if (
            dependency_before
            != accepted["dependency_receipt"]["current_runtime_dependency_closure"]
        ):
            raise AuditError("accepted runtime dependency closure changed")
        before = auditor.exposure_inventory(results_root=RESULTS)
        payload = build_payload(
            bindings={**bindings, "audit_code": code_bindings},
            accepted=accepted,
            auditor=auditor,
            grouped=grouped,
            exposure=before,
            runtime_dependency_closure=dependency_before,
        )
        after = auditor.exposure_inventory(results_root=RESULTS)
        if before != after:
            raise AuditError("exposure closure changed during availability audit")
        dependency_after = _validator.snapshot_runtime_dependencies(
            raws["runtime_dependency_manifest"]
        )
        if dependency_before != dependency_after:
            raise AuditError("runtime dependencies changed during availability audit")
        _revalidate_identities(bindings, identities)
        _revalidate_identities(code_bindings, code_identities)
        publish_json(output, payload)
        return payload
    except BaseException as error:
        receipt = {
            "schema": FAILURE_SCHEMA,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "output_created": output.exists(),
            "selection_performed": False,
            "tensor_values_read": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "network_used": False,
            "outcome_values_used": False,
            **FLAGS,
        }
        if not failure.exists():
            publish_json(failure, receipt)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failure-output", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    run(output=args.output, failure=args.failure_output, claim=args.claim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
