"""Exact audit-only compatibility wrapper for the frozen direct-map auditor."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any, Callable, Iterable, Mapping

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
ORIGINAL = STUDY / "audit-v1"
ORIGINAL_DRIVER = ORIGINAL / "prepare_availability.py"
ORIGINAL_FAILURE = ORIGINAL / "availability-audit-failure-v1.json"
ROOT_FAILURE = ORIGINAL / "root-execution-failure-v1.json"
H_AUDIT = (
    RESULTS
    / "olmo-granite-primary-capacity-v1"
    / "availability-dependency-recovery-v2"
    / "availability-audit-v1.json"
)
H_ACCEPTANCE = H_AUDIT.with_name("availability-audit-independent-acceptance-v1.json")
SELF = Path(__file__)
TEST = HERE / "test_prepare_availability.py"
CODE_REVIEW = HERE / "code-review-v1.json"
OUTPUT = HERE / "availability-audit-contract-v2.json"
FAILURE = HERE / "availability-audit-contract-v2-failure.json"
CLAIM = HERE / "availability-audit-contract-v2.claim"
REVIEW_SCHEMA = "qwen-granite-direct-map-quality-audit-contract-v2-code-review/v1"
REVIEW_VERDICT = "APPROVE_EXACT_PRIMARY_CAPACITY_AUDIT_ONLY_COMPATIBILITY"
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
ORIGINAL_LINEAGE = {
    "driver": (
        ORIGINAL_DRIVER,
        22292,
        "9a1ed8b4c0fe78deb17f3fa16e1b993edaad5af249427055327c8982a2bc216d",
    ),
    "tests": (
        ORIGINAL / "test_prepare_availability.py",
        13855,
        "f2029083e3c830e8b9eb2df09e67b7e3ee2bba2602f1b78669ec9d05e871843d",
    ),
    "config": (
        ORIGINAL / "audit-config-v1.json",
        3571,
        "1281310bf8116f3fe4046e418851b6e6731e418d9de21b67db458320e260716f",
    ),
    "code_review": (
        ORIGINAL / "audit-code-review-v1.json",
        1254,
        "d7eff11a1888dd4f9483c06c9b8634686a9a4a3b4f8f665a847a8aa76769c454",
    ),
    "failure": (
        ORIGINAL_FAILURE,
        520,
        "5873a43f36ba3cc8d034fe27439b244518c8f19915dc4f752817e618936ce289",
    ),
    "root_failure": (
        ROOT_FAILURE,
        1976,
        "ae3c68798855c69aa6fcbb02da4f8b0f9c2644f518a9ae28da2e4b6ddf07542f",
    ),
}
H_LINEAGE = {
    "primary_capacity_audit": (
        H_AUDIT,
        33482703,
        "22751c36a9d40df4b69b1dc94170277e71b7e3c75c95148ae4cac972071d4207",
    ),
    "primary_capacity_audit_acceptance": (
        H_ACCEPTANCE,
        6782,
        "b30a934eaedd71044371a631073fa5f4f7c38b49fc832ff097e77c8a9fa1a986",
    ),
}
LAYER_ROOT = RESULTS / "qwen-granite-layer-correspondence-v1"
LAYER_SOURCE_DOCUMENTS = {
    "source-availability-plan-v1.json": (
        330538,
        "0543b9973bf6917bdbc66a4f834e6c8efa2d0cb3ecf0c93dc87f3ec6bd1fa3ac",
        "qwen-granite-layer-correspondence-source-availability-plan/v1",
        "source_records",
    ),
    "source-availability-v1.json": (
        87421,
        "014a26f92edc338e5a8ab007a0db1ff5f3c5f337bb3b15eb11b24bdad24d8909",
        "qwen-granite-layer-current-source-stat-inventory/v1",
        "path_stat_identities",
    ),
}
LAYER_LINEAGE = {
    "layer_source_plan": (
        LAYER_ROOT / "source-availability-plan-v1.json",
        330538,
        LAYER_SOURCE_DOCUMENTS["source-availability-plan-v1.json"][1],
    ),
    "layer_source_inventory": (
        LAYER_ROOT / "source-availability-v1.json",
        87421,
        LAYER_SOURCE_DOCUMENTS["source-availability-v1.json"][1],
    ),
    "layer_source_plan_upload_copy": (
        LAYER_ROOT / "upload-v1/source-availability-plan-v1.json",
        330538,
        LAYER_SOURCE_DOCUMENTS["source-availability-plan-v1.json"][1],
    ),
    "layer_source_inventory_upload_copy": (
        LAYER_ROOT / "upload-v1/source-availability-v1.json",
        87421,
        LAYER_SOURCE_DOCUMENTS["source-availability-v1.json"][1],
    ),
    "layer_source_acceptance": (
        LAYER_ROOT / "source-availability-independent-acceptance-v1.json",
        2432,
        "7bc4172b09e3ed11286f7f8cbd9fdd92ac7d4f8d0ea1ba252d079daa0bfe970a",
    ),
}


class AuditContractError(RuntimeError):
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
        raise AuditContractError(
            f"regular nonsymlink input required: {path}"
        ) from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AuditContractError(f"regular nonsymlink input required: {path}")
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
        raise AuditContractError(f"input changed during read: {path}")
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def _snapshot_exact(
    records: Mapping[str, tuple[Path, int, str]],
) -> tuple[
    dict[str, bytes], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, (path, expected_bytes, expected_sha256) in records.items():
        raw, binding, identity = read_regular(path)
        if binding["bytes"] != expected_bytes or binding["sha256"] != expected_sha256:
            raise AuditContractError("frozen lineage changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def _validate_original(raws: Mapping[str, bytes]) -> None:
    try:
        failure = json.loads(raws["failure"])
        root_failure = json.loads(raws["root_failure"])
        review = json.loads(raws["code_review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditContractError("frozen original lineage is invalid JSON") from error
    if (
        failure.get("schema")
        != "qwen-granite-direct-map-quality-availability-audit-failure/v1"
        or failure.get("error_message") != "unknown eligible-inventory schema"
        or failure.get("output_created") is not False
        or failure.get("selection_performed") is not False
        or failure.get("gpu_used") is not False
        or root_failure.get("schema") != "direct-map-audit-execution-failure/v1"
        or root_failure.get("failure", {}).get("sha256")
        != ORIGINAL_LINEAGE["failure"][2]
        or root_failure.get("stage")
        != "first exposure_inventory: old matched-fresh _identities line168 rejected unknown eligible-inventory schema"
        or root_failure.get("original_artifacts_preserved") is not True
        or root_failure.get("reexecution_forbidden") is not True
        or review.get("schema")
        != "qwen-granite-direct-map-quality-availability-audit-code-review/v1"
        or review.get("verdict") != "APPROVE_ONE_CPU_AVAILABILITY_AUDIT"
        or review.get("approved") is not True
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditContractError("frozen original failure or review changed")


def _validate_h_lineage(
    raws: Mapping[str, bytes], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    try:
        audit = json.loads(raws["primary_capacity_audit"])
        acceptance = json.loads(raws["primary_capacity_audit_acceptance"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditContractError(
            "primary-capacity audit lineage is invalid JSON"
        ) from error
    body = {key: value for key, value in audit.items() if key != "payload_sha256"}
    policy = audit.get("inventory_policy")
    inventory = audit.get("inventory")
    if (
        audit.get("schema") != "olmo-granite-primary-capacity-availability-audit/v1"
        or audit.get("selection_performed") is not False
        or audit.get("data_selected") is not False
        or audit.get("tensor_values_read") is not False
        or audit.get("model_forward_performed") is not False
        or audit.get("gpu_used") is not False
        or audit.get("network_used") is not False
        or audit.get("outcome_values_used") is not False
        or any(audit.get(key) is not False for key in FLAGS)
        or not isinstance(policy, Mapping)
        or policy.get("candidates_are_not_exposures") is not True
        or policy.get("selection_performed") is not False
        or policy.get("required_per_bucket_quartile") != 8
        or not isinstance(inventory, Mapping)
        or not isinstance(inventory.get("eligible_candidates"), list)
        or len(inventory["eligible_candidates"]) != 3632
        or audit.get("payload_sha256") != canonical(body)
    ):
        raise AuditContractError("primary-capacity audit-only contract changed")
    if (
        acceptance.get("schema")
        != "olmo-granite-primary-capacity-availability-audit-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FROZEN_PRIMARY_CAPACITY_ELIGIBILITY_INVENTORY"
        or acceptance.get("approved") is not True
        or acceptance.get("audit") != bindings["primary_capacity_audit"]
        or acceptance.get("eligible_rows") != 3632
        or acceptance.get("selection_implementation_approved") is not True
        or acceptance.get("data_selection_approved") is not False
        or acceptance.get("gpu_execution_approved") is not False
        or any(acceptance.get(key) is not False for key in FLAGS)
    ):
        raise AuditContractError("primary-capacity audit acceptance changed")


def _validate_layer_lineage(
    raws: Mapping[str, bytes], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    try:
        acceptance = json.loads(raws["layer_source_acceptance"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditContractError("layer source acceptance is invalid JSON") from error
    accepted_bindings = acceptance.get("bindings")
    if (
        acceptance.get("schema")
        != "qwen-granite-layer-source-availability-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_CURRENT_SOURCE_STAT_AVAILABILITY"
        or acceptance.get("records") != 128
        or acceptance.get("tensor_bytes_read") != 0
        or acceptance.get("tensor_deserializations") != 0
        or acceptance.get("historical_hashes_computed") != 0
        or acceptance.get("current_sha256_verified") is not False
        or not isinstance(accepted_bindings, Mapping)
        or accepted_bindings.get("source-availability-plan-v1.json")
        != bindings["layer_source_plan"]
        or accepted_bindings.get("source-availability-v1.json")
        != bindings["layer_source_inventory"]
        or any(acceptance.get(key) is not False for key in FLAGS)
    ):
        raise AuditContractError("layer source acceptance changed")
    if (
        raws["layer_source_plan"] != raws["layer_source_plan_upload_copy"]
        or raws["layer_source_inventory"] != raws["layer_source_inventory_upload_copy"]
    ):
        raise AuditContractError("layer source upload copies changed")


def snapshot_additive_lineage() -> tuple[
    dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, path in (
        ("wrapper", SELF),
        ("tests", TEST),
        ("code_review", CODE_REVIEW),
    ):
        raw, binding, identity = read_regular(path)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    try:
        review = json.loads(raws["code_review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditContractError("additive code review is invalid JSON") from error
    if (
        set(review)
        != {
            "schema",
            "verdict",
            "approved",
            "files",
            "original_failure",
            "root_failure",
            "scope",
            *FLAGS,
        }
        or review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or review.get("files")
        != {SELF.name: bindings["wrapper"], TEST.name: bindings["tests"]}
        or review.get("original_failure")
        != {
            "path": str(ORIGINAL_FAILURE.resolve()),
            "bytes": ORIGINAL_LINEAGE["failure"][1],
            "sha256": ORIGINAL_LINEAGE["failure"][2],
        }
        or review.get("root_failure")
        != {
            "path": str(ROOT_FAILURE.resolve()),
            "bytes": ORIGINAL_LINEAGE["root_failure"][1],
            "sha256": ORIGINAL_LINEAGE["root_failure"][2],
        }
        or not isinstance(review.get("scope"), str)
        or not review["scope"]
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditContractError("additive code review contract changed")
    return bindings, identities


def parse_primary_capacity_audit(
    path: Path,
    raw: bytes,
    fallback: Callable[[Path, bytes], tuple[set[str], set[str], bool]],
    *,
    expected_raw: bytes,
) -> tuple[set[str], set[str], bool]:
    if path.resolve() != H_AUDIT.resolve():
        return fallback(path, raw)
    if raw != expected_raw:
        raise AuditContractError(
            "accepted primary-capacity audit changed during exposure scan"
        )
    return set(), set(), True


def _layer_source_paths(name: str) -> set[Path]:
    return {(LAYER_ROOT / name).resolve(), (LAYER_ROOT / "upload-v1" / name).resolve()}


def parse_layer_source_document(
    path: Path,
    raw: bytes,
    fallback: Callable[[Path, bytes], tuple[set[str], set[str], bool]],
) -> tuple[set[str], set[str], bool]:
    matched = next(
        (
            (name, contract)
            for name, contract in LAYER_SOURCE_DOCUMENTS.items()
            if path.resolve() in _layer_source_paths(name)
        ),
        None,
    )
    if matched is None:
        return fallback(path, raw)
    name, (expected_bytes, expected_sha256, schema, records_key) = matched
    if len(raw) != expected_bytes or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise AuditContractError("exact layer source document changed: " + name)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditContractError(
            "exact layer source document is invalid JSON"
        ) from error
    counts = value.get("counts")
    records = value.get(records_key)
    if (
        value.get("schema") != schema
        or not isinstance(counts, Mapping)
        or type(counts.get("unique_case_ids")) is not int
        or counts.get("unique_case_ids") != 128
        or type(counts.get("unique_articles")) is not int
        or counts.get("unique_articles") != 128
        or not isinstance(records, list)
        or len(records) != 128
    ):
        raise AuditContractError(
            "exact layer source identity contract changed: " + name
        )
    cases: set[str] = set()
    articles: set[str] = set()
    for row in records:
        if not isinstance(row, Mapping):
            raise AuditContractError("exact layer source row changed: " + name)
        case_id = row.get("case_id")
        article = row.get("article_sha256")
        if (
            not isinstance(case_id, str)
            or not case_id
            or not isinstance(article, str)
            or len(article) != 64
            or any(character not in "0123456789abcdef" for character in article)
        ):
            raise AuditContractError("exact layer source row changed: " + name)
        cases.add(case_id)
        articles.add(article)
    if len(cases) != 128 or len(articles) != 128:
        raise AuditContractError(
            "exact layer source identities are not unique: " + name
        )
    return articles, cases, False


def _revalidate(
    bindings: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    for name, binding in bindings.items():
        path = Path(str(binding["path"]))
        if _identity(path.lstat()) != identities[name]:
            raise AuditContractError(
                "bound lineage changed before publication: " + name
            )


def _load_original(raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader("direct_map_frozen_auditor_v1", loader=None)
    if spec is None:
        raise AuditContractError("cannot create frozen original module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(ORIGINAL_DRIVER)
    sys.modules[spec.name] = module
    exec(compile(raw, str(ORIGINAL_DRIVER), "exec"), module.__dict__)
    return module


def patch_original(
    module: Any,
    original_bindings: Mapping[str, Mapping[str, Any]],
    original_identities: Mapping[str, tuple[int, int, int, int]],
    h_raws: Mapping[str, bytes],
    h_bindings: Mapping[str, Mapping[str, Any]],
    h_identities: Mapping[str, tuple[int, int, int, int]],
    layer_bindings: Mapping[str, Mapping[str, Any]],
    layer_identities: Mapping[str, tuple[int, int, int, int]],
    additive_bindings: Mapping[str, Mapping[str, Any]],
    additive_identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    original_configure = module._configure_exposure_parser
    original_build = module.build_payload
    original_claim = module.acquire_claim
    original_revalidate = module._revalidate_identities

    def configure(*args: Any, **kwargs: Any) -> None:
        original_configure(*args, **kwargs)
        auditor = args[0]
        fallback = auditor.identities_from_raw

        def layer_fallback(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
            return parse_layer_source_document(path, raw, fallback)

        def parse(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
            return parse_primary_capacity_audit(
                path,
                raw,
                layer_fallback,
                expected_raw=h_raws["primary_capacity_audit"],
            )

        auditor.identities_from_raw = parse

    def acquire_claim(
        path: Path, code_lineage: Mapping[str, Mapping[str, Any]]
    ) -> None:
        original_claim(
            path,
            {
                **code_lineage,
                "audit_contract_v2": dict(additive_bindings),
                "frozen_original": dict(original_bindings),
                "accepted_primary_capacity_audit": dict(h_bindings),
                "accepted_layer_source_metadata": dict(layer_bindings),
            },
        )

    def build_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = original_build(*args, **kwargs)
        payload["input_bindings"]["audit_contract_v2"] = {
            "additive_lineage": dict(additive_bindings),
            "frozen_original": dict(original_bindings),
            "original_failure": dict(original_bindings["failure"]),
            "root_execution_failure": dict(original_bindings["root_failure"]),
            "accepted_primary_capacity_audit": dict(h_bindings),
            "accepted_layer_source_metadata": dict(layer_bindings),
            "exact_layer_source_documents": {
                name: {
                    "paths": sorted(str(path) for path in _layer_source_paths(name)),
                    "bytes": contract[0],
                    "sha256": contract[1],
                    "schema": contract[2],
                    "records_key": contract[3],
                }
                for name, contract in LAYER_SOURCE_DOCUMENTS.items()
            },
            "interpretation": "exact_independently_accepted_unselected_inventory_is_audit_only_not_exposure",
            "all_other_metadata_uses_frozen_fallback": True,
        }
        payload.pop("payload_sha256", None)
        payload["payload_sha256"] = module.canonical(payload)
        return payload

    def revalidate(
        bindings: Mapping[str, Mapping[str, Any]],
        identities: Mapping[str, tuple[int, int, int, int]],
    ) -> None:
        original_revalidate(bindings, identities)
        _revalidate(original_bindings, original_identities)
        _revalidate(h_bindings, h_identities)
        _revalidate(layer_bindings, layer_identities)
        _revalidate(additive_bindings, additive_identities)

    module._configure_exposure_parser = configure
    module.acquire_claim = acquire_claim
    module.build_payload = build_payload
    module._revalidate_identities = revalidate


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    additive_bindings, additive_identities = snapshot_additive_lineage()
    original_raws, original_bindings, original_identities = _snapshot_exact(
        ORIGINAL_LINEAGE
    )
    h_raws, h_bindings, h_identities = _snapshot_exact(H_LINEAGE)
    layer_raws, layer_bindings, layer_identities = _snapshot_exact(LAYER_LINEAGE)
    _validate_original(original_raws)
    _validate_h_lineage(h_raws, h_bindings)
    _validate_layer_lineage(layer_raws, layer_bindings)
    module = _load_original(original_raws["driver"])
    patch_original(
        module,
        original_bindings,
        original_identities,
        h_raws,
        h_bindings,
        h_identities,
        layer_bindings,
        layer_identities,
        additive_bindings,
        additive_identities,
    )
    _revalidate(original_bindings, original_identities)
    _revalidate(h_bindings, h_identities)
    _revalidate(layer_bindings, layer_identities)
    _revalidate(additive_bindings, additive_identities)
    return module.run(output=output, failure=failure, claim=claim)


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
