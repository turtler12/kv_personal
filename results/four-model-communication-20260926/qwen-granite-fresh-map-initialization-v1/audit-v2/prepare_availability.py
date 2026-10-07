"""Additive exact audit-only compatibility for the fresh-map availability audit.

The accepted audit kernel remains responsible for exposure parsing, inventory
filtering, and feasibility.  This wrapper adds only byte-bound recognition of the
accepted direct-map audit and acceptance as audit-only metadata.  The same parser
installer accepts the forthcoming fresh-map audit and acceptance only when their
exact bindings and bytes are supplied by the reviewed freezer.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
V1 = STUDY / "audit-v1"
V1_DRIVER = V1 / "prepare_availability.py"
SELF = Path(__file__)
TEST = HERE / "test_prepare_availability.py"
CODE_REVIEW = HERE / "audit-v2-code-review-v1.json"
OUTPUT = HERE / "availability-audit-v2.json"
ACCEPTANCE = HERE / "availability-independent-acceptance-v1.json"
FAILURE = HERE / "availability-audit-v2-failure.json"
CLAIM = HERE / "availability-audit-v2.claim"
REVIEW_SCHEMA = "qwen-granite-fresh-map-initialization-audit-v2-code-review/v1"
REVIEW_VERDICT = "APPROVE_EXACT_AUDIT_ONLY_SCHEMA_COMPATIBILITY"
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
P_AUDIT = (
    RESULTS
    / "qwen-granite-direct-map-quality-v1/audit-contract-v2/availability-audit-v2.json"
)
P_ACCEPTANCE = (
    RESULTS
    / "qwen-granite-direct-map-quality-v1/audit-contract-v2/availability-independent-acceptance-v1.json"
)
PINNED = {
    "v1_driver": (
        V1_DRIVER,
        9688,
        "6a722afad248d650e9208e1adf3f389f0d61bda4477be4c2c03bee1c9f355050",
    ),
    "v1_tests": (
        V1 / "test_prepare_availability.py",
        5850,
        "6c604f0df1ef29806092f062ee5707b58e1496fabe54b3f668df3a3d87793863",
    ),
    "v1_review": (
        V1 / "audit-code-review-v1.json",
        1242,
        "ef4482eca616b6ffc9a61e6f16b631eb3a74ed4c7069c308bc7f7b1801a819a6",
    ),
    "v1_failure": (
        V1 / "availability-audit-failure-v1.json",
        520,
        "5873a43f36ba3cc8d034fe27439b244518c8f19915dc4f752817e618936ce289",
    ),
    "v1_claim": (
        V1 / "availability-audit-v1.claim",
        5614,
        "2505cd0b65584a6ebb59913962e79ed74a0d1d563a27cb94a78f2236810427d1",
    ),
    "accepted_p_audit": (
        P_AUDIT,
        31477060,
        "4cf78975e49ce80c9547a9682f00b979d8e37eff27bb9d7c79bb17310144a582",
    ),
    "accepted_p_acceptance": (
        P_ACCEPTANCE,
        2668,
        "6c1953db489acde58bea9205c25fc12c74e7900daa1f4d8b21bdb4211f8d7e56",
    ),
}


class AuditV2Error(RuntimeError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular(path: Path) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AuditV2Error("regular nonsymlink input required: " + str(path))
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if _identity(before) != _identity(after) or _identity(after) != _identity(current):
        raise AuditV2Error("input changed during read: " + str(path))
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def snapshot_pins() -> tuple[
    dict[str, bytes], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, (path, size, digest) in PINNED.items():
        raw, binding, identity = read_regular(path)
        if binding["bytes"] != size or binding["sha256"] != digest:
            raise AuditV2Error("pinned compatibility prerequisite changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def _validate_v1_failure(raw: bytes) -> None:
    try:
        failure = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditV2Error("frozen audit-v1 failure is invalid JSON") from error
    if (
        failure.get("error_type") != "AuditError"
        or failure.get("error_message") != "unknown eligible-inventory schema"
        or failure.get("output_created") is not False
        or failure.get("selection_performed") is not False
        or failure.get("tensor_values_read") is not False
        or failure.get("model_forward_performed") is not False
        or failure.get("gpu_used") is not False
        or failure.get("network_used") is not False
        or failure.get("outcome_values_used") is not False
        or any(failure.get(key) is not False for key in FLAGS)
    ):
        raise AuditV2Error("frozen audit-v1 failure evidence changed")


def snapshot_reviewed_code() -> tuple[
    dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, path in (("wrapper", SELF), ("tests", TEST), ("review", CODE_REVIEW)):
        raws[name], bindings[name], identities[name] = read_regular(path)
    try:
        review = json.loads(raws["review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditV2Error("audit-v2 code review is invalid JSON") from error
    if (
        not isinstance(review, dict)
        or review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or review.get("files")
        != {SELF.name: bindings["wrapper"], TEST.name: bindings["tests"]}
        or review.get("preserved_failure")
        != {
            "path": str(PINNED["v1_failure"][0].resolve()),
            "bytes": PINNED["v1_failure"][1],
            "sha256": PINNED["v1_failure"][2],
        }
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditV2Error("audit-v2 code review contract changed")
    return bindings, identities


def _json_object(raw: bytes, name: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditV2Error("invalid audit-only JSON: " + name) from error
    if not isinstance(value, dict):
        raise AuditV2Error("audit-only JSON object required: " + name)
    return value


def validate_audit_only_documents(
    documents: Mapping[str, tuple[Mapping[str, Any], bytes]],
) -> None:
    expected = {
        "accepted_p_audit": (
            "qwen-granite-direct-map-quality-availability-audit/v1",
            False,
            P_AUDIT,
        ),
        "accepted_p_acceptance": (
            "qwen-granite-direct-map-quality-availability-independent-acceptance/v1",
            True,
            P_ACCEPTANCE,
        ),
        "fresh_audit": (
            "qwen-granite-fresh-map-initialization-availability-audit/v1",
            False,
            OUTPUT,
        ),
        "fresh_acceptance": (
            "qwen-granite-fresh-map-initialization-availability-independent-acceptance/v1",
            True,
            ACCEPTANCE,
        ),
    }
    if not documents or not set(documents) <= set(expected):
        raise AuditV2Error("unknown audit-only document contract")
    for name, (binding, raw) in documents.items():
        value = _json_object(raw, name)
        schema, is_acceptance, expected_path = expected[name]
        if (
            set(binding) != {"path", "bytes", "sha256"}
            or Path(str(binding.get("path"))).resolve() != expected_path.resolve()
            or binding.get("bytes") != len(raw)
            or binding.get("sha256") != hashlib.sha256(raw).hexdigest()
            or value.get("schema") != schema
            or value.get("selection_performed") is not False
            or any(value.get(key) is not False for key in FLAGS)
            or (is_acceptance and value.get("approved") is not True)
        ):
            raise AuditV2Error("exact audit-only document changed: " + name)
    for acceptance_name, audit_name in (
        ("accepted_p_acceptance", "accepted_p_audit"),
        ("fresh_acceptance", "fresh_audit"),
    ):
        if acceptance_name in documents:
            if audit_name not in documents:
                raise AuditV2Error("audit-only acceptance missing bound audit")
            acceptance = _json_object(documents[acceptance_name][1], acceptance_name)
            if acceptance.get("audit") != documents[audit_name][0]:
                raise AuditV2Error("audit-only acceptance binding changed")


def install_audit_only_parser(
    auditor: Any,
    documents: Mapping[str, tuple[Mapping[str, Any], bytes]],
) -> None:
    """Install exact path-and-byte audit-only recognition over a frozen parser."""

    validate_audit_only_documents(documents)
    fallback = auditor.identities_from_raw
    by_path = {
        str(Path(str(binding["path"])).resolve()): (name, dict(binding), raw)
        for name, (binding, raw) in documents.items()
    }
    if len(by_path) != len(documents):
        raise AuditV2Error("audit-only document paths collide")

    def parse(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
        matched = by_path.get(str(path.resolve()))
        if matched is None:
            return fallback(path, raw)
        name, binding, expected_raw = matched
        if (
            raw != expected_raw
            or len(raw) != binding["bytes"]
            or hashlib.sha256(raw).hexdigest() != binding["sha256"]
        ):
            raise AuditV2Error("exact audit-only bytes changed: " + name)
        return set(), set(), True

    auditor.identities_from_raw = parse


def patch_contract(
    contract: Any,
    *,
    documents: Mapping[str, tuple[Mapping[str, Any], bytes]],
    lineage_bindings: Mapping[str, Mapping[str, Any]],
    lineage_identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    old_patch = contract.patch_original

    def patch_original(*args: Any, **kwargs: Any) -> None:
        old_patch(*args, **kwargs)
        original = args[0]
        old_configure = original._configure_exposure_parser
        old_build = original.build_payload
        old_claim = original.acquire_claim
        old_revalidate = original._revalidate_identities

        def configure(*configure_args: Any, **configure_kwargs: Any) -> None:
            old_configure(*configure_args, **configure_kwargs)
            install_audit_only_parser(configure_args[0], documents)

        def build_payload(*build_args: Any, **build_kwargs: Any) -> dict[str, Any]:
            payload = old_build(*build_args, **build_kwargs)
            study = payload["input_bindings"]["fresh_map_initialization_study"]
            study["audit_v2_compatibility"] = {
                "lineage": dict(lineage_bindings),
                "audit_only_documents": {
                    name: dict(binding) for name, (binding, _raw) in documents.items()
                },
                "cohort_exclusions_added": False,
                "selection_decisions_changed": False,
            }
            study["exposure_parser_changed"] = True
            study["exposure_exemptions_added"] = True
            payload.pop("payload_sha256", None)
            payload["payload_sha256"] = original.canonical(payload)
            return payload

        def acquire_claim(
            path: Path, code_lineage: Mapping[str, Mapping[str, Any]]
        ) -> None:
            old_claim(
                path,
                {**code_lineage, "fresh_map_audit_v2": dict(lineage_bindings)},
            )

        def revalidate(
            bindings: Mapping[str, Mapping[str, Any]],
            identities: Mapping[str, tuple[int, int, int, int]],
        ) -> None:
            old_revalidate(bindings, identities)
            for name, binding in lineage_bindings.items():
                if (
                    _identity(Path(str(binding["path"])).lstat())
                    != lineage_identities[name]
                ):
                    raise AuditV2Error("audit-v2 lineage changed: " + name)

        original._configure_exposure_parser = configure
        original.build_payload = build_payload
        original.acquire_claim = acquire_claim
        original._revalidate_identities = revalidate

    contract.patch_original = patch_original


def _load_v1(raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader("fresh_map_frozen_audit_v1", loader=None)
    if spec is None:
        raise AuditV2Error("cannot create frozen audit-v1 module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(V1_DRIVER)
    sys.modules[spec.name] = module
    exec(compile(raw, str(V1_DRIVER), "exec"), module.__dict__)
    return module


def prepare_module() -> Any:
    raws, bindings, identities = snapshot_pins()
    code_bindings, code_identities = snapshot_reviewed_code()
    _validate_v1_failure(raws["v1_failure"])
    v1 = _load_v1(raws["v1_driver"])
    contract = v1.prepare_module()
    documents = {
        "accepted_p_audit": (bindings["accepted_p_audit"], raws["accepted_p_audit"]),
        "accepted_p_acceptance": (
            bindings["accepted_p_acceptance"],
            raws["accepted_p_acceptance"],
        ),
    }
    patch_contract(
        contract,
        documents=documents,
        lineage_bindings={**bindings, **code_bindings},
        lineage_identities={**identities, **code_identities},
    )
    return contract


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    return prepare_module().run(output=output, failure=failure, claim=claim)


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
