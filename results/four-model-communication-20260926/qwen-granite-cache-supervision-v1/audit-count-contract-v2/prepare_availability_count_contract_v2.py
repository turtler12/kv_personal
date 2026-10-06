"""Additive exact-count repair for the frozen cache-supervision auditor."""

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
ORIGINAL = STUDY / "audit-v1"
ORIGINAL_DRIVER = ORIGINAL / "prepare_availability.py"
ORIGINAL_FAILURE = ORIGINAL / "availability-audit-failure-v1.json"
OUTPUT = HERE / "availability-audit-count-contract-v2.json"
FAILURE = HERE / "availability-audit-count-contract-v2-failure.json"
CLAIM = HERE / "availability-audit-count-contract-v2.claim"
TESTS = HERE / "test_prepare_availability_count_contract_v2.py"
CODE_REVIEW = HERE / "code-review-v1.json"
REVIEW_SCHEMA = (
    "qwen-granite-cache-supervision-availability-count-contract-v2-code-review/v1"
)
REVIEW_VERDICT = "APPROVE_EXACT_LATENT_CAPTURE_COUNT_CONTRACT_REPAIR"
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
        19503,
        "48468514afa735465f6b41b89447cc10571ac53a73bd9dad1d1da1565131d2b4",
    ),
    "tests": (
        ORIGINAL / "test_prepare_availability.py",
        8289,
        "90d4c4693ad7a10a9dac3511260ae5272eca9b45ebdd247d26475bc94582a56e",
    ),
    "config": (
        ORIGINAL / "audit-config-v1.json",
        2555,
        "b0c52488fc4d097a43205e79c7adaa2c7049d9e24ab5e7992182e532f90494cf",
    ),
    "code_review": (
        ORIGINAL / "code-review-v1.json",
        2051,
        "44243f00ed38b747d94c3b0165b98b0f79e487fa6e3877ee1be3bc4ff768547b",
    ),
    "failure": (
        ORIGINAL_FAILURE,
        531,
        "f042c825bd01472ff5ce974c707fa1acdeb1e023ddc6474c936852cedc29430f",
    ),
    "failure_evidence": (
        ORIGINAL / "execution-failure-v1/evidence.json",
        2734,
        "670c42fbd252bd5fbbe0514b721e10e463b0897a104eec407d45091bbd24dfd8",
    ),
}
RECEIPT_RELATIVE_PATHS = (
    "qwen-granite-latent-capacity-v1/capture-v1/capture-independent-acceptance-v1.json",
    "qwen-granite-latent-capacity-v1/evaluation-v1/upload-v1/capture-acceptance.json",
    "qwen-granite-latent-capacity-v1/training-v1/upload-v1/latent_capture_acceptance.json",
)
RECEIPT_BYTES = 2741
RECEIPT_SHA256 = "de92885b0e15f9a5ebb3ed8d600223479a664253f5facbf2e26ccb7961755f1a"
RECEIPT_SCHEMA = "qwen-granite-latent-capacity-source-capture-independent-acceptance/v1"
RECEIPT_VERDICT = "ACCEPT_VALID_LATENT_CAPACITY_SOURCE_CAPTURE"


class CountContractError(RuntimeError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular(path: Path) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise CountContractError(
            f"regular nonsymlink input required: {path}"
        ) from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise CountContractError(f"regular nonsymlink input required: {path}")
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
        raise CountContractError(f"input changed during read: {path}")
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def load_original() -> tuple[
    Any, dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, (path, expected_bytes, expected_sha256) in ORIGINAL_LINEAGE.items():
        raw, binding, identity = read_regular(path)
        if binding["bytes"] != expected_bytes or binding["sha256"] != expected_sha256:
            raise CountContractError("frozen original lineage changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    try:
        failure = json.loads(raws["failure"])
        failure_evidence = json.loads(raws["failure_evidence"])
        review = json.loads(raws["code_review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CountContractError("frozen original lineage is invalid JSON") from error
    if (
        failure.get("schema")
        != "qwen-granite-cache-supervision-availability-audit-failure/v1"
        or failure.get("error_message")
        != "ambiguous case identity list: unique_case_ids"
        or failure.get("output_created") is not False
        or failure.get("selection_performed") is not False
        or failure.get("tensor_values_read") is not False
        or failure.get("gpu_used") is not False
        or failure_evidence.get("schema")
        != "qwen-granite-cache-supervision-availability-execution-failure/v1"
        or failure_evidence.get("files", {})
        .get("availability-audit-failure-v1.json", {})
        .get("sha256")
        != ORIGINAL_LINEAGE["failure"][2]
        or failure_evidence.get("audit_published") is not False
        or failure_evidence.get("selection_performed") is not False
        or failure_evidence.get("gpu_used") is not False
        or review.get("verdict") != "APPROVE_ONE_CPU_AVAILABILITY_AUDIT"
        or review.get("approved") is not True
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise CountContractError("frozen original failure or review changed")
    spec = importlib.util.spec_from_loader(
        "cache_supervision_frozen_auditor_v1", loader=None
    )
    if spec is None:
        raise CountContractError("cannot create frozen original module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(ORIGINAL_DRIVER)
    sys.modules[spec.name] = module
    exec(compile(raws["driver"], str(ORIGINAL_DRIVER), "exec"), module.__dict__)
    return module, bindings, identities


def snapshot_additive_lineage() -> tuple[
    dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    paths = {"wrapper": Path(__file__), "tests": TESTS, "code_review": CODE_REVIEW}
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, path in paths.items():
        raw, binding, identity = read_regular(path)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    try:
        review = json.loads(raws["code_review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CountContractError("additive code review is invalid JSON") from error
    if set(review) != {
        "schema",
        "verdict",
        "approved",
        "files",
        "original_failure",
        "scope",
        *FLAGS,
    }:
        raise CountContractError("additive code review keyset changed")
    files = review.get("files")
    if (
        review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or not isinstance(files, dict)
        or set(files)
        != {
            "prepare_availability_count_contract_v2.py",
            "test_prepare_availability_count_contract_v2.py",
        }
        or files["prepare_availability_count_contract_v2.py"] != bindings["wrapper"]
        or files["test_prepare_availability_count_contract_v2.py"] != bindings["tests"]
        or review.get("original_failure")
        != {
            "path": str(ORIGINAL_FAILURE.resolve()),
            "bytes": ORIGINAL_LINEAGE["failure"][1],
            "sha256": ORIGINAL_LINEAGE["failure"][2],
        }
        or not isinstance(review.get("scope"), str)
        or not review["scope"]
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise CountContractError("additive code review contract changed")
    return bindings, identities


def _receipt_paths(results_root: Path) -> set[Path]:
    return {(results_root / relative).resolve() for relative in RECEIPT_RELATIVE_PATHS}


def parse_exact_count_receipt(
    path: Path,
    raw: bytes,
    fallback: Callable[[Path, bytes], tuple[set[str], set[str], bool]],
    *,
    results_root: Path,
) -> tuple[set[str], set[str], bool]:
    if path.resolve() not in _receipt_paths(results_root):
        return fallback(path, raw)
    if len(raw) != RECEIPT_BYTES or hashlib.sha256(raw).hexdigest() != RECEIPT_SHA256:
        raise CountContractError("exact latent capture acceptance receipt changed")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CountContractError(
            "exact latent capture acceptance is invalid JSON"
        ) from error
    if (
        value.get("schema") != RECEIPT_SCHEMA
        or value.get("verdict") != RECEIPT_VERDICT
        or value.get("approved") is not True
        or type(value.get("unique_case_ids")) is not int
        or value.get("unique_case_ids") != 64
        or type(value.get("unique_articles")) is not int
        or value.get("unique_articles") != 64
        or any(value.get(key) is not False for key in FLAGS)
    ):
        raise CountContractError(
            "exact latent capture acceptance count contract changed"
        )
    normalized = dict(value)
    del normalized["unique_case_ids"]
    return fallback(
        path,
        (json.dumps(normalized, sort_keys=True, separators=(",", ":")) + "\n").encode(),
    )


def patch_original(
    module: Any,
    bindings: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, tuple[int, int, int, int]],
    additive_bindings: Mapping[str, Mapping[str, Any]],
    additive_identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    original_configure = module._configure_exposure_parser
    original_build = module.build_payload
    original_revalidate = module._revalidate_identities

    def configure(auditor: Any, compatibility: Any, path: Path, digest: str) -> None:
        original_configure(auditor, compatibility, path, digest)
        fallback = auditor.identities_from_raw
        auditor.identities_from_raw = lambda candidate, raw: parse_exact_count_receipt(
            candidate, raw, fallback, results_root=module.RESULTS
        )

    def build_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = original_build(*args, **kwargs)
        payload["input_bindings"]["count_contract_v2"] = {
            "additive_lineage": dict(additive_bindings),
            "frozen_original": dict(bindings),
            "original_failure": dict(bindings["failure"]),
            "original_failure_evidence": dict(bindings["failure_evidence"]),
            "exact_receipt_paths": list(RECEIPT_RELATIVE_PATHS),
            "exact_receipt_bytes": RECEIPT_BYTES,
            "exact_receipt_sha256": RECEIPT_SHA256,
            "interpretation": "unique_case_ids_is_redundant_nonnegative_integer_count_64",
            "future_count_field_name": "unique_case_ids_count",
            "all_other_identity_fields_use_frozen_fallback": True,
        }
        payload.pop("payload_sha256", None)
        payload["payload_sha256"] = module.canonical(payload)
        return payload

    def revalidate(
        original_bindings: Mapping[str, Mapping[str, Any]],
        original_identities: Mapping[str, tuple[int, int, int, int]],
    ) -> None:
        original_revalidate(original_bindings, original_identities)
        _revalidate(bindings, identities)
        _revalidate(additive_bindings, additive_identities)

    module._configure_exposure_parser = configure
    module.build_payload = build_payload
    module._revalidate_identities = revalidate


def _revalidate(
    bindings: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, tuple[int, int, int, int]],
) -> None:
    for name, binding in bindings.items():
        path = Path(str(binding["path"]))
        if _identity(path.lstat()) != identities[name]:
            raise CountContractError("frozen original changed before dispatch: " + name)


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    additive_bindings, additive_identities = snapshot_additive_lineage()
    module, bindings, identities = load_original()
    patch_original(module, bindings, identities, additive_bindings, additive_identities)
    _revalidate(bindings, identities)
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
