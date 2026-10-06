"""Verified schema adapter for the accepted outcome-blind DEV64 selector."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
LATENT = RESULTS / "qwen-granite-latent-capacity-v1/cohort-v1"
STUDY = HERE.parent
KERNEL = LATENT / "select_frozen_cohort.py"
KERNEL_TESTS = LATENT / "test_select_frozen_cohort.py"
KERNEL_REVIEW = LATENT / "selector-code-review-v1.json"
CONTRACT = STUDY / "prospective-selection-contract-v1.json"
CONTRACT_REVIEW = STUDY / "selection-contract-independent-review-v1.json"
OUTPUT_SCHEMA = "qwen-granite-cache-supervision-selected-cohort/v1"
FLAG_NAMES = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)
EXPECTED = {
    "kernel": (
        KERNEL,
        9172,
        "be3f54a9f255ca6889630f4133e248ff423493e190d46c64dd2f618926b8d5df",
    ),
    "kernel_tests": (
        KERNEL_TESTS,
        10023,
        "64688cc314061bb76cc21b09ed5de57e7d51615acca24230d6582fee4aa1dd09",
    ),
    "kernel_review": (
        KERNEL_REVIEW,
        977,
        "f62975c35188f4bb4d05b7cdaa7f769ec95531e940a73c610dc16c7184036c77",
    ),
    "contract": (
        CONTRACT,
        5144,
        "45af0e5e8ce7d22a313d65dcffa0bb07a3b170aa69afee3c13a21f845c6e2b99",
    ),
    "contract_review": (
        CONTRACT_REVIEW,
        2506,
        "01c88b96fef8cc4f2e11c1b3fc345d720fbb12909139db38bccbf0b64f7ad172",
    ),
}


class SelectionError(ValueError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _read_regular(
    path: Path,
) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise SelectionError(
            f"regular nonsymlink selector input required: {path}"
        ) from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SelectionError(f"regular nonsymlink selector input required: {path}")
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
        raise SelectionError(f"selector input changed during read: {path}")
    return (
        raw,
        {
            "path": str(path.resolve()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        _identity(after),
    )


def _snapshot() -> tuple[
    dict[str, bytes], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]
]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name, (path, expected_bytes, expected_sha256) in EXPECTED.items():
        raw, binding, identity = _read_regular(path)
        if binding["bytes"] != expected_bytes or binding["sha256"] != expected_sha256:
            raise SelectionError("accepted selector lineage changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def _compile_kernel(raw: bytes, path: Path = KERNEL) -> Any:
    spec = importlib.util.spec_from_loader(
        "cache_supervision_accepted_selector_kernel", loader=None
    )
    if spec is None:
        raise SelectionError("cannot create accepted selector module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _validate_lineage(
    raws: Mapping[str, bytes], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    try:
        contract = json.loads(raws["contract"])
        review = json.loads(raws["contract_review"])
        kernel_review = json.loads(raws["kernel_review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SelectionError("selector lineage JSON is invalid") from error
    accepted = contract.get("accepted_selector_kernel", {})
    if (
        contract.get("schema")
        != "qwen-granite-cache-supervision-prospective-selection-contract/v1"
        or contract.get("selection_seed") != 2026100308
        or contract.get("runtime_seed") != 2026100222
        or contract.get("phase_order", {}).get("algorithm_contract_frozen_now")
        is not True
        or contract.get("phase_order", {}).get("availability_audit_result_read")
        is not False
        or contract.get("output_contract", {}).get("future_schema") != OUTPUT_SCHEMA
        or any(contract.get(key) is not False for key in FLAG_NAMES)
        or accepted.get("source") != bindings["kernel"]
        or accepted.get("tests") != bindings["kernel_tests"]
        or accepted.get("independent_review") != bindings["kernel_review"]
        or review.get("schema")
        != "qwen-granite-cache-supervision-selection-contract-independent-review/v1"
        or review.get("verdict")
        != "APPROVE_PROSPECTIVE_OUTCOME_BLIND_SELECTION_CONTRACT"
        or review.get("approved") is not True
        or review.get("contract") != bindings["contract"]
        or review.get("selection_seed") != 2026100308
        or review.get("runtime_seed") != 2026100222
        or review.get("audit_result_read") is not False
        or kernel_review.get("verdict") != "APPROVE_OUTCOME_BLIND_DEV64_SELECTOR"
        or kernel_review.get("approved") is not True
        or any(review.get(key) is not False for key in FLAG_NAMES)
        or any(kernel_review.get(key) is not False for key in FLAG_NAMES)
    ):
        raise SelectionError("accepted selector contract or review changed")


def _revalidate() -> None:
    for name, binding in _BINDINGS.items():
        path = Path(str(binding["path"]))
        if _identity(path.lstat()) != _IDENTITIES[name]:
            raise SelectionError(
                "accepted selector lineage changed before selection: " + name
            )


_RAWS, _BINDINGS, _IDENTITIES = _snapshot()
_validate_lineage(_RAWS, _BINDINGS)
_KERNEL = _compile_kernel(_RAWS["kernel"])

SEED = _KERNEL.SEED
RUNTIME_SEED = _KERNEL.RUNTIME_SEED
BUCKETS = _KERNEL.BUCKETS
STRATA = _KERNEL.STRATA
FORBIDDEN_FIELDS = _KERNEL.FORBIDDEN_FIELDS
FLAGS = _KERNEL.FLAGS
canonical = _KERNEL.canonical
order_hash = _KERNEL.order_hash
validate_inventory = _KERNEL.validate_inventory


def select(
    inventory: Mapping[str, Any],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
) -> dict[str, Any]:
    _revalidate()
    try:
        result = _KERNEL.select(
            inventory,
            exposed_articles=exposed_articles,
            exposed_cases=exposed_cases,
        )
    except _KERNEL.SelectionError as error:
        raise SelectionError(str(error)) from error
    if result.get("schema") != "qwen-granite-latent-capacity-selected-cohort/v1":
        raise SelectionError("accepted selector output schema changed")
    adapted = dict(result)
    adapted["schema"] = OUTPUT_SCHEMA
    _revalidate()
    return adapted
