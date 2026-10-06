"""Thin reviewed adapter over the accepted cache-supervision DEV64 selector."""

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
STUDY = HERE.parent
RESULTS = STUDY.parent
BASE = RESULTS / "qwen-granite-cache-supervision-v1/cohort-v1"
BASE_SELECTOR = BASE / "select_frozen_cohort.py"
BASE_TESTS = BASE / "test_select_frozen_cohort.py"
BASE_REVIEW = BASE / "selector-code-review-v1.json"
BASE_CONTRACT = BASE.parent / "prospective-selection-contract-v1.json"
CONTRACT = STUDY / "prospective-selection-contract-v1.json"
CONTRACT_REVIEW = STUDY / "selection-contract-independent-review-v1.json"
SEED_DECISION = STUDY / "selection-seeds-v1.json"
OUTPUT_SCHEMA = "qwen-granite-direct-map-quality-selected-cohort/v1"
FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)
EXPECTED = {
    "base_selector": (
        BASE_SELECTOR,
        7591,
        "7b3baf21e4568dc6f33667352257d34f17e3994fd73b06f671a78c9c20af716c",
    ),
    "base_tests": (
        BASE_TESTS,
        5646,
        "92f01a4b590b6ab72f71c9ab421a43209f31add976e785b3c5b88dee994503cf",
    ),
    "base_review": (
        BASE_REVIEW,
        1035,
        "6d7cdb19281d635535feb7da340a39193323d703bc8e14ceeb39158b2fe297af",
    ),
    "base_contract": (
        BASE_CONTRACT,
        5144,
        "45af0e5e8ce7d22a313d65dcffa0bb07a3b170aa69afee3c13a21f845c6e2b99",
    ),
    "contract": (
        CONTRACT,
        5716,
        "cf2a938ae612cfc494ad50b1f31cb9b03c470a2d87f03d763928dfcd33932458",
    ),
    "contract_review": (
        CONTRACT_REVIEW,
        1361,
        "c802715df48b3b9cd510ee9e824030b75c366d6982520d1218e832c66cc6abf1",
    ),
    "seed_decision": (
        SEED_DECISION,
        1260,
        "7a947d7be5cb7d40d9863fc87addda18b9998d38217ddaea6ca2ae0720c28467",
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


def _compile(raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(
        "direct_map_accepted_cache_supervision_selector", loader=None
    )
    if spec is None:
        raise SelectionError("cannot create accepted selector module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(BASE_SELECTOR)
    sys.modules[spec.name] = module
    exec(compile(raw, str(BASE_SELECTOR), "exec"), module.__dict__)
    return module


def _validate_lineage(
    raws: Mapping[str, bytes], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    try:
        contract = json.loads(raws["contract"])
        review = json.loads(raws["contract_review"])
        seed = json.loads(raws["seed_decision"])
        base_review = json.loads(raws["base_review"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SelectionError("selector lineage JSON is invalid") from error
    accepted = contract.get("accepted_previous_selection_contract")
    if (
        contract.get("schema")
        != "qwen-granite-direct-map-quality-prospective-selection-contract/v1"
        or contract.get("selection_seed") != 2026100308
        or contract.get("runtime_seed") != 2026100222
        or contract.get("output_contract", {}).get("future_schema") != OUTPUT_SCHEMA
        or contract.get("phase_order", {}).get("algorithm_contract_frozen_now")
        is not True
        or contract.get("phase_order", {}).get(
            "selector_code_review_required_before_execution"
        )
        is not True
        or contract.get("phase_order", {}).get("actual_selection_allowed") is not False
        or accepted != bindings["base_contract"]
        or review.get("schema")
        != "qwen-granite-direct-map-quality-selection-contract-independent-review/v1"
        or review.get("verdict")
        != "APPROVE_REUSED_OUTCOME_BLIND_DEV64_SELECTION_CONTRACT"
        or review.get("approved") is not True
        or review.get("contract") != bindings["contract"]
        or review.get("seed_decision") != bindings["seed_decision"]
        or review.get("selection_performed") is not False
        or seed.get("schema")
        != "qwen-granite-direct-map-prospective-selection-seeds/v1"
        or seed.get("selection_seed") != 2026100308
        or seed.get("runtime_seed") != 2026100222
        or seed.get("availability_result_read") is not False
        or seed.get("selection_performed") is not False
        or base_review.get("schema")
        != "qwen-granite-cache-supervision-selector-code-review/v1"
        or base_review.get("verdict") != "APPROVE_OUTCOME_BLIND_DEV64_SELECTOR_WRAPPER"
        or base_review.get("approved") is not True
        or any(contract.get(key) is not False for key in FLAGS)
        or any(review.get(key) is not False for key in FLAGS)
        or any(seed.get(key) is not False for key in FLAGS)
        or any(base_review.get(key) is not False for key in FLAGS)
    ):
        raise SelectionError("accepted selector contract or review changed")


def _revalidate() -> None:
    for name, binding in _BINDINGS.items():
        if _identity(Path(str(binding["path"])).lstat()) != _IDENTITIES[name]:
            raise SelectionError(
                "accepted selector lineage changed before selection: " + name
            )


_RAWS, _BINDINGS, _IDENTITIES = _snapshot()
_validate_lineage(_RAWS, _BINDINGS)
_BASE = _compile(_RAWS["base_selector"])

SEED = _BASE.SEED
RUNTIME_SEED = _BASE.RUNTIME_SEED
BUCKETS = _BASE.BUCKETS
STRATA = _BASE.STRATA
FORBIDDEN_FIELDS = _BASE.FORBIDDEN_FIELDS
canonical = _BASE.canonical
order_hash = _BASE.order_hash
validate_inventory = _BASE.validate_inventory


def select(
    inventory: Mapping[str, Any],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
) -> dict[str, Any]:
    _revalidate()
    try:
        result = _BASE.select(
            inventory,
            exposed_articles=exposed_articles,
            exposed_cases=exposed_cases,
        )
    except _BASE.SelectionError as error:
        raise SelectionError(str(error)) from error
    if result.get("schema") != "qwen-granite-cache-supervision-selected-cohort/v1":
        raise SelectionError("accepted selector output schema changed")
    adapted = dict(result)
    adapted["schema"] = OUTPUT_SCHEMA
    _revalidate()
    return adapted
