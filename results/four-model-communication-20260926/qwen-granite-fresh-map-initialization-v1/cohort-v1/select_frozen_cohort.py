"""Prospective exact-source adapter over the accepted DEV64 selector."""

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
BASE = RESULTS / "qwen-granite-direct-map-quality-v1/cohort-v1"
BASE_SELECTOR = BASE / "select_frozen_cohort.py"
PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
CONTRACT = STUDY / "prospective-selection-contract-candidate-v1.json"
SEEDS = STUDY / "selection-seeds-candidate-v1.json"
OUTPUT_SCHEMA = "qwen-granite-fresh-map-initialization-selected-cohort/v1"
FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)
PINNED = {
    "base_selector": (
        BASE_SELECTOR,
        8400,
        "e0aed7a015ef762998bc2295db3405650045896cabf4aafe06ff30760d89fd18",
    ),
    "base_tests": (
        BASE / "test_select_frozen_cohort.py",
        3620,
        "e0699c1b7fde825911f8096a14deb91b1c8fc9fa9ebacd298d4521e0fa9a8167",
    ),
    "proposal": (
        PROPOSAL,
        16767,
        "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759",
    ),
    "proposal_review": (
        PROPOSAL_REVIEW,
        1251,
        "80ae41985e98ed4b5fcdafc55354ddabf5fbefc153029c568a66f750936ec01e",
    ),
    "selection_contract_candidate": (
        CONTRACT,
        2908,
        "cd724c51ddf2aa848dda705723f092bf9af11be4a166364d7ab793e528e45a82",
    ),
    "selection_seeds_candidate": (
        SEEDS,
        1399,
        "c4363280048b62181c260e72456a12ff49b3912e8b5065a7e136d8c09fca5572",
    ),
}


class SelectionError(ValueError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _read_regular(
    path: Path,
) -> tuple[bytes, dict[str, Any], tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SelectionError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    raw = b"".join(chunks)
    if _identity(before) != _identity(after) or _identity(after) != _identity(current):
        raise SelectionError(f"input changed during read: {path}")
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
    for name, (path, size, digest) in PINNED.items():
        raw, binding, identity = _read_regular(path)
        if binding["bytes"] != size or binding["sha256"] != digest:
            raise SelectionError("pinned selector prerequisite changed: " + name)
        raws[name], bindings[name], identities[name] = raw, binding, identity
    return raws, bindings, identities


def _revalidate() -> None:
    for name, binding in _BINDINGS.items():
        if _identity(Path(str(binding["path"])).lstat()) != _IDENTITIES[name]:
            raise SelectionError("pinned selector prerequisite changed: " + name)


def _validate_new_contract(raws: Mapping[str, bytes]) -> None:
    contract = json.loads(raws["selection_contract_candidate"])
    seeds = json.loads(raws["selection_seeds_candidate"])
    if (
        contract.get("schema")
        != "qwen-granite-fresh-map-initialization-prospective-selection-contract/v1"
        or contract.get("selection_seed") != 2026100308
        or contract.get("runtime_seed") != 2026100222
        or contract.get("phase_order", {}).get("actual_audit_allowed") is not False
        or contract.get("phase_order", {}).get("actual_selection_allowed") is not False
        or contract.get("output_contract", {}).get("validation_cases") != 64
        or contract.get("output_contract", {}).get("validation_cases_per_bucket") != 32
        or contract.get("output_contract", {}).get(
            "validation_cases_per_bucket_quartile"
        )
        != 8
        or seeds.get("schema")
        != "qwen-granite-fresh-map-initialization-prospective-selection-seeds/v1"
        or seeds.get("selection_seed") != 2026100308
        or seeds.get("runtime_seed") != 2026100222
        or seeds.get("availability_result_read") is not False
        or seeds.get("selection_performed") is not False
        or any(contract.get(key) is not False for key in FLAGS)
        or any(seeds.get(key) is not False for key in FLAGS)
    ):
        raise SelectionError("prospective selection contract changed")


def _compile(raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(
        "fresh_map_pinned_direct_map_selector", loader=None
    )
    if spec is None:
        raise SelectionError("cannot create accepted selector module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(BASE_SELECTOR)
    sys.modules[spec.name] = module
    exec(compile(raw, str(BASE_SELECTOR), "exec"), module.__dict__)
    return module


_RAWS, _BINDINGS, _IDENTITIES = _snapshot()
_validate_new_contract(_RAWS)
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
    adapted = dict(result)
    adapted["schema"] = OUTPUT_SCHEMA
    adapted["prospective_contract"] = dict(_BINDINGS["selection_contract_candidate"])
    adapted["prospective_seeds"] = dict(_BINDINGS["selection_seeds_candidate"])
    adapted.pop("payload_sha256", None)
    adapted["payload_sha256"] = canonical(adapted)
    _revalidate()
    return adapted
