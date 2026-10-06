"""Apply unchanged relative gates to current versus extended endpoints.

This pure arithmetic helper requires independent execution acceptance upstream.
It never grants route qualification and does not read experimental outcomes itself.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent.parent / "olmo-granite-route-v1/compare_route.py"
REFERENCE_SHA256 = "248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c"
CANDIDATES = ("current_endpoint_00576", "extended_endpoint_01536")
ALIASES = {"initialized_start": "current_endpoint_00576", "endpoint": "extended_endpoint_01536"}
CLASSIFICATIONS = {
    "OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED": "QWEN_GRANITE_COVERAGE_960_SUPPORTED",
    "OLMO_GRANITE_ROUTE_HARMFUL_TRADEOFF": "QWEN_GRANITE_COVERAGE_960_HARMFUL_TRADEOFF",
    "OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED": "QWEN_GRANITE_COVERAGE_960_NOT_SUPPORTED",
}


def reference_comparator() -> Any:
    if (
        REFERENCE.is_symlink()
        or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA256
    ):
        raise ValueError("frozen comparison arithmetic changed")
    spec = importlib.util.spec_from_file_location(
        "coverage_extension_reference_gates", REFERENCE
    )
    if spec is None or spec.loader is None:
        raise ValueError("cannot import frozen gate arithmetic")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    if set(rows) != set(CANDIDATES):
        raise ValueError("expected current and extended endpoints only")
    # An invalid native reference is an execution failure, not a negative result.
    if any(
        row.get("parity", {}).get("passed") is not True
        for values in rows.values()
        for row in values
    ):
        raise ValueError("native parity must pass before scientific comparison")
    reference = reference_comparator()
    result = reference.summarize({old: rows[new] for old, new in ALIASES.items()})
    result["classification"] = CLASSIFICATIONS[result["classification"]]
    for bucket in result["buckets"].values():
        for key in ("candidates", "absolute_references_by_candidate"):
            bucket[key] = {ALIASES[name]: value for name, value in bucket[key].items()}
        bucket["absolute_extended_endpoint_01536_references"] = bucket.pop(
            "absolute_endpoint_references"
        )
    return {
        "schema": "qwen-granite-coverage-960-gate-summary/v1",
        **result,
        "baseline": "current_endpoint_00576",
        "candidate": "extended_endpoint_01536",
        "baseline_cumulative_updates": 576,
        "candidate_cumulative_updates": 1536,
        "added_optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "reference_comparator_sha256": REFERENCE_SHA256,
        "reference_argument_aliases": ALIASES,
        "execution_acceptance_required": True,
    }
