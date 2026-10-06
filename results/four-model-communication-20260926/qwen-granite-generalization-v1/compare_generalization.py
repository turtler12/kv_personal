"""Apply the frozen route arithmetic to initialized-start versus fit-endpoint."""

from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / "olmo-granite-route-v1/compare_route.py"
REFERENCE_SHA256 = "248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c"
CLASSIFICATIONS = {
    "OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED": "QWEN_GRANITE_GENERALIZATION_SUPPORTED",
    "OLMO_GRANITE_ROUTE_HARMFUL_TRADEOFF": "QWEN_GRANITE_GENERALIZATION_HARMFUL_TRADEOFF",
    "OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED": "QWEN_GRANITE_GENERALIZATION_NOT_SUPPORTED",
}


def comparator() -> Any:
    if (
        REFERENCE.is_symlink()
        or not REFERENCE.is_file()
        or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA256
    ):
        raise ValueError("frozen comparison arithmetic changed")
    spec = importlib.util.spec_from_file_location(
        "qwen_generalization_reference", REFERENCE
    )
    if spec is None or spec.loader is None:
        raise ValueError("cannot load comparator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    if set(rows) != {"initialized_start", "fit_endpoint"}:
        raise ValueError("candidate set changed")
    if any(
        row.get("parity", {}).get("passed") is not True
        for values in rows.values()
        for row in values
    ):
        raise ValueError("native parity must pass before comparison")
    result = comparator().summarize(
        {
            "initialized_start": rows["initialized_start"],
            "endpoint": rows["fit_endpoint"],
        }
    )
    result["classification"] = CLASSIFICATIONS[result["classification"]]
    for bucket in result["buckets"].values():
        for key in ("candidates", "absolute_references_by_candidate"):
            bucket[key] = {
                ("fit_endpoint" if name == "endpoint" else name): value
                for name, value in bucket[key].items()
            }
        bucket["absolute_fit_endpoint_references"] = bucket.pop(
            "absolute_endpoint_references"
        )
    return {
        "schema": "qwen-granite-generalization-gate-summary/v1",
        **result,
        "baseline": "initialized_start",
        "candidate": "fit_endpoint",
        "baseline_updates": 0,
        "candidate_updates": 64,
        "reference_comparator_sha256": REFERENCE_SHA256,
        "execution_acceptance_required": True,
    }
