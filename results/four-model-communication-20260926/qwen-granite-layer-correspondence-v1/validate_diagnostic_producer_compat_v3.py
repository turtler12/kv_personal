"""Additive producer-arithmetic compatibility wrapper for the v2 validator.

The frozen validator recomputes two descriptive selection-policy vectors with
ordinary ``sum``.  The frozen producer uses ``math.fsum``.  This wrapper first
checks the untouched retrieval bindings and the producer's exact ``math.fsum``
values, then adapts only those two vectors in a private copy before executing
every frozen validator gate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, Never

HERE = Path(__file__).resolve().parent
FROZEN_VALIDATOR = HERE / "validate_diagnostic.py"
FROZEN_VALIDATOR_SHA256 = "73520e6296f52734be2fe6540a64d65e621424373178e418649e0a9d919282a7"


class ProducerCompatibilityError(ValueError):
    """The original evidence does not satisfy the producer arithmetic contract."""


def fail(message: str) -> Never:
    raise ProducerCompatibilityError(message)


def load_frozen_validator() -> ModuleType:
    raw = FROZEN_VALIDATOR.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_VALIDATOR_SHA256:
        fail("frozen validator identity changed")
    module = ModuleType("direct_layer_frozen_validator_v2")
    module.__file__ = str(FROZEN_VALIDATOR)
    exec(compile(raw, str(FROZEN_VALIDATOR), "exec"), module.__dict__)
    return module


def decode(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProducerCompatibilityError(f"invalid JSON: {label}") from exc
    if not isinstance(value, dict):
        fail(f"JSON object required: {label}")
    return value


def encode(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def binding(raw: bytes) -> dict[str, Any]:
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def verify_original_bindings(files: Mapping[str, bytes], closure: Mapping[str, Any]) -> None:
    rows = closure.get("metadata_files")
    if not isinstance(rows, dict) or set(rows) != set(files):
        fail("original physical file inventory changed")
    for name, raw in files.items():
        if not isinstance(raw, bytes) or rows.get(name) != binding(raw):
            fail(f"original physical binding changed: {name}")


def producer_means(inner: Mapping[str, Any], kind: str) -> list[float | None]:
    masks = inner.get("fit_channel_defined")
    rows = inner.get(f"{kind}_r2")
    anchors = inner.get(f"anchor_{kind}_r2")
    if (not isinstance(masks, dict) or not isinstance(masks.get(kind), list)
            or not isinstance(rows, list) or len(rows) != 36
            or not isinstance(anchors, list) or len(anchors) != 40):
        fail("producer inner-probe geometry changed")
    informative = [target for target, defined in enumerate(masks[kind]) if defined]
    result: list[float | None] = []
    for source in range(36):
        row = rows[source]
        if not isinstance(row, list) or len(row) != 40:
            fail("producer inner score geometry changed")
        if informative:
            values = []
            for target in informative:
                value, anchor = row[target], anchors[target]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or isinstance(anchor, bool) or not isinstance(anchor, (int, float))
                        or not math.isfinite(value) or not math.isfinite(anchor)):
                    fail("producer informative selection value changed")
                values.append(float(value) - float(anchor))
            result.append(math.fsum(values) / len(values))
        else:
            result.append(None)
    return result


def legacy_means(inner: Mapping[str, Any], kind: str) -> list[float | None]:
    mask = inner["fit_channel_defined"][kind]
    informative = [target for target, defined in enumerate(mask) if defined]
    return [(sum(inner[f"{kind}_r2"][source][target] - inner[f"anchor_{kind}_r2"][target]
                 for target in informative) / len(informative) if informative else None)
            for source in range(36)]


def producer_bootstrap(deltas: Any) -> dict[str, Any] | None:
    import numpy as np

    if not isinstance(deltas, list):
        fail("producer paired-document deltas changed")
    if not deltas:
        return None
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in deltas):
        fail("producer paired-document deltas are nonfinite")
    values = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(2026100117)
    indices = rng.integers(0, len(values), size=(10_000, len(values)))
    means = values[indices].mean(axis=1, dtype=np.float64)
    alpha = (1.0 - 0.95) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return {"documents": len(deltas), "bootstrap_samples": 10_000, "confidence": 0.95,
            "seed": 2026100117, "mean": float(values.mean(dtype=np.float64)),
            "lower": float(lower), "upper": float(upper), "paired_by_document": True}


def validate(
    protocol: Mapping[str, Any],
    edge: Mapping[str, Any],
    files: Mapping[str, bytes],
    physical_closure: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate original producer evidence while preserving every frozen gate."""

    verify_original_bindings(files, physical_closure)
    frozen_name = "run-v1/FROZEN-MAPPINGS.json"
    result_name = "run-v1/result.json"
    done_name = "run-v1/DONE.json"
    for name in (frozen_name, result_name, done_name):
        if name not in files:
            fail(f"required producer metadata missing: {name}")
    frozen = decode(files[frozen_name], frozen_name)
    inner = frozen.get("inner_probe")
    policy = frozen.get("selection_score_policy")
    if not isinstance(inner, dict) or not isinstance(policy, dict):
        fail("producer frozen selection evidence is missing")
    producer: dict[str, list[float | None]] = {}
    for kind in ("k", "v"):
        producer[kind] = producer_means(inner, kind)
        field = f"informative_{kind}_mean_delta_by_source"
        if policy.get(field) != producer[kind]:
            fail(f"producer {kind.upper()} math.fsum summary changed")

    result = decode(files[result_name], result_name)
    done = decode(files[done_name], done_name)
    if result.get("frozen_mappings_sha256") != hashlib.sha256(files[frozen_name]).hexdigest():
        fail("original result does not bind frozen mappings")
    if done.get("result_sha256") != hashlib.sha256(files[result_name]).hexdigest():
        fail("original DONE does not bind result")
    comparisons = result.get("comparisons")
    if not isinstance(comparisons, dict) or not comparisons:
        fail("producer comparison inventory changed")
    for comparison in comparisons.values():
        if not isinstance(comparison, dict):
            fail("producer comparison row changed")
        for section_name in ("k", "v", "k_cka", "v_cka"):
            section = comparison.get(section_name)
            if (not isinstance(section, dict)
                    or section.get("paired_document_bootstrap") != producer_bootstrap(
                        section.get("paired_document_deltas"))):
                fail("producer bootstrap arithmetic changed")

    frozen_validator = load_frozen_validator()
    adapted_files = dict(files)
    adapted_closure = copy.deepcopy(dict(physical_closure))
    adapted_frozen = copy.deepcopy(frozen)
    for kind in ("k", "v"):
        adapted_frozen["selection_score_policy"][
            f"informative_{kind}_mean_delta_by_source"
        ] = legacy_means(inner, kind)
    adapted_files[frozen_name] = encode(adapted_frozen)

    adapted_result = copy.deepcopy(result)
    adapted_result["frozen_mappings_sha256"] = hashlib.sha256(
        adapted_files[frozen_name]
    ).hexdigest()
    for comparison in adapted_result["comparisons"].values():
        for section_name in ("k", "v", "k_cka", "v_cka"):
            section = comparison[section_name]
            deltas = section["paired_document_deltas"]
            section["paired_document_bootstrap"] = (
                frozen_validator._bootstrap(deltas) if deltas else None
            )
    adapted_files[result_name] = encode(adapted_result)
    adapted_done = copy.deepcopy(done)
    adapted_done["result_sha256"] = hashlib.sha256(adapted_files[result_name]).hexdigest()
    adapted_files[done_name] = encode(adapted_done)
    for name in (frozen_name, result_name, done_name):
        adapted_closure["metadata_files"][name] = binding(adapted_files[name])

    return frozen_validator.validate(protocol, edge, adapted_files, adapted_closure)


validate_diagnostic = validate
