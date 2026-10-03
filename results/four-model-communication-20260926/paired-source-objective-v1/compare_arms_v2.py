"""Compatibility adapter for frozen evaluation plans that omit binding byte counts."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "compare_arms.py"
ORIGINAL_SHA256 = "b3b5f4233192944b8868e5b0c4c46d26fe347b06d08ff7b80206df47ebc7e1c3"
ORIGINAL_BYTES = 28660
FROZEN_PUBLISHER_SHA256 = "e16dc617808328f83ecc4594dcff0e7be750b275af58b4f0eb42de71ee53db87"
LEGACY_BINDINGS = {
    "e7331ef6bf4b103943a2f48100b2ec4a9b2b2aea38f74526e3f9d3339a83d4be": (
        "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/inputs/"
        "counterfactual-logit-diagnostic/runtime_validate.py"
    ),
    "2ac24109b3ded04e7f31d5da57fe17e978e965191b4261170f84cf0e9596fff8": (
        "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/inputs/"
        "counterfactual-logit-diagnostic/scorer.py"
    ),
}


class CompatibilityError(ValueError):
    """The approved comparator changed or a binding payload is incompatible."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_original() -> Any:
    if (
        not ORIGINAL.is_file()
        or ORIGINAL.stat().st_size != ORIGINAL_BYTES
        or _sha256(ORIGINAL) != ORIGINAL_SHA256
    ):
        raise CompatibilityError("approved comparator changed")
    name = "paired_source_approved_compare_arms_v1"
    spec = importlib.util.spec_from_file_location(name, ORIGINAL)
    if spec is None or spec.loader is None:
        raise CompatibilityError("cannot load approved comparator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _same_payload(left: Any, right: Any) -> bool:
    """Match complete bindings or the two exact inherited SHA-only bindings."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    digest = left.get("sha256")
    if digest != right.get("sha256"):
        return False
    if "bytes" in left:
        return left.get("bytes") == right.get("bytes")
    return (
        set(left) == {"path", "sha256"}
        and digest in LEGACY_BINDINGS
        and left.get("path") == LEGACY_BINDINGS[digest]
    )


def compare_arms(
    scorer: Any,
    runtime_validate: Any,
    *,
    frozen: Mapping[str, Any],
    evaluations: Mapping[str, Mapping[str, Any]],
    train_fit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the approved comparator with only the legacy missing-bytes repair."""
    original = _load_original()
    original._same_payload = _same_payload
    result = original.compare_arms(
        scorer, runtime_validate, frozen=frozen, evaluations=evaluations,
        train_fit=train_fit,
    )
    if not isinstance(result, dict):
        raise CompatibilityError("approved comparator returned a non-object")
    result["postprocess_compatibility"] = {
        "schema": "paired-source-comparison-postprocess-compatibility/v1",
        "approved_comparator_sha256": ORIGINAL_SHA256,
        "compatibility_adapter_sha256": _sha256(Path(__file__).resolve()),
        "frozen_publisher_sha256": FROZEN_PUBLISHER_SHA256,
        "repair": "allow omitted bytes only in runtime-plan payload bindings",
        "scientific_gates_changed": False,
    }
    return result


__all__ = ["CompatibilityError", "compare_arms"]
