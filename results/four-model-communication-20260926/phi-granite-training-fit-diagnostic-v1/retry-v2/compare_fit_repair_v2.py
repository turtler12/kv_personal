"""Additive postprocessor repair for the frozen objective weight_sweep schema mismatch."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
ORIGINAL_PATH = HERE / "upload-v1/compare_fit.py"
FAILURE_NAME = "comparison-original-failure-v1.json"
REPAIR_SCHEMA = "phi-granite-training-fit-diagnostic-retry-v2-comparison-repair/v1"


def _load_original() -> Any:
    spec = importlib.util.spec_from_file_location("fit_frozen_comparator_v1", ORIGINAL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen comparator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


original = _load_original()
_frozen_protocol = original._protocol


def repaired_protocol(
    protocol: Any, protocol_path: Path, payload: Mapping[str, Any]
) -> Mapping[str, Any]:
    if not isinstance(protocol, dict):
        raise original.ComparisonError("prospective TRAIN fitting contract changed")
    normalized = copy.deepcopy(protocol)
    objectives = normalized.get("objectives")
    if not isinstance(objectives, dict) or set(objectives) != set(original.ARMS):
        raise original.ComparisonError("prospective TRAIN fitting contract changed")
    for arm in original.ARMS:
        value = objectives.get(arm)
        if (not isinstance(value, dict) or value.get("weight_sweep") is not False
                or set(value) != {"label", "ce_coefficient",
                    "kl_native_to_mapped_coefficient",
                    "normalized_prefix_cache_mse_coefficient", "weight_sweep"}):
            raise original.ComparisonError("objective weight_sweep repair boundary changed")
        del value["weight_sweep"]
    return _frozen_protocol(normalized, protocol_path, payload)


def validate_protocol(protocol_path: Path, expected_sha: str) -> Mapping[str, Any]:
    if original.sha(protocol_path) != expected_sha:
        raise original.ComparisonError("protocol changed")
    protocol = original._json(protocol_path)
    payload = original._json(HERE / "cases-v1.json")
    comparator = protocol.get("code", {}).get("comparator")
    original._local_binding(comparator, ORIGINAL_PATH, "frozen comparator")
    return repaired_protocol(protocol, protocol_path, payload)


def write_json(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def compare(run: Path, protocol_path: Path, expected_sha: str, failure_path: Path) -> dict[str, Any]:
    validate_protocol(protocol_path, expected_sha)
    try:
        original.compare(run, protocol_path, expected_sha)
    except original.ComparisonError as error:
        if str(error) != "prospective TRAIN fitting contract changed":
            raise
        failure = {"schema": "phi-granite-training-fit-comparator-failure/v1",
            "error_type": type(error).__name__, "error": str(error),
            "protocol": original.binding(protocol_path),
            "original_comparator": original.binding(ORIGINAL_PATH),
            "quality_certified": False, "qualification_allowed": False,
            "promotion_allowed": False}
        write_json(failure_path, failure)
    else:
        raise original.ComparisonError("frozen comparator unexpectedly accepted repaired protocol")
    original._protocol = repaired_protocol
    value = original.compare(run, protocol_path, expected_sha)
    value["schema"] = REPAIR_SCHEMA
    value["postprocessor_repair"] = {
        "scope": "accept_exact_weight_sweep_false_only",
        "original_failure": original.binding(failure_path),
        "original_comparator": original.binding(ORIGINAL_PATH),
        "repaired_comparator": original.binding(Path(__file__).resolve()),
        "scientific_gates_changed": False,
    }
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise original.ComparisonError("comparison output must be exclusive")
    failure_path = args.output.parent / FAILURE_NAME
    if failure_path.exists() or failure_path.is_symlink():
        raise original.ComparisonError("original failure output must be exclusive")
    value = compare(args.run, args.protocol, args.protocol_sha256, failure_path)
    write_json(args.output, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
