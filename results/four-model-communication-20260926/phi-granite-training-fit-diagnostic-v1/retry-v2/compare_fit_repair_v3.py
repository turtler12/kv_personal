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
V2_FAILURE_NAME = "comparison-repair-v2-failure.json"
V2_PATH = HERE / "compare_fit_repair_v2.py"
V2_SHA = "d6122772b15f836961e4a8b6cd405166dbb34fd2d12c7fc404c754f87d81f626"
REPAIR_SCHEMA = "phi-granite-training-fit-diagnostic-retry-v2-comparison-repair/v3"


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
_frozen_load_validator = original._load_validator
_frozen_evaluation = original._evaluation


def repaired_load_validator() -> Any:
    path = HERE.parent.parent / "native-relative-transfer-v1/compare_results.py"
    if original.sha(path) != original.VALIDATOR_SHA:
        raise original.ComparisonError("frozen measurement validator changed")
    spec = importlib.util.spec_from_file_location("fit_frozen_measurement_validator", path)
    if spec is None or spec.loader is None:
        raise original.ComparisonError("cannot load measurement validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def repaired_evaluation(
    run: Path,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: dict[str, Any],
    endpoints: Mapping[str, Any],
    training: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows, evidence = _frozen_evaluation(
        run, protocol, payload, captures, endpoints, training
    )
    receipts = original._json(run / "recipient/result.json").get("results")
    if not isinstance(receipts, dict):
        raise original.ComparisonError("recipient evaluation receipt changed")
    for candidate in original.CANDIDATES:
        remote = receipts.get(candidate, {}).get("memory_observations")
        local = evidence[candidate]["memory_observations"]
        expected_path = (Path(str(protocol["output_root"])) / "run-v1/recipient/evaluation"
                         / candidate / "memory-observations.jsonl")
        if (not isinstance(remote, dict) or remote.get("bytes") != local["bytes"]
                or remote.get("sha256") != local["sha256"]
                or Path(str(remote.get("path"))) != expected_path):
            raise original.ComparisonError("recipient memory receipt changed")
        evidence[candidate]["memory_observations"] = remote
    return rows, evidence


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
    _frozen_protocol(normalized, protocol_path, payload)
    # The normalized copy is only the compatibility input to the frozen protocol
    # validator. Downstream evidence retains the actual, frozen false declaration.
    return copy.deepcopy(protocol)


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


def compare(run: Path, protocol_path: Path, expected_sha: str, failure_path: Path,
            v2_failure_path: Path) -> dict[str, Any]:
    validate_protocol(protocol_path, expected_sha)
    expected_failure = {"schema": "phi-granite-training-fit-comparator-failure/v1",
        "error_type": "ComparisonError", "error": "prospective TRAIN fitting contract changed",
        "protocol": original.binding(protocol_path),
        "original_comparator": original.binding(ORIGINAL_PATH),
        "quality_certified": False, "qualification_allowed": False,
        "promotion_allowed": False}
    if failure_path.exists():
        if failure_path.is_symlink() or original._json(failure_path) != expected_failure:
            raise original.ComparisonError("preserved original failure changed")
    else:
        try:
            original.compare(run, protocol_path, expected_sha)
        except original.ComparisonError as error:
            if str(error) != expected_failure["error"]:
                raise
            write_json(failure_path, expected_failure)
        else:
            raise original.ComparisonError("frozen comparator unexpectedly accepted repaired protocol")
    if original.sha(V2_PATH) != V2_SHA:
        raise original.ComparisonError("frozen v2 repair changed")
    expected_v2_failure = {
        "schema": "phi-granite-training-fit-comparator-repair-failure/v2",
        "error_type": "ComparisonError",
        "error": "ce_kl_cache update identity changed",
        "protocol": original.binding(protocol_path),
        "run_result": original.binding(run / "result.json"),
        "repaired_comparator_v2": original.binding(V2_PATH),
        "original_failure": original.binding(failure_path),
        "quality_certified": False,
        "qualification_allowed": False,
        "promotion_allowed": False,
    }
    if (not v2_failure_path.is_file() or v2_failure_path.is_symlink()
            or original._json(v2_failure_path) != expected_v2_failure):
        raise original.ComparisonError("preserved v2 repair failure changed")
    original._protocol = repaired_protocol
    original._load_validator = repaired_load_validator
    original._evaluation = repaired_evaluation
    value = original.compare(run, protocol_path, expected_sha)
    value["schema"] = REPAIR_SCHEMA
    value["postprocessor_repair"] = {
        "scope": "accept_exact_weight_sweep_false_only",
        "path_binding_scope": "translate_validated_local_memory_binding_to_exact_remote_receipt",
        "original_failure": original.binding(failure_path),
        "v2_failure": original.binding(v2_failure_path),
        "original_comparator": original.binding(ORIGINAL_PATH),
        "repaired_comparator_v2": original.binding(V2_PATH),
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
    v2_failure_path = args.output.parent / V2_FAILURE_NAME
    value = compare(args.run, args.protocol, args.protocol_sha256, failure_path,
                    v2_failure_path)
    write_json(args.output, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
