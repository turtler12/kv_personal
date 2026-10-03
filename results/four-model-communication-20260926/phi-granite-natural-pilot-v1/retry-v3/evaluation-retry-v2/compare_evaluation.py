"""Fail-closed descriptive replay for the exposed-cohort evaluation continuation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
RETRY = HERE.parent
STUDY = RETRY.parent
SOURCE_RUN = RETRY / "retrieved-v1/h100/run-v1"
SCHEMA = "phi-granite-natural-evaluation-retry-comparison/v2"
BARRIER = ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"]


class ComparisonError(ValueError):
    """Raised when evaluation continuation evidence is incomplete or changed."""


def sha(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def obj(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ComparisonError(f"expected object: {path}")
    return value


def rows(path: Path) -> list[dict[str, Any]]:
    values = [json.loads(line) for line in path.read_text().splitlines()]
    if any(not isinstance(value, dict) for value in values):
        raise ComparisonError(f"expected object rows: {path}")
    return values


def local_binding(record: Mapping[str, Any], local: Path) -> None:
    if (
        set(record) != {"path", "bytes", "sha256"}
        or not local.is_file()
        or local.stat().st_size != record["bytes"]
        or sha(local) != record["sha256"]
    ):
        raise ComparisonError(f"local binding differs: {local}")


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ComparisonError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_protocol_linkage(
    result: Mapping[str, Any], work: Mapping[str, Any], protocol_path: Path
) -> None:
    expected = sha(protocol_path)
    if (
        result.get("protocol_sha256") != expected
        or work.get("protocol_sha256") != expected
    ):
        raise ComparisonError("evaluation result protocol linkage changed")


def compare(run: Path, protocol_path: Path) -> dict[str, Any]:
    protocol = obj(protocol_path)
    if (
        protocol.get("schema") != "phi-granite-natural-evaluation-retry-protocol/v2"
        or protocol.get("cohort_exposed") is not True
        or protocol.get("decision_authorized") is not False
        or protocol.get("training_authorized") is not False
        or protocol.get("parity") != {
            "exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5
        }
        or protocol.get("post_case_lifetime_barrier")
        != {"sequence": BARRIER, "every_cases": 1, "memory_evidence": True}
    ):
        raise ComparisonError("evaluation retry protocol changed")
    local_binding(protocol["data"], STUDY / "cases-v1.json")
    local_binding(protocol["manifest"], STUDY / "roster-manifest-v1.json")
    local_binding(protocol["source_failure_receipt"], RETRY / "failure-completion-observations-v1.json")
    acceptance_path = RETRY / "training-completion-independent-acceptance-v1.json"
    local_binding(protocol["source_training_acceptance"], acceptance_path)
    acceptance = obj(acceptance_path)
    if (
        acceptance.get("verdict")
        != "PASS_TRAINING_ARTIFACTS_WITH_EVALUATION_RESOURCE_FAILURE"
        or acceptance.get("training_complete") is not True
        or acceptance.get("evaluation_recovery", {}).get("eligible") is not True
        or acceptance.get("scope", {}).get("training_artifacts_validated") is not True
        or acceptance.get("scope", {}).get("evaluation_artifacts_validated") is not False
        or acceptance.get("quality_certified") is not False
        or acceptance.get("qualification_allowed") is not False
        or acceptance.get("promotion_allowed") is not False
    ):
        raise ComparisonError("independent training acceptance changed")
    superseded = protocol["superseded_evaluation_v1"]
    local_binding(
        superseded["launch_rejection"],
        RETRY / "evaluation-retry-v1/launch-rejection-v1.json",
    )
    rejection = obj(RETRY / "evaluation-retry-v1/launch-rejection-v1.json")
    if (
        superseded.get("reason") != "MISSING_REQUIRED_ORIGINAL_PARITY_MAPPING"
        or superseded.get("protocol_sha256")
        != "7926fc51a663c410c4488d2eaa9d3c2f943d399603bbdd25acb6215e9c6bf21e"
        or superseded.get("archive_sha256")
        != "6cf65dc547886f129edcd8dca3cb5e3041eb6c7c8bb9b71300a6ed52c372b557"
        or rejection.get("verdict") != "REQUEST_CHANGES"
        or rejection.get("gpu_launched") is not False
        or rejection.get("execution_authorized") is not False
        or {item.get("id") for item in rejection.get("findings", [])}
        != {
            "missing_frozen_measurement_parity_contract",
            "partial_runtime_construction_skips_strict_cleanup",
            "comparison_does_not_bind_published_protocol_hash",
        }
    ):
        raise ComparisonError("superseded evaluation-v1 reason changed")
    artifacts = protocol["source_run_artifacts"]
    local_paths = {
        "captures": SOURCE_RUN / "source/captures.json",
        "initialization_report": SOURCE_RUN / "initialization_scratch/initialization-report.json",
        "solver_validation": SOURCE_RUN / "recipient/training/cuda-ridge-validation.json",
        "training_summary": SOURCE_RUN / "recipient/training/training-summary.json",
        "endpoint_frozen": SOURCE_RUN / "recipient/training/ENDPOINT-FROZEN.json",
        "failed": SOURCE_RUN / "FAILED.json",
        "partial_parent_measurements": SOURCE_RUN / "recipient/parent/measurements.jsonl",
        "recipient_cleanup": SOURCE_RUN / "recipient/cleanup.json",
    }
    for key, local in local_paths.items():
        local_binding(artifacts["bindings"][key], local)
    if not run.is_dir() or (run / "FAILED.json").exists():
        raise ComparisonError("evaluation continuation absent or failed")
    result = obj(run / "result.json")
    work = obj(run / "WORK-COMPLETE.json")
    validate_protocol_linkage(result, work, protocol_path)
    if (
        result.get("schema") != "phi-granite-natural-evaluation-retry-result/v2"
        or result.get("source_execution_failed") is not True
        or result.get("source_training_reused") is not True
        or result.get("training_performed") is not False
        or result.get("capture_performed") is not False
        or result.get("initialization_performed") is not False
        or result.get("cohort_exposed") is not True
        or result.get("decision_authorized") is not False
        or result.get("quality_certified") is not False
        or result.get("qualification_allowed") is not False
        or result.get("promotion_allowed") is not False
        or work.get("result_sha256") != sha(run / "result.json")
        or work.get("quality_certified") is not False
        or work.get("qualification_allowed") is not False
        or work.get("promotion_allowed") is not False
    ):
        raise ComparisonError("evaluation continuation lifecycle changed")
    if obj(run / "cleanup.json") != {
        "allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True
    }:
        raise ComparisonError("evaluation continuation cleanup changed")
    payload = obj(STUDY / "cases-v1.json")
    cases = [case for case in payload["cases"] if case["id"] in payload["validation_ids"]]
    captures = obj(SOURCE_RUN / "source/captures.json")
    wrong = {value["case_id"]: value for value in payload["wrong_source_evidence"]}
    frozen = load("evaluation_retry_frozen_compare", RETRY / "compare_pilot.py")
    validator = load(
        "evaluation_retry_row_validator",
        STUDY.parent / "native-relative-transfer-v1/compare_results.py",
    )
    parsed: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    for label, step in (("parent", "0"), ("endpoint", "128")):
        root = run / label
        measured = rows(root / "measurements.jsonl")
        expected_checkpoint = artifacts["checkpoints"][step]["sha256"]
        frozen._validate_measurement_identity(measured, cases, label, expected_checkpoint)
        adapter_before = json.loads((root / "adapter-before.json").read_text())
        if not isinstance(adapter_before, list) or len(adapter_before) != 2:
            raise ComparisonError("adapter-before inventory changed")
        controls = frozen._validate_control_evidence(
            root,
            expected_candidate_manifest=adapter_before[0],
        )
        parsed[label] = [
            validator._validate_row(row, case, "granite", "gh200", captures, wrong)
            for row, case in zip(measured, cases, strict=True)
        ]
        memory = rows(root / "memory-observations.jsonl")
        if len(memory) != 32:
            raise ComparisonError("memory observation inventory changed")
        for index, (record, case) in enumerate(zip(memory, cases, strict=True), 1):
            after = record.get("after_barrier", {})
            resources = record.get("resources_after_barrier", {})
            if (
                record.get("label") != label
                or record.get("case_index") != index
                or record.get("case_id") != case["id"]
                or record.get("barrier") != BARRIER
                or not isinstance(after.get("allocated_bytes"), int)
                or not isinstance(after.get("reserved_bytes"), int)
                or after["allocated_bytes"] < 0
                or after["reserved_bytes"] < after["allocated_bytes"]
                or resources.get("own_bytes", 1 << 60) > protocol["cuda"]["process_ceiling_bytes"]
            ):
                raise ComparisonError("post-case memory evidence changed")
        evidence[label] = {
            "measurements": binding(root / "measurements.jsonl"),
            "memory_observations": binding(root / "memory-observations.jsonl"),
            **controls,
        }
    for parent, endpoint in zip(parsed["parent"], parsed["endpoint"], strict=True):
        frozen._validate_native_replay(parent, endpoint)
    descriptive = frozen.score_rows(parsed["parent"], parsed["endpoint"])
    return {
        "schema": SCHEMA,
        "classification": "EXPOSED_COHORT_DESCRIPTIVE_ONLY",
        "source_execution_failed": True,
        "cohort_exposed": True,
        "decision_authorized": False,
        "descriptive_gate_replay": descriptive,
        "evidence": evidence,
        "protocol": binding(protocol_path),
        "run": str(run),
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = compare(args.run, args.protocol)
    args.output.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
