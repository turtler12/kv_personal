#!/usr/bin/env python3
"""Prospective development-completion gate; never loads or names final inputs.

This module defines the development executor and same-process GPU verification receipt contract;
it does not claim that prospective stages have run.
Three terminal/protocol digests must be supplied by an independent admitting
caller. No default digest, success boolean, quality threshold, or row-derived
configuration can replace them. All supplied artifacts are bytes; no input path
is accepted. Reconstructed DEVELOPMENT cases, geometry, and a tokenizer loaded
from independently verified public files are supplied in memory by the caller.

The protocol freezes the fifteen split-independent provenance fields before
development. Five case/stage fields are bound by the pinned development DONE,
avoiding a protocol/admission-receipt hash cycle. A future final-case admitter
must preserve the fixed fifteen fields and verify this gate's immutable receipt
before deriving any final private path. This gate neither opens that firewall
itself nor qualifies host/model/checkpoint admission or the future executor.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import audit_evaluation_v4 as audit
import evaluation_rows_v3 as row_contract


HERE = Path(__file__).resolve().parent
SCHEMA = "scale72-long-context-final-admission/v2"
PROTOCOL_SCHEMA = "scale72-long-context-final-prerequisite-protocol/v1"
DEVELOPMENT_SCHEMA = "scale72-long-context-development-stage/v1"
VERIFICATION_SCHEMA = "scale72-long-context-development-inprocess-verification/v1"
PROVENANCE_SCHEMA = "scale72-long-context-development-provenance/v1"
SUMMARY_SCHEMA = "scale72-long-context-development-summary/v1"
EXECUTION_SCHEMA = "scale72-long-context-sequential-execution/v1"
WARMUP_PLAN = {"split": "smoke", "budget": 8192, "base_index": 0,
               "arms": ["native", "dense", "sparse"], "per_configuration": True,
               "included_in_measured_rows": False, "case_state_reused": False}
EXECUTION_ARTIFACTS = {
    "RESERVED.json", "configuration-provenance.json", "configuration-transitions.jsonl",
    "warmup.jsonl", "rows.jsonl", "summary.json", "local-row-audit.json",
}
MACHINE_SHA256 = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
SOURCE_FILES = {
    "audit_evaluation_v4.py", "evaluation_rows_v3.py", "long_context_evaluation_adapter_v4.py",
    "long_context_runtime_v7.py", "run_evaluation_v1.py", "EVALUATION-CASE-POLICY-v1.json",
}
SPLIT_PROVENANCE_FIELDS = {
    "case_lock_sha256", "evaluation_case_projection_sha256",
    "evaluation_case_materialization_done_sha256", "selected_private_cases_sha256",
    "evaluation_admission_sha256",
}
FIXED_PROVENANCE_FIELDS = audit.PROVENANCE_KEYS - SPLIT_PROVENANCE_FIELDS
SHARED_PROVENANCE_FIELDS = SPLIT_PROVENANCE_FIELDS | {
    "evaluation_policy_sha256", "evaluation_adapter_sha256", "runtime_source_sha256",
    "model_inventory_sha256", "target_runtime_config_sha256", "full_freshness_attestation_sha256",
}
BUNDLE_KEYS = {
    "protocol", "development_reserved", "development_done", "development_provenance",
    "development_rows", "development_summary", "verification_reserved", "verification_done",
    "verification_report", "generation_config", "development_execution",
}
TOKENIZER_FILES = {
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "merges.txt", "vocab.json",
}
FINAL_RULES = {
    "all_six_configurations_required": True,
    "all_five_budgets_required": True,
    "quality_threshold_applied": False,
    "outcome_based_configuration_selection": False,
    "configuration_dropping_allowed": False,
    "retries_allowed": False,
}
MATRIX = {
    "checkpoint_configurations": list(audit.CHECKPOINTS), "budgets": list(audit.BUDGETS),
    "shared_bases_per_split": 64, "budget_specific_cases_per_split": 320,
    "logical_cases_per_split": 1920, "rows_per_case": 15,
    "raw_rows_per_split": 28800, "paired_arms": list(audit.PAIRED_ARMS),
    "paired_repeats": 3, "controls_once": list(audit.CONTROLS),
}
SUMMARY_FIELDS = {
    "raw_rows", "logical_cases", "unique_row_keys", "shared_base_identities",
    "budget_specific_case_identities", "quality", "paired_output_parity",
    "paired_latency_base_clusters", "required_output_parity",
}


class FinalAdmissionError(ValueError):
    """No final permission has been emitted."""


@dataclass(frozen=True)
class FinalGatePins:
    protocol_sha256: str | None
    development_done_sha256: str | None
    verification_done_sha256: str | None


@dataclass(frozen=True)
class DevelopmentReplayInputs:
    """The caller must admit the tokenizer and reconstruct DEVELOPMENT inputs."""

    cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]]
    case_geometry: Mapping[tuple[int, int], Mapping[str, int]]
    tokenizer: Any
    target_tokenizer_files_sha256: Mapping[str, str]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FinalAdmissionError(message)


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def hash_json(value: Any) -> str:
    return sha_bytes(canonical_bytes(value))


def same(left: Any, right: Any) -> bool:
    """JSON equality must distinguish booleans, integers, floats, and strings."""
    return canonical_bytes(left) == canonical_bytes(right)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        require(name not in result, "duplicate JSON key")
        result[name] = value
    return result


def _nonfinite(_value: str) -> None:
    raise FinalAdmissionError("nonfinite JSON number")


def _object(value: bytes, *, name: str) -> dict[str, Any]:
    require(type(value) is bytes, f"{name} must be immutable bytes")
    result = json.loads(value, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
    require(isinstance(result, dict), f"{name} must be a JSON object")
    return result


def _keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    require(set(value) == expected, f"{name} field inventory differs")


def _time(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value) and value >= 0


def source_index() -> dict[str, str]:
    """Rehash reviewed public code and enforce the imported verifier origins."""
    require(Path(audit.__file__).resolve() == HERE / "audit_evaluation_v4.py"
            and Path(row_contract.__file__).resolve() == HERE / "evaluation_rows_v3.py"
            and Path(row_contract.frozen.__file__).resolve() == HERE / "run_evaluation_v1.py",
            "gate verifier source origin differs")
    require(audit.ROW_SCHEMA == row_contract.SCHEMA
            and audit.ADAPTER_SCHEMA == row_contract.ADAPTER_SCHEMA
            and audit.ADAPTER_SHA256 == row_contract.ADAPTER_SHA256
            and audit.RUNTIME_SHA256 == row_contract.RUNTIME_SHA256
            and audit.POLICY_SHA256 == row_contract.POLICY_SHA256,
            "integrated row/audit method contract differs")
    pinned_method = {
        "long_context_evaluation_adapter_v4.py": audit.ADAPTER_SHA256,
        "long_context_runtime_v7.py": audit.RUNTIME_SHA256,
        "EVALUATION-CASE-POLICY-v1.json": audit.POLICY_SHA256,
    }
    result = {}
    for name in SOURCE_FILES:
        path = HERE / name
        require(path.is_file() and not path.is_symlink(), f"gate source file differs: {name}")
        result[name] = audit.sha(path)
        require(name not in pinned_method or result[name] == pinned_method[name],
                f"gate method source bytes differ: {name}")
    # The external protocol pin binds these integrated bytes before outcomes;
    # this helper does not treat a freshly calculated digest as authorization.
    return {**result, Path(__file__).name: audit.sha(Path(__file__))}


def fixed_configuration_provenance(values: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, str]]:
    audit.validate_expected_configuration_provenance(values)
    return {name: {key: proof[key] for key in FIXED_PROVENANCE_FIELDS}
            for name, proof in values.items()}


def reconstruction_binding(inputs: DevelopmentReplayInputs) -> dict[str, str]:
    """Hash supplied development-only objects; never open their source files."""
    audit.validate_cases(inputs.cases_by_budget, split="development")
    case_index = {(budget, index): case for budget, cases in inputs.cases_by_budget.items()
                  for index, case in enumerate(cases)}
    geometry_hash = audit.validate_case_geometry(case_index, inputs.case_geometry)
    lock = row_contract.held_out_lock_payload(
        split="development", cases_by_budget=inputs.cases_by_budget)
    return {
        "development_cases_sha256": hash_json(inputs.cases_by_budget),
        "case_geometry_sha256": geometry_hash,
        "case_lock_sha256": hash_json(lock),
        "target_tokenizer_files_sha256": hash_json(inputs.target_tokenizer_files_sha256),
    }


def development_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema_version": SUMMARY_SCHEMA, "split": "development",
            **{key: report[key] for key in SUMMARY_FIELDS}}


def verify_final_admission(
    *, artifacts: Mapping[str, bytes], pins: FinalGatePins,
    replay_inputs: DevelopmentReplayInputs,
) -> dict[str, Any]:
    """Replay a fully pinned prospective receipt graph without any input I/O.

    The only reads are this module's reviewed public source/policy files. The
    caller's three pins must come from independently verified actual receipts,
    not from computing digests of an untrusted bundle merely to satisfy this API.
    No final paths, checkpoint payloads, model weights, or final identities enter
    this function. No quality result is used for the admission decision.
    """
    roots = {
        "protocol": pins.protocol_sha256, "development_done": pins.development_done_sha256,
        "verification_done": pins.verification_done_sha256,
    }
    require(all(audit._is_sha(value) for value in roots.values()), "unresolved external admission pin")
    require(set(artifacts) == BUNDLE_KEYS and all(type(value) is bytes for value in artifacts.values()),
            "development-only byte bundle inventory differs")
    digests = {name: sha_bytes(value) for name, value in artifacts.items()}
    require(all(digests[name] == digest for name, digest in roots.items()), "external admission hash differs")
    sources = source_index()
    protocol = _object(artifacts["protocol"], name="protocol")
    _keys(protocol, {
        "schema_version", "frozen_at", "matrix", "rules", "evaluation_policy_sha256",
        "source_sha256", "receiver_placement", "fixed_configuration_provenance",
        "target_tokenizer_files_sha256", "development_reconstruction",
        "development_attempt", "development_executor_sha256", "verification_producer_sha256",
    }, "protocol")
    require(protocol["schema_version"] == PROTOCOL_SCHEMA and _time(protocol["frozen_at"]),
            "protocol schema/freeze time differs")
    require(same(protocol["matrix"], MATRIX) and same(protocol["rules"], FINAL_RULES),
            "frozen full-matrix/no-selection/no-retry policy differs")
    require(protocol["evaluation_policy_sha256"] == audit.POLICY_SHA256
            and same(protocol["source_sha256"], sources), "protocol policy/source binding differs")
    audit.validate_expected_receiver_placement(protocol["receiver_placement"])
    require(isinstance(protocol["development_attempt"], str)
            and bool(audit.HEX64.fullmatch(protocol["development_attempt"]))
            and audit._is_sha(protocol["development_executor_sha256"])
            and audit._is_sha(protocol["verification_producer_sha256"]), "frozen attempt/producer binding differs")
    tokenizer_files = protocol["target_tokenizer_files_sha256"]
    require(isinstance(tokenizer_files, dict) and set(tokenizer_files) == TOKENIZER_FILES
            and all(audit._is_sha(value) for value in tokenizer_files.values())
            and same(tokenizer_files, replay_inputs.target_tokenizer_files_sha256)
            and tokenizer_files["generation_config.json"] == digests["generation_config"],
            "pinned tokenizer/GenerationConfig metadata differs")
    reconstruction = reconstruction_binding(replay_inputs)
    require(same(protocol["development_reconstruction"], reconstruction),
            "pinned development regeneration inputs differ")

    provenance = _object(artifacts["development_provenance"], name="development provenance")
    _keys(provenance, {"schema_version", "split", "protocol_sha256", "configuration_provenance"},
          "development provenance")
    require(provenance["schema_version"] == PROVENANCE_SCHEMA and provenance["split"] == "development"
            and provenance["protocol_sha256"] == digests["protocol"], "development provenance binding differs")
    configurations = provenance["configuration_provenance"]
    fixed = fixed_configuration_provenance(configurations)
    require(same(fixed, protocol["fixed_configuration_provenance"]),
            "development configurations differ from the pre-development protocol")
    require(all(proof["case_lock_sha256"] == reconstruction["case_lock_sha256"]
                for proof in configurations.values()), "development case-lock provenance differs")
    # One independently admitted split/model/runtime is used by every checkpoint.
    for field in SHARED_PROVENANCE_FIELDS:
        require(len({proof[field] for proof in configurations.values()}) == 1,
                f"shared development provenance differs: {field}")

    reserved = _object(artifacts["development_reserved"], name="development reservation")
    done = _object(artifacts["development_done"], name="development DONE")
    common = {
        "schema_version": DEVELOPMENT_SCHEMA, "split": "development",
        "protocol_sha256": digests["protocol"], "attempt": protocol["development_attempt"],
        "machine_id_sha256": MACHINE_SHA256,
        "executor_sha256": protocol["development_executor_sha256"],
    }
    _keys(reserved, set(common) | {"status", "started_at"}, "development reservation")
    _keys(done, set(common) | {"status", "finished_at", "exit_code", "raw_rows", "artifact_sha256"},
          "development DONE")
    require(all(same(reserved[key], value) and same(done[key], value) for key, value in common.items())
            and reserved["status"] == "reserved" and done["status"] == "complete"
            and type(done["exit_code"]) is int and done["exit_code"] == 0
            and type(done["raw_rows"]) is int and done["raw_rows"] == 28800,
            "development terminal identity/completion differs")
    expected_development_artifacts = {name: digests[name] for name in (
        "development_reserved", "development_provenance", "development_rows", "development_summary",
        "development_execution")}
    require(same(done["artifact_sha256"], expected_development_artifacts), "development artifact hash chain differs")
    execution = _object(artifacts["development_execution"], name="development execution")
    _keys(execution, {"schema_version", "split", "measured_rows", "warmup_rows", "warmup_plan", "warmup_materialization",
                      "quality_threshold_applied", "independent_verification_pending", "execution_process",
                      "artifacts_sha256"},
          "development execution")
    require(same({key: execution[key] for key in execution
                  if key not in {"artifacts_sha256", "warmup_materialization", "execution_process"}}, {
        "schema_version": EXECUTION_SCHEMA, "split": "development", "measured_rows": 28800,
        "warmup_rows": 18, "warmup_plan": WARMUP_PLAN, "quality_threshold_applied": False,
        "independent_verification_pending": True,
    }), "development execution/warmup contract differs")
    warmup = execution["warmup_materialization"]
    require(isinstance(warmup, dict) and set(warmup) == {"done_sha256", "case_lock_sha256", "admission_sha256"}
            and all(audit._is_sha(value) for value in warmup.values()),
            "development warmup materialization binding differs")
    execution_artifacts = execution["artifacts_sha256"]
    require(isinstance(execution_artifacts, dict) and set(execution_artifacts) == EXECUTION_ARTIFACTS
            and all(audit._is_sha(value) for value in execution_artifacts.values()),
            "development execution safe inventory differs")
    require(all(execution_artifacts[name] == digests[key] for name, key in {
        "RESERVED.json": "development_reserved", "configuration-provenance.json": "development_provenance",
        "rows.jsonl": "development_rows", "summary.json": "development_summary",
    }.items()), "development execution direct artifact hashes differ")
    require(_time(reserved["started_at"]) and _time(done["finished_at"])
            and protocol["frozen_at"] <= reserved["started_at"] <= done["finished_at"],
            "protocol/development chronology differs")

    verification_reserved = _object(artifacts["verification_reserved"], name="verification reservation")
    verification_done = _object(artifacts["verification_done"], name="verification DONE")
    execution_process = execution["execution_process"]
    require(isinstance(execution_process, dict)
            and set(execution_process) == {
                "worker_pid", "lease_admission_sha256", "source_manifest_sha256", "cuda_initialized",
            }
            and type(execution_process["worker_pid"]) is int and execution_process["worker_pid"] > 0
            and all(audit._is_sha(execution_process[key]) for key in (
                "lease_admission_sha256", "source_manifest_sha256"))
            and execution_process["cuda_initialized"] is True,
            "recorded development execution process/GPU observation differs")
    verification_common = {
        "schema_version": VERIFICATION_SCHEMA, "split": "development",
        "protocol_sha256": digests["protocol"], "development_done_sha256": digests["development_done"],
        "machine_id_sha256": MACHINE_SHA256, "producer_sha256": protocol["verification_producer_sha256"],
        "auditor_sha256": sources["audit_evaluation_v4.py"],
        "development_reconstruction": reconstruction,
        "execution_mode": "gpu_evaluation_process", "separate_process": False,
        "cpu_only": False, **execution_process,
    }
    _keys(verification_reserved, set(verification_common) | {"status", "started_at"}, "verification reservation")
    _keys(verification_done, set(verification_common) | {"status", "finished_at", "exit_code", "artifact_sha256"}, "verification DONE")
    require(all(same(verification_reserved[key], value) and same(verification_done[key], value)
                for key, value in verification_common.items())
            and verification_reserved["status"] == "reserved" and verification_done["status"] == "complete"
            and type(verification_done["exit_code"]) is int and verification_done["exit_code"] == 0,
            "verification terminal identity/completion differs")
    require(same(verification_done["artifact_sha256"], {name: digests[name] for name in (
        "verification_reserved", "verification_report", "generation_config", "development_done",
        "development_rows", "development_provenance")}), "verification artifact hash chain differs")
    require(_time(verification_reserved["started_at"]) and _time(verification_done["finished_at"])
            and done["finished_at"] <= verification_reserved["started_at"] <= verification_done["finished_at"],
            "development/verification chronology differs")

    lines = artifacts["development_rows"].splitlines()
    require(len(lines) == 28800 and all(lines), "complete development JSONL is required")
    rows = [_object(line, name="development raw row") for line in lines]
    report = audit.audit_rows(
        rows, replay_inputs.cases_by_budget, replay_inputs.tokenizer, split="development",
        generation_config_bytes=artifacts["generation_config"],
        expected_generation_config_sha256=tokenizer_files["generation_config.json"],
        case_geometry=replay_inputs.case_geometry,
        expected_configuration_provenance=configurations,
        expected_receiver_placement=protocol["receiver_placement"],
    )
    recorded_report = _object(artifacts["verification_report"], name="verification report")
    require(same(report, recorded_report), "independent full development audit replay differs")
    summary = _object(artifacts["development_summary"], name="development summary")
    require(same(summary, development_summary(report)), "independently recomputed development summary differs")
    require(source_index() == sources, "gate public sources changed during replay")
    return {
        "schema_version": SCHEMA, "status": "FINAL-ADMITTED", "scope": "one-final-split-all-fixed-configurations",
        "protocol_sha256": digests["protocol"], "development_done_sha256": digests["development_done"],
        "verification_done_sha256": digests["verification_done"],
        "development_rows_sha256": digests["development_rows"],
        "verification_report_sha256": digests["verification_report"],
        "recomputed_audit_sha256": hash_json(report), "artifact_sha256": digests,
        "fixed_configuration_provenance": fixed,
        "receiver_placement": protocol["receiver_placement"],
        "matrix": json.loads(canonical_bytes(MATRIX)), "rules": json.loads(canonical_bytes(FINAL_RULES)),
        "execution_process": json.loads(canonical_bytes(execution_process)),
        "development_full_replay_verified": True, "final_private_data_accessed": False,
        "production_executor_admission_verified": False, "source_sha256": sources,
    }


def admit_final(
    *, output: Path, artifacts: Mapping[str, bytes], pins: FinalGatePins,
    replay_inputs: DevelopmentReplayInputs,
) -> dict[str, Any]:
    """Exclusively emit one scoped receipt after successful complete replay.

    ``output`` is an already existing metadata-only gate directory selected by
    the host wrapper, not a final case path. Existing receipts are never replaced
    or treated as permission to retry. The host wrapper owns continuous leases,
    exclusive final-stage reservation, and admission of the future case loader.
    """
    require(output.is_absolute() and output.resolve() == output and output.is_dir()
            and not output.is_symlink(), "existing absolute metadata output directory is required")
    destination = output / "FINAL-ADMITTED.json"
    require(not destination.exists() and not destination.is_symlink(), "final admission receipt already exists")
    result = verify_final_admission(artifacts=artifacts, pins=pins, replay_inputs=replay_inputs)
    with destination.open("xb") as stream:
        stream.write(canonical_bytes(result) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return result
