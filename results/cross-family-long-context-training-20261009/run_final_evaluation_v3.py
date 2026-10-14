#!/usr/bin/env python3
"""Prospective final GPU wrapper; requires actual completed upstream evidence.

The three external final-gate roots and completed training terminals are never
inferred from supplied files. The same immutable source bundle must have been
used for development. Only named smoke/development inputs are reconstructed
before the gate; final measurement is reserved and materialized once, before
model construction. Negative quality is retained without selection or retries.
This source is undeployed; it does not claim successful training or admission.
"""
from __future__ import annotations
# ruff: noqa: E402 -- prohibit bytecode writes before importing the immutable bundle

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, cast

sys.dont_write_bytecode = True

import torch

import admit_evaluation_cases_v3 as admission
import audit_final_evaluation_stage_v3 as verification_runner
import evaluation_host_admission_v3 as host_admission
import evaluation_rows_v3 as rows
import execute_evaluation_stage_v3 as execution
import final_evaluation_gate_v2 as gate
import long_context_runtime_v7 as runtime_module
import materialize_admitted_evaluation_v5 as materializer


SCHEMA = "scale72-long-context-final-campaign/v1"
OUTPUT = host_admission.ROOT / "evaluation-final-campaign-v3"
DEVELOPMENT_FILES = {
    "development_reserved": "RESERVED.json", "development_done": "DONE.json",
    "development_provenance": "configuration-provenance.json", "development_rows": "rows.jsonl",
    "development_summary": "summary.json", "development_execution": "EXECUTION.json",
}
VERIFICATION_FILES = {"verification_reserved": "RESERVED.json", "verification_report": "report.json",
             "verification_done": "DONE.json"}
SAFE_ARTIFACTS = (
    "RESERVED.json", "HOST-ADMISSION.json", "EXPECTED-CONFIGURATIONS.json", "ACTUAL-CONFIGURATIONS.json",
    "DEVELOPMENT-GATE.json", "WRAPPER-ADMISSION.json", "DONE.json",
)


def _read(path: Path) -> bytes:
    rows.require(path.is_absolute() and path.resolve() == path and path.is_file()
                 and not path.is_symlink(), "canonical metadata file required")
    return path.read_bytes()


def _roots(pins: gate.FinalGatePins) -> dict[str, str]:
    values = {"protocol_sha256": pins.protocol_sha256, "development_done_sha256": pins.development_done_sha256,
              "verification_done_sha256": pins.verification_done_sha256}
    rows.require(all(rows.is_sha256(value) for value in values.values()), "three external final-gate roots required")
    return cast(dict[str, str], values)


def _source_origins(host: host_admission.HostAdmission) -> str:
    folder = host.source_manifest.parent
    paths = [Path(__file__), *(Path(str(module.__file__)) for module in (
        host_admission, admission, materializer, materializer.selection, rows, gate, execution, runtime_module))]
    for supplied in paths:
        path = supplied.resolve()
        rows.require(path.parent == folder and host.source_files.get(path.name) == rows.sha(path),
                     "final runner dependency is outside the verified source bundle")
    return rows.sha(Path(__file__))


def _bundle(
    *, root: Path, host: host_admission.HostAdmission, protocol_path: Path, development: Path,
    verification: Path, pins: gate.FinalGatePins,
) -> tuple[dict[str, bytes], dict[Path, bytes]]:
    roots = _roots(pins)
    rows.require(protocol_path == root / "evaluation-campaign-v3/frozen-protocol.json"
                 and development == root / "evaluation-campaign-v3/development"
                 and verification == root / "evaluation-campaign-v3/development-verification",
                 "fixed development/protocol/verification metadata namespaces required")
    for folder in (development.parent, development, verification):
        rows.require(folder.is_dir() and not folder.is_symlink() and folder.resolve() == folder
                     and not (folder / "FAILED.json").exists(), "upstream completion conflicts with absent/failed input")
    generation = Path(host.preparation_evidence["config"]["target"]) / "generation_config.json"
    paths = {"protocol": protocol_path, "generation_config": generation,
             **{key: development / name for key, name in DEVELOPMENT_FILES.items()},
             **{key: verification / name for key, name in VERIFICATION_FILES.items()}}
    rows.require(set(paths) == gate.BUNDLE_KEYS, "development gate bundle ABI differs")
    artifacts = {key: _read(path) for key, path in paths.items()}
    for key, digest in roots.items():
        rows.require(gate.sha_bytes(artifacts[key.removesuffix("_sha256")]) == digest,
                     "externally pinned development/verification root differs")
    return artifacts, {paths[key]: value for key, value in artifacts.items()}


def _protocol(
    artifacts: Mapping[str, bytes], host: host_admission.HostAdmission,
    fixed: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    value = gate._object(artifacts["protocol"], name="protocol")
    rows.require(set(value) == execution.PROTOCOL_FIELDS and value["schema_version"] == gate.PROTOCOL_SCHEMA,
                 "frozen protocol fields differ")
    rows.require(gate.same(value["fixed_configuration_provenance"], fixed)
                 and set(fixed) == set(rows.CHECKPOINT_CONFIGURATIONS)
                 and all(set(proof) == gate.FIXED_PROVENANCE_FIELDS
                         and proof["source_inventory_sha256"] == host.source_manifest_sha256
                         for proof in fixed.values()),
                 "final configurations/source bundle differ from development fixed fifteen")
    rows.require(value["development_executor_sha256"] == rows.sha(Path(execution.__file__))
                 and value["verification_producer_sha256"] == host.source_files.get("audit_evaluation_stage_v3.py"),
                 "development executor/verification producer is outside the same source bundle")
    return value


def _wrapper_receipt(
    *, host: host_admission.HostAdmission, host_receipt: Path, protocol_sha256: str, runner_sha256: str,
    gate_pins: gate.FinalGatePins,
) -> dict[str, Any]:
    live = host_admission.live_resource_guard(host)
    rows.require(gate.same(live["leases"], host.host_proof["leases"]), "live lease identity changed")
    return {
        "schema_version": admission.FINAL_WRAPPER_SCHEMA, "campaign_root": str(host.root),
        "preparation_directory": str(host.preparation_kwargs["preparation"]), "protocol_sha256": protocol_sha256,
        "machine_id_sha256": live["machine_id_sha256"], "host_admission_sha256": rows.sha(host_receipt),
        "lease_admission_sha256": rows.hash_json(live["leases"]),
        "source_manifest_sha256": host.source_manifest_sha256, "created_at": time.time(),
        "source_sha256": host_admission.final_wrapper_source_sha256(host),
        "execution_mode": "gpu_evaluation_process", "separate_process": False, "cpu_only": False,
        "cuda_initialized": torch.cuda.is_initialized(), "worker_pid": os.getpid(),
        "development_done_sha256": gate_pins.development_done_sha256,
        "verification_done_sha256": gate_pins.verification_done_sha256,
    }


def _live_wrapper_guard(
    host: host_admission.HostAdmission, *, receipt: Mapping[str, Any], expected: Mapping[str, Any],
    host_receipt: Path, runner_sha256: str,
) -> None:
    # The receipt hash is integrity only. Actual current machine/source/leases
    # are independently checked each time; live memory/counters are not frozen.
    live = host_admission.live_resource_guard(host)
    rows.require(gate.same(receipt, expected) and rows.sha(host_receipt) == receipt["host_admission_sha256"]
                 and live["machine_id_sha256"] == receipt["machine_id_sha256"]
                 and rows.hash_json(live["leases"]) == receipt["lease_admission_sha256"]
                 and _source_origins(host) == runner_sha256
                 and receipt["source_manifest_sha256"] == host.source_manifest_sha256,
                 "final live wrapper host/source/lease proof changed")


def _verify_completed_stage(
    folder: Path, result: Mapping[str, Any], *, protocol_sha256: str,
) -> dict[str, str]:
    done = gate._object(_read(folder / "DONE.json"), name="final stage DONE")
    execution_receipt = gate._object(_read(folder / "EXECUTION.json"), name="final execution")
    rows.require(done.get("schema_version") == execution.SCHEMA and done.get("split") == "final"
                 and done.get("status") == "complete" and type(done.get("exit_code")) is int
                 and done["exit_code"] == 0 and type(done.get("raw_rows")) is int and done["raw_rows"] == 28800
                 and done.get("protocol_sha256") == protocol_sha256
                 and done.get("executor_sha256") == rows.sha(Path(execution.__file__))
                 and done.get("machine_id_sha256") == gate.MACHINE_SHA256
                 and done.get("attempt") == rows.hash_json({"protocol": protocol_sha256, "split": "final"}),
                 "complete final stage required")
    digests = {name: rows.sha(folder / name) for name in execution.SAFE_ARTIFACTS}
    rows.require(gate.same(done.get("artifact_sha256"), {
        key: digests[name] for key, name in DEVELOPMENT_FILES.items() if key != "development_done"}),
        "final stage artifact chain differs")
    rows.require(execution_receipt.get("schema_version") == execution.SCHEMA
                 and execution_receipt.get("split") == "final"
                 and type(execution_receipt.get("measured_rows")) is int
                 and execution_receipt["measured_rows"] == 28800
                 and type(execution_receipt.get("warmup_rows")) is int and execution_receipt["warmup_rows"] == 18
                 and gate.same(execution_receipt.get("warmup_plan"), execution.WARMUP_PLAN)
                 and execution_receipt.get("quality_threshold_applied") is False
                 and execution_receipt.get("independent_verification_pending") is True
                 and gate.same(execution_receipt.get("artifacts_sha256"), {
                     name: digest for name, digest in digests.items() if name not in {"DONE.json", "EXECUTION.json"}}),
                 "final execution inventory/counts differ")
    rows.require(result.get("done_sha256") == digests["DONE.json"]
                 and result.get("execution_sha256") == digests["EXECUTION.json"]
                 and type(result.get("raw_rows")) is int and result["raw_rows"] == 28800,
                 "executor return differs from actual final receipts")
    return digests


def run_final(
    *, root: Path, source_manifest: Path, expected_source_manifest_sha256: str,
    expected_training_terminal_sha256: Mapping[str, str], protocol_path: Path,
    development: Path, verification: Path, gate_pins: gate.FinalGatePins, output: Path = OUTPUT,
) -> dict[str, Any]:
    upstream = _roots(gate_pins)
    rows.require(rows.is_sha256(expected_source_manifest_sha256)
                 and set(expected_training_terminal_sha256) == host_admission.checkpoints.TERMINAL_KEYS
                 and all(rows.is_sha256(value) for value in expected_training_terminal_sha256.values()),
                 "external source and all three training terminals required")
    host = host_admission.admit_host(root=root, source_manifest=source_manifest,
        expected_source_manifest_sha256=expected_source_manifest_sha256,
        expected_training_terminal_sha256=expected_training_terminal_sha256, require_gpu_leases=True)
    runner_sha = _source_origins(host)
    artifacts, snapshots = _bundle(root=root, host=host, protocol_path=protocol_path,
                                  development=development, verification=verification, pins=gate_pins)
    expected_proofs = host_admission.expected_configuration_proofs(host)
    fixed = host_admission.fixed_provenance(host, expected_proofs)
    protocol = _protocol(artifacts, host, fixed)
    rows.require(output == OUTPUT and output.parent == root and output.resolve() == output
                 and not output.exists() and not output.is_symlink(), "new fixed final campaign namespace required")
    output.mkdir(mode=0o700)
    materializer.write_new(output / "RESERVED.json", {
        "schema_version": SCHEMA, "status": "reserved", "started_at": time.time(),
        "source_manifest_sha256": expected_source_manifest_sha256,
        "training_terminal_sha256": dict(expected_training_terminal_sha256), "upstream": upstream,
        "runner_sha256": runner_sha, "final_private_data_accessed": False,
    })
    try:
        host_receipt = output / "HOST-ADMISSION.json"
        materializer.write_new(host_receipt, host.public_proof())
        materializer.write_new(output / "EXPECTED-CONFIGURATIONS.json", expected_proofs)
        config = host.preparation_evidence["config"]
        source_tokenizer, target_tokenizer = host.tokenizer_loader(config)
        smoke = materializer.materialize(output=output / "materialized-smoke", split="smoke",
                                         **host.materialization_kwargs())
        development_cases = materializer.materialize(output=output / "materialized-development", split="development",
                                                     **host.materialization_kwargs())
        tokenizer_files = {name: host.public_inventory["target"]["files_sha256"][name] for name in gate.TOKENIZER_FILES}
        replay = gate.DevelopmentReplayInputs(development_cases.admitted.cases_by_budget,
            development_cases.admitted.geometry, target_tokenizer, tokenizer_files)
        admitted = gate.verify_final_admission(artifacts=artifacts, pins=gate_pins, replay_inputs=replay)
        rows.require(gate.same(admitted["fixed_configuration_provenance"], fixed),
                     "development gate and current expected configuration states differ")
        materializer.write_new(output / "DEVELOPMENT-GATE.json", admitted)
        wrapper = _wrapper_receipt(host=host, host_receipt=host_receipt,
                                  protocol_sha256=upstream["protocol_sha256"], runner_sha256=runner_sha,
                                  gate_pins=gate_pins)
        wrapper_path = output / "WRAPPER-ADMISSION.json"
        materializer.write_new(wrapper_path, wrapper)
        request = admission.FinalAdmissionRequest(
            artifacts, gate_pins, replay, _read(wrapper_path), rows.sha(wrapper_path), runner_sha,
            lambda received: _live_wrapper_guard(host, receipt=received, expected=wrapper,
                host_receipt=host_receipt, runner_sha256=runner_sha))
        # This is the first place a final-private path may be derived/opened.
        final_cases = materializer.materialize(output=output / "materialized-final", split="final",
            final_request=request, **host.materialization_kwargs())
        rows.require(not torch.cuda.is_initialized(), "all named case admission must precede model construction")
        runtime = runtime_module.LongContextRuntime.from_pretrained(config["source"], config["target"],
                                                                   rank=64, local_files_only=True)
        host_admission.runtime_guard(host, runtime)
        actual_proofs = execution.prepare_configuration_proofs(runtime, host.campaign)
        rows.require(gate.same(actual_proofs, expected_proofs), "actual six configuration resets differ from protocol")
        materializer.write_new(output / "ACTUAL-CONFIGURATIONS.json", actual_proofs)
        # v4 adds final receipts to the same structural MaterializedCases ABI.
        result = execution.execute_stage(output=output / "final", split="final", runtime=runtime,
            source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer, campaign=host.campaign,
            materialized=cast(execution.MaterializedCases, final_cases), smoke=cast(execution.MaterializedCases, smoke),
            configuration_proofs=actual_proofs, protocol_path=protocol_path,
            expected_protocol_sha256=upstream["protocol_sha256"], generation_config_bytes=artifacts["generation_config"],
            expected_generation_config_sha256=protocol["target_tokenizer_files_sha256"]["generation_config.json"],
            runtime_guard=lambda: host_admission.runtime_guard(host, runtime),
            source_manifest_sha256=expected_source_manifest_sha256,
            final_gate_artifacts=artifacts, final_gate_pins=gate_pins, final_replay_inputs=replay)
        stage_digests = _verify_completed_stage(output / "final", result, protocol_sha256=upstream["protocol_sha256"])
        verified = verification_runner.run(
            host=host, runtime=runtime, root=root, output=output / "final-verification",
            source_manifest=source_manifest, expected_source_manifest_sha256=expected_source_manifest_sha256,
            expected_training_terminal_sha256=expected_training_terminal_sha256,
            protocol_path=protocol_path, development=development, development_verification=verification,
            development_pins=gate_pins, final_stage=output / "final",
            expected_final_done_sha256=stage_digests["DONE.json"], final_materialization=output / "materialized-final",
            smoke_materialization=output / "materialized-smoke")
        host_admission.runtime_guard(host, runtime)
        rows.require(all(_read(path) == before for path, before in snapshots.items()),
                     "upstream public/development metadata changed during final execution")
        after = host_admission.training.verify_public_model_inventory(Path(host.preparation_kwargs["public_manifest"]), config)
        rows.require(gate.same(after, host.public_inventory), "public model inventory changed during final execution")
        rows.require(_source_origins(host) == runner_sha, "final wrapper sources changed")
        rows.require(all(rows.sha(value.output / "DONE.json") == value.materialization_done_sha256
                         for value in (smoke, development_cases, final_cases))
                     and rows.is_sha256(final_cases.final_gate_sha256)
                     and rows.is_sha256(final_cases.final_reservation_sha256),
                     "materialization terminal/final reservation binding changed")
        metadata = {name: rows.sha(output / name) for name in SAFE_ARTIFACTS if name != "DONE.json"}
        done = {
            "schema_version": SCHEMA, "status": "final_complete_inprocess_verified", "finished_at": time.time(),
            "exit_code": 0, "raw_rows": 28800, "warmup_rows": 18,
            "all_six_configurations": True, "all_five_budgets": True, "quality_threshold_applied": False,
            "inprocess_final_verification_complete": verified["status"] == "complete", "upstream": upstream,
            "final_verification_done_sha256": rows.sha(output / "final-verification/DONE.json"),
            "verification_execution_mode": "gpu_evaluation_process", "separate_verification_process": False,
            "source_manifest_sha256": expected_source_manifest_sha256, "runner_sha256": runner_sha,
            "training_terminal_sha256": dict(expected_training_terminal_sha256),
            "artifact_sha256": metadata, "final_stage_artifact_sha256": stage_digests,
            "materialization_done_sha256": {"smoke": smoke.materialization_done_sha256,
                "development": development_cases.materialization_done_sha256, "final": final_cases.materialization_done_sha256},
            "final_gate_sha256": final_cases.final_gate_sha256,
            "final_measurement_reservation_sha256": final_cases.final_reservation_sha256,
        }
        materializer.write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        materializer.write_new(output / "FAILED.json", {
            "schema_version": SCHEMA, "status": "failed", "failed_at": time.time(), "upstream": upstream,
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": rows.sha(output / "RESERVED.json"), "partial_artifacts_preserved": True,
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source-manifest", "protocol", "development", "verification"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-manifest", "protocol", "development-done", "verification-done",
                 "training-source-resolution-receipt", "training-supervisor-done", "training-launch-receipt"):
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args()
    try:
        done = run_final(root=args.root, source_manifest=args.source_manifest,
            expected_source_manifest_sha256=args.expected_source_manifest_sha256,
            expected_training_terminal_sha256={"source_resolution_receipt": args.expected_training_source_resolution_receipt_sha256,
                "supervisor_done": args.expected_training_supervisor_done_sha256,
                "training_launch_receipt": args.expected_training_launch_receipt_sha256},
            protocol_path=args.protocol, development=args.development, verification=args.verification,
            gate_pins=gate.FinalGatePins(args.expected_protocol_sha256, args.expected_development_done_sha256,
                                         args.expected_verification_done_sha256))
    except Exception as error:
        print(gate.canonical_bytes({"status": "failed", "error_type": type(error).__name__,
              "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()}).decode())
        raise SystemExit(1) from None
    print(gate.canonical_bytes({"status": done["status"], "done_sha256": rows.sha(OUTPUT / "DONE.json")}).decode())


if __name__ == "__main__":
    main()
