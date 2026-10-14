#!/usr/bin/env python3
"""Admitted A100 smoke plus development execution; no checkpoint selection.

Requires the actual completed five-arm training chain and a reviewed immutable
source bundle. Run only under the campaign's existing eight-GPU lease supervisor.
No future terminal digest is embedded or inferred as authority by this command.
Final is a separate admitted phase after source-reviewed in-process verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import time
from typing import Any, Mapping

import torch

import audit_evaluation_stage_v3 as verification
import evaluation_host_admission_v3 as host_admission
import evaluation_rows_v3 as rows
import execute_evaluation_stage_v3 as execution
import final_evaluation_gate_v2 as gate
import long_context_runtime_v7 as runtime_module
import materialize_admitted_evaluation_v5 as materializer


SCHEMA = "scale72-long-context-evaluation-campaign/v1"
OUTPUT = host_admission.ROOT / "evaluation-campaign-v3"


def load_terminal_pins(path: Path, expected_sha256: str) -> dict[str, str]:
    rows.require(rows.is_sha256(expected_sha256) and not path.is_symlink()
                 and rows.sha(path) == expected_sha256, "externally pinned training terminal map differs")
    value = json.loads(path.read_bytes())
    rows.require(set(value) == host_admission.checkpoints.TERMINAL_KEYS
                 and all(rows.is_sha256(item) for item in value.values()), "training terminal pins are unresolved")
    return value


def protocol_payload(
    *, host: host_admission.HostAdmission, fixed: Mapping[str, Mapping[str, str]],
    development: materializer.MaterializedCases, target_tokenizer: Any, verification_producer_path: Path,
) -> dict[str, Any]:
    rows.require(verification_producer_path.parent == host.source_manifest.parent
                 and verification_producer_path.name == "audit_evaluation_stage_v3.py"
                 and host.source_files.get(verification_producer_path.name) == rows.sha(verification_producer_path),
                 "prospective in-process verifier is outside reviewed source bundle")
    tokenizer_files = {name: host.public_inventory["target"]["files_sha256"][name]
                       for name in gate.TOKENIZER_FILES}
    replay = gate.DevelopmentReplayInputs(
        development.admitted.cases_by_budget, development.admitted.geometry, target_tokenizer, tokenizer_files)
    return {
        "schema_version": gate.PROTOCOL_SCHEMA, "frozen_at": time.time(), "matrix": gate.MATRIX,
        "rules": gate.FINAL_RULES, "evaluation_policy_sha256": rows.POLICY_SHA256,
        "source_sha256": gate.source_index(), "receiver_placement": rows.EXPECTED_RECEIVER_PLACEMENT,
        "fixed_configuration_provenance": fixed, "target_tokenizer_files_sha256": tokenizer_files,
        "development_reconstruction": gate.reconstruction_binding(replay),
        "development_attempt": secrets.token_hex(32),
        "development_executor_sha256": rows.sha(Path(execution.__file__)),
        "verification_producer_sha256": rows.sha(verification_producer_path),
    }


def run_development(
    *, root: Path, source_manifest: Path, expected_source_manifest_sha256: str,
    expected_training_terminal_sha256: Mapping[str, str], output: Path = OUTPUT,
) -> dict[str, Any]:
    rows.require(output == OUTPUT and not output.exists() and output.resolve() == output,
                 "new fixed evaluation campaign namespace required; retries do not resume")
    host = host_admission.admit_host(
        root=root, source_manifest=source_manifest,
        expected_source_manifest_sha256=expected_source_manifest_sha256,
        expected_training_terminal_sha256=expected_training_terminal_sha256, require_gpu_leases=True)
    runner = Path(__file__).resolve()
    runner_sha256 = rows.sha(runner)
    rows.require(runner.parent == source_manifest.parent and host.source_files.get(runner.name) == runner_sha256,
                 "campaign runner is outside the verified source bundle")
    output.mkdir(mode=0o700)
    materializer.write_new(output / "RESERVED.json", {
        "schema_version": SCHEMA, "status": "reserved", "started_at": time.time(),
        "source_manifest_sha256": expected_source_manifest_sha256,
        "training_terminal_sha256": dict(expected_training_terminal_sha256),
        "host_admission_sha256": rows.hash_json(host.public_proof()), "final_data_accessed": False,
        "runner_sha256": runner_sha256,
    })
    try:
        materializer.write_new(output / "HOST-ADMISSION.json", host.public_proof())
        expected_proofs = host_admission.expected_configuration_proofs(host)
        fixed = host_admission.fixed_provenance(host, expected_proofs)
        materializer.write_new(output / "EXPECTED-CONFIGURATIONS.json", expected_proofs)
        source_tokenizer, target_tokenizer = host.tokenizer_loader(host.preparation_evidence["config"])
        smoke = materializer.materialize(output=output / "materialized-smoke", split="smoke",
                                         **host.materialization_kwargs())
        development = materializer.materialize(output=output / "materialized-development", split="development",
                                               **host.materialization_kwargs())
        protocol = protocol_payload(
            host=host, fixed=fixed, development=development, target_tokenizer=target_tokenizer,
            verification_producer_path=source_manifest.parent / "audit_evaluation_stage_v3.py")
        protocol_path = output / "frozen-protocol.json"
        materializer.write_new(protocol_path, protocol)
        protocol_sha = rows.sha(protocol_path)
        rows.require(not torch.cuda.is_initialized(), "protocol must freeze before CUDA model construction")
        config = host.preparation_evidence["config"]
        runtime = runtime_module.LongContextRuntime.from_pretrained(
            config["source"], config["target"], rank=64, local_files_only=True)
        host_admission.runtime_guard(host, runtime)
        actual_proofs = execution.prepare_configuration_proofs(runtime, host.campaign)
        rows.require(actual_proofs == expected_proofs, "actual mapper resets differ from independent prospective states")
        materializer.write_new(output / "ACTUAL-CONFIGURATIONS.json", actual_proofs)
        generation = (Path(config["target"]) / "generation_config.json").read_bytes()
        common = {
            "runtime": runtime, "source_tokenizer": source_tokenizer, "target_tokenizer": target_tokenizer,
            "campaign": host.campaign, "smoke": smoke, "configuration_proofs": actual_proofs,
            "protocol_path": protocol_path, "expected_protocol_sha256": protocol_sha,
            "generation_config_bytes": generation,
            "expected_generation_config_sha256": protocol["target_tokenizer_files_sha256"]["generation_config.json"],
            "runtime_guard": lambda: host_admission.runtime_guard(host, runtime),
            "source_manifest_sha256": expected_source_manifest_sha256,
        }
        smoke_result = execution.execute_stage(output=output / "smoke", split="smoke", materialized=smoke, **common)
        # The row audit includes exact/control parity, never a quality threshold.
        development_result = execution.execute_stage(
            output=output / "development", split="development", materialized=development, **common)
        verified = verification.run(
            host=host, runtime=runtime, root=root, output=output / "development-verification",
            source_manifest=source_manifest, expected_source_manifest_sha256=expected_source_manifest_sha256,
            expected_training_terminal_sha256=expected_training_terminal_sha256,
            protocol_path=protocol_path, expected_protocol_sha256=protocol_sha,
            development=output / "development", expected_development_done_sha256=development_result["done_sha256"],
            materialization=output / "materialized-development", smoke_materialization=output / "materialized-smoke")
        host_admission.runtime_guard(host, runtime)
        # Rehash every public weight/tokenizer file, not just its file timestamps.
        after = host_admission.training.verify_public_model_inventory(
            Path(host.preparation_kwargs["public_manifest"]), config)
        rows.require(after == host.public_inventory, "public model inventory changed during evaluation")
        result = {"schema_version": SCHEMA, "status": "development_complete_inprocess_verified",
                  "finished_at": time.time(), "protocol_sha256": protocol_sha,
                  "smoke": smoke_result, "development": development_result,
                  "all_six_configurations": True, "all_five_budgets": True,
                  "quality_threshold_applied": False, "final_data_accessed": False,
                  "inprocess_verification_complete": verified["status"] == "complete",
                  "verification_done_sha256": rows.sha(output / "development-verification/DONE.json"),
                  "verification_execution_mode": "gpu_evaluation_process", "separate_verification_process": False,
                  "host_admission_sha256": rows.sha(output / "HOST-ADMISSION.json"),
                  "expected_configurations_sha256": rows.sha(output / "EXPECTED-CONFIGURATIONS.json"),
                  "actual_configurations_sha256": rows.sha(output / "ACTUAL-CONFIGURATIONS.json"),
                  "source_manifest_sha256": expected_source_manifest_sha256}
        result["runner_sha256"] = runner_sha256
        materializer.write_new(output / "DONE.json", result)
        return result
    except BaseException as error:
        materializer.write_new(output / "FAILED.json", {
            "schema_version": SCHEMA, "status": "failed", "failed_at": time.time(),
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": rows.sha(output / "RESERVED.json"), "partial_artifacts_preserved": True,
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--expected-source-manifest-sha256", required=True)
    parser.add_argument("--training-terminal-pins", type=Path, required=True)
    parser.add_argument("--expected-training-terminal-pins-sha256", required=True)
    args = parser.parse_args()
    pins = load_terminal_pins(args.training_terminal_pins, args.expected_training_terminal_pins_sha256)
    run_development(root=args.root, source_manifest=args.source_manifest,
                    expected_source_manifest_sha256=args.expected_source_manifest_sha256,
                    expected_training_terminal_sha256=pins)


if __name__ == "__main__":
    main()
