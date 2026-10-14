#!/usr/bin/env python3
"""Verification-only final reread after externally pinned completed measurement.

This is not a measuring loader. It neither creates nor consumes measurement
markers, runs a model, chooses checkpoints, nor authorizes another experiment.
The full development gate and the completed final execution are verified before
the final preparation path is derived. Private text is reconstructed only on
the admitted A100 host; exported products contain aggregates and hashes only.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import admit_evaluation_cases_v1 as original
import admit_evaluation_cases_v2 as measurement
import audit_evaluation_stage_v2 as common
import audit_evaluation_v4 as audit
import evaluation_rows_v3 as rows
import final_evaluation_gate_v1 as gate
import materialize_admitted_evaluation_v4 as materializer


SCHEMA = "scale72-long-context-final-cpu-audit/v1"
SAFE_ARTIFACTS = common.SAFE_ARTIFACTS
PURPOSE = "completed-final-verification-only"


def _sources(host: Any, host_module: Any) -> None:
    common._source_origins(host, host_module)
    for module in (measurement, materializer):
        gate.require(isinstance(module.__file__, str), "final audit dependency origin missing")
        assert isinstance(module.__file__, str)
        path = Path(module.__file__).resolve()
        gate.require(path.parent == host.source_manifest.parent and host.source_files.get(path.name) == rows.sha(path),
                     "final audit dependency is outside the admitted source bundle")
    path = Path(__file__).resolve()
    gate.require(path.parent == host.source_manifest.parent and host.source_files.get(path.name) == rows.sha(path),
                 "final audit producer source differs")
    gate.require(materializer.ADMITTER_SHA256 == rows.sha(Path(measurement.__file__))
                 and measurement.FINAL_GATE_SHA256 == rows.sha(Path(gate.__file__)),
                 "final measurement source pins differ")


def _final_stage(folder: Path, expected_done_sha256: str, protocol: Mapping[str, Any],
                 protocol_sha256: str) -> tuple[dict[str, bytes], dict[Path, bytes]]:
    """Authenticate completed final metadata before any final preparation lookup."""
    done_bytes = common.read_file(folder / "DONE.json")
    gate.require(gate.sha_bytes(done_bytes) == expected_done_sha256, "external final execution DONE differs")
    gate.require(not (folder / "FAILED.json").exists(), "final execution has a conflicting failure")
    artifacts = {name: done_bytes if name == "development_done" else common.read_file(folder / filename)
                 for name, filename in common.STAGE_FILES.items()}
    done = gate._object(done_bytes, name="final execution DONE")
    reserved = gate._object(artifacts["development_reserved"], name="final execution reservation")
    identity = {"schema_version": common.EXECUTION_SCHEMA, "split": "final", "protocol_sha256": protocol_sha256,
                "attempt": rows.hash_json({"protocol": protocol_sha256, "split": "final"}),
                "machine_id_sha256": gate.MACHINE_SHA256, "executor_sha256": protocol["development_executor_sha256"]}
    gate._keys(done, set(identity) | {"status", "finished_at", "exit_code", "raw_rows", "artifact_sha256"}, "final DONE")
    gate._keys(reserved, set(identity) | {"status", "started_at"}, "final reservation")
    gate.require(all(gate.same(done[key], value) and gate.same(reserved[key], value) for key, value in identity.items())
                 and done["status"] == "complete" and reserved["status"] == "reserved"
                 and type(done["exit_code"]) is int and done["exit_code"] == 0
                 and type(done["raw_rows"]) is int and done["raw_rows"] == 28800,
                 "complete fixed final measurement is required")
    gate.require(gate.same(done["artifact_sha256"], {name: gate.sha_bytes(data) for name, data in artifacts.items()
                                                   if name != "development_done"}), "final execution artifact chain differs")
    gate.require(gate._time(reserved["started_at"]) and gate._time(done["finished_at"])
                 and protocol["frozen_at"] <= reserved["started_at"] <= done["finished_at"] <= time.time(),
                 "final execution chronology differs")
    return artifacts, {folder / common.STAGE_FILES[name]: data for name, data in artifacts.items()}


def _smoke_lock(folder: Path, host: Any, expected: Mapping[str, str]) -> tuple[str, dict[Path, bytes]]:
    """Bind the warmup identity to admitted smoke metadata without loading smoke text."""
    evidence = common._named_evidence(host, "smoke")
    gate.require(not (folder / "FAILED.json").exists(), "smoke materialization has a conflicting failure")
    snapshots = {folder / name: common.read_file(folder / name) for name in materializer.SAFE_ARTIFACTS}
    values = {path.name: gate._object(data, name=path.name) for path, data in snapshots.items()}
    done, admitted, lock = (values[name] for name in ("DONE.json", "ADMISSION.json", "case-lock.json"))
    actual = {"done_sha256": gate.sha_bytes(snapshots[folder / "DONE.json"]),
              "case_lock_sha256": gate.sha_bytes(snapshots[folder / "case-lock.json"]),
              "admission_sha256": gate.sha_bytes(snapshots[folder / "ADMISSION.json"])}
    gate.require(gate.same(actual, expected), "execution warmup materialization hash binding differs")
    gate.require(done.get("schema_version") == materializer.SCHEMA and done.get("split") == "smoke"
                 and done.get("status") == "materialized" and type(done.get("selected_cases")) is int
                 and done["selected_cases"] == 10 and done.get("input_private_cases_sha256") == evidence.named_private_cases_sha256
                 and done.get("independent_questions_and_geometry_reconstructed") is True
                 and done.get("gpu_execution_admitted") is False and gate.same(done.get("safe_artifacts_sha256"), {
                     name: gate.sha_bytes(snapshots[folder / name]) for name in materializer.SAFE_ARTIFACTS if name != "DONE.json"}),
                 "smoke materialization completion/hash chain differs")
    gate.require(admitted.get("schema_version") == materializer.SCHEMA and admitted.get("split") == "smoke"
                 and admitted.get("input_private_cases_sha256") == evidence.named_private_cases_sha256
                 and admitted.get("preparation_config_sha256") == evidence.config_sha256
                 and admitted.get("preparation_projection_sha256") == evidence.projection_sha256
                 and admitted.get("preparation_done_sha256") == evidence.preparation_done_sha256
                 and admitted.get("freshness_attestation_sha256") == evidence.freshness_attestation_sha256
                 and admitted.get("freshness_done_sha256") == evidence.freshness_done_sha256
                 and admitted.get("helper_source_sha256", {}).get("materializer") == rows.sha(Path(materializer.__file__))
                 and admitted.get("named_split_metadata_admitted_before_private_read") is True,
                 "smoke materialization was not bound to admitted preparation")
    records = lock.get("rows")
    gate.require(lock.get("schema_version") == rows.frozen.SCHEMA and lock.get("split") == "smoke"
                 and lock.get("kind") == "held-out-case-lock" and type(lock.get("base_count")) is int
                 and lock["base_count"] == 2 and gate.same(lock.get("budgets"), list(rows.BUDGETS))
                 and isinstance(records, list) and len(records) == 10
                 and lock.get("rows_sha256") == rows.hash_json(records)
                 and done.get("case_lock_content_sha256") == rows.hash_json(lock), "smoke case-lock differs")
    assert isinstance(records, list)
    for record, (budget, index) in zip(records, ((b, i) for b in rows.BUDGETS for i in range(2)), strict=True):
        gate.require(set(record) == {"budget", "base_index", "base_id_sha256", "case_id_sha256",
                                      "prepared_case_id_sha256", "prepared_case_sha256", "selected_question_sha256"}
                     and type(record["budget"]) is int and record["budget"] == budget
                     and type(record["base_index"]) is int and record["base_index"] == index
                     and all(rows.is_sha256(record[key]) for key in record if key not in {"budget", "base_index"})
                     and record["case_id_sha256"] == record["prepared_case_id_sha256"], "smoke lock product differs")
    return records[0]["case_id_sha256"], snapshots


def _execution(folder: Path, artifacts: Mapping[str, bytes], *, host: Any, host_module: Any,
               proofs: Mapping[str, Mapping[str, Any]], smoke_materialization: Path,
               eos_ids: list[int]) -> dict[Path, bytes]:
    execution = gate._object(artifacts["development_execution"], name="final execution")
    gate.require(set(execution) == {"schema_version", "split", "measured_rows", "warmup_rows", "warmup_plan",
                     "warmup_materialization", "quality_threshold_applied", "independent_cpu_audit_pending", "artifacts_sha256"}
                 and gate.same({key: value for key, value in execution.items()
                                if key not in {"warmup_materialization", "artifacts_sha256"}}, {
                    "schema_version": common.EXECUTION_SCHEMA, "split": "final", "measured_rows": 28800,
                    "warmup_rows": 18, "warmup_plan": common.WARMUP_PLAN, "quality_threshold_applied": False,
                    "independent_cpu_audit_pending": True}), "final execution policy/counts differ")
    snapshots = {folder / name: common.read_file(folder / name) for name in common.EXECUTION_FILES}
    gate.require(gate.same(execution["artifacts_sha256"], {path.name: gate.sha_bytes(data) for path, data in snapshots.items()}),
                 "complete final execution safe-artifact chain differs")
    warm_sha, smoke_snapshots = _smoke_lock(smoke_materialization, host, execution["warmup_materialization"])
    geometry = gate._object(smoke_snapshots[smoke_materialization / "geometry.json"], name="smoke geometry")
    records = geometry.get("records")
    gate.require(geometry.get("schema_version") == materializer.SCHEMA and geometry.get("split") == "smoke"
                 and isinstance(records, list) and len(records) == 10, "smoke warmup geometry differs")
    assert isinstance(records, list)
    for item, (budget, index) in zip(records, ((b, i) for b in rows.BUDGETS for i in range(2)), strict=True):
        gate.require(set(item) == {"budget", "base_index"} | audit.GEOMETRY_KEYS
                     and type(item["budget"]) is int and item["budget"] == budget
                     and type(item["base_index"]) is int and item["base_index"] == index
                     and all(type(item[key]) is int and 0 < item[key] <= (131072 if "source" in key else 65536)
                             for key in audit.GEOMETRY_KEYS), "smoke warmup geometry product differs")
    warm_geometry = {key: records[0][key] for key in audit.GEOMETRY_KEYS}
    warmups = [gate._object(line, name="final warmup") for line in snapshots[folder / "warmup.jsonl"].splitlines()]
    gate.require(len(warmups) == 18, "eighteen final warmups required")
    for item, (name, arm) in zip(warmups, ((n, a) for n in rows.CHECKPOINT_CONFIGURATIONS
                                         for a in common.WARMUP_PLAN["arms"]), strict=True):
        gate.require(set(item) == {"schema_version", "configuration", "plan", "case_id_sha256", "adapter_output"}
                     and item["schema_version"] == common.EXECUTION_SCHEMA and item["configuration"] == name
                     and gate.same(item["plan"], common.WARMUP_PLAN) and item["case_id_sha256"] == warm_sha,
                     "final warmup identity/order differs")
        common._warmup_output(item["adapter_output"], arm=arm, case_sha256=warm_sha, geometry=warm_geometry, eos_ids=eos_ids)
    transitions = [gate._object(line, name="final configuration transition")
                   for line in snapshots[folder / "configuration-transitions.jsonl"].splitlines()]
    gate.require(len(transitions) == 12, "six final before/after configuration pairs required")
    static_reference = leases_reference = counters_before = None
    for index, item in enumerate(transitions):
        name, phase = rows.CHECKPOINT_CONFIGURATIONS[index // 2], "after" if index % 2 else "before"
        field = "mapper_state_sha256" if phase == "after" else "proof"
        gate.require(set(item) == {"configuration", "phase", field, "runtime", "host_runtime_proof"}
                     and item["configuration"] == name and item["phase"] == phase
                     and gate.same(item[field], proofs[name]["mapper_state_sha256"] if phase == "after" else proofs[name]),
                     "final configuration reset/state differs")
        common._runtime(item["runtime"], host, host_module, eos_ids)
        common._host_runtime(item["host_runtime_proof"], item["runtime"], host_module)
        static = {key: value for key, value in item["runtime"].items()
                  if key not in {"attention_counters", "detached_cache_vjp_counters"}}
        leases, counters = item["host_runtime_proof"]["leases"], item["runtime"]["attention_counters"]
        if static_reference is None:
            static_reference, leases_reference = static, leases
        gate.require(gate.same(static, static_reference) and gate.same(leases, leases_reference),
                     "final runtime identity/leases changed")
        if counters_before is not None:
            gate.require(all(counters[key] >= counters_before[key] for key in counters)
                         and (phase != "after" or counters["wrapper_calls"] > counters_before["wrapper_calls"]),
                         "final inference counters differ")
        counters_before = counters
    return {**snapshots, **smoke_snapshots}


def _final_metadata(host: Any) -> original.PreparationEvidence:
    """Called only after completed final DONE and development gate validation."""
    kwargs = dict(host.preparation_kwargs)
    kwargs["selection"] = kwargs.pop("selection_path")
    evidence = measurement._admit_preparation_split(split="final", **kwargs)
    gate.require(gate.same(evidence.config, host.preparation_evidence["config"]), "final preparation binding differs")
    return original.PreparationEvidence(**{field.name: getattr(evidence, field.name)
                                          for field in fields(original.PreparationEvidence)})


def _load_final_content(evidence: original.PreparationEvidence, *,
                        tokenizer_loader: Callable[[Mapping[str, Any]], tuple[Any, Any]]) -> original.AdmittedEvaluationCases:
    """Verification-only reconstruction; never call or alter measurement markers."""
    gate.require(evidence.split == "final", "final verification evidence required")
    private_rows = original._load_preparation_cases(evidence.named_private_cases_path,
                                                   expected_sha256=evidence.named_private_cases_sha256)
    source, target = tokenizer_loader(evidence.config)
    helper = original._question_module(evidence)
    grouped: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for row in private_rows:
        gate.require(row.get("total_token_budget") in original.BUDGETS and isinstance(row.get("base_id"), str)
                     and row.get("context_name") in original.CONTEXTS, "final prepared grouping differs")
        contexts = grouped.setdefault((int(row["total_token_budget"]), str(row["base_id"])), {})
        gate.require(row["context_name"] not in contexts, "final prepared context repeats")
        contexts[row["context_name"]] = row
    geometry: dict[tuple[int, int], Mapping[str, int]] = {}
    for (budget, _base), contexts in grouped.items():
        gate.require(set(contexts) == original.CONTEXTS, "final prepared base lacks four contexts")
        case = contexts["original"]
        questions = original._regenerated_questions(case, helper=helper, target=target)
        matches = [item for item in questions if all(item[key] == case.get(key)
                                                    for key in ("suffix", "empty", "answer", "wrong_answer"))]
        gate.require(len(matches) == 1, "final generator-selected question differs")
        question = matches[0]
        lengths = original._geometry(case, source=source, target=target, question=question)
        gate.require(type(case.get("base_index")) is int and type(case.get("max_new_tokens")) is int
                     and case["max_new_tokens"] == 8
                     and question["target_total_tokens"] == lengths["target_prefix_tokens"] + lengths["suffix_tokens"] + 8
                     and case.get("target_prefix_tokens", 0) + case.get("max_question_suffix_tokens", -1)
                     + 8 + case.get("unused_budget_tokens", -1) == budget, "final token-budget geometry differs")
        key = (budget, case["base_index"])
        gate.require(key not in geometry, "final geometry identity repeats")
        geometry[key] = lengths
    cases = common.materializer.selection.materialize_split(private_rows, split="final")
    projection = common.materializer.selection.hash_projection(split="final", materialized=cases)
    gate.require(set(geometry) == {(budget, index) for budget in rows.BUDGETS for index in range(64)},
                 "complete final 64-base geometry required")
    return original.AdmittedEvaluationCases("final", cases, projection, geometry, evidence)


def _attempt(
    host: Any, materialization: Path, gate_result: Mapping[str, Any], evidence: original.PreparationEvidence,
) -> tuple[dict[str, str], dict[Path, bytes]]:
    """Validate, but never consume or rewrite, the original measurement receipts."""
    directory = host.root / measurement.FINAL_ATTEMPT_NAME
    gate.require(not (directory / "FAILED.json").exists(), "canonical final measurement attempt failed")
    snapshots = {directory / name: common.read_file(directory / name) for name in measurement.FINAL_SAFE_ARTIFACTS}
    for name in measurement.FINAL_SAFE_ARTIFACTS:
        copy_path = materialization / "final-attempt" / name
        snapshots[copy_path] = common.read_file(copy_path)
        gate.require(snapshots[copy_path] == snapshots[directory / name], "copied measurement receipts differ")
    values = {name: gate._object(snapshots[directory / name], name=name) for name in measurement.FINAL_SAFE_ARTIFACTS}
    gate.require(gate.same(values["FINAL-ADMITTED.json"], gate_result), "measured final gate differs from fresh development replay")
    hashes = {name: gate.sha_bytes(snapshots[directory / name]) for name in measurement.FINAL_SAFE_ARTIFACTS}
    wrapper = values["WRAPPER-ADMISSION.json"]
    gate.require(set(wrapper) == {"schema_version", "campaign_root", "preparation_directory", "protocol_sha256",
        "machine_id_sha256", "host_admission_sha256", "lease_admission_sha256", "source_manifest_sha256", "source_sha256", "created_at"}
        and wrapper["schema_version"] == measurement.FINAL_WRAPPER_SCHEMA and wrapper["campaign_root"] == str(host.root)
        and wrapper["preparation_directory"] == str(host.preparation_kwargs["preparation"])
        and wrapper["protocol_sha256"] == gate_result["protocol_sha256"]
        and wrapper["machine_id_sha256"] == gate.MACHINE_SHA256
        and wrapper["source_manifest_sha256"] == host.source_manifest_sha256
        and all(rows.is_sha256(wrapper[key]) for key in ("host_admission_sha256", "lease_admission_sha256")),
        "measured final wrapper admission differs")
    expected_sources = {"gate": rows.sha(Path(gate.__file__)), "admitter": rows.sha(Path(measurement.__file__)),
        "materializer": rows.sha(Path(materializer.__file__)), "executor": host.source_files["execute_evaluation_stage_v2.py"],
        "wrapper": host.source_files["run_final_evaluation_v2.py"]}
    gate.require(gate.same(wrapper["source_sha256"], expected_sources), "measured final wrapper source binding differs")
    reserved = values["RESERVED.json"]
    expected_reserved = {"schema_version": measurement.SCHEMA, "status": "reserved", "purpose": "final-measurement",
        "created_at": reserved.get("created_at"), "protocol_sha256": gate_result["protocol_sha256"],
        "final_gate_sha256": hashes["FINAL-ADMITTED.json"], "wrapper_admission_sha256": hashes["WRAPPER-ADMISSION.json"],
        "admitter_sha256": rows.sha(Path(measurement.__file__)), "private_measurement_read_started": False}
    binding = {"final_gate_sha256": hashes["FINAL-ADMITTED.json"], "final_reservation_sha256": hashes["RESERVED.json"]}
    metadata = {"schema_version": measurement.SCHEMA, "split": "final",
        "preparation_config_sha256": evidence.config_sha256, "preparation_projection_sha256": evidence.projection_sha256,
        "preparation_done_sha256": evidence.preparation_done_sha256,
        "freshness_attestation_sha256": evidence.freshness_attestation_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256, "input_private_cases_sha256": evidence.named_private_cases_sha256,
        **binding}
    gate.require(gate.same(reserved, expected_reserved) and gate.same(values["METADATA-ADMITTED.json"], metadata),
                 "final measurement reservation/metadata chain differs")
    read_reserved, read_done = values["MEASUREMENT-READ-RESERVED.json"], values["MEASUREMENT-READ-DONE.json"]
    gate.require(gate.same(read_reserved, {"schema_version": measurement.SCHEMA, "purpose": "final-measurement",
        "status": "reserved", "started_at": read_reserved.get("started_at"),
        "metadata_admission_sha256": hashes["METADATA-ADMITTED.json"], "final_gate_sha256": binding["final_gate_sha256"],
        "input_private_cases_sha256": evidence.named_private_cases_sha256})
        and gate.same(read_done, {"schema_version": measurement.SCHEMA, "purpose": "final-measurement", "status": "complete",
            "finished_at": read_done.get("finished_at"), "read_reservation_sha256": hashes["MEASUREMENT-READ-RESERVED.json"],
            "input_private_cases_sha256": evidence.named_private_cases_sha256, "selected_cases": 320,
            "safe_projection_sha256": read_done.get("safe_projection_sha256"), "independent_final_cpu_audit_still_required": True})
        and rows.is_sha256(read_done["safe_projection_sha256"]), "final measurement-read completion differs")
    times = [wrapper["created_at"], reserved["created_at"], read_reserved["started_at"], read_done["finished_at"]]
    gate.require(all(gate._time(value) for value in times) and times == sorted(times) and times[-1] <= time.time(),
                 "final measurement-read chronology differs")
    return binding, snapshots


def _materialization(folder: Path, loaded: original.AdmittedEvaluationCases, binding: Mapping[str, str],
                     attempt_snapshots: Mapping[Path, bytes]) -> tuple[dict[str, str], dict[Path, bytes]]:
    snapshots = {folder / name: common.read_file(folder / name) for name in materializer.SAFE_ARTIFACTS}
    values = {path.name: gate._object(data, name=path.name) for path, data in snapshots.items()}
    evidence = loaded.evidence
    reserved, admitted, done = (values[name] for name in ("RESERVED.json", "ADMISSION.json", "DONE.json"))
    expected_reserved = {"schema_version": materializer.SCHEMA, "split": "final", "created": reserved.get("created"),
        "input_private_cases_sha256": evidence.named_private_cases_sha256, "preparation_done_sha256": evidence.preparation_done_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256, "private_file_read_started": False,
        "model_or_gpu_admission_claimed": False, **binding}
    expected_admitted = {"schema_version": materializer.SCHEMA, "split": "final",
        "preparation_config_sha256": evidence.config_sha256, "preparation_projection_sha256": evidence.projection_sha256,
        "preparation_done_sha256": evidence.preparation_done_sha256, "freshness_attestation_sha256": evidence.freshness_attestation_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256, "input_private_cases_sha256": evidence.named_private_cases_sha256,
        "named_split_metadata_admitted_before_private_read": True, "evaluation_policy_sha256": rows.POLICY_SHA256,
        "helper_source_sha256": {"admitter": rows.sha(Path(measurement.__file__)), "materializer": rows.sha(Path(materializer.__file__)),
            "case_selection": rows.sha(Path(materializer.selection.__file__)), "row_contract": rows.sha(Path(rows.__file__)),
            "frozen_schedule": rows.sha(Path(rows.frozen.__file__))},
        "private_read_call_started": admitted.get("private_read_call_started"), "gpu_execution_admitted": False, **binding}
    gate.require(gate.same(reserved, expected_reserved) and gate.same(admitted, expected_admitted),
                 "final materialization admission differs")
    geometry = {"schema_version": materializer.SCHEMA, "split": "final", "records": [
        {"budget": budget, "base_index": index, **dict(value)} for (budget, index), value in sorted(loaded.geometry.items())]}
    lock = rows.held_out_lock_payload(split="final", cases_by_budget=loaded.cases_by_budget)
    gate.require(gate.same(values["projection.json"], loaded.safe_projection) and gate.same(values["geometry.json"], geometry)
                 and gate.same(values["case-lock.json"], lock), "independently reconstructed final materialization differs")
    selected_digest = hashlib.sha256()
    for budget in rows.BUDGETS:
        for case in loaded.cases_by_budget[budget]:
            selected_digest.update(common.encoded(case))
    private_sha = selected_digest.hexdigest()
    safe_hashes = {name: gate.sha_bytes(snapshots[folder / name]) for name in materializer.SAFE_ARTIFACTS if name != "DONE.json"}
    safe_hashes.update({f"final-attempt/{name}": gate.sha_bytes(attempt_snapshots[folder / "final-attempt" / name])
                       for name in measurement.FINAL_SAFE_ARTIFACTS})
    expected_done = {"schema_version": materializer.SCHEMA, "status": "materialized", "split": "final", "completed": done.get("completed"),
        "input_private_cases_sha256": evidence.named_private_cases_sha256, "selected_private_cases_sha256": private_sha,
        "private_artifacts_sha256": {"private/selected-cases.jsonl": private_sha}, "safe_artifacts_sha256": safe_hashes,
        "selected_cases": 320, "case_lock_content_sha256": rows.hash_json(lock),
        "independent_questions_and_geometry_reconstructed": True, "gpu_execution_admitted": False, **binding}
    gate.require(gate.same(done, expected_done), "final materialization terminal differs")
    read_done = gate._object(attempt_snapshots[folder / "final-attempt/MEASUREMENT-READ-DONE.json"], name="measurement read DONE")
    gate.require(read_done["safe_projection_sha256"] == rows.hash_json(loaded.safe_projection),
                 "final measurement projection differs from independent reread")
    times = [reserved["created"], admitted["private_read_call_started"], read_done["finished_at"], done["completed"]]
    gate.require(all(gate._time(value) for value in times) and times == sorted(times), "final materialization chronology differs")
    return {"case_lock_sha256": rows.hash_json(lock), "evaluation_case_projection_sha256": safe_hashes["projection.json"],
        "evaluation_case_materialization_done_sha256": gate.sha_bytes(snapshots[folder / "DONE.json"]),
        "selected_private_cases_sha256": private_sha, "evaluation_admission_sha256": safe_hashes["ADMISSION.json"]}, snapshots


def run(*, root: Path, output: Path, source_manifest: Path, expected_source_manifest_sha256: str,
        expected_training_terminal_sha256: Mapping[str, str], protocol_path: Path,
        development: Path, development_cpu: Path, development_pins: gate.FinalGatePins,
        final_stage: Path, expected_final_done_sha256: str, final_materialization: Path,
        smoke_materialization: Path) -> dict[str, Any]:
    gate.require(all(rows.is_sha256(value) for value in (expected_source_manifest_sha256, expected_final_done_sha256,
        development_pins.protocol_sha256, development_pins.development_done_sha256, development_pins.cpu_audit_done_sha256))
        and set(expected_training_terminal_sha256) == common.TRAINING_TERMINAL_KEYS
        and all(rows.is_sha256(value) for value in expected_training_terminal_sha256.values()),
        "all external final/development/source/training pins are required before final access")
    common.cpu_guard()
    import evaluation_host_admission_v2 as host_module
    host = host_module.admit_host(root=root, source_manifest=source_manifest,
        expected_source_manifest_sha256=expected_source_manifest_sha256,
        expected_training_terminal_sha256=expected_training_terminal_sha256, require_gpu_leases=False)
    _sources(host, host_module)
    for path in (output, protocol_path, development, development_cpu, final_stage, final_materialization, smoke_materialization):
        gate.require(path.is_absolute() and path.resolve() == path and path.is_relative_to(root) and path != root,
                     "canonical final audit artifact path required")
    gate.require(output.parent.is_dir() and not output.exists(), "new immutable final CPU audit output required")
    proofs = host_module.expected_configuration_proofs(host)
    fixed = host_module.fixed_provenance(host, proofs)
    protocol_bytes = common.read_file(protocol_path)
    assert isinstance(development_pins.protocol_sha256, str)
    protocol = common._protocol(protocol_bytes, host=host, fixed=fixed, expected_sha256=development_pins.protocol_sha256)
    final_artifacts, snapshots = _final_stage(final_stage, expected_final_done_sha256, protocol, development_pins.protocol_sha256)
    tokenizer_files, generation_path = common._tokenizer_files(host, protocol)
    generation_bytes = common.read_file(generation_path)
    dev_evidence = common._named_evidence(host)
    tokenizers: list[Any] = []
    def load_tokenizers(config: Mapping[str, Any]) -> tuple[Any, Any]:
        pair = host.tokenizer_loader(config)
        tokenizers[:] = pair
        return pair
    dev_cases = original.load_admitted_split(dev_evidence, tokenizer_loader=load_tokenizers)
    replay = gate.DevelopmentReplayInputs(dev_cases.cases_by_budget, dev_cases.geometry, tokenizers[1], tokenizer_files)
    bundle = {"protocol": protocol_bytes, "generation_config": generation_bytes,
        **{name: common.read_file(development / filename) for name, filename in common.STAGE_FILES.items()},
        **{name: common.read_file(development_cpu / filename) for name, filename in {
            "cpu_audit_reserved": "RESERVED.json", "cpu_audit_done": "DONE.json", "cpu_audit_report": "report.json"}.items()}}
    gate.require(not (development / "FAILED.json").exists() and not (development_cpu / "FAILED.json").exists(),
                 "development gate has conflicting failures")
    gate_result = gate.verify_final_admission(artifacts=bundle, pins=development_pins, replay_inputs=replay)
    gate.require(gate.same(gate_result["fixed_configuration_provenance"], fixed), "final fixed configuration lineage differs")
    execution_snapshots = _execution(final_stage, final_artifacts, host=host, host_module=host_module, proofs=proofs,
        smoke_materialization=smoke_materialization, eos_ids=list(audit.generation_eos_ids(
            generation_bytes, expected_sha256=tokenizer_files["generation_config.json"])))
    provenance = gate._object(final_artifacts["development_provenance"], name="final provenance")
    gate.require(set(provenance) == {"schema_version", "split", "protocol_sha256", "configuration_provenance"}
                 and provenance["schema_version"] == common.EXECUTION_SCHEMA and provenance["split"] == "final"
                 and provenance["protocol_sha256"] == development_pins.protocol_sha256
                 and gate.same(gate.fixed_configuration_provenance(provenance["configuration_provenance"]), fixed),
                 "final measurement fixed provenance differs")
    terminal = {"schema_version": SCHEMA, "purpose": PURPOSE, "split": "final",
        "protocol_sha256": development_pins.protocol_sha256, "final_execution_done_sha256": expected_final_done_sha256,
        "development_done_sha256": development_pins.development_done_sha256,
        "development_cpu_audit_done_sha256": development_pins.cpu_audit_done_sha256,
        "source_manifest_sha256": expected_source_manifest_sha256, "producer_sha256": rows.sha(Path(__file__)),
        "auditor_sha256": rows.sha(Path(audit.__file__)), "machine_id_sha256": gate.MACHINE_SHA256,
        "cpu_only": True, "cuda_initialized": False, "quality_threshold_applied": False,
        "measurement_markers_modified": False}
    output.mkdir(mode=0o700)
    try:
        reserved_bytes = common.write_new(output / "RESERVED.json", {**terminal, "status": "reserved", "started_at": time.time()})
        # Only here, after all external gates and completed execution above, is
        # the original final input path derived, hashed, or opened.
        evidence = _final_metadata(host)
        gate.require(not (final_materialization / "FAILED.json").exists(), "final materialization failed")
        binding, attempt_snapshots = _attempt(host, final_materialization, gate_result, evidence)
        wrapper = gate._object(attempt_snapshots[host.root / measurement.FINAL_ATTEMPT_NAME / "WRAPPER-ADMISSION.json"],
                               name="measured wrapper admission")
        cpu_done = gate._object(bundle["cpu_audit_done"], name="development CPU DONE")
        gate.require(cpu_done["finished_at"] <= wrapper["created_at"],
                     "final measurement admission preceded completed development audit")
        loaded = _load_final_content(evidence, tokenizer_loader=load_tokenizers)
        specific, materialized_snapshots = _materialization(final_materialization, loaded, binding, attempt_snapshots)
        configurations = {name: {**proof, **specific} for name, proof in fixed.items()}
        gate.require(gate.same(provenance["configuration_provenance"], configurations), "final full provenance differs")
        stage_reserved = gate._object(final_artifacts["development_reserved"], name="final reservation")
        materialized_done = gate._object(materialized_snapshots[final_materialization / "DONE.json"], name="final materialization DONE")
        gate.require(materialized_done["completed"] <= stage_reserved["started_at"], "final measured before materialization completed")
        lines = final_artifacts["development_rows"].splitlines()
        gate.require(len(lines) == 28800 and all(lines), "complete 28,800 final rows required")
        report = audit.audit_rows([gate._object(line, name="final raw row") for line in lines], loaded.cases_by_budget,
            tokenizers[1], split="final", generation_config_bytes=generation_bytes,
            expected_generation_config_sha256=tokenizer_files["generation_config.json"], case_geometry=loaded.geometry,
            expected_configuration_provenance=configurations, expected_receiver_placement=protocol["receiver_placement"])
        summary = {"schema_version": common.EXECUTION_SCHEMA, "split": "final",
                   **{key: report[key] for key in gate.SUMMARY_FIELDS}}
        gate.require(gate.same(gate._object(final_artifacts["development_summary"], name="final summary"), summary)
                     and gate.same(gate._object(execution_snapshots[final_stage / "local-row-audit.json"], name="local final audit"), report),
                     "independent final report differs from recorded results")
        snapshots.update({protocol_path: protocol_bytes, generation_path: generation_bytes,
            **{development / filename: bundle[name] for name, filename in common.STAGE_FILES.items()},
            **{development_cpu / filename: bundle[name] for name, filename in {
                "cpu_audit_reserved": "RESERVED.json", "cpu_audit_done": "DONE.json", "cpu_audit_report": "report.json"}.items()},
            **execution_snapshots, **attempt_snapshots, **materialized_snapshots})
        gate.require(all(common.read_file(path) == value for path, value in snapshots.items()), "final audit input changed")
        gate.require(all(not (folder / "FAILED.json").exists() for folder in (
            final_stage, development, development_cpu, final_materialization, smoke_materialization,
            host.root / measurement.FINAL_ATTEMPT_NAME)), "final audit acquired a conflicting failure")
        gate.require(rows.sha(evidence.named_private_cases_path) == evidence.named_private_cases_sha256
                     and gate.same(common._evidence_identity(_final_metadata(host)), common._evidence_identity(evidence)),
                     "final original preparation changed during verification")
        gate.require(gate.same(host_module.expected_configuration_proofs(host), proofs), "final checkpoint proof changed")
        common._tokenizer_files(host, protocol)
        host_module.verify_source_bundle(source_manifest, expected_source_manifest_sha256)
        _sources(host, host_module)
        gate.require(host_module.training.sha(Path("/etc/machine-id")) == gate.MACHINE_SHA256, "audit host identity changed")
        common.cpu_guard()
        report_bytes = common.write_new(output / "report.json", report)
        done = {**terminal, "status": "complete", "finished_at": time.time(), "exit_code": 0,
            "raw_rows": 28800, "logical_cases": 1920, "shared_bases": 64,
            "artifact_sha256": {"reservation": gate.sha_bytes(reserved_bytes), "report": gate.sha_bytes(report_bytes),
                "final_done": expected_final_done_sha256, "final_rows": gate.sha_bytes(final_artifacts["development_rows"]),
                "final_provenance": gate.sha_bytes(final_artifacts["development_provenance"]),
                "final_execution": gate.sha_bytes(final_artifacts["development_execution"]),
                "final_materialization_done": specific["evaluation_case_materialization_done_sha256"],
                "generation_config": gate.sha_bytes(generation_bytes)},
            "independent_final_reconstruction": {"cases_sha256": rows.hash_json(loaded.cases_by_budget),
                "projection_sha256": rows.hash_json(loaded.safe_projection),
                "geometry_sha256": audit.validate_case_geometry({(b, i): case for b, cases in loaded.cases_by_budget.items()
                                                                  for i, case in enumerate(cases)}, loaded.geometry)},
            "final_data_read_for_verification_only": True}
        common.write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        common.write_new(output / "FAILED.json", {**terminal, "status": "failed", "failed_at": time.time(),
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "all_partial_artifacts_preserved": True})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "source-manifest", "protocol", "development", "development-cpu",
                 "final-stage", "final-materialization", "smoke-materialization"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-manifest", "protocol", "development-done", "development-cpu-done", "final-done",
                 "training-controller-done", "training-supervisor-done", "training-launch-receipt"):
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args()
    try:
        result = run(root=args.root, output=args.output, source_manifest=args.source_manifest,
            expected_source_manifest_sha256=args.expected_source_manifest_sha256,
            expected_training_terminal_sha256={"controller_done": args.expected_training_controller_done_sha256,
                "supervisor_done": args.expected_training_supervisor_done_sha256,
                "training_launch_receipt": args.expected_training_launch_receipt_sha256},
            protocol_path=args.protocol, development=args.development, development_cpu=args.development_cpu,
            development_pins=gate.FinalGatePins(args.expected_protocol_sha256, args.expected_development_done_sha256,
                                               args.expected_development_cpu_done_sha256),
            final_stage=args.final_stage, expected_final_done_sha256=args.expected_final_done_sha256,
            final_materialization=args.final_materialization, smoke_materialization=args.smoke_materialization)
    except Exception as error:
        print(common.encoded({"status": "failed", "error_type": type(error).__name__,
                              "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()}).decode().strip())
        raise SystemExit(1) from None
    print(common.encoded({"status": result["status"], "done_sha256": rows.sha(args.output / "DONE.json")}).decode().strip())


if __name__ == "__main__":
    main()
