#!/usr/bin/env python3
"""Independent development reconstruction inside the measured GPU worker.

The externally pinned training/source/protocol/development chain is admitted
before the named development split is loaded. Cases are reconstructed from the
original preparation, never from the executor's materialized private file or
rows. Only aggregate audit and hash receipts are written. This producer does
not issue final admission; its completed DONE digest must be verified by a
separate admitting caller before the final gate can replay the evidence.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import time
from typing import Any, Mapping

import torch

import admit_evaluation_cases_v3 as admission
import audit_evaluation_v4 as audit
import evaluation_rows_v3 as rows
import final_evaluation_gate_v2 as gate
import materialize_admitted_evaluation_v5 as materializer


SCHEMA = gate.VERIFICATION_SCHEMA
SAFE_ARTIFACTS = ("RESERVED.json", "report.json", "DONE.json", "FAILED.json")
STAGE_FILES = {
    "development_reserved": "RESERVED.json", "development_done": "DONE.json",
    "development_provenance": "configuration-provenance.json",
    "development_rows": "rows.jsonl", "development_summary": "summary.json",
    "development_execution": "EXECUTION.json",
}
TRAINING_TERMINAL_KEYS = {"source_resolution_receipt", "supervisor_done", "training_launch_receipt"}
EXECUTION_SCHEMA = "scale72-long-context-sequential-execution/v1"
EXECUTION_FILES = {"RESERVED.json", "configuration-provenance.json", "configuration-transitions.jsonl",
                   "warmup.jsonl", "rows.jsonl", "summary.json", "local-row-audit.json"}
WARMUP_PLAN = {"split": "smoke", "budget": 8192, "base_index": 0,
               "arms": ["native", "dense", "sparse"], "per_configuration": True,
               "included_in_measured_rows": False, "case_state_reused": False}


def encoded(value: Any) -> bytes:
    return gate.canonical_bytes(value) + b"\n"


def write_new(path: Path, value: Mapping[str, Any]) -> bytes:
    data = encoded(value)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)
    return data


def inprocess_guard(host: Any, host_module: Any, runtime: Any) -> dict[str, Any]:
    gate.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5,6,7"
                 and torch.cuda.is_initialized(), "verification requires the live GPU evaluation worker")
    live = host_module.runtime_guard(host, runtime)
    gate.require(gate.same(live["leases"], host.host_proof["leases"]), "verification leases changed")
    return {"worker_pid": os.getpid(), "lease_admission_sha256": rows.hash_json(live["leases"]),
            "source_manifest_sha256": host.source_manifest_sha256,
            "cuda_initialized": torch.cuda.is_initialized()}


def verify_execution_process(value: Any, host: Any) -> None:
    expected = {"worker_pid": os.getpid(), "lease_admission_sha256": rows.hash_json(host.host_proof["leases"]),
                "source_manifest_sha256": host.source_manifest_sha256, "cuda_initialized": True}
    gate.require(gate.same(value, expected), "verification must run in the actual measured GPU worker")


def verify_bound_host(host: Any, root: Path, source_manifest: Path, expected_source: str,
                      training_pins: Mapping[str, str]) -> None:
    gate.require(host.root == root and host.source_manifest == source_manifest
                 and host.source_manifest_sha256 == expected_source,
                 "in-process host/source admission differs")
    gate.require(gate.same(dict(training_pins), {
        "source_resolution_receipt": host.campaign.source_resolution_receipt_sha256,
        "supervisor_done": host.campaign.supervisor_done_sha256,
        "training_launch_receipt": host.campaign.training_launch_receipt_sha256,
    }), "verification training roots differ from original worker admission")
    paths = {"source_resolution_receipt": "mapper-training-source-resolution-v5.json",
             "supervisor_done": "mapper-training-supervisor-v5/DONE.json",
             "training_launch_receipt": "mapper-training-launch-v5.json"}
    for key, relative in paths.items():
        gate.require(gate.sha_bytes(read_file(root / relative)) == training_pins[key],
                     "externally admitted training terminal changed")


def read_file(path: Path) -> bytes:
    gate.require(path.is_absolute() and path.resolve() == path and path.is_file()
                 and not path.is_symlink(), "canonical metadata file is required")
    return path.read_bytes()


def object_file(path: Path) -> tuple[dict[str, Any], bytes]:
    data = read_file(path)
    return gate._object(data, name=path.name), data


def _source_origins(host: Any, host_module: Any) -> None:
    folder = host.source_manifest.parent
    paths = [Path(__file__), *(Path(str(module.__file__)) for module in (
        host_module, admission, audit, rows, gate, materializer, materializer.selection))]
    for supplied in paths:
        path = supplied.resolve()
        gate.require(path.parent == folder and host.source_files.get(path.name) == rows.sha(path),
                     "In-process verification dependency is outside the hash-bound source bundle")
    gate.require(host.source_manifest_sha256 == rows.sha(host.source_manifest),
                 "evaluation source manifest changed")


def _protocol(
    data: bytes, *, host: Any, fixed: Mapping[str, Mapping[str, str]],
    expected_sha256: str,
) -> dict[str, Any]:
    gate.require(gate.sha_bytes(data) == expected_sha256, "external protocol digest differs")
    value = gate._object(data, name="protocol")
    gate._keys(value, {
        "schema_version", "frozen_at", "matrix", "rules", "evaluation_policy_sha256",
        "source_sha256", "receiver_placement", "fixed_configuration_provenance",
        "target_tokenizer_files_sha256", "development_reconstruction", "development_attempt",
        "development_executor_sha256", "verification_producer_sha256",
    }, "protocol")
    gate.require(value["schema_version"] == gate.PROTOCOL_SCHEMA and gate._time(value["frozen_at"])
                 and gate.same(value["matrix"], gate.MATRIX) and gate.same(value["rules"], gate.FINAL_RULES)
                 and value["evaluation_policy_sha256"] == rows.POLICY_SHA256
                 and gate.same(value["source_sha256"], gate.source_index()),
                 "frozen protocol/source/matrix differs")
    gate.require(value["verification_producer_sha256"] == rows.sha(Path(__file__))
                 and value["development_executor_sha256"] == host.source_files.get("execute_evaluation_stage_v3.py")
                 and rows.is_sha256(value["development_executor_sha256"])
                 and rows.is_sha256(value["development_attempt"]), "protocol producer/body binding differs")
    audit.validate_expected_receiver_placement(value["receiver_placement"])
    gate.require(gate.same(value["fixed_configuration_provenance"], fixed),
                 "protocol fixed provenance differs from independently admitted training/model proofs")
    reconstruction = value["development_reconstruction"]
    gate.require(isinstance(reconstruction, dict) and set(reconstruction) == {
        "development_cases_sha256", "case_geometry_sha256", "case_lock_sha256",
        "target_tokenizer_files_sha256"} and all(rows.is_sha256(item) for item in reconstruction.values()),
        "protocol development reconstruction binding differs")
    return value


def _stage(
    artifacts: Mapping[str, bytes], protocol: Mapping[str, Any], *, protocol_sha256: str,
    expected_done_sha256: str,
) -> dict[str, Any]:
    gate.require(gate.sha_bytes(artifacts["development_done"]) == expected_done_sha256,
                 "external development DONE digest differs")
    done = gate._object(artifacts["development_done"], name="development DONE")
    reserved = gate._object(artifacts["development_reserved"], name="development reservation")
    common = {
        "schema_version": gate.DEVELOPMENT_SCHEMA, "split": "development",
        "protocol_sha256": protocol_sha256, "attempt": protocol["development_attempt"],
        "machine_id_sha256": gate.MACHINE_SHA256,
        "executor_sha256": protocol["development_executor_sha256"],
    }
    gate._keys(done, set(common) | {"status", "finished_at", "exit_code", "raw_rows", "artifact_sha256"},
               "development DONE")
    gate._keys(reserved, set(common) | {"status", "started_at"}, "development reservation")
    gate.require(all(gate.same(done[key], value) and gate.same(reserved[key], value)
                     for key, value in common.items()) and done["status"] == "complete"
                 and reserved["status"] == "reserved" and type(done["exit_code"]) is int
                 and done["exit_code"] == 0 and type(done["raw_rows"]) is int and done["raw_rows"] == 28800,
                 "development terminal identity/completion differs")
    gate.require(gate.same(done["artifact_sha256"], {
        name: gate.sha_bytes(data) for name, data in artifacts.items() if name != "development_done"}),
        "development artifact hash chain differs")
    gate.require(gate._time(reserved["started_at"]) and gate._time(done["finished_at"])
                 and protocol["frozen_at"] <= reserved["started_at"] <= done["finished_at"] <= time.time(),
                 "development chronology differs")
    return done


def _tokenizer_files(host: Any, protocol: Mapping[str, Any]) -> tuple[dict[str, str], Path]:
    config = host.preparation_evidence["config"]
    folder = Path(config["target"])
    declared = config["tokenizer_bindings"]["target"]["files_sha256"]
    inventory = host.public_inventory["target"]["files_sha256"]
    expected = protocol["target_tokenizer_files_sha256"]
    gate.require(isinstance(expected, dict) and set(expected) == gate.TOKENIZER_FILES
                 and all(rows.is_sha256(value) for value in expected.values()),
                 "protocol target tokenizer inventory differs")
    for name, digest in expected.items():
        gate.require(declared.get(name) == digest and inventory.get(name) == digest
                     and rows.sha(folder / name) == digest, "admitted public tokenizer bytes differ")
    return dict(expected), folder / "generation_config.json"


def _named_evidence(host: Any, split: str = "development") -> admission.PreparationEvidence:
    gate.require(split in {"development", "smoke"}, "only development and smoke metadata are admitted")
    kwargs = dict(host.preparation_kwargs)
    kwargs["selection"] = kwargs.pop("selection_path")
    evidence = admission.admit_named_split(split=split, **kwargs)
    gate.require(gate.same(evidence.config, host.preparation_evidence["config"]),
                 "named development preparation differs from complete training admission")
    return evidence


def _evidence_identity(evidence: admission.PreparationEvidence) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(evidence).items()}


def _materialization(
    folder: Path, loaded: admission.AdmittedEvaluationCases,
) -> tuple[dict[str, str], dict[Path, bytes]]:
    """Reconstruct all five split bindings without opening materialized private files."""
    snapshots = {folder / name: read_file(folder / name) for name in materializer.SAFE_ARTIFACTS}
    values = {path.name: gate._object(data, name=path.name) for path, data in snapshots.items()}
    done, reserved, admitted = (values[name] for name in ("DONE.json", "RESERVED.json", "ADMISSION.json"))
    evidence = loaded.evidence
    expected_reserved = {
        "schema_version": materializer.SCHEMA, "split": "development", "created": reserved.get("created"),
        "input_private_cases_sha256": evidence.named_private_cases_sha256,
        "preparation_done_sha256": evidence.preparation_done_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256,
        "private_file_read_started": False, "model_or_gpu_admission_claimed": False,
    }
    expected_admitted = {
        "schema_version": materializer.SCHEMA, "split": "development",
        "preparation_config_sha256": evidence.config_sha256,
        "preparation_projection_sha256": evidence.projection_sha256,
        "preparation_done_sha256": evidence.preparation_done_sha256,
        "freshness_attestation_sha256": evidence.freshness_attestation_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256,
        "input_private_cases_sha256": evidence.named_private_cases_sha256,
        "named_split_metadata_admitted_before_private_read": True,
        "evaluation_policy_sha256": rows.POLICY_SHA256,
        "helper_source_sha256": {
            "admitter": rows.sha(Path(admission.__file__)), "materializer": rows.sha(Path(materializer.__file__)),
            "case_selection": rows.sha(Path(materializer.selection.__file__)),
            "row_contract": rows.sha(Path(rows.__file__)), "frozen_schedule": rows.sha(Path(rows.frozen.__file__)),
        },
        "private_read_call_started": admitted.get("private_read_call_started"), "gpu_execution_admitted": False,
    }
    gate.require(gate.same(reserved, expected_reserved) and gate.same(admitted, expected_admitted),
                 "materialization admission/reservation differs from independent preparation")
    geometry = {
        "schema_version": materializer.SCHEMA, "split": "development",
        "records": [{"budget": budget, "base_index": index, **dict(value)}
                    for (budget, index), value in sorted(loaded.geometry.items())],
    }
    lock = rows.held_out_lock_payload(split="development", cases_by_budget=loaded.cases_by_budget)
    gate.require(gate.same(values["projection.json"], loaded.safe_projection)
                 and gate.same(values["geometry.json"], geometry)
                 and gate.same(values["case-lock.json"], lock),
                 "materialized projection/geometry/lock differs from independent reconstruction")
    # Match the immutable producer's exact JSONL serialization in memory. No
    # materialized private file is opened, copied, or used as a reconstruction.
    selected_digest = hashlib.sha256()
    for budget in rows.BUDGETS:
        for case in loaded.cases_by_budget[budget]:
            selected_digest.update(encoded(case))
    selected_sha = selected_digest.hexdigest()
    safe_hashes = {name: gate.sha_bytes(snapshots[folder / name])
                   for name in materializer.SAFE_ARTIFACTS if name != "DONE.json"}
    expected_done = {
        "schema_version": materializer.SCHEMA, "status": "materialized", "split": "development",
        "completed": done.get("completed"), "input_private_cases_sha256": evidence.named_private_cases_sha256,
        "selected_private_cases_sha256": selected_sha,
        "private_artifacts_sha256": {"private/selected-cases.jsonl": selected_sha},
        "safe_artifacts_sha256": safe_hashes, "selected_cases": 320,
        "case_lock_content_sha256": rows.hash_json(lock),
        "independent_questions_and_geometry_reconstructed": True, "gpu_execution_admitted": False,
    }
    gate.require(gate.same(done, expected_done), "materialization terminal/hash chain differs")
    times = (reserved["created"], admitted["private_read_call_started"], done["completed"])
    gate.require(all(gate._time(value) for value in times) and times[0] <= times[1] <= times[2] <= time.time(),
                 "materialization chronology differs")
    return {
        "case_lock_sha256": rows.hash_json(lock), "evaluation_case_projection_sha256": safe_hashes["projection.json"],
        "evaluation_case_materialization_done_sha256": gate.sha_bytes(snapshots[folder / "DONE.json"]),
        "selected_private_cases_sha256": selected_sha, "evaluation_admission_sha256": safe_hashes["ADMISSION.json"],
    }, snapshots


def _smoke_lock(folder: Path, host: Any, expected: Mapping[str, str]) -> tuple[str, dict[Path, bytes]]:
    """Bind the warmup identity to admitted smoke metadata without loading smoke text."""
    evidence = _named_evidence(host, "smoke")
    gate.require(not (folder / "FAILED.json").exists(), "smoke materialization has a conflicting failure")
    snapshots = {folder / name: read_file(folder / name) for name in materializer.SAFE_ARTIFACTS}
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


def _runtime(value: Mapping[str, Any], host: Any, host_module: Any, eos_ids: list[int]) -> None:
    module = host_module.runtime_module
    native = module.predecessor
    target = native.EXPECTED_TARGET_RUNTIME
    placement = module.contiguous_rebalanced_qwen_device_map(80)
    binding = value.get("runtime_binding")
    gate.require(isinstance(binding, dict) and set(binding) == {
        "source_device_map", "source_parameter_devices", "expected_target_device_map", "actual_target_device_map",
        "prepared_target_runtime_config", "actual_target_runtime_config", "qwen_mlp",
        "bf16_reduced_precision_reduction", "placement_change_only", "detached_cache_vjp_policy"},
        "runtime binding inventory differs")
    assert isinstance(binding, dict)
    gate.require(gate.same(binding["source_device_map"], {"": 0})
                 and binding["source_parameter_devices"] == ["cuda:0"]
                 and gate.same(binding["expected_target_device_map"], placement)
                 and gate.same(binding["actual_target_device_map"], placement)
                 and gate.same(binding["prepared_target_runtime_config"], target)
                 and gate.same(binding["actual_target_runtime_config"], target)
                 and gate.same(host.preparation_evidence["config"]["target_runtime_config"], target)
                 and gate.same(binding["detached_cache_vjp_policy"], module.vjp_policy())
                 and binding["bf16_reduced_precision_reduction"] is True
                 and binding["placement_change_only"] is True, "native runtime placement/configuration differs")
    mlp = binding["qwen_mlp"]
    gate.require(isinstance(mlp, dict) and set(mlp) == {"layers", "core_forward_sha256", "class_source_sha256",
                 "chunk_wrapper_installed", "hooked_original_forward_layers"}
                 and type(mlp["layers"]) is int and mlp["layers"] == 80 and mlp["chunk_wrapper_installed"] is False
                 and mlp["core_forward_sha256"] == native.QWEN_CORE_FORWARD_SHA256
                 and mlp["class_source_sha256"] == native.QWEN_CLASS_SOURCE_SHA256
                 and isinstance(mlp["hooked_original_forward_layers"], list)
                 and len(mlp["hooked_original_forward_layers"]) == 80, "native Qwen MLP proof differs")
    for index, layer in enumerate(mlp["hooked_original_forward_layers"]):
        gate.require(gate.same(layer, {"layer": index, "device": placement[f"model.layers.{index}"],
                     "hook": "AlignDevicesHook", "original_forward": "Qwen2MLP.forward"}), "native MLP hook/layer differs")
    attention = host_module.adapter.attention
    registration = {**attention.attention_recompute_policy(), "registered": True,
                    "attention_callable": "sdpa_recompute_kv_forward", "mask_is_sdpa_mask": True}
    expected_keys = {"schema_version", "adapter_sha256", "method_source_sha256", "source_attention", "target_attention",
        "attention_registration", "attention_counters", "detached_cache_vjp_counters", "configuration_sha256",
        "target_max_position_embeddings",
        "target_rope_scaling", "target_eos_token_ids", "receiver_placement", "receiver_placement_sha256",
        "runtime_binding", "receiver_layer_counts", "bf16_reduced_precision_reduction", "native_qwen_mlp",
        "placement_change_only", "evaluation_uses_no_grad", "production_admission_verified"}
    gate.require(set(value) == expected_keys and value["schema_version"] == "scale72-long-context-evaluation-runtime/v4"
                 and value["adapter_sha256"] == rows.ADAPTER_SHA256
                 and gate.same(value["method_source_sha256"], host_module.adapter.METHOD_SOURCE_SHA256)
                 and value["source_attention"] == "sdpa" and value["target_attention"] == attention.ATTENTION_ALIAS
                 and gate.same(value["attention_registration"], registration)
                 and rows.is_sha256(value["configuration_sha256"])
                 and type(value["target_max_position_embeddings"]) is int and value["target_max_position_embeddings"] == 65536
                 and gate.same(value["target_eos_token_ids"], eos_ids)
                 and gate.same(value["receiver_placement"], audit.EXPECTED_RECEIVER_PLACEMENT)
                 and value["receiver_placement_sha256"] == rows.hash_json(audit.EXPECTED_RECEIVER_PLACEMENT)
                 and gate.same(value["receiver_layer_counts"], list(native.QWEN_LAYER_COUNTS))
                 and all(value[key] is True for key in ("bf16_reduced_precision_reduction", "native_qwen_mlp",
                           "placement_change_only", "evaluation_uses_no_grad"))
                 and value["production_admission_verified"] is False, "evaluation runtime policy differs")
    rope = value["target_rope_scaling"]
    gate.require(isinstance(rope, dict) and set(rope) <= {"type", "rope_type", "factor", "original_max_position_embeddings"}
                 and rope.get("type", "yarn") == rope.get("rope_type", "yarn") == "yarn"
                 and gate.same({"type": rope.get("type", rope.get("rope_type")), "factor": rope.get("factor"),
                                "original_max_position_embeddings": rope.get("original_max_position_embeddings")},
                               target["rope_scaling"]), "runtime YaRN policy differs")
    counters = value["attention_counters"]
    gate.require(isinstance(counters, dict) and set(counters) == set(attention.attention_recompute_counters())
                 and all(type(count) is int and count >= 0 for count in counters.values())
                 and counters["wrapper_calls"] == counters["delegated_calls"]
                 and counters["masked_calls"] <= counters["wrapper_calls"]
                 and all(counters[name] == 0 for name in ("checkpointed_calls", "kernel_forward_calls", "kernel_recompute_calls")),
                 "inference must delegate native attention without backward/checkpoint execution")
    vjp = value["detached_cache_vjp_counters"]
    # These process-local observations do not impose a training-update count
    # on inference. Match the runtime's structural and bounded-liveness checks.
    gate.require(isinstance(vjp, dict) and set(vjp) == set(module.vjp_counters())
                 and all(type(count) is int and count >= 0 for count in vjp.values())
                 and vjp["live_mapper_chunks"] == 0 and vjp["max_live_mapper_chunks"] <= 1,
                 "inference VJP counter observation differs")


def _host_runtime(value: Mapping[str, Any], runtime: Mapping[str, Any], host_module: Any) -> None:
    gate.require(set(value) == {"machine_id_sha256", "leases", "runtime_binding", "physical_gpu_inventory", "gpu_memory"}
                 and value["machine_id_sha256"] == gate.MACHINE_SHA256
                 and gate.same(value["runtime_binding"], {
                     **runtime["runtime_binding"],
                     "detached_cache_vjp_counters": runtime["detached_cache_vjp_counters"],
                 })
                 and gate.same(value["physical_gpu_inventory"], [[str(i), uuid, "NVIDIA A100-SXM4-40GB"]
                        for i, uuid in enumerate(host_module.supervisor.GPU_UUIDS)]), "execution host/runtime identity differs")
    leases = value["leases"]
    gate.require(isinstance(leases, dict) and set(leases) == {"machine_id_sha256", "campaign_lock", "gpu_leases", "cuda_initialized"}
                 and leases["machine_id_sha256"] == gate.MACHINE_SHA256 and leases["cuda_initialized"] is False
                 and isinstance(leases["gpu_leases"], dict) and set(leases["gpu_leases"]) == {str(i) for i in range(8)},
                 "execution lease inventory differs")
    descriptors = [leases["campaign_lock"], *leases["gpu_leases"].values()]
    gate.require(all(isinstance(item, dict) and set(item) == {"fd", "device", "inode"}
                     and all(type(number) is int and number >= 0 for number in item.values()) for item in descriptors)
                 and len({item["fd"] for item in descriptors}) == 9
                 and len({(item["device"], item["inode"]) for item in descriptors}) == 9,
                 "execution nine-lease descriptors differ")
    memory = value["gpu_memory"]
    gate.require(isinstance(memory, dict) and set(memory) == {str(i) for i in range(8)}, "execution GPU memory inventory differs")
    for item in memory.values():
        gate.require(isinstance(item, dict) and set(item) == {"allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes"}
                     and all(type(count) is int and count >= 0 for count in item.values())
                     and item["allocated_bytes"] <= item["reserved_bytes"] <= item["peak_reserved_bytes"]
                     and item["allocated_bytes"] <= item["peak_allocated_bytes"] <= item["peak_reserved_bytes"],
                     "execution GPU memory counters differ")


def _warmup_output(value: Mapping[str, Any], *, arm: str, case_sha256: str,
                   geometry: Mapping[str, int], eos_ids: list[int]) -> None:
    """Validate exported warmup fields without reconstructing a private label.

    The row producer's raw-output validator requires a literal private case ID,
    which warmup exports intentionally omit. Trace validation instead uses the
    admitted safe geometry and the original hash, without inventing a case ID.
    Warmup correctness is type-checked only and never used as a quality gate.
    """
    gate.require(set(value) == rows.OUTPUT_KEYS and value["schema_version"] == rows.ADAPTER_SCHEMA
                 and value["arm"] == arm and value["finite_logits"] is True
                 and isinstance(value["answer"], str) and type(value["correct"]) is bool
                 and type(value["counterfactual_correct"]) is bool
                 and (value["terminated"] or not (value["correct"] or value["counterfactual_correct"])),
                 "warmup output types differ")
    audit.validate_arm_trace(value, arm=arm, geometry=geometry, max_new_tokens=8, expected_eos_ids=eos_ids)
    gate.require(audit._finite_number(value["total_first_logit_ms"], positive=True)
                 and audit._finite_number(value["decode_ms"]) and value["decode_ms"] >= 0
                 and audit._finite_number(value["gold_first_token_nll"]) and value["gold_first_token_nll"] >= 0
                 and value["timing_mode"] == "end_to_end_noninstrumented" and value["stage_ms"] is None
                 and value["cold_metadata"] is True and value["cold_metadata_scope"] == "adapter_case_state"
                 and value["metadata_built_after_timer_start"] is True
                 and gate.same(value["receiver_placement"], audit.EXPECTED_RECEIVER_PLACEMENT)
                 and value["receiver_placement_sha256"] == rows.hash_json(audit.EXPECTED_RECEIVER_PLACEMENT),
                 "warmup timing/placement/cold metadata differs")
    receipt = value["cold_metadata_receipt"]
    gate.require(isinstance(receipt, dict) and set(receipt) == {
        "generation", "case_id_sha256", "previous_case_metadata_cleared", "scope"}
        and type(receipt["generation"]) is int and receipt["generation"] > 0
        and receipt["case_id_sha256"] == case_sha256 and type(receipt["previous_case_metadata_cleared"]) is bool
        and receipt["scope"] == "adapter_case_state", "warmup case/cold metadata binding differs")


def _execution(
    development: Path, artifacts: Mapping[str, bytes], *, host: Any, host_module: Any,
    proofs: Mapping[str, Mapping[str, Any]], smoke_materialization: Path, eos_ids: list[int],
) -> dict[Path, bytes]:
    execution = gate._object(artifacts["development_execution"], name="execution")
    expected_keys = {"schema_version", "split", "measured_rows", "warmup_rows", "warmup_plan", "warmup_materialization", "execution_process",
                     "quality_threshold_applied", "independent_verification_pending", "artifacts_sha256"}
    gate.require(set(execution) == expected_keys and execution["schema_version"] == EXECUTION_SCHEMA
                 and execution["split"] == "development" and type(execution["measured_rows"]) is int
                 and execution["measured_rows"] == 28800 and type(execution["warmup_rows"]) is int
                 and execution["warmup_rows"] == 18 and gate.same(execution["warmup_plan"], WARMUP_PLAN)
                 and execution["quality_threshold_applied"] is False and execution["independent_verification_pending"] is True,
                 "complete execution/warmup policy differs")
    verify_execution_process(execution["execution_process"], host)
    snapshots = {development / name: read_file(development / name) for name in EXECUTION_FILES}
    gate.require(gate.same(execution["artifacts_sha256"], {path.name: gate.sha_bytes(data) for path, data in snapshots.items()}),
                 "execution artifact hash chain differs")
    warm_case_sha, smoke_snapshots = _smoke_lock(smoke_materialization, host, execution["warmup_materialization"])
    geometry = gate._object(smoke_snapshots[smoke_materialization / "geometry.json"], name="smoke geometry")
    geometry_records = geometry.get("records")
    gate.require(geometry.get("schema_version") == materializer.SCHEMA and geometry.get("split") == "smoke"
                 and isinstance(geometry_records, list) and len(geometry_records) == 10, "smoke geometry inventory differs")
    assert isinstance(geometry_records, list)
    for item, (budget, index) in zip(geometry_records, ((b, i) for b in rows.BUDGETS for i in range(2)), strict=True):
        gate.require(set(item) == {"budget", "base_index"} | audit.GEOMETRY_KEYS
                     and type(item["budget"]) is int and item["budget"] == budget
                     and type(item["base_index"]) is int and item["base_index"] == index
                     and all(type(item[key]) is int and 0 < item[key] <= (131072 if "source" in key else 65536)
                             for key in audit.GEOMETRY_KEYS), "smoke geometry product differs")
    warm_geometry = {key: geometry_records[0][key] for key in audit.GEOMETRY_KEYS}
    warmups = [gate._object(line, name="warmup row") for line in snapshots[development / "warmup.jsonl"].splitlines()]
    gate.require(len(warmups) == 18, "complete eighteen warmups required")
    for item, (name, arm) in zip(warmups, ((name, arm) for name in rows.CHECKPOINT_CONFIGURATIONS
                                         for arm in WARMUP_PLAN["arms"]), strict=True):
        gate.require(set(item) == {"schema_version", "configuration", "plan", "case_id_sha256", "adapter_output"}
                     and item["schema_version"] == EXECUTION_SCHEMA and item["configuration"] == name
                     and gate.same(item["plan"], WARMUP_PLAN) and item["case_id_sha256"] == warm_case_sha
                     and isinstance(item["adapter_output"], dict) and set(item["adapter_output"]) == rows.OUTPUT_KEYS,
                     "warmup output/identity/product differs")
        _warmup_output(item["adapter_output"], arm=arm, case_sha256=warm_case_sha,
                       geometry=warm_geometry, eos_ids=eos_ids)
    transitions = [gate._object(line, name="configuration transition")
                   for line in snapshots[development / "configuration-transitions.jsonl"].splitlines()]
    gate.require(len(transitions) == 12, "six before/after configuration pairs required")
    first_runtime, first_leases = None, None
    previous_counters = None
    for index, item in enumerate(transitions):
        name, phase = rows.CHECKPOINT_CONFIGURATIONS[index // 2], "after" if index % 2 else "before"
        extra = "mapper_state_sha256" if phase == "after" else "proof"
        gate.require(set(item) == {"configuration", "phase", extra, "runtime", "host_runtime_proof"}
                     and item["configuration"] == name and item["phase"] == phase
                     and gate.same(item[extra], proofs[name]["mapper_state_sha256"] if phase == "after" else proofs[name]),
                     "actual configuration transition differs from independently derived parent/reset proof")
        _runtime(item["runtime"], host, host_module, eos_ids)
        _host_runtime(item["host_runtime_proof"], item["runtime"], host_module)
        static = {key: value for key, value in item["runtime"].items()
                  if key not in {"attention_counters", "detached_cache_vjp_counters"}}
        leases = item["host_runtime_proof"]["leases"]
        if first_runtime is None:
            first_runtime, first_leases = static, leases
        gate.require(gate.same(static, first_runtime) and gate.same(leases, first_leases),
                     "runtime identity/leases changed across checkpoint measurements")
        counters = item["runtime"]["attention_counters"]
        if previous_counters is not None:
            gate.require(all(counters[key] >= previous_counters[key] for key in counters)
                         and (phase != "after" or counters["wrapper_calls"] > previous_counters["wrapper_calls"]),
                         "attention counters did not preserve inference execution")
        previous_counters = counters
    return {**snapshots, **smoke_snapshots}


def run(
    *, host: Any, runtime: Any, root: Path, output: Path, source_manifest: Path, expected_source_manifest_sha256: str,
    expected_training_terminal_sha256: Mapping[str, str], protocol_path: Path, expected_protocol_sha256: str,
    development: Path, expected_development_done_sha256: str, materialization: Path, smoke_materialization: Path,
) -> dict[str, Any]:
    """Verify serialized results outside timing; never grant its own final admission."""
    gate.require(all(rows.is_sha256(value) for value in (expected_source_manifest_sha256,
                 expected_protocol_sha256, expected_development_done_sha256))
                 and set(expected_training_terminal_sha256) == TRAINING_TERMINAL_KEYS
                 and all(rows.is_sha256(value) for value in expected_training_terminal_sha256.values()),
                 "all external source/protocol/development/training pins are required")
    import evaluation_host_admission_v3 as host_module
    verify_bound_host(host, root, source_manifest, expected_source_manifest_sha256, expected_training_terminal_sha256)
    process = inprocess_guard(host, host_module, runtime)
    _source_origins(host, host_module)
    for path in (output, protocol_path, development, materialization, smoke_materialization):
        gate.require(path.is_absolute() and path.resolve() == path and path.is_relative_to(root)
                     and path != root and not path.is_symlink(), "canonical campaign artifact path is required")
    gate.require(output.parent.is_dir() and not output.exists(), "new immutable in-process verification output is required")
    for folder in (development, materialization):
        gate.require(folder.is_dir() and not (folder / "FAILED.json").exists(), "completed input conflicts with failure")
    source_before = gate.source_index()
    proofs = host_module.expected_configuration_proofs(host)
    fixed = host_module.fixed_provenance(host, proofs)
    protocol_bytes = read_file(protocol_path)
    protocol = _protocol(protocol_bytes, host=host, fixed=fixed, expected_sha256=expected_protocol_sha256)
    stage_paths = {name: development / filename for name, filename in STAGE_FILES.items()}
    artifacts = {name: read_file(path) for name, path in stage_paths.items()}
    _stage(artifacts, protocol, protocol_sha256=expected_protocol_sha256,
           expected_done_sha256=expected_development_done_sha256)
    tokenizer_files, generation_path = _tokenizer_files(host, protocol)
    generation_bytes = read_file(generation_path)
    evidence = _named_evidence(host)
    common = {
        "schema_version": SCHEMA, "split": "development", "protocol_sha256": expected_protocol_sha256,
        "development_done_sha256": expected_development_done_sha256, "machine_id_sha256": gate.MACHINE_SHA256,
        "producer_sha256": protocol["verification_producer_sha256"],
        "auditor_sha256": source_before["audit_evaluation_v4.py"],
        "development_reconstruction": protocol["development_reconstruction"], "cpu_only": False,
        "execution_mode": "gpu_evaluation_process", "separate_process": False, **process,
    }
    output.mkdir(mode=0o700)
    try:
        reserved_bytes = write_new(output / "RESERVED.json", {**common, "status": "reserved", "started_at": time.time()})
        tokenizers: list[Any] = []
        def load_tokenizers(config: Mapping[str, Any]) -> tuple[Any, Any]:
            pair = host.tokenizer_loader(config)
            gate.require(not tokenizers, "development tokenizers unexpectedly loaded twice")
            tokenizers.extend(pair)
            return pair
        loaded = admission.load_admitted_split(evidence, tokenizer_loader=load_tokenizers)
        gate.require(loaded.split == "development" and loaded.evidence == evidence and len(tokenizers) == 2,
                     "independent development loader ABI differs")
        gate.require(gate.same(inprocess_guard(host, host_module, runtime), process), "verification process changed")
        replay = gate.DevelopmentReplayInputs(loaded.cases_by_budget, loaded.geometry, tokenizers[1], tokenizer_files)
        gate.require(gate.same(gate.reconstruction_binding(replay), common["development_reconstruction"]),
                     "frozen development reconstruction differs")
        split_proof, materialized_snapshots = _materialization(materialization, loaded)
        configurations = {name: {**value, **split_proof} for name, value in fixed.items()}
        audit.validate_expected_configuration_provenance(configurations)
        provenance = gate._object(artifacts["development_provenance"], name="development provenance")
        gate.require(gate.same(provenance, {
            "schema_version": gate.PROVENANCE_SCHEMA, "split": "development",
            "protocol_sha256": expected_protocol_sha256, "configuration_provenance": configurations}),
            "development full provenance differs from independent host and materialization proofs")
        eos_ids = audit.generation_eos_ids(generation_bytes, expected_sha256=tokenizer_files["generation_config.json"])
        execution_snapshots = _execution(development, artifacts, host=host, host_module=host_module, proofs=proofs,
                                         smoke_materialization=smoke_materialization, eos_ids=list(eos_ids))
        lines = artifacts["development_rows"].splitlines()
        gate.require(len(lines) == 28800 and all(lines), "complete development JSONL is required")
        report = audit.audit_rows(
            [gate._object(line, name="development raw row") for line in lines], loaded.cases_by_budget,
            tokenizers[1], split="development", generation_config_bytes=generation_bytes,
            expected_generation_config_sha256=tokenizer_files["generation_config.json"],
            case_geometry=loaded.geometry, expected_configuration_provenance=configurations,
            expected_receiver_placement=protocol["receiver_placement"])
        gate.require(gate.same(gate._object(artifacts["development_summary"], name="development summary"),
                               gate.development_summary(report)), "independent development summary differs")
        gate.require(gate.same(gate._object(execution_snapshots[development / "local-row-audit.json"], name="local row audit"), report),
                     "executor row audit differs from independent audit")
        snapshots = {protocol_path: protocol_bytes, generation_path: generation_bytes,
                     **{stage_paths[name]: data for name, data in artifacts.items()}, **materialized_snapshots, **execution_snapshots}
        gate.require(all(read_file(path) == data for path, data in snapshots.items()), "audit input changed during replay")
        gate.require(gate.same(_evidence_identity(_named_evidence(host)), _evidence_identity(evidence)),
                     "preparation metadata changed during replay")
        gate.require(rows.sha(evidence.named_private_cases_path) == evidence.named_private_cases_sha256,
                     "admitted original development input changed during replay")
        gate.require(gate.same(host_module.expected_configuration_proofs(host), proofs),
                     "checkpoint state changed during replay")
        _tokenizer_files(host, protocol)
        host_module.verify_source_bundle(source_manifest, expected_source_manifest_sha256)
        _source_origins(host, host_module)
        gate.require(gate.source_index() == source_before, "audit sources changed during replay")
        gate.require(host_module.training.sha(Path("/etc/machine-id")) == gate.MACHINE_SHA256, "host identity changed")
        gate.require(gate.same(inprocess_guard(host, host_module, runtime), process), "verification process changed")
        report_bytes = write_new(output / "report.json", report)
        done = {**common, "status": "complete", "finished_at": time.time(), "exit_code": 0,
                "artifact_sha256": {
                    "verification_reserved": gate.sha_bytes(reserved_bytes), "verification_report": gate.sha_bytes(report_bytes),
                    "generation_config": gate.sha_bytes(generation_bytes),
                    **{name: gate.sha_bytes(artifacts[name]) for name in (
                        "development_done", "development_rows", "development_provenance")}}}
        write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        write_new(output / "FAILED.json", {
            "schema_version": SCHEMA, "split": "development", "status": "failed", "failed_at": time.time(),
            "protocol_sha256": expected_protocol_sha256, "development_done_sha256": expected_development_done_sha256,
            "source_manifest_sha256": expected_source_manifest_sha256,
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "all_partial_artifacts_preserved": True,
        })
        raise



if __name__ == "__main__":
    raise SystemExit("Call run(host=..., runtime=...) inside the admitted GPU evaluation worker; no standalone CPU job.")
