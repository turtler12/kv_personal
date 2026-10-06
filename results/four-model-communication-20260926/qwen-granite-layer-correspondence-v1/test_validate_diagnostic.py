from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("validate_diagnostic", HERE / "validate_diagnostic.py")
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

FLAGS = {name: False for name in MODULE.FLAGS}


def encode(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def binding(raw: bytes) -> dict[str, Any]:
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def mapping(strategy: str, source: int = 35) -> dict[str, Any]:
    return {"source_by_target": [source] * 40, "strategy": strategy,
            "source_layers": 36, "target_layers": 40, "train_documents": 32}


def make_evidence() -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes], dict[str, Any]]:
    protocol = {
        "schema": MODULE.SCHEMA, "edge": MODULE.EDGE,
        "output": "/remote/attempt-v1/run-v1",
        "outer_timeout_seconds": 900, "inner_timeout_seconds": 780,
        "runtime_timeout_seconds": 780,
        "gpu_uuid": "GPU-test", "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30, "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30, "disk_reserve_bytes": 30 << 30,
        "cuda": {"external_owner_baseline": []},
        "lock": {"path": "/locks/original.lock", "device": 7, "inode": 11},
        "code": {name: {"path": "/code/" + name, "bytes": 1, "sha256": "a" * 64}
                 for name in MODULE.CODE_FILES},
        "data": {"path": "/data/cases.json", "bytes": 2, "sha256": "b" * 64},
        **FLAGS,
    }
    protocol["precision_helper"] = protocol["code"]["selected_layer_training.py"]
    cases = []
    for index in range(128):
        split = "fit" if index < 32 else "selection" if index < 64 else "validation"
        case_id = f"case-{index:03d}"
        cases.append({
            "case_id": case_id, "article_sha256": f"{index + 1:064x}", "audit_split": split,
            "cka_positions": list(range(128)), "probe_positions": list(range(8)),
            "capture": {"file": {"path": f"/historical/{case_id}.pt", "bytes": 1000 + index,
                                   "sha256": f"{index + 1000:064x}"},
                        "shape": [36, 130 + index, 2048]},
            "source_current_stat": {"order_index": index, "case_id": case_id,
                "article_sha256": f"{index + 1:064x}", "audit_split": split,
                "path": f"/historical/{case_id}.pt",
                "stat": {"st_dev": 9, "st_ino": 10000 + index,
                         "st_size": 1000 + index, "st_mtime_ns": 20000 + index},
                "historical_sha256_lineage": f"{index + 1000:064x}",
                "current_sha256_verified": False, "historical_content_reverified": False},
            "target_render": {"prefix_ids": [1, 2, index + 3]},
        })
    edge = {"source_layers": 36, "target_layers": 40,
            "fixed_source_layer_map": MODULE.BASELINE, "source_alias": "qwen",
            "target_alias": "granite",
            "source_model_spec": {"identity": MODULE.SOURCE_IDENTITY,
                "artifact_manifest": {"manifest_sha256": MODULE.SOURCE_MANIFEST}},
            "target_model_spec": {"identity": MODULE.TARGET_IDENTITY,
                "artifact_manifest": {"manifest_sha256": MODULE.TARGET_MANIFEST}},
            "cases": cases}
    files: dict[str, bytes] = {}
    prefix = "run-v1/"
    pid = 4242
    protocol_sha = "9" * 64
    files[prefix + "RUN.json"] = encode({"pid": pid, "unix": 1.0,
        "protocol_sha256": protocol_sha,
        "ordered_cases_sha256": MODULE._canonical(cases), **FLAGS})
    resource = {"gpu": {"uuid": "GPU-test", "free_bytes": 60 << 30,
                         "total_bytes": 80 << 30},
                "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 2 << 30},
                "processes": [{"pid": pid, "used_bytes": 40 << 30}],
                "allocator": {"allocated_bytes": 30 << 30, "reserved_bytes": 31 << 30,
                              "max_allocated_bytes": 32 << 30,
                              "max_reserved_bytes": 33 << 30},
                "own_bytes": 40 << 30, "free_disk_bytes": 40 << 30, "unix": 2.0}
    admission_resource = copy.deepcopy(resource)
    admission_resource["processes"] = []
    admission_resource["own_bytes"] = 0
    admission_resource["allocator"] = {key: 0 for key in admission_resource["allocator"]}
    files[prefix + "admission.json"] = encode(admission_resource)
    progress = [{"unix": 3.0, "stage": "loading_native_recipient"}]
    for phase_index, phase in enumerate(("discovery", "validation")):
        for index in range(64):
            progress.append({"unix": 10.0 + phase_index * 100 + index,
                "stage": "native_cache_capture", "phase": phase,
                "completed": index + 1, "total": 64, "resources": resource})
        if phase == "discovery":
            progress.append({"unix": 69.0, "stage": "inner_layer_probe",
                             "candidate_pairs": 1440})
    progress.append({"unix": 180.0, "stage": "outer_layer_probe_refit"})
    files[prefix + "progress.jsonl"] = b"".join(encode(row) for row in progress)
    model = {"finite": True, "manifest_sha256": "d" * 64, "tensor_count": 1,
             "tensors": [{"name": "weight", "dtype": "torch.float32", "finite": True,
                          "shape": [1], "native_sha256": "e" * 64}]}
    files[prefix + "model-before.json"] = encode(model)
    files[prefix + "model-after.json"] = encode(model)
    precision_rows = [{"layer": layer, "channel": channel, "load_dtype": "torch.bfloat16",
                       "load_sha256": f"{layer * 2 + (channel == 'k'):064x}",
                       "load_nonzero": 10, "execution_dtype": "torch.float32",
                       "execution_nonzero": 10,
                       "roundtrip_sha256": f"{layer * 2 + (channel == 'k'):064x}",
                       "exact_load_value_preservation": True}
                      for layer in (20, 23, 24, 26, 27, 29) for channel in ("q", "k")]
    precision = {"load_precision_evidence": {"requested_load_dtype": "torch.bfloat16",
                 "parameter_tensors": 100, "execution_dtype": "torch.float32",
                 "implicated_coefficients": precision_rows,
                 "all_implicated_values_preserved_exactly": True},
                 "checkpoint_load_dtype": "torch.bfloat16", "execution_dtype": "torch.float32",
                 **FLAGS}
    files[prefix + "precision-load.json"] = encode(precision)
    cka_matrix = [[source + target / 1000 for target in range(40)] for source in range(36)]
    zero_matrix = [[0.0] * 40 for _ in range(36)]
    cka_matrices = {"k": cka_matrix, "v": cka_matrix, "candidate_joint": cka_matrix,
                    "anchored_joint": cka_matrix, "k_null": zero_matrix,
                    "v_null": zero_matrix, "anchored_joint_null": zero_matrix,
                    "k_null_subtracted": cka_matrix, "v_null_subtracted": cka_matrix,
                    "anchored_joint_null_subtracted": cka_matrix}
    for case in cases:
        capture = case["capture"]["file"]
        row = {"case_id": case["case_id"], "article_sha256": case["article_sha256"],
               "audit_split": case["audit_split"], "positions": case["cka_positions"],
               "source_file": {"path": capture["path"], "bytes": capture["bytes"],
                               "historical_sha256_lineage": capture["sha256"]},
               "source_current_stat": case["source_current_stat"]["stat"],
               "current_sha256_verified": False, "historical_content_reverified": False,
               "native_prefill_proof": {"consumed_input_ids": case["target_render"]["prefix_ids"],
                    "input_tokens": 3, "resulting_cache_tokens": 3,
                    "input_ids_sha256": MODULE._trace_digest(case["target_render"]["prefix_ids"])},
               "source_shape": case["capture"]["shape"], "target_shape": [40, 3, 2048],
               "alignment_sha256": "f" * 64,
               "cka": {"matrices": cka_matrices,
                       "diagnostics": {name: {"scores": cka_matrices[name]}
                                       for name in ("k", "v", "candidate_joint",
                                                    "anchored_joint", "k_null", "v_null",
                                                    "anchored_joint_null")}},
               "in_memory_probe_positions": 8, "durable_tensor_files": 0, **FLAGS}
        files[prefix + case["case_id"] + ".json"] = encode(row)
    scores = [[source + target / 1000 for target in range(40)] for source in range(36)]
    probe = {"k_r2": scores, "v_r2": scores, "anchor_k_r2": [0.0] * 40,
             "anchor_v_r2": [0.0] * 40,
             "fit_channel_defined": {"k": [True] * 40, "v": [True] * 40},
             "fit_constant_expected_values": {"k": [None] * 40, "v": [None] * 40},
             "unsupported_outer_variation": False, "documents": 32, "samples_per_document": 8}
    files[prefix + "inner-probe.json"] = encode({"probe": probe, **FLAGS})
    policy_means = [sum(scores[source][target] for target in range(40)) / 40
                    for source in range(36)]
    policy = {"scores": scores, "weighting": "fixed_equal_k_v_constant_channel_zero_term",
              "informative_k_layers": 40, "informative_v_layers": 40,
              "informative_k_mean_delta_by_source": policy_means,
              "informative_v_mean_delta_by_source": policy_means,
              "target_layers": 40}
    maps = {"primary_monotone": mapping("monotone_maximum_sum"),
            "independent": mapping("independent_argmax"),
            "descriptive_cka_monotone": mapping("monotone_maximum_sum"),
            "descriptive_cka_independent": mapping("independent_argmax")}
    frozen = {"unix": 70.0, "mappings": maps, "depth_baseline": MODULE.BASELINE,
              "selection_case_ids": [case["case_id"] for case in cases[32:64]],
              "validation_not_read": True, "inner_probe": probe,
              "channel_policy": {"fit_channel_defined": probe["fit_channel_defined"],
                                 "fit_constant_expected_values": probe["fit_constant_expected_values"]},
              "selection_score_policy": policy, **FLAGS}
    files[prefix + "FROZEN-MAPPINGS.json"] = encode(frozen)
    strict_zero = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True, **FLAGS}
    files[prefix + "recipient-release.json"] = encode(strict_zero)
    documents = [[[source + target / 1000 + document / 10000 for target in range(40)]
                  for source in range(36)] for document in range(64)]
    outer_probe = {"documents": 64, "samples_per_document": 8,
        "document_k_r2": documents, "document_v_r2": documents,
        "anchor_k_r2": [0.0] * 40, "anchor_v_r2": [0.0] * 40,
        "k_squared_error": scores, "v_squared_error": scores,
        "k_max_absolute_error": scores, "v_max_absolute_error": scores,
        "fit_channel_defined": probe["fit_channel_defined"],
        "fit_constant_expected_values": probe["fit_constant_expected_values"],
        "unsupported_outer_variation": False}
    files[prefix + "outer-probe.json"] = encode({"probe": outer_probe, **FLAGS})
    comparisons = {}
    for name, map_value in maps.items():
        selected = [sum(document[35][target] for target in range(40)) / 40
                    for document in documents]
        depth = [sum(document[MODULE.BASELINE[target]][target] for target in range(40)) / 40
                 for document in documents]
        deltas = [a - b for a, b in zip(selected, depth)]
        selected_per_layer = [sum(document[35][target] for document in documents) / 64
                              for target in range(40)]
        depth_per_layer = [sum(document[MODULE.BASELINE[target]][target]
                               for document in documents) / 64 for target in range(40)]
        section = {"informative_target_layers": list(range(40)), "undefined_target_layers": [],
                   "mapped_mean_r2": sum(selected) / 64, "depth_mean_r2": sum(depth) / 64,
                   "delta": sum(deltas) / 64, "paired_document_deltas": deltas,
                   "mapped_per_layer_r2": selected_per_layer,
                   "depth_per_layer_r2": depth_per_layer,
                   "anchor_mean_r2": 0.0,
                   "mapped_minus_anchor_r2": sum(selected) / 64,
                   "paired_document_bootstrap": MODULE._bootstrap(deltas),
                   "layers_improved": sum(a > b for a, b in zip(selected_per_layer,
                                                                  depth_per_layer))}
        for metric_name in ("squared_error", "max_absolute_error"):
            section[f"mapped_{metric_name}_by_layer"] = [scores[35][target]
                                                          for target in range(40)]
            section[f"depth_{metric_name}_by_layer"] = [
                scores[MODULE.BASELINE[target]][target] for target in range(40)]
        cka_documents = [cka_matrix] * 64
        cka_selected = [sum(document[35][target] for target in range(40)) / 40
                        for document in cka_documents]
        cka_depth = [sum(document[MODULE.BASELINE[target]][target] for target in range(40)) / 40
                     for document in cka_documents]
        cka_deltas = [left - right for left, right in zip(cka_selected, cka_depth)]
        cka_selected_layers = [sum(document[35][target] for document in cka_documents) / 64
                               for target in range(40)]
        cka_depth_layers = [sum(document[MODULE.BASELINE[target]][target]
                                for document in cka_documents) / 64 for target in range(40)]
        cka_section = {"informative_target_layers": list(range(40)),
            "undefined_target_layers": [], "mapped_mean_cka": sum(cka_selected) / 64,
            "depth_mean_cka": sum(cka_depth) / 64, "delta": sum(cka_deltas) / 64,
            "layers_improved": sum(a > b for a, b in zip(cka_selected_layers, cka_depth_layers)),
            "mapped_per_layer_cka": cka_selected_layers, "depth_per_layer_cka": cka_depth_layers,
            "paired_document_deltas": cka_deltas,
            "paired_document_bootstrap": MODULE._bootstrap(cka_deltas), "statistic": "CKA"}
        comparisons[name] = {"mapping": map_value, "k": section, "v": copy.deepcopy(section),
                             "k_cka": cka_section, "v_cka": copy.deepcopy(cka_section)}
    def mean_repeated(matrix: list[list[float]]) -> list[list[float]]:
        return [[sum([value] * 64) / 64 for value in row] for row in matrix]

    cka_summary = {name: {"scores": mean_repeated(matrix),
                          "defined_document_counts": [[64] * 40 for _ in range(36)],
                          "documents": 64}
                   for name, matrix in cka_matrices.items()}
    result = {"schema": "qwen-granite-layer-correspondence-result/v1", "edge": MODULE.EDGE,
        "frozen_mappings_sha256": hashlib.sha256(files[prefix + "FROZEN-MAPPINGS.json"]).hexdigest(),
        "outer_probe": outer_probe, "primary": "primary_monotone",
        "baseline": {"source_by_target": MODULE.BASELINE, "strategy": "normalized_depth",
                     "source_layers": 36, "target_layers": 40, "train_documents": 0},
        "comparisons": comparisons, "channel_policy": frozen["channel_policy"],
        "execution_domain": "BF16 checkpoint load then FP32 eager execution",
        "load_precision_evidence": precision["load_precision_evidence"],
        "validation_cka_mean_matrices": cka_summary, "historical_source_files_opened": 128,
        "historical_source_files_rehashed": 0, "durable_tensor_files": 0,
        "native_recipient_tensor_files": 0,
        "interpretation": "Previously exposed TRAIN diagnostic only; no global optimality claim.", **FLAGS}
    files[prefix + "result.json"] = encode(result)
    files[prefix + "cleanup.json"] = encode(strict_zero)
    files[prefix + "DONE.json"] = encode({"unix": 200.0,
        "result_sha256": hashlib.sha256(files[prefix + "result.json"]).hexdigest(), **FLAGS})
    dispatch = {"schema": "qwen-granite-layer-diagnostic-dispatch/v1",
                "monitor_pid": 4241, "unix": 0.0, "config_sha256": protocol_sha,
                "output": protocol["output"], **FLAGS}
    launch = {"pid": pid, "monitor_pid": 4241, "started_unix": 0.5,
              "timeout_seconds": 900, "config_sha256": protocol_sha,
              "cublas_workspace_config": ":4096:8", **FLAGS}
    exit_row = {**launch, "finished_unix": 250.0, "returncode": 0,
                "timed_out": False, "signals_received": [], "signals_sent": [],
                "child_reaped": True}
    files["dispatch.json"] = encode(dispatch)
    files["monitor-launch.json"] = encode({**dispatch,
        "schema": "qwen-granite-layer-diagnostic-monitor-launch/v1", "arguments": ["monitor"]})
    files["launch.json"] = encode(launch)
    files["exit.json"] = encode(exit_row)
    files["run.log"] = b""
    files["monitor.log"] = b""
    closure = {"schema": "direct-layer-physical-closure/v1",
        "protocol_sha256": protocol_sha, "checked_unix": 300.0,
        "source_current_stats": [case["source_current_stat"] for case in cases],
        "historical_tensor_hashes": 0, "new_tensor_files": 0, "new_tensor_bytes": 0,
        "tensor_files": [], "owned_pids_absent": [4242, 4241],
        "lock": {"path": "/locks/original.lock", "device": 7, "inode": 11, "free": True},
        "gpu_owners": [], "exit": exit_row,
        "metadata_files": {}, **FLAGS}
    refresh(closure, files)
    return protocol, edge, files, closure


def refresh(closure: dict[str, Any], files: dict[str, bytes]) -> None:
    closure["metadata_files"] = {name: binding(raw) for name, raw in files.items()}


def rewrite(files: dict[str, bytes], closure: dict[str, Any], name: str, mutate: Any) -> None:
    value = json.loads(files[name])
    mutate(value)
    files[name] = encode(value)
    refresh(closure, files)


def test_complete_synthetic_36_to_40_response_passes() -> None:
    protocol, edge, files, closure = make_evidence()
    assert MODULE.validate_diagnostic(protocol, edge, files, closure) == {
        "validated": True, "edge": MODULE.EDGE, "cases": 128, "fit": 32,
        "selection": 32, "outer": 64, "source_layers": 36, "target_layers": 40,
        "metadata_files": 147, "tensor_outputs": 0, "historical_tensor_hashes": 0}


@pytest.mark.parametrize("mutant", [
    "split", "mapping", "support", "model", "resource", "tensor", "lifecycle", "flags",
    "positions", "provenance", "inventory", "precision", "bootstrap", "proof_hash",
    "runtime_owner_erased", "gpu_total", "resource_time",
])
def test_rejects_contract_mutants(mutant: str) -> None:
    protocol, edge, files, closure = make_evidence()
    if mutant == "split":
        edge["cases"][0]["audit_split"] = "selection"
    elif mutant == "mapping":
        rewrite(files, closure, "run-v1/FROZEN-MAPPINGS.json",
                lambda value: value["mappings"]["primary_monotone"]["source_by_target"].__setitem__(0, 34))
    elif mutant == "support":
        rewrite(files, closure, "run-v1/outer-probe.json",
                lambda value: value["probe"]["fit_channel_defined"]["k"].__setitem__(0, False))
    elif mutant == "model":
        rewrite(files, closure, "run-v1/model-after.json",
                lambda value: value.__setitem__("manifest_sha256", "0" * 64))
    elif mutant == "resource":
        for name in ["run-v1/admission.json", "run-v1/progress.jsonl"]:
            if name.endswith("jsonl"):
                rows = [json.loads(line) for line in files[name].splitlines()]
                for row in rows:
                    if "resources" in row:
                        row["resources"]["allocator"]["reserved_bytes"] = 45 << 30
                files[name] = b"".join(encode(row) for row in rows)
            else:
                value = json.loads(files[name])
                value["allocator"]["reserved_bytes"] = 45 << 30
                files[name] = encode(value)
        refresh(closure, files)
    elif mutant == "tensor":
        files["run-v1/leak.pt"] = b"tensor"
        closure["new_tensor_files"] = 1
        closure["tensor_files"] = ["run-v1/leak.pt"]
        refresh(closure, files)
    elif mutant == "lifecycle":
        closure["owned_pids_absent"] = [4242]
    elif mutant == "flags":
        rewrite(files, closure, "run-v1/DONE.json",
                lambda value: value.__setitem__("winner_selected", True))
    elif mutant == "positions":
        rewrite(files, closure, "run-v1/case-000.json",
                lambda value: value["positions"].__setitem__(0, 999))
    elif mutant == "provenance":
        rewrite(files, closure, "run-v1/case-000.json",
                lambda value: value["source_current_stat"].__setitem__("st_ino", 999))
    elif mutant == "inventory":
        files["unexpected.json"] = encode({**FLAGS})
        refresh(closure, files)
    elif mutant == "precision":
        rewrite(files, closure, "run-v1/precision-load.json",
                lambda value: value["load_precision_evidence"]["implicated_coefficients"][0].update(
                    {"load_nonzero": 0, "execution_nonzero": 0}))
    elif mutant == "bootstrap":
        result = json.loads(files["run-v1/result.json"])
        for comparison in result["comparisons"].values():
            comparison["k"]["paired_document_bootstrap"]["seed"] = 1
            comparison["v"]["paired_document_bootstrap"]["seed"] = 1
        files["run-v1/result.json"] = encode(result)
        done = json.loads(files["run-v1/DONE.json"])
        done["result_sha256"] = hashlib.sha256(files["run-v1/result.json"]).hexdigest()
        files["run-v1/DONE.json"] = encode(done)
        refresh(closure, files)
    elif mutant == "proof_hash":
        rewrite(files, closure, "run-v1/case-000.json",
                lambda value: value["native_prefill_proof"].__setitem__("input_ids_sha256",
                                                                         "0" * 64))
    elif mutant in {"runtime_owner_erased", "gpu_total", "resource_time"}:
        rows = [json.loads(line) for line in files["run-v1/progress.jsonl"].splitlines()]
        captures = [row for row in rows if "resources" in row]
        if mutant == "runtime_owner_erased":
            for row in captures:
                row["resources"]["processes"] = []
                row["resources"]["own_bytes"] = 0
        elif mutant == "gpu_total":
            for row in captures:
                row["resources"]["gpu"]["total_bytes"] = 81 << 30
        else:
            captures[1]["resources"]["unix"] = 1.5
        files["run-v1/progress.jsonl"] = b"".join(encode(row) for row in rows)
        refresh(closure, files)
    with pytest.raises(MODULE.DiagnosticValidationError):
        MODULE.validate_diagnostic(protocol, edge, files, closure)


def test_module_is_cpu_only() -> None:
    source = (HERE / "validate_diagnostic.py").read_text()
    assert "import torch" not in source
    assert "import transformers" not in source
    assert "subprocess" not in source
    assert "socket" not in source
