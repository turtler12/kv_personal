from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT.parents[1]


def load():
    s = importlib.util.spec_from_file_location("co", ROOT / "collect_bridge.py")
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_remote_contract_compiles_and_is_stat_only():
    m = load()
    compile(m.REMOTE_CHECK, "<bridge>", "exec")
    assert "historical_source_files_rehashed':0" in m.REMOTE_CHECK
    assert "historical_native_files_rehashed':0" in m.REMOTE_CHECK
    assert "historical_checkpoint_files_rehashed':0" in m.REMOTE_CHECK
    assert "new_tensor_files':0" in m.REMOTE_CHECK
    assert "hashlib.sha256(path.read_bytes())" not in m.REMOTE_CHECK


def test_exact_physical_schema_and_inventory():
    s = load().REMOTE_CHECK
    assert "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE" in s
    assert (
        "source_files_statted':64" in s
        and "historical_native_files_statted':64" in s
        and "checkpoint_files_statted':2" in s
    )
    assert "dev-current_endpoint_00576-measurements.jsonl" in s


def test_public_embedded_validators_exist_and_are_called():
    module = load()
    for name in (
        "validate_lifecycle",
        "validate_admission",
        "validate_runtime_controls",
        "validate_token_proofs",
        "validate_result_metadata",
    ):
        assert callable(getattr(module, name))
        assert f"collector.{name}(" in module.REMOTE_CHECK
    assert "'historical_native_stat_identities':native_stats" in module.REMOTE_CHECK
    assert "'native_reference_stat_identities':native_stats" not in module.REMOTE_CHECK


def test_embedded_lifecycle_admission_and_controls_boundary_executes():
    module = load()
    flags = dict(module.FLAGS)
    config_sha = "a" * 64
    output = "/remote/attempt-v1/run-v1"
    args = ["python", "launch_evaluation.py", "--monitor"]
    result_binding = {"path": "/remote/result.json", "bytes": 3, "sha256": "b" * 64}
    dispatch = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-dispatch/v1",
        "monitor_pid": 20, "unix": 1.0, "config_sha256": config_sha,
        "output": output, **flags,
    }
    monitor = {
        **dispatch,
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-monitor-launch/v1",
        "arguments": args,
    }
    launch = {
        "pid": 21, "monitor_pid": 20, "started_unix": 1.5,
        "timeout_seconds": 900, "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8", **flags,
    }
    end = {
        **launch, "finished_unix": 4.0, "returncode": 0, "timed_out": False,
        "signals_received": [], "signals_sent": [], "child_reaped": True,
    }
    run = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-run/v1",
        "pid": 21, "started_unix": 2.0, "config_sha256": config_sha,
        "worker_id": "gh200",
    }
    work = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-work-complete/v1",
        "pid": 21, "completed_unix": 3.0, "config_sha256": config_sha,
        "result": result_binding, "flags": flags,
    }
    config = {
        "seed": 2026100222,
        "cuda": {
            "gpu_uuid": "GPU-test", "minimum_free_bytes": 10,
            "minimum_host_available_bytes": 20, "process_rss_ceiling_bytes": 30,
            "external_owner_baseline": [], "disk_reserve_bytes": 40,
        },
    }
    admission = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-admission/v1",
        "gpu": {"uuid": "GPU-test", "free_bytes": 90, "total_bytes": 100},
        "host_memory": {"available_bytes": 50, "process_rss_bytes": 5},
        "processes": [], "own_bytes": 0, "free_disk_bytes": 100, "unix": 1.0,
    }
    controls = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-runtime-controls/v1",
        "seed": 2026100222, "deterministic_algorithms": True,
        "cuda_visible_devices": "GPU-test", "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False, "cudnn_allow_tf32": False, **flags,
    }
    module.validate_lifecycle(
        dispatch, monitor, launch, end, run, work,
        config_sha256=config_sha, output=output, monitor_arguments=args,
        result_binding=result_binding,
    )
    module.validate_admission(admission, config)
    module.validate_runtime_controls(controls, config)
    bad = copy.deepcopy(end)
    bad["returncode"] = 1
    with pytest.raises(ValueError, match="lifecycle crosslink changed"):
        module.validate_lifecycle(
            dispatch, monitor, launch, bad, run, work,
            config_sha256=config_sha, output=output, monitor_arguments=args,
            result_binding=result_binding,
        )
    bad_dispatch = dict(dispatch, unix=1.75)
    with pytest.raises(ValueError, match="lifecycle crosslink changed"):
        module.validate_lifecycle(
            bad_dispatch, monitor, launch, end, run, work,
            config_sha256=config_sha, output=output, monitor_arguments=args,
            result_binding=result_binding,
        )


def test_actual_accepted_token_proofs_and_coherent_fake_hash_rejected():
    module = load()
    prior = (
        STUDIES
        / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1"
    )
    cases = json.loads(
        (STUDIES / "qwen-granite-repeat-pass-v1/data-v1/fresh-dev-cases-v1.json").read_text()
    )["cases"]
    native = json.loads((prior / "native/references.json").read_text())["records"][0]
    row = json.loads(
        (prior / "evaluation/dev-accepted_endpoint_01536-measurements.jsonl")
        .read_text()
        .splitlines()[0]
    )
    suffix_pid = row["arms"]["native_cached"]["evidence"]["suffix_trace"][0][
        "process_id"
    ]
    native_pid = native["trace"][0]["process_id"]
    artifact = native["trace"][0]["model_artifacts_sha256"]
    module.validate_token_proofs(
        native,
        row,
        cases[0],
        launch_pid=suffix_pid,
        target_artifact=artifact,
        native_launch_pid=native_pid,
    )
    bad = copy.deepcopy(row)
    proof = bad["arms"]["mapped_correct_source"]["evidence"]["suffix_proof"]
    trace = bad["arms"]["mapped_correct_source"]["evidence"]["suffix_trace"][0]
    proof["consumed_input_ids"][0] += 1
    fake = module.canonical([proof["consumed_input_ids"]])
    proof["input_ids_sha256"] = fake
    trace["input_ids_sha256"] = fake
    with pytest.raises(ValueError, match="cached suffix token proof changed"):
        module.validate_token_proofs(
            native,
            bad,
            cases[0],
            launch_pid=suffix_pid,
            target_artifact=artifact,
            native_launch_pid=native_pid,
        )
    bad = copy.deepcopy(row)
    bad["arms"]["native_cached"]["evidence"]["suffix_proof"]["input_tokens"] = 63
    with pytest.raises(ValueError, match="cached suffix token proof changed"):
        module.validate_token_proofs(
            native, bad, cases[0], launch_pid=suffix_pid,
            target_artifact=artifact, native_launch_pid=native_pid,
        )


def test_resource_evidence_rejects_duplicate_process_and_impossible_counters():
    module = load()
    config = {
        "cuda": {
            "gpu_uuid": "GPU-test", "minimum_host_available_bytes": 10,
            "process_rss_ceiling_bytes": 20, "process_ceiling_bytes": 30,
            "disk_reserve_bytes": 40, "allocator_limit_bytes": 50,
        }
    }
    row = {
        "gpu": {"uuid": "GPU-test", "free_bytes": 80, "total_bytes": 100},
        "host_memory": {"available_bytes": 100, "process_rss_bytes": 5},
        "processes": [{"pid": 7, "used_bytes": 6}], "own_bytes": 6,
        "free_disk_bytes": 100, "unix": 1.0, "allocated_bytes": 10,
        "reserved_bytes": 20, "peak_allocated_bytes": 15,
        "peak_reserved_bytes": 25,
    }
    rows = [dict(row, stage=stage, unix=float(index + 1)) for index, stage in enumerate(module.expected_resource_stages())]
    module.validate_resource_evidence(rows, config, 7)
    bad = copy.deepcopy(rows)
    bad[1]["processes"].append({"pid": 7, "used_bytes": 0})
    with pytest.raises(ValueError, match="resource evidence changed"):
        module.validate_resource_evidence(bad, config, 7)
    bad = copy.deepcopy(rows)
    bad[2]["allocated_bytes"] = 21
    with pytest.raises(ValueError, match="resource evidence changed"):
        module.validate_resource_evidence(bad, config, 7)
    bad = copy.deepcopy(rows)
    bad[2]["unix"] = 1.0
    with pytest.raises(ValueError, match="resource evidence changed"):
        module.validate_resource_evidence(bad, config, 7)


def test_result_metadata_rejects_binding_and_cleanup_tamper():
    module = load()
    flags = dict(module.FLAGS)
    cases = [
        {"id": f"case-{index:02d}", "article_sha256": f"{index:064x}"}
        for index in range(64)
    ]
    binding = {"path": "/tmp/x", "bytes": 1, "sha256": "a" * 64}
    names = {
        "tensor_inventory", "checkpoint_identities", "seeded_before", "seeded_after",
        "resources", "model_before", "model_after", "cleanup", "measurements",
        "adapter_before", "adapter_after",
    }
    bindings = {name: dict(binding, path=f"/tmp/{name}") for name in names}
    accepted_model = {"parameters": 1}
    adapter = {"records": []}
    seeded = {"records": [1]}
    documents = {
        "cleanup": {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
        "model_before": accepted_model,
        "model_after": accepted_model,
        "seeded_before": seeded,
        "seeded_after": seeded,
        "adapter_before": adapter,
        "adapter_after": adapter,
    }
    candidate = {
        "scope": "dev", "label": "current_endpoint_00576", "rows": 64,
        "measurements": bindings["measurements"],
        "adapter_before": bindings["adapter_before"],
        "adapter_after": bindings["adapter_after"], "adapter_frozen": True,
        "evaluation_seconds": 1.0, "case_ids": [case["id"] for case in cases], **flags,
    }
    result = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-result/v1",
        "config_sha256": "b" * 64, "cases": 64, "evaluation_rows": 64,
        "evaluation": {"current_endpoint_00576": candidate},
        "frozen_cases": {"dev": cases},
        "historical_native_references": {"sha256": "c" * 64},
        "historical_native_references_frozen": {"sha256": "d" * 64},
        "tensor_inventory": bindings["tensor_inventory"],
        "checkpoint_identities": bindings["checkpoint_identities"],
        "seeded_untrained_before": bindings["seeded_before"],
        "seeded_untrained_after": bindings["seeded_after"],
        "seeded_untrained_frozen": True, "resources": bindings["resources"],
        "model_before": bindings["model_before"], "model_after": bindings["model_after"],
        "cleanup": bindings["cleanup"], "strict_zero": True,
        "training_performed": False, "data_selection_performed": False,
        "source_capture_performed": False, "native_reference_creation_performed": False,
        "dev_evaluation_performed": True, **flags,
    }
    inputs = {"dev_cases": cases, "accepted_model_manifest": accepted_model}
    config = {
        "dev_native_references": result["historical_native_references"],
        "dev_native_references_frozen": result["historical_native_references_frozen"],
    }
    module.validate_result_metadata(
        result, inputs, config=config, config_sha256="b" * 64,
        bindings=bindings, documents=documents,
        accepted_adapter_manifest=adapter,
        accepted_seeded_manifest=seeded,
        manifest_matcher=lambda expected, observed: expected == observed,
    )
    bad = copy.deepcopy(result)
    bad["cleanup"] = dict(binding, sha256="e" * 64)
    with pytest.raises(ValueError, match="binding changed"):
        module.validate_result_metadata(
            bad, inputs, config=config, config_sha256="b" * 64,
            bindings=bindings, documents=documents,
            accepted_adapter_manifest=adapter,
            accepted_seeded_manifest=seeded,
            manifest_matcher=lambda expected, observed: expected == observed,
        )
    bad_docs = copy.deepcopy(documents)
    bad_docs["cleanup"]["allocated_bytes"] = 1
    with pytest.raises(ValueError, match="strict-zero cleanup changed"):
        module.validate_result_metadata(
            result, inputs, config=config, config_sha256="b" * 64,
            bindings=bindings, documents=bad_docs,
            accepted_adapter_manifest=adapter,
            accepted_seeded_manifest=seeded,
            manifest_matcher=lambda expected, observed: expected == observed,
        )
    wrong = {"records": ["coherently-wrong"]}
    coherent = copy.deepcopy(documents)
    coherent["adapter_before"] = wrong
    coherent["adapter_after"] = wrong
    with pytest.raises(ValueError, match="model, adapter, or seeded-control"):
        module.validate_result_metadata(
            result, inputs, config=config, config_sha256="b" * 64,
            bindings=bindings, documents=coherent,
            accepted_adapter_manifest=adapter,
            accepted_seeded_manifest=seeded,
            manifest_matcher=lambda expected, observed: expected == observed,
        )
