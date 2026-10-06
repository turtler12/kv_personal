"""Full metadata-boundary tests for the calibration collector."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


subject = load("selected_layer_collect", HERE / "collect_calibration.py")
producer = load("selected_layer_producer_for_collector", HERE / "calibrate_layers.py")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def bind(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def stat_id(path: Path) -> dict[str, Any]:
    value = path.stat()
    return {
        "path": str(path), "bytes": value.st_size, "device": value.st_dev,
        "inode": value.st_ino, "mtime_ns": value.st_mtime_ns,
    }


def probe(documents: int, fit_samples: int) -> dict[str, Any]:
    matrix = [[0.0] * 40 for _ in range(32)]
    anchor = [0.0] * 40
    document_matrix = [[[0.0] * 40 for _ in range(32)] for _ in range(documents)]
    document_anchor = [[0.0] * 40 for _ in range(documents)]
    return {
        "k_r2": matrix, "v_r2": matrix, "anchor_k_r2": anchor,
        "anchor_v_r2": anchor, "lambdas": [1.0] * 32, "anchor_lambda": 1.0,
        "fit_samples": fit_samples, "eval_samples": documents * 8,
        "regularization_fraction": 0.01, "pooled_k_r2": matrix,
        "pooled_v_r2": matrix, "pooled_anchor_k_r2": anchor,
        "pooled_anchor_v_r2": anchor, "document_k_r2": document_matrix,
        "document_v_r2": document_matrix, "document_anchor_k_r2": document_anchor,
        "document_anchor_v_r2": document_anchor, "documents": documents,
        "samples_per_document": 8,
    }


def resource(stage: str, pid: int, *, admission: bool = False, cleanup: bool = False) -> dict[str, Any]:
    processes = [{"pid": subject.CUDA["protected_pid"], "used_bytes": 1 << 30}]
    if not admission and not cleanup:
        processes.append({"pid": pid, "used_bytes": 2 << 30})
    row: dict[str, Any] = {
        "stage": stage,
        "gpu": {"uuid": subject.CUDA["gpu_uuid"], "free_bytes": 60 << 30, "total_bytes": 80 << 30},
        "host_memory": {"available_bytes": 70 << 30, "process_rss_bytes": 1 << 30},
        "processes": processes,
        "own_bytes": 0 if admission or cleanup else 2 << 30,
        "free_disk_bytes": 40 << 30,
        "unix": 4.0,
    }
    if not admission:
        row.update(
            allocated_bytes=0 if cleanup else 1 << 30,
            reserved_bytes=0 if cleanup else 2 << 30,
            peak_allocated_bytes=3 << 30,
            peak_reserved_bytes=4 << 30,
        )
    return row


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "remote" / "calibration-v1"
    code = root / "code-v1"
    attempt = root / "attempt-v1"
    run = attempt / "run-v1"
    code.mkdir(parents=True)
    run.mkdir(parents=True)

    shutil.copyfile(HERE / "collect_calibration.py", code / "collect_calibration.py")
    (code / "calibrate_layers.py").write_text("# frozen driver\n")
    (code / "launch_calibration.py").write_text("# frozen launcher\n")
    helper_names = {
        "roster_runtime", "resource_guard", "mesh_architectures", "mesh_rendering",
        "transfer_runtime", "selected_layer_training", "fit_probe", "layer_metrics",
        "prepare_audit",
    }
    for name in helper_names:
        (code / f"{name}.py").write_text(f"# {name}\n")

    selected: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    physical_stats: list[dict[str, Any]] = []
    for index in range(128):
        path = tmp_path / "sources" / f"{index:04d}.pt"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"historical")
        observed = stat_id(path)
        split = "fit" if index < 32 else "selection" if index < 64 else "outer_diagnostic"
        flat = hashlib.sha256(f"flat-{index}".encode()).hexdigest()
        batch = hashlib.sha256(f"batch-{index}".encode()).hexdigest()
        case_id = f"case-{index:04d}"
        row = {
            "case_id": case_id, "calibration_split": split,
            "source_file": {"path": str(path), "bytes": path.stat().st_size, "sha256": "f" * 64},
            "source_stat_identity": observed, "source_shape": [32, 8, 8192],
            "target_prefix_tokens": 128, "target_prefix_ids_sha256": flat,
            "target_batch_ids_sha256": batch,
        }
        selected.append(row)
        source_rows.append({
            "case_id": case_id, "study_split": "training", "file": row["source_file"],
            "stat_identity": observed,
        })
        physical_stats.append(observed)
    for index in range(128, 2048):
        observed = {"path": f"/historical/{index}.pt", "bytes": 1, "device": 1, "inode": index + 100, "mtime_ns": 1}
        physical_stats.append(observed)
        source_rows.append({"case_id": f"case-{index:04d}", "study_split": "training", "file": {"path": observed["path"], "bytes": 1, "sha256": "e" * 64}, "stat_identity": observed})
    for index in range(2048, 2112):
        observed = {"path": f"/dev/{index}.pt", "bytes": 1, "device": 1, "inode": index + 100, "mtime_ns": 1}
        source_rows.append({"case_id": f"case-{index:04d}", "study_split": "dev", "file": {"path": observed["path"], "bytes": 1, "sha256": "d" * 64}, "stat_identity": observed})

    data = {
        "schema": "olmo-granite-selected-layer-calibration-data/v1",
        "counts": {"total": 128, "fit": 32, "selection": 32, "outer_diagnostic": 64, "per_bucket": 64},
        "records": selected, **subject.FLAGS,
    }
    source_manifest = {"schema": "olmo-granite-route-source-combined-manifest/v1", "records": source_rows, **subject.FLAGS}
    physical = {
        "schema": "olmo-granite-route-training-physical-closure/v1",
        "verdict": "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE",
        "historical_source_files_rehashed": 0,
        "source_stat_identities": physical_stats, **subject.FLAGS,
    }
    accepted_model = {"finite": True, "parameter_count": 1}
    metadata: dict[str, Path] = {}
    for name, value in {
        "calibration-data-v1.json": data, "cases-v1.json": {"schema": "cases/v1"},
        "source-manifest.json": source_manifest, "training-physical.json": physical,
        "manifest.json": {"schema": "manifest/v1"}, "PLAN.md": "fixed plan\n",
        "prospective.json": {"schema": "prospective/v1"},
        "approval.json": {"schema": "approval/v1"}, "preparer.py": "# preparer\n",
        "accepted-model.json": accepted_model,
    }.items():
        path = code / name
        write(path, value)
        metadata[name] = path

    lock_path = tmp_path / "lock"
    lock_path.write_text("lock")
    lock_stat = lock_path.stat()
    lock = {"path": str(lock_path), "device": lock_stat.st_dev, "inode": lock_stat.st_ino}
    monkeypatch.setattr(subject, "LOCK", lock)
    code_bindings = {
        "driver": bind(code / "calibrate_layers.py"),
        "launcher": bind(code / "launch_calibration.py"),
        "collector": bind(code / "collect_calibration.py"),
    }
    config = {
        "schema": "olmo-granite-selected-layer-calibration-config/v1", "worker_id": "h100",
        "seed": 2026100304, "helpers": {name: bind(code / f"{name}.py") for name in helper_names},
        "code": code_bindings, "calibration_data": bind(metadata["calibration-data-v1.json"]),
        "cases": bind(metadata["cases-v1.json"]), "source_manifest": bind(metadata["source-manifest.json"]),
        "training_physical_closure": bind(metadata["training-physical.json"]),
        "manifest": bind(metadata["manifest.json"]), "plan": bind(metadata["PLAN.md"]),
        "prospective_inputs": bind(metadata["prospective.json"]),
        "prospective_approval": bind(metadata["approval.json"]), "preparer": bind(metadata["preparer.py"]),
        "target_snapshot": "/models/granite", "accepted_target_model_manifest": bind(metadata["accepted-model.json"]),
        "algorithm": subject.ALGORITHM, "cuda": subject.CUDA, "lock": lock,
        "output_root": str(attempt), "timeout_seconds": 1800, "inner_timeout_seconds": 1680,
        "tensor_budget": {"metadata_max_bytes": 256 << 20, "disk_reserve_bytes": 30 << 30, "tensor_files_created": 0},
        "flags": subject.FLAGS,
    }
    config_path = code / "protocol-h100-v1.json"
    write(config_path, config)
    config_sha = subject.sha256(config_path)
    pid, monitor_pid = 999_991, 999_992

    selection = probe(32, 256)
    outer = probe(64, 512)
    mapping = {"source_by_target": [0] * 40, "strategy": "monotone_maximum_sum", "source_layers": 32, "target_layers": 40, "train_documents": 32}
    baseline_ids = [round(target * 31 / 39) for target in range(40)]
    baseline = {"source_by_target": baseline_ids, "strategy": "normalized_depth", "source_layers": 32, "target_layers": 40, "train_documents": 0}
    frozen = {
        "schema": "olmo-granite-selected-layer-frozen-mapping/v1", "mapping": mapping,
        "normalized_depth": baseline, "fit_case_ids": [row["case_id"] for row in selected[:32]],
        "selection_case_ids": [row["case_id"] for row in selected[32:64]],
        "source_stat_identities": [row["source_stat_identity"] for row in selected],
        "case_ids_sha256": subject._canonical([row["case_id"] for row in selected]),
        "algorithm": subject.ALGORITHM, "outer_cases_opened": False,
        "selection_probe": selection, **subject.FLAGS,
    }
    write(run / "FROZEN-MAPPING.json", frozen)
    features = {
        "schema": "olmo-granite-selected-layer-calibration-features-destroyed/v1",
        "case_feature_sets_destroyed": 128, "tensor_files_created": 0,
        "outer_diagnostic_read_after_mapping_freeze": True, **subject.FLAGS,
    }
    write(run / "FEATURES-DESTROYED.json", features)
    comparisons = {
        name: {kind: {"per_layer_r2": [0.0] * 40, "mean_r2": 0.0, "anchor_mean_r2": 0.0, "paired_document_r2": [0.0] * 64} for kind in ("k", "v")}
        for name in ("primary_monotone", "normalized_depth")
    }
    evidence = []
    for row in selected:
        trace = {
            "model_id": "granite", "process_id": pid, "model_artifacts_sha256": "a" * 64,
            "input_tokens": 128, "input_ids_sha256": row["target_batch_ids_sha256"],
            "cache_present": False, "cache_seq_length": 0, "prefix_tokens_forwarded": 128,
            "used_native_prefix": True, "generated_native_prefix": True,
            "purpose": "selected-layer-calibration-prefix",
        }
        evidence.append({
            "case_id": row["case_id"], "positions": list(range(8)),
            "alignment_sha256": "b" * 64, "target_trace": [trace],
            "target_prefix_ids_sha256": row["target_prefix_ids_sha256"],
            "target_batch_ids_sha256": row["target_batch_ids_sha256"],
            "source_shape": [32, 8, 8192], "aligned_shape": [32, 8, 8192],
            "target_shape": [40, 8, 2048],
        })
    input_names = {
        "calibration_data", "cases", "source_manifest", "training_physical_closure",
        "manifest", "plan", "prospective_inputs", "prospective_approval", "preparer",
        "accepted_target_model_manifest",
    }
    result = {
        "mapping": mapping, "normalized_depth": baseline,
        "selection_score_matrix": [[0.0] * 40 for _ in range(32)],
        "outer_probe": outer, "comparisons": comparisons,
        "schema": "olmo-granite-selected-layer-calibration-result/v1",
        "config_sha256": config_sha, "frozen_mapping": bind(run / "FROZEN-MAPPING.json"),
        "cases": 128, "inputs": {name: config[name] for name in input_names}, "code": code_bindings,
        "target_prefix_forwards": 128, "suffix_forwards": 0, "tensor_files_created": 0,
        "feature_evidence": evidence, "features_destroyed": bind(run / "FEATURES-DESTROYED.json"),
        "training_performed": False, "dev_evaluation_performed": False, **subject.FLAGS,
    }
    write(run / "result.json", result)
    write(run / "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
    write(run / "RUN.json", {"schema": "olmo-granite-selected-layer-calibration-run/v1", "pid": pid, "config_sha256": config_sha, **subject.FLAGS})
    runtime = {
        "schema": "olmo-granite-selected-layer-calibration-runtime-controls/v1",
        "seed": 2026100304, "cuda_seeded": True, "cublas_workspace_config": ":4096:8",
        "cuda_visible_devices": subject.CUDA["gpu_uuid"], "deterministic_algorithms": True,
        "matmul_allow_tf32": False, "cudnn_allow_tf32": False,
        "allocator_limit_bytes": subject.CUDA["allocator_limit_bytes"],
        "device_total_memory": 80 << 30, **subject.FLAGS,
    }
    write(run / "runtime-controls.json", runtime)
    write(run / "model-before.json", accepted_model)
    write(run / "model-after.json", accepted_model)
    rows = [
        resource("admission", pid, admission=True), resource("calibration-1", pid),
        resource("calibration-64", pid), resource("mapping-frozen-before-outer", pid),
        resource("completed", pid, cleanup=True),
    ]
    (run / "resources.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    write(run / "WORK-COMPLETE.json", {
        "schema": "olmo-granite-selected-layer-calibration-work-complete/v1",
        "result": bind(run / "result.json"), "cleanup": bind(run / "cleanup.json"), **subject.FLAGS,
    })
    launch = {"pid": pid, "monitor_pid": monitor_pid, "started_unix": 2.0, "timeout_seconds": 1800, "config_sha256": config_sha, "cublas_workspace_config": ":4096:8", **subject.FLAGS}
    dispatch = {"schema": "olmo-granite-selected-layer-calibration-dispatch/v1", "monitor_pid": monitor_pid, "unix": 1.0, "config_sha256": config_sha, "output": str(run), **subject.FLAGS}
    write(attempt / "dispatch.json", dispatch)
    write(attempt / "monitor-launch.json", {
        **dispatch,
        "schema": "olmo-granite-selected-layer-calibration-monitor-launch/v1",
        "arguments": [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            str(code / "launch_calibration.py"), "--config", str(config_path),
            "--config-sha256", config_sha, "--monitor",
        ],
    })
    write(attempt / "launch.json", launch)
    write(attempt / "exit.json", {**launch, "finished_unix": 3.0, "returncode": 0, "timed_out": False, "signals_received": [], "signals_sent": [], "child_reaped": True})
    (attempt / "monitor.log").write_text("")
    (attempt / "run.log").write_text("")

    monkeypatch.setattr(subject.subprocess, "check_output", lambda *_args, **_kwargs: f'{subject.CUDA["gpu_uuid"]}, {subject.CUDA["protected_pid"]}, 1024\n')
    installed = {name: subject.sha256(code / name) for name in ("collect_calibration.py", "calibrate_layers.py", "launch_calibration.py")}
    return root, installed


def test_full_producer_shaped_metadata_fixture_reaches_physical_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert subject.sha256(HERE / "calibrate_layers.py") == "862b9e41fd56de5c5f256f6e89d9733cf313a0597c68006bfff63890fa58fc72"
    root, installed = fixture(tmp_path, monkeypatch)
    payload = subject.remote_collect(root, installed)
    closure = payload["closure"]
    assert closure["source_files_statted"] == 128
    assert closure["historical_source_files_rehashed"] == 0
    assert closure["tensor_files_created"] == 0
    assert closure["historical_tensor_files_rehashed"] == 0
    assert closure["metadata_files"] == 16
    assert len(payload["files"]) == 16
    assert not any(name.endswith(".pt") for name in payload["files"])


def test_full_fixture_rejects_changed_mapping_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, installed = fixture(tmp_path, monkeypatch)
    frozen_path = root / "attempt-v1/run-v1/FROZEN-MAPPING.json"
    frozen = json.loads(frozen_path.read_text())
    frozen["mapping"]["source_by_target"] = [1] * 40
    write(frozen_path, frozen)
    path = root / "attempt-v1/run-v1/result.json"
    value = json.loads(path.read_text())
    value["mapping"]["source_by_target"] = [1] * 40
    value["frozen_mapping"] = bind(frozen_path)
    write(path, value)
    work = json.loads((root / "attempt-v1/run-v1/WORK-COMPLETE.json").read_text())
    work["result"] = bind(path)
    write(root / "attempt-v1/run-v1/WORK-COMPLETE.json", work)
    with pytest.raises(ValueError, match="dynamic-programming"):
        subject.remote_collect(root, installed)


def test_resource_contract_rejects_active_row_without_allocator_receipts() -> None:
    row = resource("calibration-1", 999_991)
    del row["peak_reserved_bytes"]
    with pytest.raises(ValueError, match="fields"):
        subject._resource_row(row, pid=999_991, admission=False)


def test_collector_never_hashes_or_transports_tensor_files() -> None:
    text = (HERE / "collect_calibration.py").read_text()
    assert 'path.suffix == ".pt"' in text
    assert '"historical_source_files_rehashed": 0' in text
    assert '"historical_tensor_files_rehashed": 0' in text
    assert '"contains_tensors": False' in text
    compile(subject.REMOTE_BOOTSTRAP, "<remote-bootstrap>", "exec")
