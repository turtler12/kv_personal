from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_capture")
operate.ROOT = HERE / "capture-v1"  # type: ignore[attr-defined]
operate.REMOTE = Path("/remote/matched-fresh/capture-v1")  # type: ignore[attr-defined]
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate_capture"] = operate
SPEC = importlib.util.spec_from_file_location(
    "matched_fresh_capture_collect", HERE / "collect_capture_transport_v2.py"
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)

PRODUCER_SPEC = importlib.util.spec_from_file_location(
    "matched_fresh_capture_phase_test", HERE / "capture_phase.py"
)
assert PRODUCER_SPEC is not None and PRODUCER_SPEC.loader is not None
producer = importlib.util.module_from_spec(PRODUCER_SPEC)
PRODUCER_SPEC.loader.exec_module(producer)


def bind(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stat_identity(path: Path) -> dict[str, Any]:
    value = path.stat()
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def test_all_new_manifest_is_exact_dev_first_train() -> None:
    ids = [f"case-{index:04d}" for index in range(1024)]
    records = [
        {
            "case_id": case_id,
            "order_index": index,
            "provenance": "matched_fresh_new_source_capture",
            "content_hash_computed_once_at_finalization": True,
        }
        for index, case_id in enumerate(ids)
    ]
    combined = {
        "schema": "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1",
        "records": records,
        "case_ids_sha256": subject.canonical(ids),
        "total_cases": 1024,
        "training_cases": 960,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 1024,
        "new_bytes": 1024,
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 1024,
        "source_model": {"alias": "qwen3"},
        "content_dtype": "float32",
        "source_only": True,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **subject.FLAGS,
    }
    assert len(subject.validate_combined_manifest(combined, ids)) == 1024
    combined["records"][64]["provenance"] = "accepted_fit_reuse"
    with pytest.raises(ValueError, match="provenance"):
        subject.validate_combined_manifest(combined, ids)


def test_hashes_only_new_files_once_and_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths = []
    for index in range(8):
        path = tmp_path / f"{index:04d}.pt"
        path.write_bytes(bytes([index]) * (index + 1))
        paths.append(path)
    records = [{"file": bind(path)} for path in paths]
    original = subject.sha256
    calls: dict[Path, int] = {}

    def counted(path: Path) -> str:
        calls[path] = calls.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "sha256", counted)
    assert [row["path"] for row in subject.hash_new_files(records)] == [
        str(path) for path in paths
    ]
    assert calls == {path: 1 for path in paths}


def test_remote_checker_is_metadata_first_and_never_transports_tensors() -> None:
    source = subject.REMOTE_CHECK
    compile(source, "<matched-fresh-capture-remote-check>", "exec")
    assert "signal.alarm(3600)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
    assert "range(1,1025)" in source
    assert "'new_tensor_files_rehashed':1024" in source
    assert "'historical_tensor_files_rehashed':0" in source
    assert "metadata[name]=base64.b64encode(raw).decode('ascii')" in source
    assert "if path.is_file() and path.suffix!='.pt'" in source
    assert "exec(compile(snapshot(phase_path)" in source
    assert "exec_module(phase)" not in source


def test_main_preserves_raw_metadata_bytes_and_transports_no_tensors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    staged = tmp_path / "capture_phase.py"
    staged.write_text("driver\n")
    write(
        root / "upload-manifest-v1.json",
        {
            "files": {
                "capture_phase.py": bind(staged),
                "protocol-gh200-v1.json": {"sha256": "a" * 64},
            }
        },
    )
    raw = b"first\r\nsecond\n"
    response = SimpleNamespace(stdout=local_response({"run.log": raw}))
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def remote(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return response

    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(
        subject.operate, "REMOTE", Path("/remote/matched-fresh/capture-v1")
    )
    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    subject.main()
    assert (root / "retrieved-capture-v1/run.log").read_bytes() == raw
    assert calls[0][1]["timeout"] == 3600


def build_remote_fixture(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    # Reuse the producer's real synthetic-cohort fixture, then make prefixes tiny so
    # the deployed checker remains fast while exercising all 1,024 rows.
    test_spec = importlib.util.spec_from_file_location(
        "matched_fresh_capture_phase_fixtures", HERE / "test_capture_phase.py"
    )
    assert test_spec is not None and test_spec.loader is not None
    fixtures = importlib.util.module_from_spec(test_spec)
    test_spec.loader.exec_module(fixtures)
    config, data = fixtures.fixture(tmp_path / "inputs")
    for index, row in enumerate([*data["validation_cases"], *data["training_cases"]]):
        ids = [index + 1]
        check = row["render_checks"]["qwen3"]
        check["prefix_tokens"] = 1
        check["prefix_ids"] = {"count": 1, "sha256": producer.canonical(ids)}
    raw_bytes = 1024 * 36 * 2048 * 4
    data["source_prefix_tokens_total"] = 1024
    data["projected_source_capture_raw_bytes"] = raw_bytes
    data["storage_projection"]["source_capture_raw_bytes"] = raw_bytes
    data["payload_sha256"] = producer.canonical(
        {key: value for key, value in data.items() if key != "payload_sha256"}
    )
    data_path = Path(config["data"]["path"])
    write(data_path, data)
    acceptance_path = Path(config["data_acceptance"]["path"])
    acceptance = json.loads(acceptance_path.read_text())
    acceptance["cases"] = bind(data_path)
    write(acceptance_path, acceptance)
    source_max = raw_bytes + (1024 * (2 << 20)) + math.ceil(raw_bytes * 0.10)
    config["data"] = bind(data_path)
    config["data_acceptance"] = bind(acceptance_path)
    config["capture"].update(
        total_source_tokens=1024,
        new_source_tokens=1024,
        total_raw_bytes=raw_bytes,
        new_raw_bytes=raw_bytes,
    )
    config["tensor_budget"].update(
        source_raw_bytes=raw_bytes, source_serialized_bytes_maximum=source_max
    )

    prior = HERE.parents[1] / "qwen-granite-generalization-v1"
    relocated_base = json.loads((prior / "protocol-gh200-v1.json").read_text())
    for name in relocated_base["helpers"]:
        relocated_base["helpers"][name] = bind(prior / "upload-v1" / f"{name}.py")
    relocated_base["manifest"] = bind(prior / "upload-v1/roster-manifest-v1.json")
    relocated_base_path = tmp_path / "relocated-base-config.json"
    write(relocated_base_path, relocated_base)
    config["base_config"] = bind(relocated_base_path)

    root = tmp_path / "remote"
    code = root / "code-v1"
    run = root / "attempt-v1/run-v1"
    new_dir = run / "source/new"
    new_dir.mkdir(parents=True)
    installed: dict[str, str] = {}
    for name in ("capture_phase.py", "launch_capture.py", "collect_capture.py"):
        target = code / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((HERE / name).read_bytes())
        installed[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    config["code"] = {
        name.removesuffix(".py")
        .replace("capture_phase", "driver")
        .replace("launch_capture", "launcher")
        .replace("collect_capture", "collector"): bind(code / name)
        for name in ("capture_phase.py", "launch_capture.py", "collect_capture.py")
    }
    config["output_root"] = str(root / "attempt-v1")
    config_path = code / "protocol-gh200-v1.json"
    write(config_path, config)
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    installed["protocol-gh200-v1.json"] = config_sha
    ordered = [*data["validation_ids"], *data["operative_training_ids"]]
    pid, monitor_pid = 999_999_991, 999_999_992
    times = {"dispatch": 1.0, "launch": 2.0, "run": 3.0, "work": 5.0, "end": 6.0}
    flags = dict(subject.FLAGS)
    dispatch = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": times["dispatch"],
        "config_sha256": config_sha,
        "output": str(run),
        **flags,
    }
    write(root / "attempt-v1/dispatch.json", dispatch)
    write(
        root / "attempt-v1/monitor-launch.json",
        {
            **dispatch,
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-monitor-launch/v1",
            "arguments": ["python"],
        },
    )
    launch = {
        "pid": pid,
        "monitor_pid": monitor_pid,
        "started_unix": times["launch"],
        "timeout_seconds": 3600.0,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    write(root / "attempt-v1/launch.json", launch)
    write(
        root / "attempt-v1/exit.json",
        {
            **launch,
            "finished_unix": times["end"],
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    (root / "attempt-v1/monitor.log").write_bytes(b"monitor\r\n")
    (root / "attempt-v1/run.log").write_bytes(b"run\r\n")
    write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-run/v1",
            "pid": pid,
            "started_unix": times["run"],
            "config_sha256": config_sha,
            **flags,
        },
    )
    model_manifest = {"tensor_count": 0, "finite": True, "tensors": []}
    model_manifest["manifest_sha256"] = producer.canonical(
        {key: model_manifest[key] for key in ("tensor_count", "finite", "tensors")}
    )
    write(run / "parameter-before.json", model_manifest)
    write(run / "parameter-after.json", model_manifest)
    records = []
    prefix_ids_by_case = {
        row["id"]: [index + 1]
        for index, row in enumerate(
            [*data["validation_cases"], *data["training_cases"]]
        )
    }
    for index, case_id in enumerate(ordered):
        case = next(
            row
            for row in [*data["validation_cases"], *data["training_cases"]]
            if row["id"] == case_id
        )
        tensor = new_dir / f"{index:04d}.pt"
        tensor.write_bytes(bytes([index % 251]))
        ids = prefix_ids_by_case[case_id]
        digest = producer.canonical([ids])
        geometry = {
            "schema_version": "mesh-render-geometry/v1",
            "token_count": 1,
            "character_count": 1,
            "region_count": 1,
            "regions": [
                {
                    "kind": "semantic",
                    "name": "document",
                    "char_start": 0,
                    "char_end": 1,
                    "added_points": [],
                    "token_pieces": [{"token": 0}],
                }
            ],
        }
        proof = {
            "consumed_input_ids": ids,
            "input_ids_sha256": digest,
            "input_tokens": 1,
            "resulting_cache_tokens": 1,
        }
        trace = [
            {
                "model_id": "qwen3",
                "purpose": "source-prefix-capture",
                "process_id": pid,
                "input_tokens": 1,
                "input_ids_sha256": digest,
                "cache_present": False,
                "cache_seq_length": 0,
                "prefix_tokens_forwarded": 1,
                "generated_native_prefix": True,
                "used_native_prefix": True,
                "model_artifacts_sha256": config["model"]["artifact_manifest_sha256"],
            }
        ]
        records.append(
            {
                "case_id": case_id,
                "order_index": index,
                "study_split": case["study_split"],
                "provenance": "matched_fresh_new_source_capture",
                "file": bind(tensor),
                "stat_identity": stat_identity(tensor),
                "shape": [36, 1, 2048],
                "dtype": "torch.float32",
                "article_sha256": case["article_sha256"],
                "source_model_identity": config["model"]["identity"],
                "source_artifact_manifest_sha256": config["model"][
                    "artifact_manifest_sha256"
                ],
                "source_geometry": geometry,
                "render_check": case["render_checks"]["qwen3"],
                "prefix_ids_sha256": producer.canonical(ids),
                "source_only_trace": trace,
                "prefill_proof": proof,
                "content_hash_computed_once_at_finalization": True,
                **flags,
            }
        )
    journal = run / "source/new-captures.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in records
        )
    )
    new_bytes = sum(row["file"]["bytes"] for row in records)
    combined = {
        "schema": "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1",
        "records": records,
        "case_ids_sha256": producer.canonical(ordered),
        "total_cases": 1024,
        "training_cases": 960,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 1024,
        "new_bytes": new_bytes,
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 1024,
        "source_model": config["model"],
        "content_dtype": "float32",
        "source_only": True,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **flags,
    }
    write(run / "source/combined-manifest.json", combined)
    write(
        run / "source/SOURCE-CAPTURES-FROZEN.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-captures-frozen/v1",
            "manifest": bind(run / "source/combined-manifest.json"),
            "new_manifest": bind(journal),
            "new_files": 1024,
            "new_bytes": new_bytes,
            "source_only": True,
            "target_model_loaded": False,
            "training_performed": False,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            "frozen_unix": 4.5,
            **flags,
        },
    )
    write(
        run / "tensor-inventory.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-tensor-inventory/v1",
            "records": [
                {"case_id": row["case_id"], "file": row["file"]} for row in records
            ],
            "files": 1024,
            "bytes": new_bytes,
            "new_content_hashes_computed_once_at_finalization": True,
            "historical_content_rehashed": False,
            **flags,
        },
    )
    gpu = {
        "uuid": config["cuda"]["gpu_uuid"],
        "free_bytes": 60 << 30,
        "total_bytes": 102625181696,
    }
    host = {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30}
    write(
        run / "admission.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-admission/v1",
            "gpu": gpu,
            "host_memory": host,
            "processes": [],
            "own_bytes": 0,
            "free_disk_bytes": config["tensor_budget"]["minimum_free_bytes"],
            "unix": 3.1,
        },
    )
    write(
        run / "storage-admission.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-storage-admission/v1",
            "source_serialized_bytes_maximum": config["tensor_budget"][
                "source_serialized_bytes_maximum"
            ],
            "study_serialized_bytes_maximum": config["tensor_budget"][
                "study_serialized_bytes_maximum"
            ],
            "minimum_free_bytes": config["tensor_budget"]["minimum_free_bytes"],
            "reserve_bytes": 30 << 30,
            "free_bytes": config["tensor_budget"]["minimum_free_bytes"],
            "passed": True,
            **flags,
        },
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-runtime-controls/v1",
            "seed": 2026100222,
            "cuda_seeded": True,
            "cublas_workspace_config": ":4096:8",
            "cuda_visible_devices": config["cuda"]["gpu_uuid"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": 44 << 30,
            "device_total_memory": 101468602368,
            **flags,
        },
    )

    def resource(stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "gpu": gpu,
            "host_memory": host,
            "processes": [{"pid": pid, "used_bytes": 1 << 30}],
            "own_bytes": 1 << 30,
            "free_disk_bytes": 40 << 30,
            "unix": 3.5,
            "allocated_bytes": 1,
            "reserved_bytes": 2,
            "peak_allocated_bytes": 3,
            "peak_reserved_bytes": 4,
        }

    stages = [
        "source-model-loaded",
        *[f"source-{index}-before-write" for index in range(1, 1025)],
        "source-captures-frozen",
    ]
    (run / "resources.jsonl").write_text(
        "".join(
            json.dumps(resource(stage), sort_keys=True, separators=(",", ":")) + "\n"
            for stage in stages
        )
    )
    write(
        run / "source/timings.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-timings/v1",
            "model_load_seconds": 1.0,
            "parameter_manifest_before_seconds": 0.1,
            "capture_seconds": 2.0,
            "parameter_manifest_after_seconds": 0.1,
            "total_seconds": 4.0,
            **flags,
        },
    )
    write(
        run / "source-cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    result = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-result/v1",
        "config_sha256": config_sha,
        "total_cases": 1024,
        "training_cases": 960,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 1024,
        "new_bytes": new_bytes,
        "runtime_seconds": 4.0,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        "model_frozen": True,
        **{
            key: config[key]
            for key in (
                "base_driver",
                "base_config",
                "data",
                "data_acceptance",
                "plan",
                "prospective_inputs",
                "plan_approval",
            )
        },
        "admission": bind(run / "admission.json"),
        "storage_admission": bind(run / "storage-admission.json"),
        "runtime_controls": bind(run / "runtime-controls.json"),
        "parameter_before": bind(run / "parameter-before.json"),
        "parameter_after": bind(run / "parameter-after.json"),
        "resources": bind(run / "resources.jsonl"),
        "timings": bind(run / "source/timings.json"),
        "new_captures": bind(journal),
        "combined_manifest": bind(run / "source/combined-manifest.json"),
        "captures_frozen": bind(run / "source/SOURCE-CAPTURES-FROZEN.json"),
        "tensor_inventory": bind(run / "tensor-inventory.json"),
        "cleanup": bind(run / "source-cleanup.json"),
        "strict_zero": True,
        **flags,
    }
    write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-work-complete/v1",
            "pid": pid,
            "completed_unix": times["work"],
            "config_sha256": config_sha,
            "result": bind(run / "result.json"),
            **flags,
        },
    )
    return root, installed


def run_remote(
    root: Path, installed: dict[str, str], mutation: str = ""
) -> subprocess.CompletedProcess[str]:
    script = subject.REMOTE_CHECK.replace(
        "validated=phase.validate_config(config)",
        "phase.OUTPUT_ROOT=str(parent); phase.FROZEN_SHA256S['base_config']=config['base_config']['sha256']; validated=phase.validate_config(config)",
    )
    lock = "with pathlib.Path(config['lock']['path']).open('r') as lock:\n identity=os.fstat(lock.fileno())\n if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock changed')\n fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)"
    script = script.replace(lock, "pass # mocked physical lock interface")
    script = script.replace(
        "raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)",
        "raw='' # mocked physical GPU owner query",
    )
    script = script.replace(
        "config=read(config_path); config_sha=sha(config_path)",
        "config=read(config_path); config_sha=sha(config_path)" + mutation,
    )
    return subprocess.run(
        [sys.executable, "-c", script, str(root), json.dumps(installed)],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def test_actual_deployed_remote_checker_happy_and_hostile_paths(tmp_path: Path) -> None:
    root, installed = build_remote_fixture(tmp_path)
    result = run_remote(root, installed)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["closure"]["torch_device_total_memory_bytes"] == 101468602368
    assert payload["closure"]["nvidia_total_memory_bytes"] == 102625181696
    assert (
        payload["closure"]["torch_device_total_memory_bytes"]
        != payload["closure"]["nvidia_total_memory_bytes"]
    )
    assert payload["closure"]["new_tensor_files_rehashed"] == 1024
    assert len(payload["closure"]["new_tensor_bindings"]) == 1024
    assert set(payload["files"]) == set(payload["closure"]["files"])
    assert "prehash-metadata-validated" in result.stderr
    decoded, closure = subject.decode_remote_payload(
        result.stdout.encode(), installed, root
    )
    published = tmp_path / "decoded-remote-response"
    subject.publish_metadata_tree(published, decoded)
    assert (published / "run-v1/result.json").is_file()
    assert closure["current_collector_tensor_file_hashes"] == 1024
    assert closure["total_collector_tensor_file_hashes"] == 2048
    assert closure["total_tensor_file_hash_observations"] == 3072

    resources = root / "attempt-v1/run-v1/resources.jsonl"
    rows = resources.read_text().splitlines()
    bad = json.loads(rows[1])
    bad["peak_reserved_bytes"] = (44 << 30) + 1
    rows[1] = json.dumps(bad)
    resources.write_text("\n".join(rows) + "\n")
    result_path = root / "attempt-v1/run-v1/result.json"
    result_row = json.loads(result_path.read_text())
    result_row["resources"] = bind(resources)
    write(result_path, result_row)
    work_path = root / "attempt-v1/run-v1/WORK-COMPLETE.json"
    work_row = json.loads(work_path.read_text())
    work_row["result"] = bind(result_path)
    write(work_path, work_row)
    failed = run_remote(root, installed)
    assert failed.returncode != 0
    assert "resource cap changed" in failed.stderr


def rebind_resources(root: Path) -> None:
    run = root / "attempt-v1/run-v1"
    result_path = run / "result.json"
    result_row = json.loads(result_path.read_text())
    result_row["resources"] = bind(run / "resources.jsonl")
    write(result_path, result_row)
    work_path = run / "WORK-COMPLETE.json"
    work_row = json.loads(work_path.read_text())
    work_row["result"] = bind(result_path)
    write(work_path, work_row)


def rebind_runtime_controls(root: Path) -> None:
    run = root / "attempt-v1/run-v1"
    result_path = run / "result.json"
    result_row = json.loads(result_path.read_text())
    result_row["runtime_controls"] = bind(run / "runtime-controls.json")
    write(result_path, result_row)
    work_path = run / "WORK-COMPLETE.json"
    work_row = json.loads(work_path.read_text())
    work_row["result"] = bind(result_path)
    write(work_path, work_row)


def test_deployed_remote_checker_requires_stable_nvidia_total(tmp_path: Path) -> None:
    root, installed = build_remote_fixture(tmp_path)
    resources = root / "attempt-v1/run-v1/resources.jsonl"
    rows = [json.loads(line) for line in resources.read_text().splitlines()]
    rows[17]["gpu"]["total_bytes"] += 1
    resources.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    )
    rebind_resources(root)
    failed = run_remote(root, installed)
    assert failed.returncode != 0
    assert "resource cap changed" in failed.stderr
    assert "prehash-metadata-validated" not in failed.stderr


def test_deployed_remote_checker_requires_torch_total_above_allocator(
    tmp_path: Path,
) -> None:
    root, installed = build_remote_fixture(tmp_path)
    controls = root / "attempt-v1/run-v1/runtime-controls.json"
    row = json.loads(controls.read_text())
    row["device_total_memory"] = 44 << 30
    write(controls, row)
    rebind_runtime_controls(root)
    failed = run_remote(root, installed)
    assert failed.returncode != 0
    assert "runtime controls changed" in failed.stderr
    assert "prehash-metadata-validated" not in failed.stderr


def test_deployed_remote_checker_rejects_dispatch_after_launch(tmp_path: Path) -> None:
    root, installed = build_remote_fixture(tmp_path)
    for name in ("dispatch.json", "monitor-launch.json"):
        path = root / "attempt-v1" / name
        row = json.loads(path.read_text())
        row["unix"] = 99.0
        write(path, row)
    failed = run_remote(root, installed)
    assert failed.returncode != 0
    assert "lifecycle chronology changed" in failed.stderr
    assert "prehash-metadata-validated" not in failed.stderr


@pytest.mark.parametrize(
    "mutation",
    (
        "negative",
        "nonfinite",
        "out_of_range",
        "unordered",
        "duplicate_pid",
        "gpu_inconsistent",
    ),
)
def test_deployed_remote_checker_rejects_malformed_resource_evidence(
    tmp_path: Path, mutation: str
) -> None:
    root, installed = build_remote_fixture(tmp_path)
    resources = root / "attempt-v1/run-v1/resources.jsonl"
    rows = [json.loads(line) for line in resources.read_text().splitlines()]
    if mutation == "negative":
        rows[1]["allocated_bytes"] = -1
    elif mutation == "nonfinite":
        rows[1]["unix"] = float("nan")
    elif mutation == "out_of_range":
        rows[1]["unix"] = 6.0
    elif mutation == "unordered":
        rows[1]["unix"] = 3.6
        rows[2]["unix"] = 3.5
    elif mutation == "duplicate_pid":
        rows[1]["processes"].append(dict(rows[1]["processes"][0]))
        rows[1]["own_bytes"] *= 2
    else:
        rows[1]["gpu"]["free_bytes"] = rows[1]["gpu"]["total_bytes"] + 1
    resources.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        )
    )
    rebind_resources(root)
    failed = run_remote(root, installed)
    assert failed.returncode != 0
    assert (
        "resource cap changed" in failed.stderr
        or "resource chronology changed" in failed.stderr
    )
    assert "prehash-metadata-validated" not in failed.stderr


def test_deployed_remote_checker_rejects_new_tensor_replacement_after_metadata(
    tmp_path: Path,
) -> None:
    root, installed = build_remote_fixture(tmp_path)
    tensor = root / "attempt-v1/run-v1/source/new/0000.pt"
    replacement = tensor.with_suffix(".replacement")
    replacement.write_bytes(b"z")
    os.replace(replacement, tensor)
    failed = run_remote(root, installed)
    assert failed.returncode != 0
    assert "prehash-metadata-validated" in failed.stderr
    assert "new source tensor stat changed" in failed.stderr


def local_response(raw_files: dict[str, bytes]) -> str:
    remote = Path("/remote/matched-fresh/capture-v1")
    complete = {name: b"metadata\n" for name in subject.METADATA_NAMES}
    complete.update(raw_files)
    bindings = {
        name: {
            "path": str(remote / "attempt-v1" / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        for name, raw in complete.items()
    }
    tensor_bindings = [
        {
            "path": str(remote / f"attempt-v1/run-v1/source/new/{index:04d}.pt"),
            "bytes": 1,
            "sha256": f"{index % 16:x}" * 64,
        }
        for index in range(1024)
    ]
    closure = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1",
        "verdict": "PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "unix": 1.0,
        "config": {
            "path": str(remote / "code-v1/protocol-gh200-v1.json"),
            "bytes": 1,
            "sha256": "a" * 64,
        },
        "result": bindings["run-v1/result.json"],
        "work": bindings["run-v1/WORK-COMPLETE.json"],
        "exit": bindings["exit.json"],
        "installed": {
            "capture_phase.py": hashlib.sha256(b"driver\n").hexdigest(),
            "protocol-gh200-v1.json": "a" * 64,
        },
        "device_totals_contract_note": subject.DEVICE_TOTALS_CONTRACT_NOTE,
        "torch_device_total_memory_bytes": 101468602368,
        "nvidia_total_memory_bytes": 102625181696,
        "prehash_metadata_validated": True,
        "new_tensor_files_rehashed": 1024,
        "new_tensor_bytes_rehashed": 1024,
        "new_tensor_bindings": tensor_bindings,
        "producer_tensor_file_hashes": 1024,
        "failed_collector_tensor_file_hashes": 1024,
        "current_collector_tensor_file_hashes": 1024,
        "total_collector_tensor_file_hashes": 2048,
        "total_tensor_file_hash_observations": 3072,
        "historical_tensor_files_statted": 0,
        "historical_tensor_files_rehashed": 0,
        "historical_tensor_files_transported": 0,
        "task_pids_absent": [101, 102],
        "original_lock_released": True,
        "external_owner_baseline": [],
        "strict_zero_cleanup": True,
        "files": bindings,
        "contains_tensors": False,
        **subject.FLAGS,
    }
    return json.dumps(
        {
            "files": {
                name: base64.b64encode(raw).decode("ascii")
                for name, raw in complete.items()
            },
            "closure": closure,
        }
    )


def local_collection_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, response_stdout: str
) -> tuple[Path, list[int]]:
    root = tmp_path / "capture-v1"
    root.mkdir()
    staged = tmp_path / "capture_phase.py"
    staged.write_text("driver\n")
    write(
        root / "upload-manifest-v1.json",
        {
            "files": {
                "capture_phase.py": bind(staged),
                "protocol-gh200-v1.json": {"sha256": "a" * 64},
            }
        },
    )
    calls: list[int] = []

    def remote(*_args: Any, **_kwargs: Any) -> Any:
        calls.append(1)
        return SimpleNamespace(stdout=response_stdout)

    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    return root, calls


def test_local_publication_predecodes_every_file_before_creating_destination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    response = json.loads(
        local_response({"run.log": b"a", "monitor.log": b"b"})
    )
    response["files"]["monitor.log"] = "not base64!"
    root, calls = local_collection_fixture(monkeypatch, tmp_path, json.dumps(response))
    with pytest.raises(ValueError):
        subject.main()
    assert calls == [1]
    assert not (root / "retrieved-capture-v1").exists()
    assert not (root / "capture-physical-closure-v1.json").exists()
    assert (root / "capture-collector-transport-v2-response.json").is_file()
    with pytest.raises(ValueError):
        subject.main()
    assert calls == [1]


def test_decoder_rejects_prefixed_names_and_shallow_remote_binding() -> None:
    remote = Path("/remote/matched-fresh/capture-v1")
    response = json.loads(local_response({}))
    prefixed = json.loads(json.dumps(response))
    prefixed["files"] = {
        "attempt-v1/" + name: value for name, value in prefixed["files"].items()
    }
    prefixed["closure"]["files"] = {
        "attempt-v1/" + name: value
        for name, value in prefixed["closure"]["files"].items()
    }
    prefixed["closure"]["result"] = prefixed["closure"]["files"][
        "attempt-v1/run-v1/result.json"
    ]
    prefixed["closure"]["work"] = prefixed["closure"]["files"][
        "attempt-v1/run-v1/WORK-COMPLETE.json"
    ]
    prefixed["closure"]["exit"] = prefixed["closure"]["files"][
        "attempt-v1/exit.json"
    ]
    with pytest.raises(ValueError, match="transport inventory"):
        subject.decode_remote_payload(
            json.dumps(prefixed).encode(), prefixed["closure"]["installed"], remote
        )

    shallow = json.loads(json.dumps(response))
    shallow["closure"]["files"]["run.log"]["path"] = str(remote / "run.log")
    with pytest.raises(ValueError, match="metadata transport"):
        subject.decode_remote_payload(
            json.dumps(shallow).encode(), shallow["closure"]["installed"], remote
        )


@pytest.mark.parametrize("mutation", ("flag", "counter", "binding"))
def test_recovered_response_revalidates_complete_physical_closure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str
) -> None:
    response = json.loads(local_response({"run.log": b"run\n"}))
    if mutation == "flag":
        response["closure"]["quality_certified"] = True
    elif mutation == "counter":
        response["closure"]["new_tensor_files_rehashed"] = 1023
    else:
        response["closure"]["result"]["sha256"] = "f" * 64
    root, calls = local_collection_fixture(monkeypatch, tmp_path, "unused")
    (root / "capture-collector-transport-v2-response.json").write_text(json.dumps(response))
    with pytest.raises(ValueError):
        subject.main()
    assert calls == []
    assert not (root / "retrieved-capture-v1").exists()
    assert not (root / "capture-physical-closure-v1.json").exists()


def test_local_staging_failure_resumes_from_saved_response_without_remote_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root, calls = local_collection_fixture(
        monkeypatch,
        tmp_path,
        local_response(
            {"run.log": b"a\r\n", "monitor.log": b"b\n"}
        ),
    )
    original_fsync = subject.os.fsync
    fsync_calls = 0

    def fail_first_staged_file(descriptor: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if fsync_calls == 3:
            raise OSError("forced staged write failure")
        original_fsync(descriptor)

    monkeypatch.setattr(subject.os, "fsync", fail_first_staged_file)
    with pytest.raises(OSError, match="staged write"):
        subject.main()
    assert calls == [1]
    assert (root / "capture-collector-transport-v2-response.json").is_file()
    assert not (root / "retrieved-capture-v1").exists()
    monkeypatch.setattr(subject.os, "fsync", original_fsync)
    subject.main()
    assert calls == [1]
    assert (root / "retrieved-capture-v1/run.log").read_bytes() == b"a\r\n"
    assert (root / "capture-collector-transport-v2-response.json").is_file()


def test_local_receipt_failure_rolls_back_tree_and_resumes_without_remote_rehash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root, calls = local_collection_fixture(
        monkeypatch,
        tmp_path,
        local_response({"run.log": b"a", "monitor.log": b"b"}),
    )
    original_publish = subject.publish_exclusive_file

    def fail_receipt(path: Path, raw: bytes) -> None:
        if path.name == "capture-physical-closure-v1.json":
            raise OSError("forced receipt failure")
        original_publish(path, raw)

    monkeypatch.setattr(subject, "publish_exclusive_file", fail_receipt)
    with pytest.raises(OSError, match="receipt failure"):
        subject.main()
    assert calls == [1]
    assert not (root / "retrieved-capture-v1").exists()
    assert not (root / "capture-physical-closure-v1.json").exists()
    assert (root / "capture-collector-transport-v2-response.json").is_file()
    monkeypatch.setattr(subject, "publish_exclusive_file", original_publish)
    subject.main()
    assert calls == [1]
    assert (root / "capture-physical-closure-v1.json").is_file()
    assert (root / "capture-collector-transport-v2-response.json").is_file()


def test_publication_race_does_not_remove_unowned_destination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root, calls = local_collection_fixture(
        monkeypatch,
        tmp_path,
        local_response({"run.log": b"run\n"}),
    )

    def competing_publish(destination: Path, _decoded: Any) -> None:
        destination.mkdir()
        (destination / "foreign.txt").write_text("foreign")
        raise FileExistsError("forced publication race")

    monkeypatch.setattr(subject, "publish_metadata_tree", competing_publish)
    with pytest.raises(FileExistsError, match="publication race"):
        subject.main()
    assert calls == [1]
    assert (root / "retrieved-capture-v1/foreign.txt").read_text() == "foreign"
    assert (root / "capture-collector-transport-v2-response.json").is_file()


def test_actual_directory_publication_is_atomic_no_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "retrieved-capture-v1"
    real_rename = subject._rename_noreplace
    observed: list[tuple[int, int]] = []

    def race_at_rename(source: Path, target: Path) -> None:
        target.mkdir()
        value = target.stat()
        observed.append((value.st_dev, value.st_ino))
        real_rename(source, target)

    monkeypatch.setattr(subject, "_rename_noreplace", race_at_rename)
    with pytest.raises(FileExistsError):
        subject.publish_metadata_tree(destination, {"run.log": b"new\n"})
    assert destination.is_dir()
    assert (destination.stat().st_dev, destination.stat().st_ino) == observed[0]
    assert list(destination.iterdir()) == []


def test_swap_after_rename_is_never_reported_as_owned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "retrieved-capture-v1"
    displaced = tmp_path / "displaced-owned-tree"
    real_rename = subject._rename_noreplace
    competitor: list[tuple[int, int]] = []

    def swap_after_rename(source: Path, target: Path) -> None:
        real_rename(source, target)
        target.rename(displaced)
        target.mkdir()
        value = target.stat()
        competitor.append((value.st_dev, value.st_ino))

    monkeypatch.setattr(subject, "_rename_noreplace", swap_after_rename)
    with pytest.raises(RuntimeError, match="was replaced"):
        subject.publish_metadata_tree(destination, {"run.log": b"ours\n"})
    assert (destination.stat().st_dev, destination.stat().st_ino) == competitor[0]
    assert list(destination.iterdir()) == []
    assert displaced.joinpath("run.log").read_bytes() == b"ours\n"


def test_rollback_never_deletes_replaced_directory(tmp_path: Path) -> None:
    destination = tmp_path / "retrieved-capture-v1"
    owned_identity = subject.publish_metadata_tree(destination, {"run.log": b"ours\n"})
    displaced = tmp_path / "displaced"
    destination.rename(displaced)
    destination.mkdir()
    competitor_identity = (destination.stat().st_dev, destination.stat().st_ino)
    with pytest.raises(RuntimeError, match="unowned"):
        subject.rollback_published_tree(destination, owned_identity)
    assert destination.is_dir()
    assert (destination.stat().st_dev, destination.stat().st_ino) == competitor_identity
    assert displaced.joinpath("run.log").read_bytes() == b"ours\n"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("device_totals_contract_note", "merged totals"),
        ("torch_device_total_memory_bytes", 0),
        ("nvidia_total_memory_bytes", -1),
    ),
)
def test_local_closure_rejects_device_total_contract_mutation(
    field: str, value: Any
) -> None:
    response = json.loads(local_response({}))
    response["closure"][field] = value
    with pytest.raises(ValueError, match="transport inventory"):
        subject.decode_remote_payload(
            json.dumps(response).encode(),
            response["closure"]["installed"],
            Path("/remote/matched-fresh/capture-v1"),
        )


def test_additive_lineage_binds_original_amendment_evidence_and_self(
    tmp_path: Path,
) -> None:
    paths = {}
    for name in (
        "collect_capture.py",
        "DEVICE-TOTALS-AMENDMENT.md",
        "device-total-mismatch-evidence-v1.json",
        "collect_capture_device_totals_v1.py",
        "COLLECTION-TRANSPORT-RECOVERY-AMENDMENT.md",
        "device-total-collector-local-decode-failure-v1.json",
        "collect_capture_transport_v2.py",
    ):
        path = tmp_path / name
        path.write_bytes((HERE / name).read_bytes())
        paths[name] = path
    bindings = subject.validate_additive_lineage(
        original_collector_path=paths["collect_capture.py"],
        amendment_path=paths["DEVICE-TOTALS-AMENDMENT.md"],
        evidence_path=paths["device-total-mismatch-evidence-v1.json"],
        failed_collector_path=paths["collect_capture_device_totals_v1.py"],
        recovery_amendment_path=paths[
            "COLLECTION-TRANSPORT-RECOVERY-AMENDMENT.md"
        ],
        decode_failure_path=paths[
            "device-total-collector-local-decode-failure-v1.json"
        ],
        collector_path=paths["collect_capture_transport_v2.py"],
    )
    assert bindings["original_collector"]["sha256"] == subject.ORIGINAL_COLLECTOR_SHA256
    assert (
        bindings["device_totals_amendment"]["sha256"]
        == subject.DEVICE_TOTALS_AMENDMENT_SHA256
    )
    assert (
        bindings["device_total_mismatch_evidence"]["sha256"]
        == subject.DEVICE_TOTAL_MISMATCH_EVIDENCE_SHA256
    )
    paths["DEVICE-TOTALS-AMENDMENT.md"].write_bytes(
        b"x" * paths["DEVICE-TOTALS-AMENDMENT.md"].stat().st_size
    )
    with pytest.raises(ValueError, match="amendment binding"):
        subject.validate_additive_lineage(
            original_collector_path=paths["collect_capture.py"],
            amendment_path=paths["DEVICE-TOTALS-AMENDMENT.md"],
            evidence_path=paths["device-total-mismatch-evidence-v1.json"],
            failed_collector_path=paths["collect_capture_device_totals_v1.py"],
            recovery_amendment_path=paths[
                "COLLECTION-TRANSPORT-RECOVERY-AMENDMENT.md"
            ],
            decode_failure_path=paths[
                "device-total-collector-local-decode-failure-v1.json"
            ],
            collector_path=paths["collect_capture_transport_v2.py"],
        )
