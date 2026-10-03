from __future__ import annotations

import fcntl
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

import verify_completion as subject


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def bound(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": subject.sha(path),
    }


def fixture(tmp_path: Path) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    remote, parent = tmp_path / "remote", tmp_path / "remote/attempt/h100"
    code, run = remote / "code-v1", parent / "run-v1"
    code.mkdir(parents=True)
    run.mkdir(parents=True)
    flags = dict(subject.FLAGS)
    lock = tmp_path / "lock"
    lock.write_text("lock")
    proc = tmp_path / "proc"
    (proc / "999").mkdir(parents=True)
    reused, files = {}, []
    for index in range(2048):
        path = tmp_path / "captures/reused" / f"{index}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"r")
        record = {"article_sha256": f"{index:064x}", "file": bound(path)}
        reused[f"train-{index}"] = record
        files.append(
            {
                "case_id": f"train-{index}",
                "article_sha256": record["article_sha256"],
                "file": record["file"],
            }
        )
    for index in range(64):
        path = tmp_path / "captures/fresh" / f"{index}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"d{index}".encode())
        files.append(
            {
                "case_id": f"dev-{index}",
                "article_sha256": f"{index + 3000:064x}",
                "file": bound(path),
            }
        )
    capture_index = code / "training-captures-v1.json"
    write(capture_index, reused)
    protocol = {
        "output_root": str(parent),
        "evaluation_candidates": ["normalized_depth", "primary_monotone"],
        "training_capture_index": bound(capture_index),
        "lock": {
            "path": str(lock),
            "device": lock.stat().st_dev,
            "inode": lock.stat().st_ino,
        },
        **flags,
    }
    protocol_path = code / "protocol-h100-v1.json"
    write(protocol_path, protocol)
    archive = remote / "code-config-data-v1.tar.gz"
    archive.write_bytes(b"archive")
    manifest = {
        "remote_directory": str(code),
        "contains_tensors": False,
        "files": {
            name: bound(path)
            for name, path in {
                protocol_path.name: protocol_path,
                capture_index.name: capture_index,
            }.items()
        },
        **flags,
    }
    manifest_path = remote / "upload-manifest-v1.json"
    write(manifest_path, manifest)
    source_inventory = {
        "case_ids": [row["case_id"] for row in files],
        "files": files,
        "source_files_unchanged": True,
        **flags,
    }
    write(run / "recipient/source-files-before.json", source_inventory)
    write(run / "recipient/source-files-after.json", source_inventory)
    source_model, target_model = {"model": "source"}, {"model": "target"}
    write(run / "source/parameter-before.json", source_model)
    write(run / "source/parameter-after.json", source_model)
    write(run / "recipient/parameter-before.json", target_model)
    write(run / "recipient/parameter-after.json", target_model)
    endpoints = {}
    for label in protocol["evaluation_candidates"]:
        checkpoint = tmp_path / "checkpoints" / f"{label}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(label.encode())
        endpoints[label] = {
            "schema": "test-adapter/v1",
            "arm": label,
            "step": 2048,
            "checkpoint": bound(checkpoint),
        }
        arm = run / "recipient/training" / label
        write(arm / "model-before.json", target_model)
        write(arm / "model-after.json", target_model)
        write(
            arm / "cleanup.json",
            {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
        )
    write(
        run / "source/cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    write(
        run / "recipient/cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    recipient = {
        "schema": "test-result/v1",
        "training_endpoints": endpoints,
        "source_files_after": source_inventory,
        **flags,
    }
    write(run / "recipient/result.json", recipient)
    result = {**recipient, "protocol_sha256": "placeholder"}
    write(run / "result.json", result)
    spec = {
        "worker": "test",
        "remote_root": str(remote),
        "output_parent": str(parent),
        "protocol_name": protocol_path.name,
        "gpu_uuid": "GPU-test",
        "protected_pid": 999,
        "lock_device": lock.stat().st_dev,
        "lock_inode": lock.stat().st_ino,
        "result_schema": "test-result/v1",
        "endpoint_schema": "test-adapter/v1",
        "protocol_sha256": subject.sha(protocol_path),
        "manifest_sha256": subject.sha(manifest_path),
        "archive_sha256": subject.sha(archive),
    }
    result["protocol_sha256"] = spec["protocol_sha256"]
    write(run / "result.json", result)
    pid, monitor_pid = 111, 222
    write(
        run / "RUN.json",
        {"pid": pid, "protocol_sha256": spec["protocol_sha256"], **flags},
    )
    write(
        run / "WORK-COMPLETE.json",
        {
            "pid": pid,
            "protocol_sha256": spec["protocol_sha256"],
            "result_sha256": subject.sha(run / "result.json"),
            **flags,
        },
    )
    write(parent / "launch.json", {"pid": pid, "monitor_pid": monitor_pid, **flags})
    write(parent / "monitor-launch.json", {"monitor_pid": monitor_pid, **flags})
    write(
        parent / "exit.json",
        {
            "pid": pid,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "error": None,
            **flags,
        },
    )
    gpu = [
        {
            "gpu_uuid": "GPU-test",
            "pid": 999,
            "process_name": "service",
            "used_gpu_memory_mib": 1,
        },
        {
            "gpu_uuid": "GPU-test",
            "pid": 777,
            "process_name": "later-job",
            "used_gpu_memory_mib": 2,
        },
    ]
    return spec, proc, gpu


def test_valid_completion_rehashes_only_new_dev_and_accepts_later_gpu_owner(
    tmp_path: Path,
) -> None:
    spec, proc, gpu = fixture(tmp_path)
    result = subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)
    assert result["new_dev_files_rehashed"] == 64
    assert result["reused_train_records_stat_checked"] == 2048
    assert result["reused_train_content_bound_by_before_after_inventory"] is True
    assert (
        result["task_pids_absent"] is True
        and len(result["selected_gpu_processes"]) == 2
    )


def test_live_task_pid_or_busy_original_lock_fails(tmp_path: Path) -> None:
    spec, proc, gpu = fixture(tmp_path)
    (proc / "111").mkdir()
    with pytest.raises(ValueError, match="still alive"):
        subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)
    spec, proc, gpu = fixture(tmp_path / "busy")
    protocol = json.loads(
        (Path(spec["remote_root"]) / "code-v1/protocol-h100-v1.json").read_text()
    )
    with Path(protocol["lock"]["path"]).open("r+") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)


def test_corrupt_new_dev_or_endpoint_fails(tmp_path: Path) -> None:
    spec, proc, gpu = fixture(tmp_path)
    fresh = next((Path(spec["remote_root"]).parent / "captures/fresh").glob("*.pt"))
    fresh.write_bytes(b"changed")
    with pytest.raises(ValueError, match="physical source|DEV capture"):
        subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)
    spec, proc, gpu = fixture(tmp_path / "endpoint")
    checkpoint = next((tmp_path / "endpoint/checkpoints").glob("*.pt"))
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="endpoint"):
        subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)


def test_inventory_lifecycle_and_protected_service_fail_closed(tmp_path: Path) -> None:
    spec, proc, gpu = fixture(tmp_path)
    run = Path(spec["output_parent"]) / "run-v1"
    after = json.loads((run / "recipient/source-files-after.json").read_text())
    after["case_ids"][0] = "foreign"
    write(run / "recipient/source-files-after.json", after)
    with pytest.raises(ValueError, match="inventories"):
        subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)
    spec, proc, gpu = fixture(tmp_path / "exit")
    parent = Path(spec["output_parent"])
    receipt = json.loads((parent / "exit.json").read_text())
    receipt["returncode"] = 1
    write(parent / "exit.json", receipt)
    with pytest.raises(ValueError, match="lifecycle"):
        subject.verify_remote(spec, gpu_query=lambda: gpu, proc_root=proc)
    spec, proc, gpu = fixture(tmp_path / "protected")
    with pytest.raises(ValueError, match="protected"):
        subject.verify_remote(spec, gpu_query=lambda: gpu[1:], proc_root=proc)


def test_embedded_remote_command_does_not_enter_local_cli() -> None:
    spec = {**subject.SPECS["h100"], "worker": "h100", "remote_root": "/absent"}
    command = subject.remote_command(spec)
    result = subprocess.run(
        [sys.executable, *command[-3:]], capture_output=True, text=True, timeout=10
    )
    assert result.returncode != 0
    assert "protocol-h100-v1.json" in result.stderr
    assert "--worker" not in result.stderr
