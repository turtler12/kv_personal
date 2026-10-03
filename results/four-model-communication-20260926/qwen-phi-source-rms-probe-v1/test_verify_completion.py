from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "rms_completion", ROOT / "verify_completion.py"
)
assert SPEC and SPEC.loader
verify = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verify
SPEC.loader.exec_module(verify)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def bind(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def fixture(tmp_path: Path) -> tuple[Path, str, dict[str, Path]]:
    root = tmp_path / "qwen-phi-source-rms-probe-v1"
    code, parent = root / "code-v1", root / "attempt-v1/gh200"
    run = parent / "run-v1"
    code.mkdir(parents=True)
    run.mkdir(parents=True)
    lock = tmp_path / "lock"
    lock.write_text("")
    lock_stat = lock.stat()
    protocol = {
        "output_root": str(parent),
        "mapping": {"source_layers": list(range(32))},
        "lock": {
            "path": str(lock),
            "device": lock_stat.st_dev,
            "inode": lock_stat.st_ino,
        },
        "cuda": {
            "gpu_uuid": "GPU-test",
            "protected_pid": 25085,
            "minimum_free_bytes": 12 * 2**30,
            "host_rss_ceiling_bytes": 32 * 2**30,
        },
    }
    protocol_path = code / "protocol-gh200-v1.json"
    write(protocol_path, protocol)
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    pid, monitor_pid, cublas = 9876541, 9876542, ":4096:8"
    write(
        parent / "dispatch.json",
        {
            "unix": 1,
            "protocol_sha256": protocol_sha,
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        parent / "monitor-launch.json",
        {
            "monitor_pid": monitor_pid,
            "unix": 2,
            "output": str(run),
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        parent / "launch.json",
        {
            "pid": pid,
            "monitor_pid": monitor_pid,
            "started_unix": 3,
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        parent / "exit.json",
        {
            "unix": 4,
            "returncode": 0,
            "timed_out": False,
            "pid": pid,
            "signals_received": [],
            "error": None,
            "cublas_workspace_config": cublas,
            **FLAGS,
        },
    )
    write(
        run / "RUN.json",
        {
            "schema": "qwen-phi-source-rms-probe-result/v1",
            "protocol_sha256": protocol_sha,
            "pid": pid,
            **FLAGS,
        },
    )
    parity_rows = [{"case_id": f"case-{index}"} for index in range(128)]
    write(run / "source-parity.json", {
        "schema": "qwen-source-rms-parity/v1", "cases": parity_rows,
        "all_128_passed_before_scoring": True, **FLAGS,
    })
    rms_files = []
    for row in parity_rows:
        path = run / "rms" / (row["case_id"] + ".pt")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fake RMS payload")
        rms_files.append({"case_id": row["case_id"], **bind(path),
                          "dtype": "torch.float32", "shape": [36, 128, 8]})
    write(run / "rms-evidence.json", {"schema": "qwen-source-rms-files/v1", "files": rms_files, "fit32_mean_sha256": "a" * 64, "fit64_mean_sha256": "b" * 64, "minimum": 0.1, "maximum": 10.0, **FLAGS})
    for filename in ("model-before.json", "model-after.json"):
        write(run / filename, {"execution_dtype": "float16"})
    write(run / "source-cleanup.json", {"strict_zero": True, "allocated_bytes": 0, "reserved_bytes": 0})
    rows = []
    for index in range(128):
        row: dict[str, Any] = {"case_id": f"case-{index}"}
        for kind in ("source", "sample"):
            path = tmp_path / "historical" / f"{kind}-{index}.bin"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(bytes([index % 251]))
            value = path.stat()
            row[kind] = {
                "path": str(path),
                "bytes": value.st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "device": value.st_dev,
                "inode": value.st_ino,
                "mtime_ns": value.st_mtime_ns,
            }
        rows.append(row)
    write(
        run / "input-identities.json",
        {"schema": "qwen-source-rms-input-identities/v1", "before": rows, "after": rows, "unchanged": True, **FLAGS},
    )
    write(
        run / "admission.json",
        {
            "schema": "qwen-source-rms-admission/v1",
            "owners": [{"gpu_uuid": "GPU-test", "pid": 25085, "memory_mib": 1}],
            "free_bytes": 13 * 2**30,
            "host_available_bytes": 33 * 2**30,
            **FLAGS,
        },
    )
    write(
        run / "cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    result = {
        "schema": "qwen-phi-source-rms-probe-result/v1",
        "protocol_sha256": protocol_sha,
        "source_model_loaded": True,
        "target_model_loaded": False,
        "training_performed": False,
        "model_before": bind(run / "model-before.json"),
        "model_after": bind(run / "model-after.json"),
        "source_cleanup": bind(run / "source-cleanup.json"),
        "source_parity": bind(run / "source-parity.json"),
        "rms_evidence": bind(run / "rms-evidence.json"),
        "input_identities": bind(run / "input-identities.json"),
        "admission": bind(run / "admission.json"),
        **FLAGS,
    }
    write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": result["schema"],
            "protocol_sha256": protocol_sha,
            "result": bind(run / "result.json"),
            "cleanup": bind(run / "cleanup.json"),
            "exit_status": 0,
            **FLAGS,
        },
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\necho 'GPU-test, 25085, 1'\n")
    nvidia.chmod(0o755)
    return root, protocol_sha, {"run": run, "parent": parent, "bin": fake_bin}


def execute(root: Path, sha: str, fake_bin: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
    return subprocess.run(
        [sys.executable, "-c", verify.REMOTE_CHECK, str(root), sha],
        capture_output=True,
        text=True,
        env=environment,
    )


def test_actual_remote_check_fake_filesystem_passes(tmp_path: Path) -> None:
    root, sha, paths = fixture(tmp_path)
    completed = execute(root, sha, paths["bin"])
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt["verdict"] == "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE"
    assert receipt["input_files_statted"] == 256
    assert receipt["historical_tensor_files_rehashed"] == 0
    assert receipt["new_rms_files_rehashed"] == 128


@pytest.mark.parametrize(
    "artifact,field,value",
    [
        ("exit.json", "returncode", 1),
        ("launch.json", "monitor_pid", 123),
        ("RUN.json", "protocol_sha256", "b" * 64),
        ("WORK-COMPLETE.json", "quality_certified", True),
        ("input-identities.json", "unchanged", False),
        ("source-parity.json", "all_128_passed_before_scoring", False),
        ("admission.json", "free_bytes", 1),
    ],
)
def test_remote_check_rejects_mutated_actual_evidence(
    tmp_path: Path, artifact: str, field: str, value: object
) -> None:
    root, sha, paths = fixture(tmp_path)
    path = paths["run"] / artifact
    if not path.exists():
        path = paths["parent"] / artifact
    payload = json.loads(path.read_text())
    payload[field] = value
    write(path, payload)
    completed = execute(root, sha, paths["bin"])
    assert completed.returncode != 0


def test_atomic_publish_is_exclusive(tmp_path: Path) -> None:
    output = tmp_path / "receipt.json"
    verify._publish(output, {"ok": True})
    with pytest.raises(FileExistsError):
        verify._publish(output, {"ok": False})
    assert json.loads(output.read_text()) == {"ok": True}
    assert list(tmp_path.iterdir()) == [output]


def rebind_work(paths: dict[str, Path]) -> None:
    run = paths["run"]
    result = json.loads((run / "result.json").read_text())
    for key, name in (("source_parity", "source-parity.json"), ("rms_evidence", "rms-evidence.json")):
        result[key] = bind(run / name)
    write(run / "result.json", result)
    work = json.loads((run / "WORK-COMPLETE.json").read_text())
    work["result"] = bind(run / "result.json")
    write(run / "WORK-COMPLETE.json", work)


@pytest.mark.parametrize("mutation", ["new_tensor", "extra_tensor", "missing_case", "wrong_dtype", "wrong_shape", "escaped_path", "target_loaded", "parity_gate"])
def test_remote_check_rejects_rebound_rms_evidence(tmp_path: Path, mutation: str) -> None:
    root, sha, paths = fixture(tmp_path)
    run = paths["run"]
    if mutation == "new_tensor":
        (run / "rms/case-0.pt").write_bytes(b"tampered payload")
    elif mutation == "extra_tensor":
        (run / "rms/extra.pt").write_bytes(b"extra payload")
    elif mutation == "target_loaded":
        result = json.loads((run / "result.json").read_text())
        result["target_model_loaded"] = True
        write(run / "result.json", result)
    elif mutation == "parity_gate":
        value = json.loads((run / "source-parity.json").read_text())
        value["all_128_passed_before_scoring"] = False
        write(run / "source-parity.json", value)
    else:
        value = json.loads((run / "rms-evidence.json").read_text())
        if mutation == "missing_case":
            value["files"].pop()
        elif mutation == "wrong_dtype":
            value["files"][0]["dtype"] = "torch.float16"
        elif mutation == "wrong_shape":
            value["files"][0]["shape"] = [32, 128, 8]
        elif mutation == "escaped_path":
            value["files"][0]["path"] = str(tmp_path / "escaped.pt")
        write(run / "rms-evidence.json", value)
    rebind_work(paths)
    completed = execute(root, sha, paths["bin"])
    assert completed.returncode != 0
