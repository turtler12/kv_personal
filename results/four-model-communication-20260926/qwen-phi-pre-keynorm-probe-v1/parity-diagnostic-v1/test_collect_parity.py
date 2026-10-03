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
SPEC = importlib.util.spec_from_file_location("pre_keynorm_collect", ROOT / "collect_parity.py")
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = collector
SPEC.loader.exec_module(collector)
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


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def bind(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fixture(tmp_path: Path) -> tuple[Path, dict[str, str], Path]:
    study = tmp_path / "qwen-phi-pre-keynorm-probe-v1"
    root = study / "parity-diagnostic-v1"
    parent = root / "attempt-v1"
    run = parent / "run-v1"
    code = study / "code-v1"
    code.mkdir(parents=True)
    run.mkdir(parents=True)
    lock = tmp_path / "lock"
    lock.write_text("")
    lock_stat = lock.stat()
    source = tmp_path / "historical.pt"
    source.write_bytes(b"source")
    source_stat = source.stat()
    source_identity = {
        "path": str(source),
        "bytes": source_stat.st_size,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "device": source_stat.st_dev,
        "inode": source_stat.st_ino,
        "mtime_ns": source_stat.st_mtime_ns,
    }
    cases = [
        {
            "case_id": f"case-{index}",
            "article_sha256": f"{index:064x}",
            "source_render": {"prefix_ids": list(range(9))},
            "capture": {
                "file": {
                    key: source_identity[key] for key in ("path", "bytes", "sha256")
                }
            },
        }
        for index in range(128)
    ]
    write(code / "cases-v1.json", {"edges": {"qwen3_to_phi3": {"cases": cases}}})
    write(
        code / "source-physical-completion-v1.json",
        {"source_records": [{**source_identity, "rehashed": False}]},
    )
    protocol = {
        "lock": {"path": str(lock), "device": lock_stat.st_dev, "inode": lock_stat.st_ino},
        "cuda": {
            "gpu_uuid": "GPU-test",
            "protected_pid": 25085,
            "minimum_free_bytes": 12 * 2**30,
            "allocator_limit_bytes": 44 * 2**30,
            "process_ceiling_bytes": 48 * 2**30,
            "host_rss_ceiling_bytes": 32 * 2**30,
        },
        "flags": FLAGS,
    }
    protocol_path = code / "protocol-gh200-v1.json"
    write(protocol_path, protocol)
    original_protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    failure = study / "attempt-v1/gh200/run-v1/FAILED.json"
    write(failure, {"error": "native keynorm"})
    normalization = study / "installed-normalization-v1.json"
    write(normalization, {"ok": True})
    installed = {}
    for name in ("PLAN.md", "parity_diagnostic.py", "launch_parity_v1.py"):
        path = root / name
        path.write_text(name + "\r\n")
        installed[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    pid, monitor_pid = 990001, 990002
    launch = {
        "pid": pid,
        "monitor_pid": monitor_pid,
        "started_unix": 1,
        "timeout_seconds": 180,
        "diagnostic_sha256": installed["parity_diagnostic.py"],
        "original_protocol_sha256": original_protocol_sha,
        "cublas_workspace_config": ":4096:8",
        **FLAGS,
    }
    write(parent / "launch.json", launch)
    write(
        parent / "exit.json",
        {
            **launch,
            "finished_unix": 2,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    (parent / "run.log").write_bytes(b"line1\r\nline2\r\n")
    write(
        run / "RUN.json",
        {
            "schema": "qwen-pre-keynorm-parity-diagnostic/v1",
            "protocol_sha256": original_protocol_sha,
            "pid": pid,
            **FLAGS,
        },
    )
    write(
        run / "admission.json",
        {
            "schema": "qwen-pre-keynorm-parity-diagnostic-admission/v1",
            "owners": [{"gpu_uuid": "GPU-test", "pid": 25085, "memory_mib": 1}],
            "free_bytes": 13 * 2**30,
            "host_available_bytes": 33 * 2**30,
            **FLAGS,
        },
    )
    body = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [{"name": "weight"}],
    }
    model = {**body, "manifest_sha256": canonical(body)}
    write(run / "model-before.json", model)
    write(run / "model-after.json", model)
    zero = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    write(run / "source-cleanup.json", zero)
    resource = {
        "owners": [
            {"gpu_uuid": "GPU-test", "pid": 25085, "memory_mib": 1},
            {"gpu_uuid": "GPU-test", "pid": pid, "memory_mib": 2},
        ],
        "protected_pid_present": True,
        "foreign_owner_present": False,
        "process_bytes": 1,
        "host_rss_bytes": 1,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_reserved_bytes": 1,
    }
    report = {
        "schema": "qwen-pre-keynorm-parity-diagnostic/v1",
        "case_index": 2,
        "case_id": cases[2]["case_id"],
        "article_sha256": cases[2]["article_sha256"],
        "source_input": source_identity,
        "source_input_ids_sha256": canonical([cases[2]["source_render"]["prefix_ids"]]),
        "parent_protocol": bind(protocol_path),
        "parent_failure": bind(failure),
        "installed_normalization": bind(normalization),
        "parent_failure_record": {"error": "native keynorm"},
        "evidence": {**FLAGS},
        "admission": bind(run / "admission.json"),
        "resources": [
            {"stage": "source-model-loaded", **resource},
            {"stage": "third-case-complete", **resource},
        ],
        "model_before": bind(run / "model-before.json"),
        "model_after": bind(run / "model-after.json"),
        "source_cleanup": bind(run / "source-cleanup.json"),
        "source_model_loaded": True,
        "target_model_loaded": False,
        "target_sample_loaded": False,
        "fit_performed": False,
        "classification_performed": False,
        "thresholds_changed": False,
        **FLAGS,
    }
    write(run / "diagnostic-report.json", report)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": report["schema"],
            "result": bind(run / "diagnostic-report.json"),
            "source_cleanup": bind(run / "source-cleanup.json"),
            "exit_status": 0,
            **FLAGS,
        },
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\necho 'GPU-test, 25085, 1'\n")
    nvidia.chmod(0o755)
    return root, installed, fake_bin


def execute(root: Path, installed: dict[str, str], fake_bin: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
    script = collector.REMOTE_CHECK.replace(
        "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d",
        hashlib.sha256((root.parent / "code-v1/protocol-gh200-v1.json").read_bytes()).hexdigest(),
    )
    return subprocess.run(
        [sys.executable, "-c", script, str(root), json.dumps(installed)],
        capture_output=True,
        text=True,
        env=environment,
    )


def test_actual_closure_and_cr_preserving_transport(tmp_path: Path) -> None:
    root, installed, fake_bin = fixture(tmp_path)
    completed = execute(root, installed, fake_bin)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["closure"]["historical_files_statted"] == 1
    assert payload["closure"]["historical_tensor_files_rehashed"] == 0
    assert payload["files"]["run.log"] == "line1\r\nline2\r\n"
    assert len(payload["files"]) == 10


@pytest.mark.parametrize("mutation", ["work", "model", "source", "owner", "extra"])
def test_closure_rejects_mutations(tmp_path: Path, mutation: str) -> None:
    root, installed, fake_bin = fixture(tmp_path)
    run = root / "attempt-v1/run-v1"
    if mutation == "work":
        value = json.loads((run / "WORK-COMPLETE.json").read_text())
        value["exit_status"] = 1
        write(run / "WORK-COMPLETE.json", value)
    elif mutation == "model":
        write(run / "model-after.json", {"changed": True})
    elif mutation == "source":
        source = Path(json.loads((run / "diagnostic-report.json").read_text())["source_input"]["path"])
        source.write_bytes(b"changed")
    elif mutation == "owner":
        fake_bin.joinpath("nvidia-smi").write_text("#!/bin/sh\necho 'GPU-test, 7, 1'\n")
    else:
        write(run / "extra.json", {})
    completed = execute(root, installed, fake_bin)
    assert completed.returncode != 0
