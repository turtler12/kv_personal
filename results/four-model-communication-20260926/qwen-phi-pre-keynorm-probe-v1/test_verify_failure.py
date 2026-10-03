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
SPEC = importlib.util.spec_from_file_location("pre_keynorm_failure", ROOT / "verify_failure.py")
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


def fixture(tmp_path: Path) -> tuple[Path, str, Path]:
    root = tmp_path / "qwen-phi-pre-keynorm-probe-v1"
    code = root / "code-v1"
    parent = root / "attempt-v1/gh200"
    run = parent / "run-v1"
    feature_root = run / "probe_features"
    code.mkdir(parents=True)
    feature_root.mkdir(parents=True)
    lock = tmp_path / "lock"
    lock.write_text("")
    lock_stat = lock.stat()
    protocol = {
        "output_root": str(parent),
        "lock": {"path": str(lock), "device": lock_stat.st_dev, "inode": lock_stat.st_ino},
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
    cases = [
        {
            "case_id": f"probe-fit-{index:03d}",
            "article_sha256": f"{index:064x}",
            "audit_split": "fit" if index < 32 else (
                "selection" if index < 64 else "validation"
            ),
            "source_render": {"prefix_ids": list(range(9))},
            "capture": {"file": {}},
        }
        for index in range(128)
    ]
    pid, monitor_pid = 9876501, 9876502
    for path, value in (
        (parent / "dispatch.json", {"unix": 1, "protocol_sha256": protocol_sha, "cublas_workspace_config": ":4096:8", **FLAGS}),
        (parent / "monitor-launch.json", {"monitor_pid": monitor_pid, "unix": 2, "output": str(run), "cublas_workspace_config": ":4096:8", **FLAGS}),
        (parent / "launch.json", {"pid": pid, "monitor_pid": monitor_pid, "started_unix": 3, "cublas_workspace_config": ":4096:8", **FLAGS}),
        (parent / "exit.json", {"unix": 4, "returncode": 1, "timed_out": False, "pid": pid, "signals_received": [], "error": None, "cublas_workspace_config": ":4096:8", **FLAGS}),
        (run / "RUN.json", {"schema": "qwen-phi-pre-keynorm-probe-result/v1", "protocol_sha256": protocol_sha, "pid": pid, **FLAGS}),
        (run / "FAILED.json", {"error_type": "PreKeyNormFeatureError", "error": "native keynorm exceeds frozen parity tolerances", "traceback": "Traceback\nPreKeyNormFeatureError", "protocol_sha256": protocol_sha, **FLAGS}),
    ):
        write(path, value)
    zero = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    write(run / "source-cleanup.json", zero)
    write(run / "cleanup.json", zero)
    write(
        run / "admission.json",
        {
            "schema": "qwen-phi-pre-keynorm-admission/v1",
            "owners": [{"gpu_uuid": "GPU-test", "pid": 25085, "memory_mib": 1}],
            "free_bytes": 13 * 2**30,
            "host_available_bytes": 33 * 2**30,
            **FLAGS,
        },
    )
    model_body = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [
            {
                "name": "weight",
                "shape": [1],
                "count": 1,
                "dtype": "torch.float16",
                "device": "cuda",
                "native_sha256": "d" * 64,
                "finite": True,
            }
        ],
    }
    write(run / "model-before.json", {**model_body, "manifest_sha256": canonical(model_body)})
    feature_rows = []
    for index in range(2):
        case_id = f"probe-fit-{index:03d}"
        identities = {}
        for kind in ("source_input", "sample_input"):
            path = tmp_path / "historical" / f"{kind}-{index}.pt"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(bytes([index + 1]))
            value = path.stat()
            identities[kind] = {
                "path": str(path),
                "bytes": value.st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "device": value.st_dev,
                "inode": value.st_ino,
                "mtime_ns": value.st_mtime_ns,
            }
        feature = feature_root / f"{case_id}.pt"
        feature.write_bytes(b"feature" + bytes([index]))
        row = {
            "schema": "qwen-phi-pre-keynorm-feature-binding/v1",
            "case_id": case_id,
            "article_sha256": f"{index:064x}",
            "audit_split": "fit",
            **identities,
            "source_input_ids_sha256": canonical([list(range(9))]),
            "source_capture_identity_sha256": canonical(identities["source_input"]),
            "source_render_sha256": "2" * 64,
            "target_render_sha256": "3" * 64,
            "alignment_sha256": "4" * 64,
            "probe_positions_sha256": "5" * 64,
            "feature_file": bind(feature),
            "epsilon": 1e-6,
            "arm_order": ["A", "C", "T", "R"],
            "block_order": ["primary", "anchor"],
            "d": {"shape": [36, 9, 8], "dtype": "torch.float32", "sha256": "6" * 64},
            "aligned_features": {"shape": [4, 2, 32, 8, 2048], "dtype": "torch.float32", "sha256": "7" * 64},
            "parity": {},
            "evidence": {},
            "trace": [],
        }
        feature_rows.append(row)
        cases[index]["capture"]["file"] = {
            key: identities["source_input"][key] for key in ("path", "bytes", "sha256")
        }
    write(code / "cases-v1.json", {"edges": {"qwen3_to_phi3": {"cases": cases}}})
    write(
        code / "sample-manifest-v1.json",
        {
            "rows": [
                {
                    "case_id": case["case_id"],
                    "sample": (
                        {
                            key: feature_rows[index]["sample_input"][key]
                            for key in ("path", "bytes", "sha256")
                        }
                        if index < 2
                        else {"path": f"/unused/{index}", "bytes": 1, "sha256": "f" * 64}
                    ),
                }
                for index, case in enumerate(cases)
            ]
        },
    )
    source_records = [
        {
            **(
                feature_rows[index]["source_input"]
                if index < 2
                else {
                    "path": f"/unused/source/{index}",
                    "bytes": 1,
                    "sha256": "e" * 64,
                    "device": 1,
                    "inode": index + 100,
                    "mtime_ns": 1,
                }
            ),
            "rehashed": False,
        }
        for index in range(2112)
    ]
    write(code / "source-physical-completion-v1.json", {"source_records": source_records})
    write(
        code / "sample-physical-completion-v1.json",
        {
            "samples": [
                {
                    "case_id": case["case_id"],
                    **(
                        {
                            key: feature_rows[index]["sample_input"][key]
                            for key in ("bytes", "sha256", "device", "inode", "mtime_ns")
                        }
                        if index < 2
                        else {
                            "bytes": 1,
                            "sha256": "f" * 64,
                            "device": 1,
                            "inode": index + 3000,
                            "mtime_ns": 1,
                        }
                    ),
                }
                for index, case in enumerate(cases)
            ]
        },
    )
    (run / "feature-manifest.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in feature_rows)
    )
    (run / "progress.jsonl").write_text(
        "".join(
            json.dumps({"stage": "source", "completed": index, "total": 128}) + "\n"
            for index in (1, 2)
        )
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\necho 'GPU-test, 25085, 1'\n")
    nvidia.chmod(0o755)
    return root, protocol_sha, fake_bin


def execute(root: Path, protocol_sha: str, fake_bin: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
    return subprocess.run(
        [sys.executable, "-c", verify.REMOTE_CHECK, str(root), protocol_sha],
        capture_output=True,
        text=True,
        env=environment,
    )


def test_actual_partial_failure_closure_passes(tmp_path: Path) -> None:
    root, protocol_sha, fake_bin = fixture(tmp_path)
    completed = execute(root, protocol_sha, fake_bin)
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(completed.stdout)
    assert receipt["new_feature_files_rehashed"] == 2
    assert receipt["historical_inputs_statted"] == 4
    assert receipt["historical_tensor_files_rehashed"] == 0
    assert receipt["target_loaded"] is False


def test_fixture_tracks_actual_collected_failure_schemas(tmp_path: Path) -> None:
    root, _, _ = fixture(tmp_path)
    fixture_run = root / "attempt-v1/gh200/run-v1"
    actual_run = ROOT / "retrieved-v1/gh200/run-v1"
    for name in ("FAILED.json", "RUN.json", "admission.json", "model-before.json"):
        assert set(json.loads((fixture_run / name).read_text())) == set(
            json.loads((actual_run / name).read_text())
        )
    fixture_row = json.loads((fixture_run / "feature-manifest.jsonl").read_text().splitlines()[0])
    actual_row = json.loads((actual_run / "feature-manifest.jsonl").read_text().splitlines()[0])
    assert set(fixture_row) == set(actual_row)
    assert fixture_row["arm_order"] == actual_row["arm_order"]
    assert fixture_row["block_order"] == actual_row["block_order"]


@pytest.mark.parametrize(
    "mutation", ["work", "freeze", "progress", "feature", "historical", "cleanup", "error"]
)
def test_partial_failure_closure_rejects_mutations(tmp_path: Path, mutation: str) -> None:
    root, protocol_sha, fake_bin = fixture(tmp_path)
    run = root / "attempt-v1/gh200/run-v1"
    if mutation == "work":
        write(run / "WORK-COMPLETE.json", {})
    elif mutation == "freeze":
        write(run / "SOURCE-FEATURES-FROZEN.json", {})
    elif mutation == "progress":
        (run / "progress.jsonl").write_text(
            json.dumps({"stage": "source", "completed": 3, "total": 128}) + "\n"
        )
    elif mutation == "feature":
        (run / "probe_features/probe-fit-000.pt").write_bytes(b"changed")
    elif mutation == "historical":
        (tmp_path / "historical/source_input-0.pt").write_bytes(b"changed")
    elif mutation == "cleanup":
        write(run / "cleanup.json", {"allocated_bytes": 1, "reserved_bytes": 0, "strict_zero": False})
    else:
        value = json.loads((run / "FAILED.json").read_text())
        value["error"] = "different"
        write(run / "FAILED.json", value)
    completed = execute(root, protocol_sha, fake_bin)
    assert completed.returncode != 0
