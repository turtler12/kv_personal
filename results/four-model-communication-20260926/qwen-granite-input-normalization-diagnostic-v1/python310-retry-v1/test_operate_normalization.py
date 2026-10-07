from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "operate_normalization_under_test", ROOT / "operate_normalization.py"
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _base() -> tuple[dict[str, Any], dict[str, Any]]:
    bundle = {
        "config": {"path": "/config", "bytes": 1, "sha256": "a" * 64},
        "archive": {"path": "/archive", "bytes": 1, "sha256": "b" * 64},
        "manifest": {"path": "/manifest", "bytes": 1, "sha256": "c" * 64},
        "files": 19,
    }
    config = {
        "output_root": subject.REMOTE + "/attempt-v1",
        "code": {
            "launcher": {"path": subject.REMOTE + "/code-v1/launch_evaluation.py"}
        },
        "cuda": {
            "gpu_uuid": "GPU-X",
            "minimum_free_bytes": 10,
            "minimum_host_available_bytes": 20,
            "disk_reserve_bytes": 30,
        },
        "lock": {"path": "/lock", "device": 1, "inode": 2},
    }
    return bundle, config


def _cpu(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-input-normalization-diagnostic-cpu-validation/v1",
        "config_sha256": bundle["config"]["sha256"],
        "cpu_validation_passed": True,
        "calibration_cases_verified": 32,
        "measurement_cases_verified": 32,
        "source_files_statted": 64,
        "checkpoint_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "torch_imported": True,
        "imported_helpers": subject.CPU_HELPERS,
        "cuda_initialized": False,
        **subject.FLAGS,
    }


def _run(bundle: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    dispatch = {
        "schema": "qwen-granite-input-normalization-diagnostic-dispatch/v1",
        "config_sha256": bundle["config"]["sha256"],
        "monitor_pid": 123,
        "output": config["output_root"] + "/run-v1",
        "unix": 1.0,
        **subject.FLAGS,
    }
    arguments = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        config["code"]["launcher"]["path"],
        "--config",
        subject.REMOTE + "/code-v1/protocol-gh200-v1.json",
        "--config-sha256",
        bundle["config"]["sha256"],
        "--monitor",
    ]
    return {
        "dispatch": dispatch,
        "proof": {
            "dispatch": dispatch,
            "monitor_launch": {
                **dispatch,
                "schema": "qwen-granite-input-normalization-diagnostic-monitor-launch/v1",
                "arguments": arguments,
            },
            "process_arguments": [arguments[0], "/proc/self/fd/7", *arguments[2:]],
            "monitor_alive": True,
        },
    }


def test_exact_cpu_and_monitor_results_pass() -> None:
    bundle, config = _base()
    subject.validate_result("validate", _cpu(bundle), config, bundle)
    subject.validate_result("run", _run(bundle, config), config, bundle)


@pytest.mark.parametrize(
    ("kind", "mutation"),
    [
        ("cpu", lambda value: value.update(measurement_cases_verified=31)),
        ("cpu", lambda value: value.update(imported_helpers=[])),
        ("run", lambda value: value["proof"].update(monitor_alive=False)),
        (
            "run",
            lambda value: value["proof"]["monitor_launch"].update(arguments=[]),
        ),
    ],
)
def test_result_hostiles_fail(kind: str, mutation: Any) -> None:
    bundle, config = _base()
    value = _cpu(bundle) if kind == "cpu" else _run(bundle, config)
    mutation(value)
    with pytest.raises(ValueError):
        subject.validate_result(
            "validate" if kind == "cpu" else "run", value, config, bundle
        )


class _Snapshots:
    def __init__(self, values: dict[Path, tuple[bytes, dict[str, Any]]]) -> None:
        self.values = values

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        return self.values[path]


def test_receipt_replays_raw_stdout_and_rejects_detached_result() -> None:
    bundle, config = _base()
    result = _cpu(bundle)
    raw = (json.dumps(result) + "\n").encode()
    stdout_path = ROOT / "validate-v1.validate.stdout"
    stderr_path = ROOT / "validate-v1.validate.stderr"
    bundle_path = ROOT / "bundle-v1.json"
    review_path = ROOT / "operator-independent-review-v1.json"
    bundle_raw, review_raw = b"bundle", b"review"
    values = {
        stdout_path: (raw, _binding(raw, stdout_path)),
        stderr_path: (b"", _binding(b"", stderr_path)),
        bundle_path: (bundle_raw, _binding(bundle_raw, bundle_path)),
        review_path: (review_raw, _binding(review_raw, review_path)),
    }
    receipt = {
        "schema": "qwen-granite-input-normalization-diagnostic-operator-receipt/v1",
        "stage": "validate",
        "config_sha256": bundle["config"]["sha256"],
        "config": bundle["config"],
        "bundle": values[bundle_path][1],
        "code_review": values[review_path][1],
        "started_unix": 1.0,
        "finished_unix": 2.0,
        "success": True,
        "evidence": [
            {
                "action": "validate",
                "returncode": 0,
                "stdout": values[stdout_path][1],
                "stderr": values[stderr_path][1],
            }
        ],
        "result": result,
        "error_type": None,
        "error": None,
        **subject.FLAGS,
    }
    snapshots = _Snapshots(values)
    subject.validate_receipt(receipt, "validate", snapshots, config, bundle)
    changed = copy.deepcopy(receipt)
    changed["result"]["measurement_cases_verified"] = 31
    with pytest.raises(ValueError, match="detached"):
        subject.validate_receipt(changed, "validate", snapshots, config, bundle)
