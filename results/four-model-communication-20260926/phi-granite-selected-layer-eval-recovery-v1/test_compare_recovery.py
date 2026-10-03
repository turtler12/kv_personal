from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
FROZEN = (
    ROOT.parent
    / "phi-granite-selected-layer-comparison-v1/postprocess-v2/compare_results_v2.py"
)


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "h_selected_layer_recovery_compare_tests", ROOT / "compare_recovery.py"
    )
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value
    spec.loader.exec_module(value)
    return value


subject = load()


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def flags() -> dict[str, bool]:
    return dict(subject.NON_QUALIFYING)


def test_frozen_h_postprocessor_and_science_delegate_are_exact() -> None:
    frozen = subject._load_frozen(FROZEN)
    assert frozen.PROTOCOL_SCHEMA == "phi-granite-selected-layer-comparison-protocol/v1"
    assert frozen.CANDIDATES == subject.CANDIDATES
    source = (ROOT / "compare_recovery.py").read_text()
    assert "decision = frozen.summarize(rows)" in source
    assert "minimum_mean_kl_gain" not in source
    assert "minimum_cases_beating_all_controls" not in source


def failed_lifecycle(root: Path, *, run_before_launch: bool) -> SimpleNamespace:
    pid, monitor_pid = 31, 32
    run_time = 2.0 if run_before_launch else 4.0
    launch_time = 3.0
    error = "parent must be an instance of adapter_class"
    values = {
        "run-v1/RUN.json": {"pid": pid, "unix": run_time, "protocol_sha256": "a" * 64, **flags()},
        "run-v1/FAILED.json": {
            "error": error,
            "traceback": "transfer_controls.TransferControlError: " + error,
            **flags(),
        },
        "run-v1/recipient/primary-error.json": {
            "error_type": "TransferControlError", "error": error, **flags()
        },
        "run-v1/recipient/stage-error.json": {"error": error, **flags()},
        "run-v1/recipient/cleanup.json": {
            "allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True
        },
        "run-v1/source/cleanup.json": {
            "allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True
        },
        "exit.json": {
            "pid": pid, "unix": 5.0, "returncode": 1, "timed_out": False,
            "signals_received": [], "error": None, **flags(),
        },
        "launch.json": {"pid": pid, "monitor_pid": monitor_pid,
                        "started_unix": launch_time, **flags()},
        "monitor-launch.json": {"monitor_pid": monitor_pid, "unix": 1.0,
                                "output": str(root / "run-v1"), **flags()},
    }
    for relative, value in values.items():
        write(root / relative, value)
    return SimpleNamespace(
        _nonqualifying=lambda value, _label: subject._flags(
            value, subject.NON_QUALIFYING, "original"
        )
    )


def test_original_lifecycle_accepts_run_before_parent_launch_timestamp(tmp_path: Path) -> None:
    frozen = failed_lifecycle(tmp_path, run_before_launch=True)
    result = subject._original_lifecycle(tmp_path, "a" * 64, frozen)
    assert result["status"] == "FAILED_AFTER_TRAINING_BEFORE_DEV"
    assert result["completed"] is False


def recovery_terminal(root: Path, endpoints: dict[str, Any]) -> None:
    pid, monitor_pid, protocol_sha = 41, 42, "b" * 64
    results = {}
    for label in subject.CANDIDATES:
        evaluation = root / "run-v1/recipient/evaluation" / label
        evaluation.mkdir(parents=True)
        (evaluation / "measurements.jsonl").write_text("{}\n")
        (evaluation / "memory-observations.jsonl").write_text("{}\n")
        results[label] = {
            "rows": 64,
            "checkpoint": endpoints[label],
            "measurements": subject.binding(evaluation / "measurements.jsonl"),
            "memory_observations": subject.binding(evaluation / "memory-observations.jsonl"),
            **flags(),
        }
    recipient = {
        "schema": subject.RESULT_SCHEMA,
        "models_frozen": True,
        "source_files_unchanged": True,
        "source_files_after": {"bound": True},
        "evaluation_candidates": 2,
        "evaluation_rows": 128,
        "training_endpoints": endpoints,
        "results": results,
        **subject.RECOVERY_FLAGS,
    }
    write(root / "run-v1/recipient/result.json", recipient)
    write(root / "run-v1/result.json", {**recipient, "protocol_sha256": protocol_sha})
    write(root / "run-v1/RUN.json", {"pid": pid, "unix": 2.0,
                                      "protocol_sha256": protocol_sha, **flags()})
    write(root / "run-v1/WORK-COMPLETE.json", {
        "pid": pid, "unix": 4.0, "protocol_sha256": protocol_sha,
        "result_sha256": subject.sha(root / "run-v1/result.json"),
        "original_execution_failed": True,
        "original_success_synthesized": False,
        **flags(),
    })
    write(root / "launch.json", {"pid": pid, "monitor_pid": monitor_pid,
                                  "started_unix": 3.0, **flags()})
    write(root / "monitor-launch.json", {"monitor_pid": monitor_pid, "unix": 1.0,
                                          "output": str(root / "run-v1"), **flags()})
    write(root / "exit.json", {"pid": pid, "unix": 5.0, "returncode": 0,
                                "timed_out": False, "signals_received": [],
                                "error": None, **flags()})


def test_recovery_terminal_accepts_run_before_parent_launch_timestamp(tmp_path: Path) -> None:
    endpoints = {label: {"arm": label, "checkpoint": {"sha256": label}}
                 for label in subject.CANDIDATES}
    recovery_terminal(tmp_path, endpoints)
    recipient, lifecycle = subject._recovery_terminal(tmp_path, "b" * 64, endpoints)
    assert recipient["evaluation_rows"] == 128
    assert lifecycle["completed"] is True


def test_original_success_marker_is_rejected(tmp_path: Path) -> None:
    frozen = failed_lifecycle(tmp_path, run_before_launch=True)
    write(tmp_path / "run-v1/WORK-COMPLETE.json", {})
    with pytest.raises(subject.RecoveryComparisonError, match="rewritten as success"):
        subject._original_lifecycle(tmp_path, "a" * 64, frozen)


def test_protocol_requires_h_worker_and_phi_granite_aliases() -> None:
    source = (ROOT / "compare_recovery.py").read_text()
    assert 'value.get("worker_id") != "h100"' in source
    assert 'value.get("source_alias") != "phi3"' in source
    assert 'value.get("target_alias") != "granite"' in source
    assert subject.PHYSICAL_SCHEMA.startswith("phi-granite-")


def test_original_consumer_is_staged_and_bound_to_source_protocol(
    tmp_path: Path,
) -> None:
    protocol = tmp_path / "protocol-h100-v1.json"
    write(protocol, {})
    source = tmp_path / "source-compare.py"
    source.write_text("SOURCE = True\n")
    staged = tmp_path / "upload-v1/original_compare_results.py"
    staged.parent.mkdir()
    staged.write_bytes(source.read_bytes())

    observed = subject._staged_original_consumer(protocol)
    assert observed == staged
    subject._same_binding(
        subject.binding(source), observed, "original selected-layer postprocessor"
    )

    staged.write_text("SOURCE = False\n")
    with pytest.raises(subject.RecoveryComparisonError, match="binding mismatch"):
        subject._same_binding(
            subject.binding(source), observed, "original selected-layer postprocessor"
        )


def test_original_consumer_colocated_remote_fallback(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol-h100-v1.json"
    write(protocol, {})
    consumer = tmp_path / "original_compare_results.py"
    consumer.write_text("SOURCE = True\n")
    assert subject._staged_original_consumer(protocol) == consumer


def test_original_consumer_binding_follows_source_protocol_manifest(
    tmp_path: Path,
) -> None:
    protocol = tmp_path / "protocol-h100-v1.json"
    consumer = tmp_path / "upload-v1/compare_results.py"
    consumer.parent.mkdir()
    consumer.write_text("SOURCE = True\n")
    manifest = tmp_path / "upload-manifest-v1.json"
    write(
        manifest,
        {
            "schema": "selected-layer-upload/v1",
            "files": {"compare_results.py": subject.binding(consumer)},
        },
    )
    manifest_binding = subject.binding(manifest)
    observed = subject._original_consumer_binding(protocol, manifest_binding)
    assert observed == subject.binding(consumer)

    write(manifest, {"schema": "selected-layer-upload/v1", "files": {}})
    manifest_binding = subject.binding(manifest)
    with pytest.raises(subject.RecoveryComparisonError, match="manifest changed"):
        subject._original_consumer_binding(protocol, manifest_binding)
