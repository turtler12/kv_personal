from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "selected_layer_recovery_physical_tests", ROOT / "verify_recovery_completion.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify = load_module()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def flagged(**values: Any) -> dict[str, Any]:
    return {**values, **verify.FLAGS}


def recovery_flagged(**values: Any) -> dict[str, Any]:
    return {**values, **verify.RECOVERY_FLAGS}


def terminal_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    parent = tmp_path / "attempt-v1/h100"
    run = parent / "run-v1"
    pid, monitor_pid = 101, 102
    recipient = recovery_flagged(
        schema="phi-granite-selected-layer-eval-recovery-result/v1",
        models_frozen=True,
        source_files_unchanged=True,
        source_files_after={},
        evaluation_candidates=2,
        evaluation_rows=128,
        training_endpoints={label: {} for label in verify.LABELS},
        results={label: {} for label in verify.LABELS},
    )
    write(run / "recipient/result.json", recipient)
    result = {**recipient, "protocol_sha256": verify.PROTOCOL_SHA256}
    write(run / "result.json", result)
    write(
        run / "RUN.json",
        flagged(pid=pid, unix=1.0, protocol_sha256=verify.PROTOCOL_SHA256),
    )
    write(
        run / "WORK-COMPLETE.json",
        flagged(
            pid=pid,
            unix=2.0,
            protocol_sha256=verify.PROTOCOL_SHA256,
            result_sha256=verify.sha(run / "result.json"),
        ),
    )
    write(parent / "launch.json", flagged(pid=pid, monitor_pid=monitor_pid, started_unix=1.5))
    write(parent / "monitor-launch.json", flagged(monitor_pid=monitor_pid, unix=0.5))
    write(
        parent / "exit.json",
        flagged(
            pid=pid,
            unix=3.0,
            returncode=0,
            timed_out=False,
            signals_received=[],
            error=None,
        ),
    )
    return parent, recipient


def test_terminal_strong_links_and_rejects_nonzero_exit(tmp_path: Path) -> None:
    parent, recipient = terminal_fixture(tmp_path)
    result = verify._terminal(parent, {})
    assert result["recipient"] == recipient
    exited = verify.load(parent / "exit.json")
    exited["returncode"] = 1
    (parent / "exit.json").write_text(json.dumps(exited) + "\n")
    with pytest.raises(ValueError, match="terminal lifecycle"):
        verify._terminal(parent, {})


def test_terminal_rejects_failure_marker(tmp_path: Path) -> None:
    parent, _ = terminal_fixture(tmp_path)
    write(parent / "run-v1/FAILED.json", {"error": "late failure"})
    with pytest.raises(ValueError, match="failure marker"):
        verify._terminal(parent, {})

    (parent / "run-v1/FAILED.json").unlink()
    write(parent / "dispatch-failed.json", {"error": "monitor setup failed"})
    with pytest.raises(ValueError, match="failure marker"):
        verify._terminal(parent, {})


def test_physical_rejects_symlink_and_content_change(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_bytes(b"bound")
    binding = {"path": str(target), "bytes": 5, "sha256": verify.sha(target)}
    assert verify.physical(binding, rehash=True)["rehashed"] is True
    target.write_bytes(b"other")
    with pytest.raises(ValueError, match="content changed"):
        verify.physical(binding, rehash=True)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        verify.physical({**binding, "path": str(link)}, rehash=False)


def test_receipt_publication_is_atomic_and_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "receipt.json"
    original_dump = verify.json.dump

    def interrupted(*_args: Any, **_kwargs: Any) -> None:
        raise KeyboardInterrupt("injected publication interruption")

    monkeypatch.setattr(verify.json, "dump", interrupted)
    with pytest.raises(KeyboardInterrupt, match="publication interruption"):
        verify.publish(output, {"complete": True})
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(verify.json, "dump", original_dump)
    verify.publish(output, {"complete": True})
    assert verify.load(output) == {"complete": True}
    with pytest.raises(FileExistsError):
        verify.publish(output, {"complete": False})
    assert verify.load(output) == {"complete": True}


def test_command_is_exact_authorized_host_and_never_imports_cuda() -> None:
    command = verify.command(
        {
            "remote_root": str(verify.REMOTE_ROOT),
            "original_root": str(verify.ORIGINAL_ROOT),
            "installed_files": 20,
        }
    )
    assert f"ubuntu@{verify.HOST}" in command
    assert verify.HOST == "192.222.52.111"
    assert "torch" not in (ROOT / "verify_recovery_completion.py").read_text()
    assert "cuda" not in (ROOT / "verify_recovery_completion.py").read_text().lower()


def test_source_closure_stats_dev_and_rehashes_only_endpoints(tmp_path: Path) -> None:
    parent = tmp_path / "recovery/attempt-v1/h100"
    run = parent / "run-v1"
    train = tmp_path / "train.pt"
    dev = tmp_path / "dev.pt"
    train.write_bytes(b"train")
    dev.write_bytes(b"dev")
    train_binding = {"path": str(train), "bytes": 5, "sha256": verify.sha(train)}
    dev_binding = {"path": str(dev), "bytes": 3, "sha256": verify.sha(dev)}
    records = [
        {"case_id": "train", "file": train_binding},
        {"case_id": "dev", "file": dev_binding},
    ]
    inventory = flagged(case_ids=["train", "dev"], files=records, source_files_unchanged=True)
    write(run / "recipient/source-files-before.json", inventory)
    write(run / "recipient/source-files-after.json", inventory)
    fresh = tmp_path / "fresh.json"
    write(fresh, {"dev": {"file": dev_binding}})
    endpoint_bindings = {}
    training_endpoints = {}
    physical_endpoints = {}
    for label in verify.LABELS:
        path = tmp_path / f"{label}.pt"
        path.write_bytes(label.encode())
        binding = {"path": str(path), "bytes": path.stat().st_size, "sha256": verify.sha(path)}
        endpoint_bindings[label] = binding
        training_endpoints[label] = {"checkpoint": binding}
        physical_endpoints[label] = verify.physical(binding, rehash=True)
    dev_stat = verify.physical(dev_binding, rehash=False)
    physical_receipt = {
        "source_records": [verify.physical(train_binding, rehash=False), dev_stat],
        "endpoints": physical_endpoints,
    }
    recipient = {"source_files_after": inventory, "training_endpoints": training_endpoints}
    observations, endpoints = verify._source_and_endpoints(
        parent,
        {"original_execution": {"captures": {"path": str(fresh)}}},
        physical_receipt,
        recipient,
        1,
        2,
    )
    assert len(observations) == 1 and observations[0]["rehashed"] is False
    assert all(value["rehashed"] is True for value in endpoints.values())
