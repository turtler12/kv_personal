from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "multisource_receiver_completion_tests", ROOT / "verify_completion.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verify = load_module()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def flagged(**values: Any) -> dict[str, Any]:
    return {**values, **verify.FLAGS}


def terminal_fixture(tmp_path: Path) -> Path:
    parent = tmp_path / "attempt-v1/gh200"
    run = parent / "run-v1"
    pid, monitor_pid = 11, 12
    recipient = flagged(
        schema="qwen-phi-multisource-receiver-result/v1",
        models_frozen=True,
        source_files_unchanged=True,
        source_files_after={},
        updates_per_arm=2048,
        training_arms=1,
        training_cases=2048,
        baseline_training_reused=True,
        baseline_checkpoint_sha256="x",
        evaluation_candidates=2,
        evaluation_rows=128,
        initialization_cases_per_arm=16,
        fresh_optimizer_per_arm=True,
        optimizer_state_resumed=False,
        representation_probe_is_separate=True,
        training_endpoints={label: {} for label in verify.LABELS},
        results={label: {} for label in verify.LABELS},
    )
    write(run / "recipient/result.json", recipient)
    write(run / "result.json", {**recipient, "protocol_sha256": verify.PROTOCOL_SHA256})
    write(run / "RUN.json", flagged(pid=pid, unix=1.0, protocol_sha256=verify.PROTOCOL_SHA256))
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
        flagged(pid=pid, unix=3.0, returncode=0, timed_out=False, signals_received=[], error=None),
    )
    return parent


def test_terminal_closes_result_and_rejects_failure(tmp_path: Path) -> None:
    parent = terminal_fixture(tmp_path)
    assert verify._terminal(parent)["pid"] == 11
    write(parent / "dispatch-failed.json", {"error": "injected"})
    with pytest.raises(ValueError, match="failure marker"):
        verify._terminal(parent)


def test_terminal_rejects_nonzero_exit(tmp_path: Path) -> None:
    parent = terminal_fixture(tmp_path)
    exited = verify.load(parent / "exit.json")
    exited["returncode"] = 1
    write(parent / "exit.json", exited)
    with pytest.raises(ValueError, match="terminal lifecycle"):
        verify._terminal(parent)


def test_physical_rejects_changed_content_and_symlink(tmp_path: Path) -> None:
    path = tmp_path / "capture.pt"
    path.write_bytes(b"bound")
    binding = {"path": str(path), "bytes": 5, "sha256": verify.sha(path)}
    assert verify.physical(binding, rehash=True)["rehashed"] is True
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="content changed"):
        verify.physical(binding, rehash=True)
    link = tmp_path / "link.pt"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="symlink"):
        verify.physical({**binding, "path": str(link)}, rehash=False)


def test_source_partition_stats_train_and_rehashes_fresh_dev(tmp_path: Path) -> None:
    parent = tmp_path / "attempt-v1/gh200"
    run = parent / "run-v1"
    train, dev = tmp_path / "train.pt", tmp_path / "dev.pt"
    train.write_bytes(b"train")
    dev.write_bytes(b"dev")
    train_binding = {"path": str(train), "bytes": 5, "sha256": verify.sha(train)}
    dev_binding = {"path": str(dev), "bytes": 3, "sha256": verify.sha(dev)}
    payload = tmp_path / "cases.json"
    write(payload, {"cases": [{"id": "train", "study_split": "training"}, {"id": "dev", "study_split": "validation"}]})
    index = tmp_path / "index.json"
    write(index, {"train": {"file": train_binding}})
    prior = verify.physical(train_binding, rehash=False)
    closure = tmp_path / "closure.json"
    write(closure, {"source_records": [prior]})
    inventory = flagged(
        case_ids=["train", "dev"],
        files=[{"case_id": "train", "file": train_binding}, {"case_id": "dev", "file": dev_binding}],
        source_files_unchanged=True,
    )
    write(run / "recipient/source-files-before.json", inventory)
    write(run / "recipient/source-files-after.json", inventory)
    protocol = {
        "data": {"path": str(payload)},
        "training_capture_index": {"path": str(index)},
        "baseline_reference": {"physical_closure": {"path": str(closure)}},
    }
    observed = verify._sources(
        parent, protocol, {"source_files_after": inventory},
        expected_training=1, expected_validation=1,
    )
    assert observed["training_statted"] == 1
    assert observed["training_rehashed"] == 0
    assert observed["validation_rehashed"] == 1


def test_command_is_exact_gh_host_and_has_no_cuda_import() -> None:
    command = verify.command()
    assert f"ubuntu@{verify.HOST}" in command
    assert verify.HOST == "192.222.58.253"
    source = (ROOT / "verify_completion.py").read_text()
    assert "import torch" not in source
    assert "import transformers" not in source


def test_publication_is_atomic_and_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "receipt.json"
    original = verify.json.dump

    def interrupted(*_args: Any, **_kwargs: Any) -> None:
        raise KeyboardInterrupt("injected")

    monkeypatch.setattr(verify.json, "dump", interrupted)
    with pytest.raises(KeyboardInterrupt):
        verify.publish(output, {"complete": True})
    assert not output.exists() and list(tmp_path.iterdir()) == []
    monkeypatch.setattr(verify.json, "dump", original)
    verify.publish(output, {"complete": True})
    with pytest.raises(FileExistsError):
        verify.publish(output, {"complete": False})
