from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import types
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("evaluation_retry_driver_tests", HERE / "evaluation_driver.py")


class Cuda:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.allocated = 11
        self.reserved = 22

    def memory_allocated(self) -> int:
        return self.allocated

    def memory_reserved(self) -> int:
        return self.reserved

    def synchronize(self) -> None:
        self.calls.append("cuda.synchronize")

    def empty_cache(self) -> None:
        self.calls.append("cuda.empty_cache")
        self.reserved = self.allocated


class Torch:
    def __init__(self, calls: list[str]) -> None:
        self.cuda = Cuda(calls)


def test_lifetime_barrier_exact_order_and_observations(monkeypatch: Any) -> None:
    calls: list[str] = []
    monkeypatch.setattr(gc, "collect", lambda: calls.append("gc.collect"))
    before, after = driver.lifetime_barrier(Torch(calls))
    assert calls == driver.BARRIER
    assert before == {"allocated_bytes": 11, "reserved_bytes": 22}
    assert after == {"allocated_bytes": 11, "reserved_bytes": 11}


def test_execute_preserves_primary_when_cleanup_also_fails(
    monkeypatch: Any, tmp_path: Path
) -> None:
    primary = RuntimeError("measurement failed")

    def fail_body(*args: Any) -> dict[str, Any]:
        state = args[-1]
        state.update({"torch": object(), "runtime": object()})
        raise primary

    def fail_cleanup(*_args: Any) -> None:
        raise ValueError("cleanup failed")

    monkeypatch.setattr(driver, "_execute_body", fail_body)
    monkeypatch.setitem(
        sys.modules, "base_driver", types.SimpleNamespace(cleanup=fail_cleanup)
    )
    with pytest.raises(RuntimeError, match="measurement failed"):
        driver.execute({}, {}, object(), tmp_path)
    cleanup_error = json.loads((tmp_path / "cleanup-error.json").read_text())
    assert cleanup_error == {"error": "cleanup failed", "type": "ValueError"}


def test_protocol_is_strictly_evaluation_only() -> None:
    protocol = json.loads((HERE / "evaluation-protocol-v1.json").read_text())
    assert protocol["training_authorized"] is False
    assert protocol["capture_authorized"] is False
    assert protocol["initialization_authorized"] is False
    assert protocol["cohort_exposed"] is True
    assert protocol["decision_authorized"] is False
    assert protocol["evaluation_labels"] == ["parent", "endpoint"]
    assert protocol["source_training_acceptance"]["sha256"] == (
        "d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50"
    )
    assert protocol["source_run_artifacts"]["checkpoints"] == {
        "0": {
            "bytes": 616454265,
            "path": "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/h100/run-v1/recipient/training/step-00000.pt",
            "sha256": "cf15c7d6d4f0ecae448a57efa9c999efadd5fb9fa1f86b3cf22374728776bc24",
        },
        "128": {
            "bytes": 616454265,
            "path": "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/h100/run-v1/recipient/training/step-00128.pt",
            "sha256": "ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff",
        },
    }


def test_bundle_replays_manifest_exactly() -> None:
    manifest = json.loads((HERE / "upload-manifest-v1.json").read_text())
    expected = {Path(row["path"]).name: row for row in manifest["files"]}
    with tarfile.open(HERE / "code-config-evaluation-v1.tar.gz", "r:gz") as stream:
        members = [member for member in stream.getmembers() if member.isfile()]
        assert {member.name for member in members} == set(expected)
        for member in members:
            extracted = stream.extractfile(member)
            assert extracted is not None
            content = extracted.read()
            row = expected[member.name]
            assert len(content) == row["bytes"]
            assert hashlib.sha256(content).hexdigest() == row["sha256"]


def test_driver_has_no_training_or_capture_entrypoint() -> None:
    source = (HERE / "evaluation_driver.py").read_text()
    assert "train_128(" not in source
    assert "train_step(" not in source
    assert "capture_sources(" not in source
    assert "initialize_and_scratch(" not in source
    assert '"training_performed": False' in source
    assert '"capture_performed": False' in source
    assert '"initialization_performed": False' in source
