"""Exercise the detached evaluation boundary without starting a GPU process."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paired_launch_test", HERE / "launch_evaluate.py")
assert SPEC is not None and SPEC.loader is not None
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


def configured(tmp_path, monkeypatch, verdict="APPROVE_EVALUATION_EXECUTION"):
    protocol = tmp_path / "protocol.json"
    review = tmp_path / "review.json"
    output = tmp_path / "evaluation"
    protocol.write_text(json.dumps({
        "output": str(output), "timeout_seconds": 8100,
        "code": {
            "launch": {"sha256": launch.sha(HERE / "launch_evaluate.py")},
            "evaluation_driver": {"path": "/bound/evaluation_driver.py"},
        },
    }))
    review.write_text(json.dumps({"verdict": verdict, "protocol_sha256": launch.sha(protocol)}))
    monkeypatch.setattr(sys, "argv", [
        launch.__file__, "--protocol", str(protocol), "--review", str(review),
        "--protocol-sha256", launch.sha(protocol), "--review-sha256", launch.sha(review),
    ])
    return output


def test_dispatch_binds_exact_driver_review_and_own_monitor(tmp_path, monkeypatch):
    output = configured(tmp_path, monkeypatch)
    calls = []

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(pid=42)

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    launch.main()
    record = json.loads(output.with_suffix(".dispatch.json").read_text())
    assert record["command"][2] == "/bound/evaluation_driver.py"
    assert record["protocol_sha256"] == hashlib.sha256((tmp_path / "protocol.json").read_bytes()).hexdigest()
    assert len(calls) == 1
    assert calls[0][0][-1] == "--monitor"
    assert calls[0][1]["start_new_session"] is True
    assert not output.exists()


def test_training_review_cannot_authorize_evaluation(tmp_path, monkeypatch):
    output = configured(tmp_path, monkeypatch, "APPROVE_TRAINING_EXECUTION")
    with pytest.raises(ValueError, match="launcher or review not bound"):
        launch.main()
    assert not output.with_suffix(".dispatch.json").exists()
