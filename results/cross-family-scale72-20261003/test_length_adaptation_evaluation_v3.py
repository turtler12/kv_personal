from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


supervisor = load("supervise_length_adaptation_evaluation_v3")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def test_evaluator_is_scientifically_identical_to_v2_except_output_name() -> None:
    previous = (HERE / "evaluate_length_adaptation_v2.py").read_text()
    current = (HERE / "evaluate_length_adaptation_v3.py").read_text()
    normalized = current.replace(
        "length-adaptation-evaluation-v3", "length-adaptation-evaluation-v2"
    ).replace("evaluate_length_adaptation_v3.py", "evaluate_length_adaptation_v2.py")
    assert normalized == previous


def test_real_five_key_preparation_shape_and_separate_schedule_pass() -> None:
    audit = json.loads((
        HERE / "remote-evidence/length-adaptation-v2/prepare/independent-audit.json"
    ).read_text())
    policy = json.loads((HERE / "length-adaptation-policy-v2.json").read_text())
    supervisor.verify_predecessor_preparation_bindings(audit, policy)
    legacy_six_key = dict(audit)
    legacy_six_key["predecessor_rejection_sha256"] = {
        **audit["predecessor_rejection_sha256"],
        "parent_length_adaptation_schedule_sha256": policy[
            "parent_length_adaptation_schedule_sha256"
        ],
    }
    with pytest.raises(RuntimeError, match="predecessor binding differs"):
        supervisor.verify_predecessor_preparation_bindings(legacy_six_key, policy)
    tampered = dict(audit)
    tampered["predecessor_schedule_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="predecessor binding differs"):
        supervisor.verify_predecessor_preparation_bindings(tampered, policy)


def test_failed_v2_admission_is_bound_and_gpu_artifacts_must_be_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "TRAIN_OUTPUT", tmp_path / "length-adaptation-v2")
    monkeypatch.setattr(supervisor, "PYTHON", tmp_path / "runtime-v2/bin/python")
    source_manifest = tmp_path / "length-adaptation-evaluation-src-v2/deployment-manifest.json"
    launch_path = tmp_path / "length-adaptation-evaluation-v2-development-launch.json"
    log_path = tmp_path / "length-adaptation-evaluation-v2-development-supervisor.log"
    train_done = tmp_path / "length-adaptation-v2/train/DONE.json"
    write(source_manifest, {"version": "length-adaptation-evaluation-src-v2"})
    write(train_done, {"updates": 128})
    write(launch_path, {
        "pid": supervisor.FAILED_V2_PID,
        "evaluation_source_manifest_sha256": supervisor.sha(source_manifest),
        "train_done_sha256": supervisor.sha(train_done),
        "command": [
            str(supervisor.PYTHON), "-u",
            str(tmp_path / "length-adaptation-evaluation-src-v2"
                / "supervise_length_adaptation_evaluation_v2.py"),
            "--phase", "development",
        ],
    })
    log_path.write_text("RuntimeError: independent preparation predecessor binding differs\n")
    monkeypatch.setattr(
        supervisor, "FAILED_V2_SOURCE_MANIFEST_SHA256", supervisor.sha(source_manifest)
    )
    monkeypatch.setattr(supervisor, "FAILED_V2_LAUNCH_SHA256", supervisor.sha(launch_path))
    monkeypatch.setattr(supervisor, "FAILED_V2_LOG_SHA256", supervisor.sha(log_path))
    result = supervisor.verify_failed_v2_admission()
    assert result["failed_before_gpu_admission"] is True
    (tmp_path / "length-adaptation-evaluation-v2").mkdir()
    with pytest.raises(RuntimeError, match="GPU/output evidence"):
        supervisor.verify_failed_v2_admission()


def test_v3_paths_are_fresh_and_distinct() -> None:
    assert supervisor.SOURCE.name == "length-adaptation-evaluation-src-v3"
    assert supervisor.OUTPUT.name == "length-adaptation-evaluation-v3"
    assert supervisor.TRAIN_OUTPUT.name == "length-adaptation-v2"
    assert supervisor.SOURCE_FILES == {
        "evaluate_length_adaptation_v3.py",
        "supervise_length_adaptation_evaluation_v3.py",
    }
