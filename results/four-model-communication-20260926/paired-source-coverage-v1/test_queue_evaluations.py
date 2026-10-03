from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "paired_queue_evaluations_test", HERE / "queue_evaluations.py"
)
assert SPEC is not None and SPEC.loader is not None
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = tmp_path / "queue-v1"
    monkeypatch.setattr(queue, "OUTPUT", output)
    monkeypatch.setattr(queue, "PYTHON", sys.executable)
    launch = tmp_path / "launch_evaluate.py"
    launch.write_text("# bound launcher\n")
    launch_binding = {
        "path": str(launch.resolve()),
        "bytes": launch.stat().st_size,
        "sha256": sha(launch),
    }
    lock_path = tmp_path / "gpu.lock"
    lock_path.write_text("")
    lock_stat = lock_path.stat()
    lock = {
        "path": str(lock_path.resolve()),
        "device": lock_stat.st_dev,
        "inode": lock_stat.st_ino,
    }
    queue_path = HERE / "queue_evaluations.py"
    queue_binding = {
        "path": str(queue_path.resolve()),
        "bytes": queue_path.stat().st_size,
        "sha256": sha(queue_path),
    }
    entries = []
    protocols = {}
    for arm in queue.ARMS:
        checkpoint = tmp_path / f"{arm}.pt"
        checkpoint.write_bytes(arm.encode())
        evaluation_output = tmp_path / f"evaluate-{arm}-v1"
        protocol = {
            "schema": "paired-source-coverage-evaluation-protocol/v1",
            "arm": arm,
            "timeout_seconds": 8100,
            "expected_rows": 384,
            "quality_certified": False,
            "promotion_allowed": False,
            "resource_limits": dict(queue.RESOURCE_LIMITS),
            "output": str(evaluation_output),
            "code": {"launch": launch_binding},
            "inputs": {
                "checkpoint": {
                    "path": str(checkpoint),
                    "bytes": checkpoint.stat().st_size,
                    "sha256": sha(checkpoint),
                }
            },
        }
        protocol_binding = write(tmp_path / f"protocol-{arm}.json", protocol)
        review_binding = write(
            tmp_path / f"review-{arm}.json",
            {
                "verdict": "APPROVE_EVALUATION_EXECUTION",
                "protocol_sha256": protocol_binding["sha256"],
                "quality_certified": False,
            },
        )
        entries.append(
            {"arm": arm, "protocol": protocol_binding, "review": review_binding}
        )
        protocols[arm] = protocol
    config = {
        "schema": queue.SCHEMA,
        "output": str(output),
        "python": sys.executable,
        "queue": queue_binding,
        "lock": lock,
        "quality_certified": False,
        "promotion_allowed": False,
        "launch": launch_binding,
        "evaluations": entries,
    }
    config_path = tmp_path / "queue-config.json"
    write(config_path, config)
    return config_path, config, protocols


def complete(protocol: dict, item: dict, pid: int) -> None:
    prefix = Path(protocol["output"])
    prefix.mkdir()
    checkpoint_sha = protocol["inputs"]["checkpoint"]["sha256"]
    manifest = {"manifest_sha256": "c" * 64, "tensor_count": 13}
    raw_rows = prefix / "raw-rows.jsonl"
    score = prefix / "score.json"
    raw_rows.write_text("rows\n")
    score.write_text("{}\n")
    result = {
        "schema": "paired-source-endpoint-evaluation-result/v1",
        "physical_rows": 384,
        "runtime_validations": 384,
        "checkpoint_arm": item["arm"],
        "checkpoint_sha256": checkpoint_sha,
        "evaluated_checkpoint": {
            "arm": item["arm"],
            "sha256": checkpoint_sha,
            "step": 116,
        },
        "checkpoint_evidence": {
            "arm": item["arm"],
            "step": 116,
            "sha256": checkpoint_sha,
            "state_manifest": manifest,
        },
        "adapter_frozen": {
            "identical": True,
            "before_state_manifest": manifest,
            "after_state_manifest": manifest,
        },
        "raw_rows_sha256": sha(raw_rows),
        "score_sha256": sha(score),
        "final_cleanup": {
            "strict_zero_required": True,
            "allocated_after_cublas_clear": 0,
            "reserved_after_cleanup": 0,
        },
        "quality_certified": False,
        "promotion_allowed": False,
    }
    result_path = prefix / "result.json"
    result_path.write_text(json.dumps(result, sort_keys=True) + "\n")
    write(
        prefix / "DONE.json",
        {
            "pid": pid,
            "arm": item["arm"],
            "protocol_sha256": item["protocol"]["sha256"],
            "result_sha256": sha(result_path),
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    write(
        prefix.with_suffix(".exit.json"),
        {
            "pid": pid,
            "returncode": 0,
            "error": None,
            "driver_running": False,
            "protocol_sha256": item["protocol"]["sha256"],
        },
    )


def test_queue_runs_both_in_fixed_order(tmp_path, monkeypatch):
    config_path, config, protocols = fixture(tmp_path, monkeypatch)
    observed = []

    def runner(command, **kwargs):
        arm = queue.ARMS[len(observed)]
        observed.append((arm, command, kwargs))
        complete(
            protocols[arm],
            config["evaluations"][len(observed) - 1],
            100 + len(observed),
        )
        return subprocess.CompletedProcess(command, 0)

    terminal = queue.run_queue(config_path, runner=runner)
    assert [item[0] for item in observed] == list(queue.ARMS)
    assert all("timeout" not in item[2] for item in observed)
    assert all(item[1][-1] == "--monitor" for item in observed)
    assert [item["arm"] for item in terminal["completed"]] == list(queue.ARMS)
    for item in terminal["completed"]:
        release = json.loads(Path(item["release"]["path"]).read_text())
        assert release["owned_pid_absent"] is True
        assert release["gpu_lane_released"] is True
        assert release["persistent_lock"]["inode"] == config["lock"]["inode"]
        assert release["persistent_lock"]["unlinked"] is False
    assert (Path(config["output"]) / "DONE.json").is_file()
    assert not (Path(config["output"]) / "FAILED.json").exists()


@pytest.mark.parametrize("field", ["arm_timeout_seconds", "unrecognized"])
def test_queue_rejects_stale_or_foreign_configuration(tmp_path, monkeypatch, field):
    config_path, config, _ = fixture(tmp_path, monkeypatch)
    config[field] = 2460
    write(config_path, config)
    with pytest.raises(ValueError, match="queue scope changed"):
        queue.validate(config_path)
    assert not Path(config["output"]).exists()


def test_failed_first_arm_stops_queue_before_next_launch(tmp_path, monkeypatch):
    config_path, config, protocols = fixture(tmp_path, monkeypatch)
    observed = []

    def runner(command, **_kwargs):
        arm = queue.ARMS[len(observed)]
        observed.append(arm)
        return subprocess.CompletedProcess(command, 7)

    with pytest.raises(RuntimeError, match="broad launcher exited 7"):
        queue.run_queue(config_path, runner=runner)
    assert observed == ["broad"]
    output = Path(config["output"])
    failed = json.loads((output / "FAILED.json").read_text())
    assert failed["completed"] == []
    assert not (output / "DONE.json").exists()
    assert not Path(protocols["repetition"]["output"]).exists()


def test_unreleased_shared_lock_stops_before_second_arm(tmp_path, monkeypatch):
    config_path, config, protocols = fixture(tmp_path, monkeypatch)
    descriptor = Path(config["lock"]["path"]).open("r+")
    fcntl.flock(descriptor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    calls = []

    def runner(command, **_kwargs):
        calls.append(command)
        complete(protocols["broad"], config["evaluations"][0], 211)
        return subprocess.CompletedProcess(command, 0)

    try:
        with pytest.raises(ValueError, match="did not release"):
            queue.run_queue(config_path, runner=runner)
    finally:
        fcntl.flock(descriptor.fileno(), fcntl.LOCK_UN)
        descriptor.close()
    assert len(calls) == 1
    assert (
        not Path(protocols["broad"]["output"])
        .with_name("evaluate-broad-v1-release.json")
        .exists()
    )


def test_invalid_completion_prevents_next_launch(tmp_path, monkeypatch):
    config_path, config, protocols = fixture(tmp_path, monkeypatch)
    calls = []

    def runner(command, **_kwargs):
        calls.append(command)
        complete(protocols["broad"], config["evaluations"][0], 301)
        result_path = Path(protocols["broad"]["output"]) / "result.json"
        result = json.loads(result_path.read_text())
        result["runtime_validations"] = 383
        result_path.write_text(json.dumps(result))
        done_path = Path(protocols["broad"]["output"]) / "DONE.json"
        done = json.loads(done_path.read_text())
        done["result_sha256"] = sha(result_path)
        done_path.write_text(json.dumps(done))
        return subprocess.CompletedProcess(command, 0)

    with pytest.raises(ValueError, match="completion changed"):
        queue.run_queue(config_path, runner=runner)
    assert len(calls) == 1


@pytest.mark.parametrize("mutation", ["failed", "raw_rows", "score"])
def test_conflicting_or_changed_completion_artifacts_stop_queue(
    tmp_path, monkeypatch, mutation
):
    config_path, config, protocols = fixture(tmp_path, monkeypatch)
    calls = []

    def runner(command, **_kwargs):
        calls.append(command)
        complete(protocols["broad"], config["evaluations"][0], 302)
        prefix = Path(protocols["broad"]["output"])
        if mutation == "failed":
            (prefix / "FAILED.json").write_text("{}")
        elif mutation == "raw_rows":
            (prefix / "raw-rows.jsonl").write_text("changed\n")
        else:
            (prefix / "score.json").write_text('{"changed":true}\n')
        return subprocess.CompletedProcess(command, 0)

    with pytest.raises(ValueError, match="completion changed"):
        queue.run_queue(config_path, runner=runner)
    assert len(calls) == 1


def test_existing_arm_artifact_fails_before_launch(tmp_path, monkeypatch):
    config_path, config, protocols = fixture(tmp_path, monkeypatch)
    Path(protocols["broad"]["output"]).with_suffix(".launch.json").write_text(
        "occupied"
    )
    called = False

    def runner(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("must not launch")

    with pytest.raises(FileExistsError, match="not fresh"):
        queue.run_queue(config_path, runner=runner)
    assert called is False
    assert (Path(config["output"]) / "FAILED.json").is_file()


def test_bound_protocol_drift_fails_before_queue_publication(tmp_path, monkeypatch):
    config_path, config, _protocols = fixture(tmp_path, monkeypatch)
    Path(config["evaluations"][0]["protocol"]["path"]).write_text("{}")
    with pytest.raises(ValueError, match="bound input changed"):
        queue.run_queue(config_path)
    assert not Path(config["output"]).exists()
