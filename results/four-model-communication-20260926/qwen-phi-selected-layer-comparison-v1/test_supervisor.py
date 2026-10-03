"""Exercise the real detached supervisor without models, SSH, or GPU allocation."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

import operate


def launch(tmp_path: Path, timeout: float, sleep: float) -> tuple[list[str], Path]:
    shutil.copyfile(Path(__file__).with_name("queue_job.py"), tmp_path / "queue_job.py")
    (tmp_path / "pilot_driver.py").write_text(
        "import argparse, pathlib, time\n"
        "p=argparse.ArgumentParser();p.add_argument('--protocol',required=True);"
        "p.add_argument('--protocol-sha256',required=True);a=p.parse_args()\n"
        "root=pathlib.Path(a.protocol).parent\n"
        "with (root/'driver-started').open('x') as f:f.write(a.protocol_sha256)\n"
        f"time.sleep({sleep})\n"
    )
    output = tmp_path / "attempt/gh200"
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"output_root": str(output), "operator_timeout_seconds": timeout}))
    command = [sys.executable, str(tmp_path / "queue_job.py"), "--protocol", str(protocol),
               "--sha256", hashlib.sha256(protocol.read_bytes()).hexdigest()]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    assert json.loads(result.stdout)["output"] == str(output / "run-v1")
    return command, output


def exit_receipt(output: Path) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if (output / "exit.json").exists():
            return json.loads((output / "exit.json").read_text())
        time.sleep(0.05)
    raise AssertionError("supervisor did not publish a terminal receipt")


def test_real_dispatch_passes_driver_hash_and_rejects_duplicate(tmp_path: Path) -> None:
    command, output = launch(tmp_path, timeout=5, sleep=0.3)
    duplicate = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert duplicate.returncode != 0
    receipt = exit_receipt(output)
    assert receipt["returncode"] == 0 and receipt["timed_out"] is False
    assert len((tmp_path / "driver-started").read_text()) == 64
    assert all(receipt[key] is False for key in (
        "quality_certified", "qualification_allowed", "route_qualified",
        "promotion_allowed", "winner_selected",
    ))


def test_timeout_stops_only_the_scoped_child(tmp_path: Path) -> None:
    _, output = launch(tmp_path, timeout=0.5, sleep=10)
    receipt = exit_receipt(output)
    assert receipt["timed_out"] is True and receipt["returncode"] != 0
    assert receipt["pid"] == json.loads((output / "launch.json").read_text())["pid"]


def test_launch_receipt_failure_does_not_orphan_the_child(tmp_path: Path) -> None:
    output = tmp_path / "attempt/gh200"
    output.mkdir(parents=True)
    (output / "launch.json").write_text("{}")
    _, output = launch(tmp_path, timeout=5, sleep=10)
    receipt = exit_receipt(output)
    assert receipt["error"]["type"] == "FileExistsError"
    assert receipt["returncode"] != 0
    with pytest.raises(ProcessLookupError):
        os.kill(receipt["pid"], 0)


def test_outer_receipt_failure_reaps_the_detached_monitor(tmp_path: Path) -> None:
    output = tmp_path / "attempt/gh200"
    output.mkdir(parents=True)
    (output / "monitor-launch.json").write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        launch(tmp_path, timeout=5, sleep=10)
    failure = json.loads((output / "dispatch-failed.json").read_text())
    assert failure["monitor_reaped"] is True
    assert failure["monitor_returncode"] is not None
    with pytest.raises(ProcessLookupError):
        os.kill(failure["monitor_pid"], 0)


def test_optimized_python_cannot_disable_preflight_hash_check(tmp_path: Path) -> None:
    path = tmp_path / "bad-protocol.json"
    path.write_text("{}")
    result = subprocess.run(
        [sys.executable, "-O", str(Path(__file__).with_name("cpu_preflight.py")),
         "--protocol", str(path), "--sha256", "0" * 64],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0 and "protocol hash changed" in result.stderr


def test_run_cannot_dispatch_after_failed_cpu_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(operate, "_local_bundle", lambda _: ({}, "manifest", "archive", "a" * 64))
    monkeypatch.setattr(operate, "_verify_remote", lambda *_: {})
    calls = []

    def fail_preflight(_worker, command, **_kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(operate, "_remote_command", fail_preflight)
    with pytest.raises(subprocess.CalledProcessError):
        operate.run("gh200")
    assert len(calls) == 1 and calls[0][2].endswith("cpu_preflight.py")


@pytest.mark.parametrize("change", [
    {"input_protocol_sha256": "b" * 64}, {"cuda_initialized": True},
    {"gpu_started": True}, {"local_path_relocation_only": True},
])
def test_run_rejects_invalid_preflight_receipt(monkeypatch: pytest.MonkeyPatch, change: dict) -> None:
    monkeypatch.setattr(operate, "_local_bundle", lambda _: ({}, "manifest", "archive", "a" * 64))
    monkeypatch.setattr(operate, "_verify_remote", lambda *_: {})
    calls = []
    receipt = {
        "schema": "selected-layer-cpu-preflight/v1", "input_protocol_sha256": "a" * 64,
        "cuda_initialized": False, "gpu_started": False, "local_path_relocation_only": False,
        **change,
    }

    def answer(_worker, command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(receipt))

    monkeypatch.setattr(operate, "_remote_command", answer)
    with pytest.raises(ValueError, match="preflight receipt"):
        operate.run("gh200")
    assert len(calls) == 1 and calls[0][2].endswith("cpu_preflight.py")
