import json
from types import SimpleNamespace as NS

import pytest

from scripts import inkling_dense_hidden_run as runner


def config():
    return dict(day2="/day2", day1="/day1", gpu=0, image="pinned", stage_timeout_seconds=60)


def test_owned_container_stopped_and_error_cannot_automatically_repeat(tmp_path, monkeypatch):
    calls = []

    def output(command, **kwargs):
        calls.append(command)
        if command[3] == "run":
            return "owned-id\n"
        return json.dumps(dict(Running=False, ExitCode=17))

    monkeypatch.setattr(runner.sp, "check_output", output)
    monkeypatch.setattr(runner.sp, "run", lambda command, **kwargs: calls.append(command))
    with pytest.raises(RuntimeError, match="exited17|exited 17"):
        runner.container(config(), tmp_path, "capture", ["-m", "fixture"], True)
    assert any(command[3:] == ["stop", "-t", "20", "owned-id"] for command in calls)
    assert json.loads((tmp_path / "capture.json").read_text())["exit_code"] == 17
    count = len(calls)
    with pytest.raises(RuntimeError, match="no automatic duplicate"):
        runner.container(config(), tmp_path, "capture", ["-m", "fixture"], True)
    assert len(calls) == count


def test_priority_job_prevents_gpu_probe_and_launch(monkeypatch):
    monkeypatch.setattr(runner.sp, "run", lambda *a, **kw: NS(returncode=0))
    monkeypatch.setattr(runner.sp, "check_output", lambda *a, **kw: pytest.fail("priority job still owns queue"))
    assert not runner.ready(dict(priority_sessions=["quality"], gpu=0))


def test_cpu_stage_never_exposes_gpu(tmp_path, monkeypatch):
    calls = []

    def output(command, **kwargs):
        calls.append(command)
        return "owned-cpu\n" if command[3] == "run" else json.dumps(dict(Running=False, ExitCode=0))

    monkeypatch.setattr(runner.sp, "check_output", output)
    monkeypatch.setattr(runner.sp, "run", lambda *a, **kwargs: None)
    runner.container(config(), tmp_path, "declare", ["-m", "fixture"], False)
    launch = calls[0]
    assert "--runtime=runc" in launch and "NVIDIA_VISIBLE_DEVICES=void" in launch
    assert "--gpus" not in launch
    assert json.loads((tmp_path / "declare.json").read_text())["status"] == "complete"


def test_archive_verifies_every_file_and_publishes_manifest_last(tmp_path, monkeypatch):
    from scripts import inkling_dense_hidden_publish as publisher

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "weights.pt").write_bytes(b"fixture-weight-bytes")
    (cache / "complete.json").write_text(
        json.dumps(dict(files={"weights.pt": dict(sha256=runner.sha(cache / "weights.pt"), bytes=20)}))
    )
    # The fixture's byte count is derived here, avoiding assumptions about serialization.
    manifest = json.loads((cache / "complete.json").read_text())
    manifest["files"]["weights.pt"]["bytes"] = (cache / "weights.pt").stat().st_size
    (cache / "complete.json").write_text(json.dumps(manifest))
    copied = []

    def command(cmd, **kwargs):
        if cmd[0] == "rclone":
            copied.append(cmd[-1])
        return NS(returncode=0)

    monkeypatch.setattr(publisher.sp, "run", command)
    monkeypatch.setattr(publisher, "remote_sha", lambda remote: runner.sha(cache / remote.rsplit("/", 1)[-1]))
    publisher.publish(
        dict(
            cache=str(cache),
            rsync_ssh="restricted",
            primary="fixture",
            r2="r2:fixture/experiment",
            status=str(tmp_path / "status.json"),
        )
    )
    assert copied == ["r2:fixture/experiment/weights.pt", "r2:fixture/experiment/complete.json"]
    assert json.loads((tmp_path / "status.json").read_text())["full_readback_verified"]


def test_priority_session_matching_is_exact_not_exporter_prefix(monkeypatch):
    calls = []

    def check(command, **kwargs):
        calls.append(command)
        # Only the persistent export session exists; a bare prefix would match it.
        return NS(returncode=0 if command[-1] == "model" else 1)

    monkeypatch.setattr(runner.sp, "run", check)
    monkeypatch.setattr(runner.sp, "check_output", lambda *a, **kw: "")
    assert runner.ready(dict(priority_sessions=["model"], gpu=0))
    assert calls[0][-1] == "=model"


def test_gpu_lease_queues_before_idle_and_releases_both_locks(tmp_path, monkeypatch):
    import fcntl
    import time

    locks = {k: str(tmp_path / k) for k in ("host_lock", "device_lock")}
    calls = []
    real = fcntl.flock

    def locked(handle, flags):
        calls.append((handle.name, flags))
        return real(handle, flags)

    monkeypatch.setattr(runner.fcntl, "flock", locked)
    with runner.queued_gpu_lease(locks, time.monotonic() + 2):
        assert calls == [(locks["host_lock"], fcntl.LOCK_EX), (locks["device_lock"], fcntl.LOCK_EX)]
        for path in locks.values():
            with open(path, "a") as probe, pytest.raises(BlockingIOError):
                real(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for path in locks.values():
        with open(path, "a") as probe:
            real(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_blocked_gpu_lease_times_out_without_releasing_other_owner(tmp_path):
    import fcntl
    import signal
    import time

    locks = {k: str(tmp_path / k) for k in ("host_lock", "device_lock")}
    original_handler = signal.getsignal(signal.SIGALRM)
    with open(locks["host_lock"], "a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match="bounded lease"):
            with runner.queued_gpu_lease(locks, time.monotonic() + 0.05):
                pytest.fail("another owner still holds the GPU host lease")
        with open(locks["host_lock"], "a") as probe, pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) == original_handler
