import fcntl
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from scripts import inkling_compact_wan_runner as runner


def test_exact_owned_ssh_tcp_counters_only():
    text = '''State Recv-Q Send-Q Local Peer Process
ESTAB 0 0 10.0.0.1:100 10.0.0.2:22 users:(("ssh",pid=123,fd=3))
 cubic bytes_sent:1000 bytes_received:2000 bytes_retrans:7
ESTAB 0 0 10.0.0.1:101 10.0.0.3:22 users:(("ssh",pid=124,fd=3))
 cubic bytes_sent:999999 bytes_received:999999
'''
    got = runner.tcp_counters(text, 123)
    assert got["bytes_sent"] == 1000 and got["bytes_received"] == 2000 and got["bytes_retrans"] == 7
    with pytest.raises(ValueError):
        runner.tcp_counters(text, 12)
    with pytest.raises(ValueError):
        runner.tcp_counters(text + text, 123)


def worker_config(tmp_path):
    value = dict(wait_sessions=[], gpu_lock=str(tmp_path / "donor.lock"), output=str(tmp_path / "donor"),
                 mini_command=["fixed", "allowed", "container"], lease_seconds=30)
    path = tmp_path / "worker.json"
    path.write_text(json.dumps(value))
    return path, value


def test_worker_busy_never_launches_and_holds_no_lock(tmp_path, monkeypatch):
    path, config = worker_config(tmp_path)
    monkeypatch.setattr(runner, "receive", lambda *a: {"action": "lease", "run_id": "a" * 32})
    monkeypatch.setattr(runner, "predecessor_running", lambda _: True)
    output = io.StringIO()
    monkeypatch.setattr(runner.sys, "stdout", output)
    monkeypatch.setattr(runner.sp, "check_output", lambda *a, **kw: pytest.fail("busy donor must not launch"))
    runner.lease_worker(path)
    assert json.loads(output.getvalue())["status"] == "busy"
    with Path(config["gpu_lock"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_worker_eof_cleans_only_its_fixed_container_before_release(tmp_path, monkeypatch):
    path, config = worker_config(tmp_path)
    steps = iter([{"action": "lease", "run_id": "a" * 32}, {"action": "start"}])
    def receive(*_):
        try:
            return next(steps)
        except StopIteration as exc:
            raise ValueError("EOF") from exc
    monkeypatch.setattr(runner, "receive", receive)
    monkeypatch.setattr(runner, "predecessor_running", lambda _: False)
    monkeypatch.setattr(runner, "gpu_idle", lambda: True)
    monkeypatch.setattr(runner.sys, "stdout", io.StringIO())
    seen = []
    def launch(command, **_):
        assert command == config["mini_command"]
        seen.append("start")
        return "c" * 64
    monkeypatch.setattr(runner.sp, "check_output", launch)
    def stop(cid, directory, role):
        assert cid == "c" * 64 and role == "mini"
        # The cleanup runs while this host's lease is still held.
        with Path(config["gpu_lock"]).open("a") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen.append("stop")
    monkeypatch.setattr(runner, "own_stop", stop)
    with pytest.raises(ValueError, match="EOF"):
        runner.lease_worker(path)
    assert seen == ["start", "stop"]
    with Path(config["gpu_lock"]).open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_controller_acquires_primary_before_donor_and_releases_after(tmp_path, monkeypatch):
    root = tmp_path / "run"
    evidence = tmp_path / "single-host.json"
    evidence.write_text(json.dumps({"summary": {"arms": {"compact-wide": {"successful": 3}}}}))
    config = dict(root=str(root), single_host_outcome=str(evidence), wait_sessions=[],
                  gpu_lock=str(tmp_path / "primary.lock"), ssh_command=["fixed-ssh"])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "predecessor_running", lambda _: False)
    monkeypatch.setattr(runner, "gpu_idle", lambda: True)
    events = []
    process = NS(stdin=io.StringIO(), stdout=io.StringIO(), pid=123, wait=lambda **_: 0)
    def ssh(command, **_):
        assert command == ["fixed-ssh"]
        with Path(config["gpu_lock"]).open("a") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        events.append("primary-held-before-ssh")
        return process
    monkeypatch.setattr(runner.sp, "Popen", ssh)
    monkeypatch.setattr(runner, "receive", lambda *a: {"status": "leased"})
    def run(*args):
        events.append("both-leased-run")
        (root / "profiles/32768").mkdir(parents=True)
        runner.save(root / "profiles/32768/outcome.json", {"status": "complete"})
    monkeypatch.setattr(runner, "run_leased", run)
    monkeypatch.setattr(runner, "remote_call", lambda *a, **kw: events.append("release-donor"))
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    runner.control(path)
    assert events == ["primary-held-before-ssh", "both-leased-run", "release-donor"]
    with Path(config["gpu_lock"]).open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
