import json
from types import SimpleNamespace

import pytest

from scripts import inkling_layer_stitch_run as run


def test_single_bounded_screen_uses_shared_lease_and_cleans_only_owned_container(tmp_path, monkeypatch):
    config = dict(
        root=str(tmp_path / "run"),
        gpu_lock=str(tmp_path / "lease"),
        priority_sessions=["quality"],
        code="/code",
        model="/model",
        documents="/docs",
        kernel_cache="/kernels",
        image="pinned",
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(run, "predecessor_running", lambda names: False)
    monkeypatch.setattr(run, "gpu_idle", lambda: True)
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        return "owned-container\n"

    def call(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="0\n")

    monkeypatch.setattr(run.sp, "check_output", launch)
    monkeypatch.setattr(run.sp, "run", call)
    run.run(path)
    assert json.loads((tmp_path / "run/intent.json").read_text())["max_model_requests"] == 4
    assert commands[-1] == ["sudo", "-n", "docker", "rm", "-f", "owned-container"]
    assert "scripts.inkling_layer_stitch_screen" in commands[0]
    before = len(commands)
    with pytest.raises(ValueError, match="already reserved"):
        run.run(path)
    assert len(commands) == before


@pytest.mark.parametrize("writable", [True, False])
def test_recovery_reserves_only_two_and_publishes_gate_after_verified_completion(tmp_path, monkeypatch, writable):
    import hashlib
    import sys

    actual_run = run.sp.run
    monkeypatch.setattr(run.os, "access", lambda *args: writable)
    prior = tmp_path / "prior"
    (prior / "oracle").mkdir(parents=True)
    original = prior / "oracle/screen.json"
    original.write_text('{"passed":false}')
    old = original.read_bytes()
    sha = hashlib.sha256(old).hexdigest()
    root = tmp_path / "recovery"
    cfg = dict(
        root=str(root),
        gpu_lock=str(tmp_path / "lock"),
        priority_sessions=[],
        code="/code",
        model="/model",
        documents="/docs",
        kernel_cache="/cache",
        image="pinned",
        recover_from=str(prior),
        recovery_report_sha=sha,
        recovery_log_sha="log",
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(run, "predecessor_running", lambda _: False)
    monkeypatch.setattr(run, "gpu_idle", lambda: True)
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        return "owned\n"

    def call(command, **kwargs):
        if command[2] == "python3":
            return actual_run([sys.executable, *command[3:]], **kwargs)
        if command[3] == "wait":
            (root / "oracle").mkdir()
            (root / "oracle/screen.json").write_text(
                json.dumps(dict(complete=True, passed=True, work_counts=dict(completed=4), recovery={}))
            )
        return SimpleNamespace(stdout="0\n")

    monkeypatch.setattr(run.sp, "check_output", launch)
    monkeypatch.setattr(run.sp, "run", call)
    run.run(path)
    assert "--recover-from" in commands[0]
    assert json.loads((root / "intent.json").read_text())["max_model_requests"] == 2
    assert json.loads(original.read_text())["passed"]
    assert original.with_name("screen.failed-" + sha + ".json").read_bytes() == old
