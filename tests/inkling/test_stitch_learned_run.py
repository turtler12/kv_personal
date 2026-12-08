import json
from types import SimpleNamespace

import pytest

from scripts import inkling_stitch_learned_run as runner


def config(tmp_path, passed=True):
    source = tmp_path / "source"
    source.mkdir()
    (source / "index.json").write_text('{"complete":true}')
    oracle = tmp_path / "oracle.json"
    oracle.write_text(json.dumps(dict(passed=passed, complete=passed, cut=36)))
    value = dict(
        root=str(tmp_path / "run"),
        source=str(source),
        oracle=str(oracle),
        host_lock=str(tmp_path / "host.lock"),
        device_lock=str(tmp_path / "device.lock"),
        code="/code",
        day1="/day1",
        design="/design.json",
        kernel_cache="/cache",
        image="pinned",
        wait_seconds=0 if not passed else 60,
        stage_seconds=120,
        priority_sessions=[],
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value))
    return path


def test_unpassed_oracle_never_starts_missing_teacher(tmp_path, monkeypatch):
    path = config(tmp_path, False)
    monkeypatch.setattr(runner.sp, "check_output", lambda *a, **k: pytest.fail("model launch before oracle"))
    with pytest.raises(TimeoutError, match="prerequisite"):
        runner.run(path)


def test_missing_targets_are_captured_then_fit_and_screen_under_owned_stages(tmp_path, monkeypatch):
    path = config(tmp_path)
    commands = []
    monkeypatch.setattr(runner, "gpu_idle", lambda: True)

    def launch(command, **kwargs):
        commands.append(command)
        return "owned" + str(len(commands)) + "\n"

    monkeypatch.setattr(runner.sp, "check_output", launch)
    monkeypatch.setattr(runner.sp, "run", lambda *a, **k: SimpleNamespace(stdout="0\n", returncode=0))
    runner.run(path)
    assert len(commands) == 5
    assert (
        "scripts.inkling_layer_stitch_capture" in commands[0] and commands[0][commands[0].index("--gpus") + 1] == "all"
    )
    assert (
        "kvt_vllm.inkling_stitch_adapter" in commands[1] and commands[1][commands[1].index("--gpus") + 1] == "device=0"
    )
    assert "--runtime=runc" in commands[2]
    assert (
        commands[3][commands[3].index("--gpus") + 1] == "device=0"
        and commands[4][commands[4].index("--gpus") + 1] == "all"
    )
    assert json.loads((tmp_path / "run/status.json").read_text())["stage"] == "complete"
    runner.run(path)
    assert len(commands) == 5  # Completed stages are not repeated.


def test_lease_queues_before_idle_probe_and_preserves_external_owner(tmp_path, monkeypatch):
    import time
    from contextlib import contextmanager

    events = []

    @contextmanager
    def lease(cfg, deadline):
        events.append("queued")
        try:
            yield
        finally:
            events.append("released")

    probes = iter([False, True])

    def idle():
        assert events[-1] == "queued"
        value = next(probes)
        events.append("idle" if value else "busy")
        return value

    monkeypatch.setattr(runner, "queued_gpu_lease", lease)
    monkeypatch.setattr(runner, "gpu_idle", idle)
    monkeypatch.setattr(runner.time, "sleep", lambda _: events.append("yield"))
    with runner.acquire_gpu(dict(priority_sessions=["unused-waiter"]), time.monotonic() + 5, tmp_path / "status.json"):
        events.append("launch")
    assert events == ["queued", "busy", "released", "yield", "queued", "idle", "launch", "released"]


def test_incomplete_dense_source_never_starts_teacher(tmp_path, monkeypatch):
    path = config(tmp_path)
    cfg = json.loads(path.read_text())
    cfg["wait_seconds"] = 0
    path.write_text(json.dumps(cfg))
    (tmp_path / "source/index.json").write_text('{"complete":false}')
    monkeypatch.setattr(runner.sp, "check_output", lambda *a, **k: pytest.fail("source prerequisite bypassed"))
    with pytest.raises(TimeoutError, match="prerequisite"):
        runner.run(path)
