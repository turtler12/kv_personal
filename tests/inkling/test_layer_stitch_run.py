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
