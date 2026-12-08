import contextlib
import json

import pytest

from scripts import inkling_linked_anchor_run as run


def test_phases_hold_lease_only_for_owned_gpu_jobs(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    plan = dict(plan_sha256="frozen", items=[{}] * 32)
    (tmp_path / "results/plan.json").write_text(json.dumps(plan))
    cfg = dict(
        root=str(tmp_path),
        frozen_file_sha256={},
        approved_plan_sha256="frozen",
        mini_revision="mini",
        small_revision="small",
    )
    state = {"lease": False}
    seen = []

    @contextlib.contextmanager
    def lease(*args):
        assert not state["lease"]
        assert json.loads((tmp_path / "status.json").read_text())["stage"] == "waiting_shared_lease"
        state["lease"] = True
        yield
        state["lease"] = False

    def phase(config, name, args, gpu):
        assert state["lease"] == gpu
        seen.append(name)
        if name == "receiver":
            assert "kvt_vllm.inkling_quality_round" in args

    monkeypatch.setattr(run, "acquire", lease)
    monkeypatch.setattr(run, "phase", phase)
    monkeypatch.setattr(run, "publish", lambda config: seen.append("publish"))
    monkeypatch.setattr(run, "backup", lambda config: None)
    run.run(cfg)
    assert seen == ["verify", "donor", "map", "receiver", "completion", "publish"]
    assert json.loads((tmp_path / "round.json").read_text())[0]["arms"] == ["mapped_replay", "evidence_only"]


def test_completed_phase_not_repeated_and_failed_phase_not_retried(tmp_path):
    cfg = dict(root=str(tmp_path))
    path = tmp_path / "receiver-outcome.json"
    path.write_text('{"exit_code":0}')
    run.phase(cfg, "receiver", [], True)
    path.write_text('{"exit_code":1}')
    with pytest.raises(RuntimeError, match="no automatic retry"):
        run.phase(cfg, "receiver", [], True)


def test_mirror_failure_cannot_terminate_model(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("temporary unavailable")

    monkeypatch.setattr(run, "mirror", fail)
    run.backup(dict(root=str(tmp_path), mirror=str(tmp_path / "backup")))
