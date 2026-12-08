"""Release ordering and no-sealed-IO invariants, using synthetic files only."""

import json
from pathlib import Path

import pytest

from scripts import inkling_confirmation_run as run


def test_absent_request_waits_without_sealed_or_model_io(tmp_path, monkeypatch):
    (tmp_path / "runtime-config.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["runner", "--root", str(tmp_path), "--check-waiting-once"])
    monkeypatch.setattr(run, "qualify", lambda *_: pytest.fail("must not qualify absent request"))
    monkeypatch.setattr(run.Runner, "execute", lambda *_: pytest.fail("must not execute absent request"))
    run.main()
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["stage"] == "waiting_frozen_selection_request"
    assert state["sealed_payloads_read"] is False and state["model_queries"] == 0
    assert not (tmp_path / "sealed").exists()


def test_existing_intent_blocks_relaunch_before_config_io(tmp_path, monkeypatch):
    (tmp_path / "release-intent.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["runner", "--root", str(tmp_path), "--check-waiting-once"])
    with pytest.raises(ValueError, match="already released"):
        run.main()


def test_unqualified_extraction_never_opens_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "sha", lambda *_: pytest.fail("must not read archive"))
    with pytest.raises(ValueError, match="not qualified"):
        run.extract_released(tmp_path / "absent.tar", tmp_path / "sealed", {"quality_qualified": False})


def test_failed_freeze_publication_cannot_create_intent_or_read_archive(tmp_path, monkeypatch):
    runner = run.Runner(tmp_path, {})
    monkeypatch.setattr(run, "publish_file", lambda *_: (_ for _ in ()).throw(RuntimeError("R2 failed")))
    monkeypatch.setattr(run, "command", lambda *_: pytest.fail("must not download sealed"))
    with pytest.raises(RuntimeError, match="R2 failed"):
        runner.execute({"freeze_sha256": "a" * 64})
    assert not (tmp_path / "release-intent.json").exists()


def test_release_intent_is_published_before_sealed_download(tmp_path, monkeypatch):
    runner = run.Runner(tmp_path, {})
    published = []
    monkeypatch.setattr(run, "publish_file", lambda path, target: published.append(Path(path).name))

    def download(argv, **kwargs):
        assert published == ["freeze.json", "release-intent.json"]
        assert (tmp_path / "release-intent.json").exists()
        raise RuntimeError("download intentionally halted")

    monkeypatch.setattr(run, "command", download)
    with pytest.raises(RuntimeError, match="intentionally halted"):
        runner.execute({"freeze_sha256": "a" * 64})
