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


@pytest.mark.parametrize("tamper", [False, True])
def test_ledger_file_bytes_and_canonical_object_are_independently_pinned(tmp_path, monkeypatch, tamper):
    import tarfile

    body = {"tokens": [3, 5]}
    canonical = run.digest(body)
    (tmp_path / "confirmation-tokens.json").write_text(
        json.dumps({"tokens": [9] if tamper else body["tokens"], "ledger_sha256": canonical}, indent=2)
    )
    archive = tmp_path / "panel.tar"
    names = ["confirmation-tokens.json", "confirmation.json", "quality-config.json", "scorer-pins.json"]
    with tarfile.open(archive, "w") as stream:
        for name in names:
            path = tmp_path / name
            if not path.exists():
                path.write_text("{}")
            stream.add(path, arcname=name)
    monkeypatch.setattr(run, "ARCHIVE_SHA", run.sha(archive))
    monkeypatch.setattr(run, "SEALED_LEDGER_SHA256", canonical)
    monkeypatch.setattr(run, "SEALED_LEDGER_FILE_SHA256", run.sha(tmp_path / names[0]))
    monkeypatch.setattr(run, "SEALED_MANIFEST_FILE_SHA256", run.sha(tmp_path / names[1]))
    config = {"quality_config_sha256": run.sha(tmp_path / names[2]), "scorer_pins_sha256": run.sha(tmp_path / names[3])}
    freeze = {"quality_qualified": True, "speed_qualified": True, "runtime_config": config}
    destination = tmp_path / "sealed"
    if tamper:
        with pytest.raises(ValueError, match="canonical ledger"):
            run.extract_released(archive, destination, freeze)
        assert not destination.exists()
    else:
        run.extract_released(archive, destination, freeze)
        assert all((destination / n).read_bytes() == (tmp_path / n).read_bytes() for n in names)
