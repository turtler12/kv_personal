import subprocess

import pytest

from scripts import inkling_official_publish as publish
from scripts.inkling_official_inventory import read, save


def setup_publication(tmp_path, monkeypatch):
    output = tmp_path / "answers"
    config = dict(
        sources=[dict(host="ubuntu@example", remote="/run", local=str(tmp_path / "synced"))],
        output=str(output),
        suite="/suite",
        index="/index",
        candidate_id="frozen",
        figure=str(tmp_path / "figures/current.html"),
        title="Actual results",
        remote="r2:bucket/frozen",
    )

    def collect(*args):
        output.mkdir(exist_ok=True)
        (output / "paired.jsonl").write_text('{"actual":true}\n')
        save(output / "summary.json", dict(actual_questions=1))
        return dict(actual_questions=1, complete=False)

    def build(paired, figure, **kwargs):
        figure.parent.mkdir(exist_ok=True)
        for suffix in (".html", ".png", ".svg", ".json"):
            figure.with_suffix(suffix).write_text("verified plotted data")

    monkeypatch.setattr(publish, "collect", collect)
    monkeypatch.setattr(publish, "build", build)
    return config, output


def test_readback_failure_cannot_publish_verified_receipt(tmp_path, monkeypatch):
    config, output = setup_publication(tmp_path, monkeypatch)

    def fail_check(command, **kwargs):
        if command[:2] == ["rclone", "check"]:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(publish.subprocess, "run", fail_check)
    with pytest.raises(subprocess.CalledProcessError):
        publish.refresh(config)
    assert not (output / "publication-verified.json").exists()


def test_success_receipt_pins_actual_paired_answers_and_excludes_tensor_scratch(tmp_path, monkeypatch):
    config, output = setup_publication(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", lambda command, **kwargs: calls.append(command))
    result = publish.refresh(config)
    receipt = read(output / "publication-verified.json")
    assert result["actual_questions"] == receipt["actual_questions"] == 1
    assert receipt["paired_sha256"] == publish.sha(output / "paired.jsonl")
    assert "--exclude=*.pt" in calls[0]
    assert sum(command[:2] == ["rclone", "check"] for command in calls) == 2


def test_new_source_provenance_is_archived_even_without_new_answers(tmp_path, monkeypatch):
    config, output = setup_publication(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", lambda command, **kwargs: calls.append(command))
    publish.refresh(config)
    first = read(output / "publication-verified.json")
    calls.clear()
    publish.refresh(config)
    assert len(calls) == 1  # Metadata sync only when all archived content is unchanged.

    def changed_sources(*args):
        summary = dict(actual_questions=1, complete=False, source_runs=["first", "prepared-second"])
        save(output / "summary.json", summary)
        return summary

    monkeypatch.setattr(publish, "collect", changed_sources)
    calls.clear()
    publish.refresh(config)
    second = read(output / "publication-verified.json")
    assert second["paired_sha256"] == first["paired_sha256"]
    assert second["summary_sha256"] != first["summary_sha256"]
    assert sum(command[:2] == ["rclone", "check"] for command in calls) == 2
