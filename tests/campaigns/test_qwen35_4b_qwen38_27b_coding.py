from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen35_4b_qwen38_27b_coding import (
    FORMAT,
    create_campaign,
    run_manifest,
    summarize,
    write_summary,
)
from kvt.config.load import load_pipeline


def _plot(path: Path, role: str, scores: dict[str, float]) -> Path:
    path.write_text(json.dumps({
        "groups": [
            {"eval": name, "bars": [{"role": role, "stat": {"mean": score}}]}
            for name, score in scores.items()
        ]
    }))
    return path


def test_create_records_exact_sharded_commands_and_valid_pipelines(tmp_path: Path) -> None:
    out = tmp_path / "campaign"
    manifest = create_campaign(out, ["humaneval@off", "mbpp@off", "livecode@off"], 37, 2, python="python3")

    assert manifest["format"] == FORMAT
    assert manifest["assignments"] == [["humaneval@off", "livecode@off"], ["mbpp@off"]]
    assert len(manifest["commands"]) == 6
    assert [item["arm"] for item in manifest["commands"][:3]] == ["source", "mapped", "receiver"]
    assert all(item["argv"][:4] == ["python3", "-m", "kvt", "run"] for item in manifest["commands"])

    mapped = load_pipeline(out / "coding-s00-mapped.toml")
    assert mapped.jobs[0].evals == ("humaneval@off", "livecode@off")
    assert mapped.jobs[0].n_all == 37
    assert mapped.jobs[0].arms == ("map:sup1k_s2_tok",)
    assert mapped.speed.tensor_parallel == 2
    assert "[speed]" not in (out / "coding-s00-source.toml").read_text()
    assert "native:source" in (out / "coding-s00-source.toml").read_text()
    assert "native:receiver" in (out / "coding-s00-receiver.toml").read_text()
    assert len((out / "commands.sh").read_text().splitlines()) == 9


def test_manifest_dry_run_and_resume_skip_completed(tmp_path: Path, capsys) -> None:
    out = tmp_path / "campaign"
    create_campaign(out, ["humaneval@off"], 5, 1, python="python3")
    manifest = out / "manifest.json"

    assert run_manifest(manifest, dry_run=True, resume=False) == 0
    printed = capsys.readouterr().out
    assert printed.count("python3 -m kvt run") == 3
    assert not (out / "state.json").exists()

    (out / "state.json").write_text(json.dumps({"format": FORMAT, "completed": ["0:source"]}))
    assert run_manifest(manifest, dry_run=True, resume=True) == 0
    resumed = capsys.readouterr().out
    assert "skip completed 0:source" in resumed
    assert resumed.count("python3 -m kvt run") == 3


def test_summary_selects_largest_gain_and_reports_retention(tmp_path: Path) -> None:
    source = _plot(tmp_path / "source.json", "source", {"human": 0.20, "mbpp": 0.50})
    mapped = _plot(tmp_path / "mapped.json", "map", {"human": 0.55, "mbpp": 0.60})
    receiver = _plot(tmp_path / "receiver.json", "receiver", {"human": 0.80, "mbpp": 0.75})

    summary = summarize([source], [mapped], [receiver])
    assert summary["selected"]["eval"] == "human"
    assert summary["selected"]["mapped_vs_source_gain"] == pytest.approx(0.35)
    assert summary["selected"]["mapped_retention_vs_receiver"] == 0.6875

    json_out, md_out = tmp_path / "summary.json", tmp_path / "summary.md"
    write_summary(summary, json_out, md_out)
    assert json.loads(json_out.read_text())["selected"]["eval"] == "human"
    markdown = md_out.read_text()
    assert "**human** has the largest mapped-vs-source gain" in markdown
    assert "68.8%" in markdown
