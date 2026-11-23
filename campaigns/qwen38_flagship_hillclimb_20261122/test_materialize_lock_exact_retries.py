from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import materialize_lock_exact_retries as tool
from kvt.scoring.common import text_sha


def _line(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def _row(item_id: str, pass_: str = "first", *, finish: str = "stop") -> dict[str, object]:
    text = f"answer-{item_id}-{pass_}"
    return {
        "rid": f"{item_id}|{pass_}", "id": item_id, "doc": item_id, "arm": "test", "pass": pass_,
        "pred": None, "gold": None, "correct": None, "score": None, "finish": finish, "looped": False,
        "think_closed": False, "think_tokens": 0, "gen_tokens": 1, "prompt_tokens": 1,
        "context_tokens": 0, "max_new": 8, "text": text, "gen_ids": None, "option_nll": None,
        "option_mass": None, "sampler": None,
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "source"
    base = root / "results" / "eval" / "mapped" / "key.jsonl"
    base.parent.mkdir(parents=True)
    header = {"format": "kvt-result-v1", "eval_id": "eval", "result_key": "key", "arm_label": "map:sup1k_s2_tok"}
    rows = [_row("a", finish="length"), _row("foreign"), _row("b")]
    base.write_text(_line({"header": header}) + "".join(_line(row) for row in rows))
    shard = base.with_name("key.shard0.jsonl")
    shard.write_text(_line({"header": {**header, "shard": 0}}) + _line(_row("a", "retry")))
    score = base.parent / "key.scores" / "test@v1.jsonl"
    score.parent.mkdir()
    score_rows = []
    for row in [*rows, _row("a", "retry")]:
        score_rows.append({
            "rid": f"{row['id']}|{row['pass']}|{text_sha(str(row['text']))}",
            "id": row["id"], "pass": row["pass"], "text_sha": text_sha(str(row["text"])),
            "scorer": "test@v1", "correct": True, "score": 1.0,
        })
    score.write_text(
        _line({"header": {"format": "kvt-scores-v1", "result_key": "key", "scorer": "test@v1"}})
        + "".join(_line(row) for row in score_rows)
    )
    (score.parent / "._test@v1.jsonl").write_bytes(b"")
    return root, base


def _digests(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_materializes_lock_exact_rows_scores_and_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, base = _fixture(tmp_path)
    (tmp_path / "lock.json").write_text("{}\n")
    monkeypatch.setattr(tool, "load_lock", lambda _: {"eval": ("a", "b")})
    before = _digests(source)

    manifests = []
    for name in ("out-a", "out-b"):
        destination = tmp_path / name
        manifests.append(tool.materialize(source_root=source, item_lock=tmp_path / "lock.json", destination=destination))
        output_base = destination / base.relative_to(source)
        result_rows = [json.loads(line) for line in output_base.read_text().splitlines()[1:]]
        assert [row["id"] for row in result_rows] == ["a", "b"]
        score = destination / output_base.relative_to(destination).parent / "key.scores" / "test@v1.jsonl"
        score_rows = [json.loads(line) for line in score.read_text().splitlines()[1:]]
        assert [row["id"] for row in score_rows] == ["a", "b", "a"]
        assert not (score.parent / "._test@v1.jsonl").exists()
        cell = manifests[-1]["cells"][0]
        assert cell["foreign_base_rows_dropped"] == 1
        assert cell["foreign_score_rows_dropped"] == 1
        assert cell["base_rows"] == 2 and cell["retry_rows"] == 1 and cell["score_rows"] == 3
        assert all("source_sha256" in artifact and "output_sha256" in artifact for artifact in cell["artifacts"])

    assert manifests[0]["cells"] == manifests[1]["cells"]
    assert _digests(source) == before


@pytest.mark.parametrize("mutation,match", [
    ("unknown", "unknown"),
    ("duplicate", "duplicate"),
    ("torn", "torn"),
    ("score", "no selected result identity"),
])
def test_fails_closed_without_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, match: str
) -> None:
    source, base = _fixture(tmp_path)
    (tmp_path / "lock.json").write_text("{}\n")
    monkeypatch.setattr(tool, "load_lock", lambda _: {"eval": ("a", "b")})
    shard = base.with_name("key.shard0.jsonl")
    if mutation == "unknown":
        lines = shard.read_text().splitlines()
        shard.write_text(lines[0] + "\n" + _line(_row("outside", "retry")))
    elif mutation == "duplicate":
        with shard.open("a") as stream:
            stream.write(_line(_row("a", "retry")))
    elif mutation == "torn":
        shard.write_bytes(shard.read_bytes().rstrip(b"\n"))
    else:
        score = base.parent / "key.scores" / "test@v1.jsonl"
        lines = score.read_text().splitlines()
        row = json.loads(lines[1])
        row.update({"rid": "a|retry|wrong", "pass": "retry", "text_sha": "wrong"})
        score.write_text(lines[0] + "\n" + _line(row) + "\n".join(lines[2:]) + "\n")

    destination = tmp_path / "output"
    with pytest.raises(tool.MaterializeError, match=match):
        tool.materialize(source_root=source, item_lock=tmp_path / "lock.json", destination=destination)
    assert not destination.exists()
