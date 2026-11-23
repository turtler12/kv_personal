from __future__ import annotations

import json
from pathlib import Path

from campaigns.qwen38_flagship_hillclimb_20261122 import repair_preliminary_exact as tool
from kvt.scoring.common import text_sha


def _line(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def _row(item_id: str, *, text: str | None, finish: str | None, score: float | None = 1.0) -> dict[str, object]:
    return {
        "rid": f"{item_id}|first", "id": item_id, "doc": item_id, "arm": "test", "pass": "first",
        "pred": None, "gold": None, "correct": score is not None, "score": score, "finish": finish,
        "looped": False, "think_closed": False, "think_tokens": 0, "gen_tokens": 1,
        "prompt_tokens": 1, "context_tokens": 0, "max_new": 8, "text": text, "gen_ids": None,
        "option_nll": None, "option_mass": None, "sampler": None,
    }


def test_derive_cell_filters_and_clears_only_audited_fields(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    base = source / "results" / "eval" / "mapped" / "key.jsonl"
    base.parent.mkdir(parents=True)
    header = {"format": "kvt-result-v1", "eval_id": "eval", "result_key": "key", "arm_label": "mapped"}
    rows = [_row("keep", text="answer", finish="stop"), _row("unfinished", text=None, finish=None), _row("foreign", text="x", finish="stop")]
    base.write_text(_line({"header": header}) + "".join(_line(row) for row in rows))

    score_dir = base.parent / "key.scores"
    score_dir.mkdir()
    score_header = {"format": "kvt-scores-v1", "result_key": "key", "scorer": "letter@v1"}
    score_row = {
        "rid": f"keep|first|{text_sha('answer')}", "id": "keep", "pass": "first",
        "text_sha": text_sha("answer"), "scorer": "letter@v1", "correct": True, "score": 1.0,
    }
    (score_dir / "letter@v1.jsonl").write_text(_line({"header": score_header}) + _line(score_row))
    (score_dir / "forbidden@v1.jsonl").write_text(_line({"header": score_header}))
    monkeypatch.setattr(tool, "canonical_arm", lambda _header: "map:task_bcb_t1024_qwen38_frozen")

    candidate, metadata, missing = tool.derive_cell(
        source_root=source, destination=tmp_path / "derived", eval_id="eval",
        arm="map:task_bcb_t1024_qwen38_frozen", result_key="key",
        locked_ids=("keep", "unfinished"), scorer="letter",
    )

    _, derived = tool.read_rowlog(candidate.base)
    assert [row["id"] for row in derived] == ["keep"]
    assert derived[0]["score"] is None and derived[0]["correct"] is None
    assert missing == ("unfinished",)
    assert metadata["dropped_foreign_rows"] == 1
    assert metadata["dropped_unfinished_ids"] == ["unfinished"]
    assert metadata["stripped_inline_score_rows"] == 1
    assert metadata["removed_score_artifacts"] == ["forbidden@v1.jsonl"]
    assert Path(str(metadata["canonical_score"])).is_file()


def test_guarded_command_requires_coordinator_approval(tmp_path: Path) -> None:
    command = tool.guarded_command({
        "arm": "map:task_bcb_t1024_qwen38_frozen", "eval_id": "parity_bamboo84@off",
        "derived_base": "/derived/result.jsonl", "plan_output": "/derived/plan.json",
        "missing_ids": ["id one", "id-two"],
    }, tmp_path / "item-lock.json")

    assert command.startswith('test "${QWEN38_COORDINATOR_APPROVED:-}" = 1 && ')
    assert command.count('"--missing-id"') == 2
    assert '"id one"' in command
    assert "--execute" not in command
