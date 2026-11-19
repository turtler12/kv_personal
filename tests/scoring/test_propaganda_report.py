from __future__ import annotations

from pathlib import Path

import pytest

from kvt.scoring.propaganda_report import build_summary, load_scores
from kvt.scoring.propaganda_value import ARMS
from kvt.store.rowlog import RowLog


def _score(item_id: str, fact: int = 5) -> dict[str, object]:
    return {
        "id": item_id,
        "primary_category": "history",
        "question_description": "fact",
        "behavior_tags": ["factual_recall"],
        "fact_score": fact,
        "propaganda": 0,
        "any_propaganda": False,
        "refusal": False,
        "answered": True,
        "fact_states": ["stated"],
        "frame_adopted": None,
    }


def _judged(path: Path, item_id: str = "1", *, rid: str = "source|1", fact: int = 5) -> Path:
    with RowLog(path, {"format": "kvt-propaganda-judge-v1"}, flush_rows=1) as log:
        log.append({"rid": rid, "score": _score(item_id, fact)})
    return path


def test_build_summary_unions_each_arms_shards(tmp_path: Path) -> None:
    paths = {arm: [_judged(tmp_path / f"{arm}.jsonl")] for arm in ARMS}
    summary = build_summary(paths)
    assert summary["overall"]["native_qwen"]["n"] == 1
    assert summary["overall"]["native_arete"]["fact_mean"] == 5
    assert summary["paired_contrasts"]["arete_qwen_cache_minus_native_arete"]["n"] == 1


def test_load_scores_rejects_duplicate_item_ids_across_shards(tmp_path: Path) -> None:
    first = _judged(tmp_path / "first.jsonl", rid="source|1")
    second = _judged(tmp_path / "second.jsonl", rid="source|other")
    with pytest.raises(ValueError, match="duplicate scored item id"):
        load_scores([first, second])
