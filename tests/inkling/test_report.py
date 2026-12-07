import json

import pytest

from scripts import inkling_quality as quality
from scripts import inkling_report as reports


def manifest(n=3):
    return quality.freeze_manifest({"reading": [
        {"id": str(i), "doc": f"article{i}", "question": "Why?", "context": f"Article {i}",
         "gold": "C", "options": ["a", "b", "c"], "meta": {}, "history": []} for i in range(n)
    ]}, n, 42, {})


def record(m, item, arm, score):
    return {"uid": item["uid"], "manifest_sha256": m["manifest_sha256"], "arm": arm,
            "context_sha256": item["context_sha256"], "question": item["question"], "gold": item["gold"],
            "run_key": "one", "status": "ok", "score_status": "scored", "scorer": "letter",
            "scorer_version": "v1", "score": score, "answer_raw": "answer text",
            "raw_response": {"finish": "stop", "prompt_tokens": 8123}}


def write(tmp_path, rows):
    raw = tmp_path / "attempts.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return raw


def test_archive_all_answers_and_pair_task_scores_on_common_subset(tmp_path):
    m = manifest()
    first, second, third = m["items"]
    rows = [record(m, first, a, s) for a, s in zip(quality.ARMS, (1, 1, 0), strict=True)]
    rows += [record(m, second, a, s) for a, s in zip(quality.ARMS, (0, 1, 1), strict=True)]
    rows.append(record(m, third, "big", 1))
    view, summary = reports.report(m, write(tmp_path, rows))
    assert len(view) == 3
    assert view[0]["answers"]["mapped"]["answer"] == "answer text"
    assert "both_natives_correct_transfer_wrong" in view[0]["flags"]
    assert "transfer_recovered_target_advantage" in view[1]["flags"]
    assert "mapped_missing" in view[2]["flags"]
    result = summary["by_task"]["reading"]
    assert result["scored_per_arm"] == {"small": 2, "big": 3, "mapped": 2}
    assert result["scored_all_three"] == 2
    assert result["mapped_minus_big_pp"] == -50
    assert result["mapped_div_big"] == .5
    assert summary["by_prompt_length"]["up_to_8Ki"]["planned"] == 3


def test_retry_pending_and_failures_remain_distinct(tmp_path):
    m = manifest(1)
    item = m["items"][0]
    failure = dict(record(m, item, "mapped", 0), status="error", score_status="not_scored", error="wrong map")
    pending = dict(record(m, item, "mapped", None), score_status="pending_scorer")
    view, summary = reports.report(m, write(tmp_path, [failure, pending, failure]))
    answer = view[0]["answers"]["mapped"]
    assert answer["answer"] == "answer text"
    assert answer["attempt_lines"] == [1, 2, 3] and answer["raw_line"] == 2
    assert set(view[0]["flags"]) == {"small_missing", "big_missing", "mapped_unscored"}
    assert summary["by_task"]["reading"]["mapped_minus_big_pp"] is None


def test_reject_mismatched_inputs_or_runs(tmp_path):
    m = manifest(1)
    row = record(m, m["items"][0], "big", 1)
    for fields in ({"question": "different"}, {"run_key": "two"}):
        with pytest.raises(ValueError):
            reports.report(m, write(tmp_path, [row, dict(row, **fields)]))
