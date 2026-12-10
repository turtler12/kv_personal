from types import SimpleNamespace

import pytest

from kvt.config.load import load_evals, to_dict
from scripts.inkling_official_scoring import finish_harness_rows
from scripts.inkling_quality import FINAL_CONTENT, freeze_manifest


def fixture():
    pool = [
        dict(id=str(i), doc=str(i), context="Find one.", question="Answer.", options=[], gold="1", meta={}, history=[])
        for i in range(2)
    ]
    manifest = freeze_manifest(
        {"math500@off": pool}, 2, 42, dict(evals={"math500@off": dict(spec=to_dict(load_evals().evals["math500@off"]))})
    )
    rows = [
        dict(
            uid=item["uid"],
            id=item["id"],
            arm="big",
            raw_response=dict(response_format=FINAL_CONTENT, text="\\boxed{1}", finish="stop", gen_tokens=4),
        )
        for item in manifest["items"]
    ]
    return dict(quality=dict(manifest=manifest)), rows


def test_harness_scores_all_rows_in_one_call(monkeypatch):
    plan, rows = fixture()
    calls = []

    def score(items, benchmarks, **kwargs):
        calls.append((items, benchmarks, kwargs))
        return [
            SimpleNamespace(id=r.id, to_json=lambda r=r: dict(id=r.id, score=1.0, correct=True, harness_lock="locked"))
            for r in items
        ]

    monkeypatch.setattr("kvt.scoring.base.scorer_fn", lambda name: score)
    result = finish_harness_rows(plan, rows, {"math500": {"harness": "/isolated/math"}})
    assert len(calls) == 1 and len(calls[0][0]) == 2
    assert all(r["score"] == 1 and r["score_status"] == "scored" for r in result)
    assert all(r["score_detail"]["harness_lock"] == "locked" for r in result)
    assert [r.max_new for r in calls[0][0]] == [4096, 4096]


def test_missing_harness_cannot_be_a_zero_score():
    plan, rows = fixture()
    with pytest.raises(ValueError, match="harness path"):
        finish_harness_rows(plan, rows, {})
