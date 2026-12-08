import pytest

from scripts.inkling_paired_quality import summarize


def data():
    items = [{"uid": str(i), "doc": str(i), "eval_id": "task" + str(i // 2)} for i in range(4)]
    rows = [
        dict(uid=r["uid"], arm=a, status="ok", score_status="scored", score=1.0)
        for r in items
        for a in ("small", "big", "mapped")
    ]
    return {"items": items}, rows


def test_complete_perfect_panel_passes():
    m, r = data()
    out = summarize(m, r, draws=100)
    assert out["operational_near_target_point_estimate"]
    assert out["gap_cluster_bootstrap_95_pp"] == [0.0, 0.0]
    assert out["lost_native_small_full_credit"] == 0


def test_regression_is_paired_and_retained_counted():
    m, r = data()
    r[2]["score"] = 0
    out = summarize(m, r, draws=100)
    assert out["candidate_minus_small_pp"] == -25
    assert out["lost_native_small_full_credit"] == 1
    assert out["native_small_full_credit_retained"] == 0.75
    assert not out["operational_near_target_point_estimate"]


def test_partial_or_unscored_rejected():
    m, r = data()
    with pytest.raises(ValueError, match="partial"):
        summarize(m, r[:-1], draws=10)
    r[0]["score_status"] = "pending_scorer"
    with pytest.raises(ValueError, match="valid final"):
        summarize(m, r, draws=10)
