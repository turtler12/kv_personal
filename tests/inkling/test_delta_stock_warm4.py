import json

import pytest

from scripts import inkling_delta_stock_warm4 as warm


def fixture(monkeypatch):
    jobs = []
    for i in range(4):
        ids = [2, 3, 4] + [20 + i] * 20
        jobs.append(dict(uid=f"fixed-{i}", boundary=dict(input_ids=ids, input_ids_sha256=warm.digest(ids))))
    plan = dict(items=jobs)
    plan["plan_sha256"] = warm.digest(plan)
    monkeypatch.setattr(warm, "PLAN", plan["plan_sha256"])
    return dict(plan=plan), dict(rows=[dict(uid=j["uid"]) for j in jobs])


def test_exact_five_requests_one_synthetic_then_original_order(monkeypatch):
    bundle, candidate = fixture(monkeypatch)
    freeze = warm.freeze(bundle, candidate, {})
    assert freeze["benchmark_timing_requests"] == 4 and freeze["synthetic_warmup_requests"] == 1
    assert freeze["orders"] == [[0, 1, 2, 3]]
    assert freeze["new_delta_requests"] == freeze["new_current_v2_requests"] == 0
    assert len(freeze["warmup"]["input_ids"]) == 16384
    assert freeze["warmup"]["input_ids"] == [1000 + i % 113 for i in range(16384)]
    assert not freeze["prefix_caching"] and not freeze["automatic_retry"]
    assert freeze["no_further_automatic_experiments"]


def test_changed_original_or_reordered_candidate_rejected(monkeypatch):
    bundle, candidate = fixture(monkeypatch)
    with pytest.raises(AssertionError):
        warm.freeze(bundle, dict(rows=candidate["rows"][::-1]), {})
    bundle["plan"]["items"][0]["boundary"]["input_ids"][0] = 5
    with pytest.raises(AssertionError):
        warm.freeze(bundle, candidate, {})


def test_active_cap_must_finish_before_queue(monkeypatch, tmp_path):
    p = tmp_path / "cap.json"
    p.write_text(json.dumps(dict(stage="running_mapped")))
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        p.write_text(json.dumps(dict(stage="model_complete_waiting_native_budget_join")))

    monkeypatch.setattr(warm.time, "sleep", sleep)
    warm.wait_priority(dict(output=str(tmp_path), cap_status=str(p)))
    assert waits == [30]
    assert json.loads((tmp_path / "status.json").read_text())["new_model_requests"] == 0


def test_failed_cap_is_terminal_without_additional_queries(tmp_path):
    p = tmp_path / "cap.json"
    p.write_text(json.dumps(dict(stage="failed")))
    warm.wait_priority(dict(output=str(tmp_path), cap_status=str(p)))
    assert not (tmp_path / "status.json").exists()
