import copy

import pytest

from scripts import inkling_stock_warm64 as old
from scripts import inkling_stock_warm_long6 as long
from scripts.inkling_quality import digest


def test_exact_cross_length_order_and_warm_law(monkeypatch):
    jobs = [
        dict(
            uid=f"{window}-{task}",
            declared_window=window,
            source_task=task,
            boundary=dict(input_ids=[99999, i, window], input_ids_sha256=digest([99999, i, window])),
        )
        for window in long.WINDOWS
        for i, task in enumerate(long.TASKS)
    ]
    plan = dict(items=jobs)
    plan["plan_sha256"] = digest(plan)
    monkeypatch.setattr(old, "PLAN", plan["plan_sha256"])
    frozen = long.freeze(dict(plan=plan), {})
    assert [(j["declared_window"], j["source_task"]) for j in frozen["jobs"]] == [
        (w, t) for t in long.TASKS for w in long.WINDOWS
    ]
    assert frozen["orders"] == [[0, 1, 2, 3, 4, 5], [3, 2, 5, 4, 1, 0], [4, 5, 0, 1, 2, 3]]
    assert frozen["warmup"]["input_ids_sha256"] == long.WARM_SHA
    assert frozen["benchmark_timing_requests"] == 18 and frozen["maximum_model_length"] == 262145
    assert not frozen["confirmation_release_authority"]


def records():
    return [
        dict(
            uid=str(j),
            cycle=i,
            position=p,
            client_request_id=f"{i}-{p}",
            ttft_ms=100 * (j % 2 + 1),
            metrics=dict(engine_prefill_ms=90 * (j % 2 + 1)),
        )
        for i, order in enumerate(long.ORDERS)
        for p, j in enumerate(order)
    ]


def test_per_length_reports_and_repeats():
    r = records()
    warm = dict(ttft_ms=1000, request_ms=1100, metrics=dict(engine_prefill_ms=900))
    report = long.summarize(r, warm, 123, "pin")
    assert report["n"] == 18 and report["by_window"]["131072"]["n"] == report["by_window"]["262144"]["n"] == 9
    assert report["by_window"]["131072"]["total_client_ttft_ms"] == 900
    assert report["by_window"]["262144"]["total_client_ttft_ms"] == 1800
    assert report["synthetic_warmup_ttft_ms"] == 1000
    for change in ("duplicate", "schedule", "missing"):
        bad = copy.deepcopy(r)
        if change == "duplicate":
            bad[1]["client_request_id"] = bad[0]["client_request_id"]
        elif change == "schedule":
            bad[6]["uid"] = "wrong"
        else:
            bad.pop()
        with pytest.raises(ValueError):
            long.summarize(bad, warm, 123, "pin")


def test_join_keeps_lengths_and_projects_overhead_separately():
    from scripts.inkling_warm_long6_comparison import length_reports

    pairs = [
        dict(
            uid=str(j),
            cycle=i,
            position=p,
            declared_window=long.WINDOWS[j % 2],
            native_client_ttft_ms=2000 * (j % 2 + 1),
            candidate_client_ttft_ms=1000,
            native_over_candidate=2 * (j % 2 + 1),
        )
        for i, order in enumerate(long.ORDERS)
        for p, j in enumerate(order)
    ]
    warm = dict(native_ms=1000, candidate_ms=5000)
    start = dict(native_container_start_to_first_warmup_ms=100000, candidate_launch_to_first_warmup_ms=100000)
    result = length_reports(pairs, warm, start)
    assert result["131072"]["native_over_candidate_total"] == 2
    assert result["262144"]["native_over_candidate_total"] == 4
    assert result["131072"]["break_even_warmup_only"]["requests"] == 4
    assert result["262144"]["break_even_warmup_only"]["requests"] == 2
    assert result["131072"]["unique_original_questions"] == 3
    pairs[0]["declared_window"] = 262144
    with pytest.raises(ValueError, match="each length"):
        length_reports(pairs, warm, start)
