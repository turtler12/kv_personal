"""Regression: missing stock metadata fails after a query, never before it."""

import copy
import json

import pytest

from scripts import inkling_delta_stock_recovery as recovery
from scripts import inkling_long_quality_stock as stock


def job(i=0):
    ids = [1, 2, 3, i + 4]
    return dict(
        uid=f"family@off:{i}",
        boundary=dict(
            input_ids=ids, input_ids_sha256=stock.native.sha(stock.native.canonical(ids)), prompt_sha256="prompt"
        ),
        generation=dict(temperature=0, seed=42, max_tokens=2048),
        declared_window=32768,
    )


def fake_native(monkeypatch):
    calls = []
    monkeypatch.setattr(stock.native, "fetch", lambda *a: "metrics")
    monkeypatch.setattr(stock.native, "native", lambda *a: None)
    monkeypatch.setattr(stock.native, "metrics", lambda *a: {})
    monkeypatch.setattr(stock.native, "metric_evidence", lambda *a: dict(verified=True, engine_prefill_ms=5))

    def request(value, **kwargs):
        calls.append(value)
        return dict(status="ok", ttft_ms=6, frames=[dict(choices=[dict(token_ids=[200001])])])

    monkeypatch.setattr(stock.native, "stream_request", request)
    return calls


def test_original_failure_happens_after_real_request_before_raw_save(tmp_path, monkeypatch):
    calls = fake_native(monkeypatch)
    with pytest.raises(KeyError, match="source_task"):
        stock.collect(tmp_path, [job()], "plan", {}, expected_count=1)
    assert len(calls) == 1
    assert len(list(tmp_path.glob("*.intent.json"))) == 1
    assert not list(tmp_path.glob("*.metrics.gz"))
    assert not (tmp_path / "summary.json").exists()


def test_corrected_stock_labels_preserve_all_ids_generation_and_original(monkeypatch, tmp_path):
    plan = dict(format="test", items=[job(i) for i in range(4)])
    plan["plan_sha256"] = recovery.digest(plan)
    monkeypatch.setattr(recovery, "PLAN", plan["plan_sha256"])
    bundle = dict(plan=plan, freeze={"unchanged": "all original selected digests"})
    untouched = copy.deepcopy(bundle)
    corrected = recovery.corrected_view(bundle)
    assert bundle == untouched
    assert corrected["plan"]["plan_sha256"] != plan["plan_sha256"]
    for old, new in zip(plan["items"], corrected["plan"]["items"], strict=True):
        assert {k: v for k, v in new.items() if k != "source_task"} == old
    calls = fake_native(monkeypatch)
    stock.collect(tmp_path, corrected["plan"]["items"], corrected["plan"]["plan_sha256"], {}, expected_count=4)
    assert len(calls) == 4
    assert len(list(tmp_path.glob("*.metrics.gz"))) == 8
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["n"] == 4 and summary["total_client_ttft_ms"] == 24
    for row in summary["rows"]:
        raw = json.loads((tmp_path / row["raw"]).read_text())
        assert raw["source_task"] == "family" and raw["metrics"]["verified"]


def test_changed_frozen_input_digest_rejected_before_query(monkeypatch):
    plan = dict(format="test", items=[job(i) for i in range(4)])
    plan["plan_sha256"] = recovery.digest(plan)
    monkeypatch.setattr(recovery, "PLAN", plan["plan_sha256"])
    plan["items"][0]["boundary"]["input_ids"][0] = 99
    with pytest.raises(AssertionError):
        recovery.corrected_view(dict(plan=plan))
