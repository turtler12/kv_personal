"""CPU-only protocol, isolation and accounting checks for the finite raw sweep."""

import json
import tarfile
from datetime import UTC, datetime

import pytest

from scripts import inkling_anchor_overnight as runner


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_window_and_predecessor_are_both_required(tmp_path):
    config = {"predecessor_status": str(tmp_path / "prior.json")}
    before = datetime(2026, 12, 9, 5, 59, 59, tzinfo=UTC)
    at = datetime(2026, 12, 9, 6, tzinfo=UTC)
    put(tmp_path / "prior.json", {"stage": "terminal"})
    assert runner.reason(config, before) == "waiting_overnight_window"
    assert runner.reason(config, at) is None
    put(tmp_path / "prior.json", {"stage": "waiting_for_overnight_window"})
    assert runner.reason(config, at) == "yielding_to_original_overnight_sweep"


def test_once_only_prior_intent_never_reissues_request(tmp_path):
    out = tmp_path / "524288"
    put(out / "candidate-phase-intent.json", {})
    runner.phase({}, out, "candidate", lambda: pytest.fail("must not issue a repeated request"))
    assert runner.read(out / "candidate-phase-outcome.json")["automatic_retry"] is False


def test_phase_rechecks_gate_after_fair_acquisition_and_releases(tmp_path, monkeypatch):
    out = tmp_path / "524288"
    out.mkdir()
    calls = []

    class Lease:
        def close(self):
            calls.append("released")

    monkeypatch.setattr(runner, "reason", lambda c: None)
    monkeypatch.setattr(runner, "acquire", lambda c, o: Lease())
    runner.phase({"output": str(tmp_path)}, out, "stock", lambda: calls.append("request"))
    assert calls == ["request", "released"]
    runner.phase({"output": str(tmp_path)}, out, "stock", lambda: pytest.fail("repeat"))


def test_per_length_cap_budget_and_isolated_stores(tmp_path, monkeypatch):
    put(tmp_path / "prepared.json", {"complete": True})
    for n in runner.LENGTHS:
        put(tmp_path / str(n) / "runtime-only.json", {"plan": {}})
    seen = []
    monkeypatch.setattr(runner, "phase", lambda c, o, n, f: f())
    monkeypatch.setattr(runner, "stock_run", lambda c, s, o, b: seen.append(("stock", c, s, o)))
    monkeypatch.setattr(runner, "run_profile", lambda c, s, o: seen.append(("candidate", c, s, o)))
    monkeypatch.setattr(runner, "summarize", lambda *a: None)
    monkeypatch.setattr(runner, "export", lambda *a: None)
    runner.run({"output": str(tmp_path), "source_sha256": {}})
    assert len(seen) == 4
    for _role, c, spec, out in seen:
        assert spec["native_max_model_len"] == spec["length"] + 1 <= 1048576
        assert spec["receiver_max_model_len"] == 8192
        assert spec["small_kv_bytes"] == 13 * 2**30
        assert c["inputs"] == c["overnight_inputs"] == str(out / "runtime-only.json")
        assert c["panel_intent"]["planned_prompt_ids"] == [f"realtext-0-{spec['length']}"]
        assert c["panel_intent"]["bounded_donor_forwards"] == 1
        assert c["panel_intent"]["planned_native_controls"] == 0


def test_export_retains_metrics_and_failed_receipts(tmp_path):
    out = tmp_path / "524288"
    put(out / "stock-phase-outcome.json", {"status": "error"})
    (out / "before.metrics.gz").write_bytes(b"actual metrics fixture")
    (tmp_path / "code.tar.gz").write_bytes(b"source fixture")
    runner.export({"output": str(tmp_path), "export": str(tmp_path / "export")}, out)
    dest = tmp_path / "export/524288"
    receipt = runner.read(dest / "export-complete.json")
    assert receipt["archive_sha256"] == runner.sha(dest / "evidence.tar.gz")
    with tarfile.open(dest / "evidence.tar.gz") as stream:
        assert set(stream.getnames()) == {"stock-phase-outcome.json", "before.metrics.gz", "code.tar.gz"}


def test_selection_records_fallback_but_uses_unchanged_anchor(tmp_path, monkeypatch):
    from kvt_vllm import inkling_anchor_overnight_runtime as runtime

    monkeypatch.setattr(runtime, "lexical_evidence", lambda *a: {"ranking": [], "ranges": []})
    monkeypatch.setattr(runtime, "route", lambda *a: {"route": "native", "reason": "diffuse"})
    actual = {"chosen": "unchanged anchor"}
    monkeypatch.setattr(runtime, "select", lambda j, t: actual)
    receipt = {}
    assert (
        runtime.selection(
            {"boundary": {"input_ids": [1] * 30, "native_head_tokens": 12}, "prefix_length": 29}, None, receipt
        )
        is actual
    )
    assert receipt["route"] == "native"
    assert receipt["full_original_cpu_routing_ms"] >= 0


def test_preparation_never_overwrites_frozen_inputs(tmp_path):
    put(tmp_path / "prepared.json", {"complete": True})
    with pytest.raises(ValueError, match="already frozen"):
        runner.prepare({"output": str(tmp_path)})
