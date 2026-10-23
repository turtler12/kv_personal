from __future__ import annotations

import json

from tools.overlap_scaling_campaign import atomic_json, compare_observations, summarize


def test_summarize_uses_only_successful_rows() -> None:
    summary = summarize([
        {"ok": True, "total_ms": 30.0},
        {"ok": False},
        {"ok": True, "total_ms": 10.0},
        {"ok": True, "total_ms": 20.0},
    ])
    assert summary == {"count": 3, "p50_ms": 20.0, "mean_ms": 20.0, "min_ms": 10.0, "max_ms": 30.0}


def test_compare_observations_checks_cache_logits_and_argmax() -> None:
    probe = [{"layer": 0, "kind": "key", "positions": [0], "values": [1.0, 2.0]}]
    serial = {"cache_probe": probe, "logits": [0.0, 2.0], "argmax": 1}
    overlap = {"cache_probe": probe, "logits": [0.0, 2.0005], "argmax": 1}
    result = compare_observations(serial, overlap)
    assert result["ok"] is True
    assert result["cache"]["exact"] is True
    assert 0.0 < result["logits_max_abs"] <= 1e-3


def test_atomic_json_replaces_complete_document(tmp_path) -> None:
    output = tmp_path / "result.json"
    atomic_json(output, {"value": 1})
    atomic_json(output, {"value": 2, "rows": [1, 2]})
    assert json.loads(output.read_text()) == {"value": 2, "rows": [1, 2]}
    assert not (tmp_path / ".result.json.tmp").exists()
