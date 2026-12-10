import json

import pytest

from scripts.inkling_fixed_blocks_report import load, render
from scripts.inkling_window2_speed_report import file_sha


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    root = tmp_path / "window"
    put(root / "ticket.json", {"host": "inkling"})
    native = root / "results/native8192"
    put(native / "summary.json", {"scope": "native synchronous timed", "warmup": {"tokens": 65536}})
    put(native / "a.json", {"status": "ok", "uid": "a", "prompt_tokens": 65536,
                            "input_ids_sha256": "prompt", "call_seconds": 2})
    row = {"uid": "a", "mode": "half", "status": "ok", "ttft_ms": 500,
           "original_tokens": 65536, "original_input_ids_sha256": "prompt", "prefix": 64511,
           "native_suffix": 1025, "recipe_sha256": "cpu-recipe", "audit_only": False,
           "native_blocks_ms": 300, "mini_capture_ms": 280,
           "terminal": {"load_receipts": [{"rank": r} for r in range(8)], "injected_tokens": 64511}}
    path = root / "results/cpu-65536/summary.json"
    put(path, {"complete": True, "recipe": {"map_device": "cpu", "native_batch": 1}, "rows": [row]})
    return root, path, row


def test_exact_prompt_control_and_nonadditive_diagnostics(tmp_path):
    root, path, row = fixture(tmp_path)
    data = load(root)
    candidate = next(c for c in data["cells"] if c["mode"] == "half")
    assert candidate["speedup"] == 4
    assert candidate["representative_phases_seconds"] == {}
    assert candidate["rows"][0]["diagnostics_seconds"]["mini_capture_ms"] == .28
    row["original_input_ids_sha256"] = "other"
    put(path, {"recipe": {}, "rows": [row]})
    candidate = next(c for c in load(root)["cells"] if c["mode"] == "half")
    assert candidate["speedup"] is None


def test_gate_requires_bound_complete_audit(tmp_path):
    root, path, row = fixture(tmp_path)
    audit_root = tmp_path / "audit"
    audit = {"source_summary_sha256": file_sha(path), "source_complete": True,
             "rows": [{"uid": "a", "mode": "half", "recipe_sha256": "cpu-recipe", "exact": True}]}
    put(audit_root / "cpu-65536.json", audit)
    candidate = next(c for c in load(root, audit_root)["cells"] if c["mode"] == "half")
    assert candidate["rows"][0]["strict_saved_target_equal"]
    audit["source_complete"] = False
    put(audit_root / "cpu-65536.json", audit)
    candidate = next(c for c in load(root, audit_root)["cells"] if c["mode"] == "half")
    assert not candidate["rows"][0]["strict_saved_target_equal"]
    audit["source_summary_sha256"] = "wrong"
    put(audit_root / "cpu-65536.json", audit)
    with pytest.raises(ValueError, match="another summary"):
        load(root, audit_root)


def test_missing_rank_rejected_and_empty_plot_rejected(tmp_path):
    root, path, row = fixture(tmp_path)
    row["terminal"]["load_receipts"].pop()
    put(path, {"recipe": {}, "rows": [row]})
    with pytest.raises(ValueError, match="rank coverage"):
        load(root)
    with pytest.raises(ValueError, match="no completed"):
        render({"cells": []}, tmp_path / "plot")


def test_canary_kept_separate(tmp_path):
    root, path, row = fixture(tmp_path)
    row["audit_only"] = True
    put(path, {"recipe": {}, "rows": [row]})
    candidate = next(c for c in load(root)["cells"] if c["mode"] == "half")
    assert candidate["canary"]
    assert not candidate["rows"][0]["strict_saved_target_equal"]


def test_explicit_failures_and_budget_skips_preserved(tmp_path):
    root, _, _ = fixture(tmp_path)
    put(root / "failure.json", {"error": "mandatory gate failed"})
    put(root / "optional-status.json", {"status": "not_attempted_budget"})
    put(root / "gpu-released.json", {"reason": "failed", "gpu_pids": []})
    data = load(root)
    assert len(data["errors"]) == 2
    assert data["sources"][0]["release"]["gpu_pids"] == []
