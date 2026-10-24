import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("q25_hidden_diagnostics", ROOT / "diagnostics.py")
assert SPEC and SPEC.loader
diag = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diag
SPEC.loader.exec_module(diag)


def fake_capture(case_id, arm, scale=1.0, context_length=8):
    rng = np.random.default_rng(17)
    hidden = rng.normal(size=(3, 8, 6)).astype(np.float32)
    key = rng.normal(size=(3, 8, 2, 3)).astype(np.float32)
    value = rng.normal(size=(3, 8, 2, 3)).astype(np.float32)
    logits = rng.normal(size=(8, 11)).astype(np.float32)
    attention = np.tril(np.ones((3, 2, 8, 8), dtype=np.float32))
    return {
        "metadata": {"schema_version": diag.SCHEMA, "case_id": case_id, "capture_arm": arm, "context_length": context_length},
        "hidden": hidden * scale, "key": key * scale, "value": value * scale,
        "logits": logits * scale, "attention": attention,
    }


def test_identity_metrics_conditioning_and_trends():
    cases = [{"id": "a", "task": "toy"}, {"id": "b", "task": "toy"}]
    captures = {
        "a": {"mapped": fake_capture("a", "mapped", context_length=8), "native": fake_capture("a", "native", context_length=8)},
        "b": {"mapped": fake_capture("b", "mapped", .5, 16), "native": fake_capture("b", "native", 1.0, 16)},
    }
    rows = [
        {"case_id": "a", "arm": "transfer-3b-72b", "output": {"correct": True}},
        {"case_id": "b", "arm": "transfer-3b-72b", "output": {"correct": False}},
    ]
    report = diag.analyze_records(cases, rows, captures, diag.DiagnosticConfig(max_tokens=4, max_layers=2, context_bins=2))
    assert len(report["layer_tokens"]) == 2 * 2 * 4
    assert all(row["hidden_cosine"] == pytest.approx(1.0) for row in report["layer_tokens"])
    assert all(row["hidden_cka"] == pytest.approx(1.0) for row in report["layer_tokens"])
    ratios = sorted({round(row["mapped_native_norm_ratio"], 6) for row in report["kv"]})
    assert ratios == [0.5, 1.0]
    assert report["error_conditioned"]["correct"]["n"] == 1
    assert report["error_conditioned"]["error"]["n"] == 1
    assert report["cases"][0]["top1_agreement"] == 1.0
    assert report["cases"][0]["mapped_to_native_kl"] == pytest.approx(0.0, abs=1e-12)
    assert report["attention"] and report["context_trends"]
    assert report["spectrum"]["native"]["singular_values"]


def test_capture_round_trip_artifacts_and_plot(tmp_path):
    cap = fake_capture("a", "mapped")
    path = tmp_path / "a--mapped.npz"
    diag.save_capture_npz(path, metadata=cap.pop("metadata"), **cap)
    loaded = diag.load_capture_npz(path)
    assert loaded["metadata"]["case_id"] == "a"
    np.testing.assert_array_equal(loaded["hidden"], cap["hidden"])

    native = fake_capture("a", "native")
    report = diag.analyze_records([{"id": "a"}], [{"case_id": "a", "arm": "transfer-3b-72b", "output": {"score": 1}}],
                                  {"a": {"mapped": loaded, "native": native}}, diag.DiagnosticConfig(context_bins=1))
    out = tmp_path / "report"
    diag.write_artifacts(report, out)
    diag.plot_report(report, out / "diagnostics.png")
    assert json.loads((out / "summary.json").read_text())["schema_version"] == "q25-hidden-state-diagnostics-v1"
    assert (out / "metrics.npz").stat().st_size > 0
    assert (out / "diagnostics.png").read_bytes().startswith(b"\x89PNG")


def test_sampling_is_reproducible_and_inputs_are_not_mutated():
    cases = [{"id": f"c{i}"} for i in range(5)]
    captures = {case["id"]: {"mapped": fake_capture(case["id"], "mapped"), "native": fake_capture(case["id"], "native")} for case in cases}
    before = json.dumps(cases, sort_keys=True)
    cfg = diag.DiagnosticConfig(seed=9, max_cases=2, max_tokens=3, max_layers=1)
    first = diag.analyze_records(cases, [], captures, cfg)
    second = diag.analyze_records(cases, [], captures, cfg)
    assert [r["case_id"] for r in first["cases"]] == [r["case_id"] for r in second["cases"]]
    assert first["layer_tokens"] == second["layer_tokens"]
    assert json.dumps(cases, sort_keys=True) == before


def test_invalid_shapes_fail_fast():
    mapped, native = fake_capture("a", "mapped"), fake_capture("a", "native")
    native["hidden"] = native["hidden"][:, :-1]
    with pytest.raises(ValueError, match="hidden arrays"):
        diag.analyze_records([{"id": "a"}], [], {"a": {"mapped": mapped, "native": native}}, diag.DiagnosticConfig())
