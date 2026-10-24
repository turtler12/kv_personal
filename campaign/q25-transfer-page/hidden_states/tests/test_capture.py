from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("q25_capture", HERE / "capture.py")
assert SPEC and SPEC.loader
capture = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = capture
SPEC.loader.exec_module(capture)


def test_stable_label_free_case_selection() -> None:
    rows = [
        {"id": f"c{i}", "prefix": "p", "probe": "q", "label": i, "expected": str(i)}
        for i in range(20)
    ]
    selected = capture.select_cases(rows, seed=25, max_cases=5)
    changed = [dict(row, label=999, expected="changed") for row in rows]
    assert [row["id"] for row in selected] == [
        row["id"] for row in capture.select_cases(changed, seed=25, max_cases=5)
    ]
    assert all("label" not in {k for k in row if k != "source"} for row in selected)


def test_atomic_npz_round_trip_and_resume_match(tmp_path: Path) -> None:
    path = tmp_path / "case.mapped.npz"
    metadata = {"schema_version": capture.SCHEMA, "case_id": "case", "capture_arm": "mapped"}
    capture.atomic_save_npz(path, metadata, {"hidden": np.ones((2, 3, 4), dtype=np.float16)})
    assert capture.existing_matches(path, metadata)
    assert not capture.existing_matches(path, {**metadata, "capture_arm": "native"})
    assert not list(tmp_path.glob("*.tmp.npz"))
    with np.load(path, allow_pickle=False) as data:
        assert data["hidden"].dtype == np.float16
        assert json.loads(str(data["metadata_json"].item())) == metadata


def test_fake_capture_writes_pair_and_resumes(monkeypatch, tmp_path: Path) -> None:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"id": "case-a", "prefix": "long prefix", "probe": "question"}) + "\n")
    sweep = tmp_path / "sweep.json"
    sweep.write_text("{}")
    fake = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
    calls = []

    def fake_capture(_resources, case, _cfg):
        calls.append(case["id"])
        arrays = {"hidden": fake, "key": fake, "value": fake, "logits": np.ones((3, 7), np.float16)}
        shared = {"context_length": 130, "effective_anchor": 128, "layer_ids": [1, 5],
                  "sampled_token_positions": [2, 40, 129], "sampled_token_ids": [4, 5, 6]}
        return arrays, arrays, shared

    monkeypatch.setattr(capture, "capture_case", fake_capture)
    monkeypatch.setattr(capture, "resource_pins", lambda _resources: {"mapper": {"sha256": "abc"}})
    resources = {"tokenizers": {"q25-3B": type("T", (), {"name_or_path": "tok"})(),
                                 "q25-72B": type("T", (), {"name_or_path": "tok"})()}}
    cfg = capture.CaptureConfig(max_cases=1, max_layers=2, max_tokens=3)
    first = capture.run_capture(cases, tmp_path / "out", resources, cfg, sweep_path=sweep,
                                factory_spec="fake:factory")
    second = capture.run_capture(cases, tmp_path / "out", resources, cfg, sweep_path=sweep,
                                 factory_spec="fake:factory")
    assert first == {"written": 2, "skipped": 0, "cases": 1}
    assert second == {"written": 0, "skipped": 2, "cases": 1}
    assert calls == ["case-a"]
    for arm in ("mapped", "native"):
        with np.load(tmp_path / "out" / f"case-a.{arm}.npz", allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            assert metadata["capture_arm"] == arm
            assert metadata["no_labels_used"] is True
            assert metadata["arm_config"] == {"native_sink": 1, "native_window": 128,
                                                "transfer_split": "ctx"}
            assert data["hidden"].dtype == np.float16


def test_cli_exposes_attention_memory_warning() -> None:
    help_text = capture.build_parser().format_help()
    assert "temporary GPU memory" in help_text
    assert capture.CaptureConfig().sink == 1
    assert capture.CaptureConfig().anchor == 128
