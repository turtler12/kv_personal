from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).parent
RETRY = HERE.parent
STUDY = RETRY.parent
ORIGINAL_STUDY = (
    STUDY.parent / "phi-granite-selected-layer-comparison-v1" / "admission-retry-v1"
)
ORIGINAL_ROOT = ORIGINAL_STUDY / "retrieved-v1" / "h100"
RECOVERY_ROOT = RETRY / "retrieved-v1" / "h100"
ORIGINAL_PROTOCOL = ORIGINAL_STUDY / "protocol-h100-v1.json"
RECOVERY_PROTOCOL = RETRY / "protocol-h100-v1.json"
PHYSICAL = RETRY / "original-physical-closure-v1.json"
FROZEN = RETRY / "upload-v1" / "frozen_compare_results.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUBJECT = load_module("h_recovery_postprocess_v2", HERE / "compare_recovery.py")


def test_actual_original_progress_replays_all_40_target_layers() -> None:
    frozen = SUBJECT._load_frozen(FROZEN)
    protocol = json.loads(ORIGINAL_PROTOCOL.read_text())
    run = ORIGINAL_ROOT / "run-v1"
    freeze = json.loads((run / "recipient/ENDPOINTS-FROZEN.json").read_text())
    result = SUBJECT._original_progress(run, protocol, freeze["unix"], frozen)
    assert result["rows"] == 64 + 2 * (16 + 40 + 2048)
    rows = SUBJECT._jsonl(run / "resource-observations.jsonl")
    solver = [
        row["progress"]
        for row in rows
        if row["progress"]["stage"] == "initialization_solver"
    ]
    assert len(solver) == 80
    assert [row["completed"] for row in solver[:40]] == list(range(1, 41))
    assert [row["completed"] for row in solver[40:]] == list(range(1, 41))


def test_old_32_layer_expectation_is_rejected_by_actual_artifact() -> None:
    rows = SUBJECT._jsonl(ORIGINAL_ROOT / "run-v1/resource-observations.jsonl")
    old_expected_count = 64 + 2 * (16 + 32 + 2048)
    assert len(rows) == 4272
    assert len(rows) != old_expected_count


def test_actual_composite_recovery_replays_end_to_end() -> None:
    original_sha = SUBJECT.sha(ORIGINAL_PROTOCOL)
    recovery_sha = SUBJECT.sha(RECOVERY_PROTOCOL)
    value = SUBJECT.compare(
        ORIGINAL_ROOT,
        RECOVERY_ROOT,
        ORIGINAL_PROTOCOL,
        original_sha,
        RECOVERY_PROTOCOL,
        recovery_sha,
        PHYSICAL,
        FROZEN,
    )
    assert value["original_progress"]["rows"] == 4272
    assert value["evaluation_recovery"]["status"] == "COMPLETE"
    assert set(value["evaluation_recovery"]["evaluation"]) == {
        "normalized_depth",
        "primary_monotone",
    }
    assert value["evaluation_recovery"]["progress"]["rows"] == 128
    assert value["original_execution_failed"] is True
    assert value["evaluation_continuation_completed"] is True
    assert value["quality_certified"] is False


def test_progress_rejects_missing_target_layer(tmp_path: Path) -> None:
    run = ORIGINAL_ROOT / "run-v1"
    copied = tmp_path / "run-v1"
    copied.mkdir()
    for name in ("RUN.json", "resource-observations.jsonl"):
        (copied / name).write_bytes((run / name).read_bytes())
    rows = (copied / "resource-observations.jsonl").read_text().splitlines()
    del rows[100]
    (copied / "resource-observations.jsonl").write_text("\n".join(rows) + "\n")
    frozen = SUBJECT._load_frozen(FROZEN)
    protocol = json.loads(ORIGINAL_PROTOCOL.read_text())
    with pytest.raises(SUBJECT.RecoveryComparisonError, match="inventory"):
        SUBJECT._original_progress(copied, protocol, float("inf"), frozen)
