from __future__ import annotations

import copy
from pathlib import Path

import pytest

import pilot_driver as subject


def _payload() -> dict:
    training = [
        {"id": f"train-{index}", "study_split": "training"}
        for index in range(2048)
    ]
    validation = [
        {"id": f"dev-{index}", "study_split": "validation"}
        for index in range(64)
    ]
    schedule = [
            {"step": index + 1, "block": index // 128 + 1, "case_id": case["id"]}
            for index, case in enumerate(training)
        ]
    return {"cases": training + validation, "training_schedule": schedule,
            "training_order": schedule}


def test_route_constants_and_treatment_are_exact() -> None:
    assert subject.SCHEMA == "qwen-phi-selected-layer-comparison-protocol/v1"
    assert subject.OUTPUT_ROOT.endswith("qwen-phi-selected-layer-comparison-v1-preflight-retry-v1/attempt-v1/gh200")
    assert subject.DIMENSIONS == {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 32,
        "target_width": 6144,
        "rank": 256,
        "residual_rank": 64,
    }
    assert subject.STAGE_TIMEOUTS == {"source": 1200, "training": 9000, "evaluation": 1800}
    assert subject.CUDA["protected_pid"] == 25085
    assert subject.CUDA["allocator_limit_bytes"] == 44 * 1024**3
    assert subject.CUDA["process_ceiling_bytes"] == 48 * 1024**3


def test_training_schedule_is_exact_one_pass() -> None:
    payload = _payload()
    observed = subject.training_schedule(payload)
    assert len(observed) == 2048
    assert observed[0] == {
        "continuation_step": 1,
        "cumulative_step": 1,
        "epoch": 1,
        "case_id": "train-0",
    }
    bad = copy.deepcopy(payload)
    bad["training_schedule"][10]["case_id"] = "train-11"
    with pytest.raises(ValueError, match="schedule"):
        subject.training_schedule(bad)


def test_capture_partition_is_reused_train_plus_fresh_dev() -> None:
    payload = _payload()
    reused = {f"train-{index}": {"file": index} for index in range(2048)}
    fresh = {f"dev-{index}": {"file": index} for index in range(64)}
    merged = subject.merge_capture_inventory(payload, reused, fresh)
    assert list(merged)[:2] == ["train-0", "train-1"]
    assert list(merged)[-1] == "dev-63"
    with pytest.raises(ValueError, match="partition"):
        subject.merge_capture_inventory(payload, reused, {**fresh, "train-0": {}})


def test_nonqualifying_flags_are_all_false() -> None:
    assert subject.FLAGS == {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "winner_selected": False,
        "promotion_allowed": False,
    }


def test_failure_receipt_error_cannot_replace_primary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    primary = RuntimeError("primary")

    def fail_write(_path: Path, _value: object) -> None:
        raise OSError("receipt")

    monkeypatch.setattr(subject, "write", fail_write)
    with pytest.raises(RuntimeError, match="primary") as raised:
        subject.write_failure_preserving(tmp_path / "FAILED.json", primary, "trace")
    assert isinstance(raised.value.__cause__, OSError)
