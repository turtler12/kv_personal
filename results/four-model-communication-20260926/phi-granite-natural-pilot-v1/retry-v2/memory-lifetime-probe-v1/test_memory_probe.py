from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import signal
from types import SimpleNamespace
from typing import Any
import weakref

import pytest

HERE = Path(__file__).resolve().parent
RETRY = HERE.parent
spec = importlib.util.spec_from_file_location("memory_probe_under_test", HERE / "memory_probe.py")
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def payload() -> dict[str, Any]:
    return json.loads((RETRY / "upload-v1/cases-v1.json").read_text())


def original_rows() -> list[dict[str, Any]]:
    path = RETRY / "retrieved-v1/h100/run-v1/recipient/training/updates.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_real_first_16_are_unique_training_and_first_15_evidence_closes() -> None:
    value = payload()
    schedule = probe._validate_schedule(value)
    rows = probe._validate_replay_rows(original_rows(), schedule)
    assert len(schedule) == 16
    assert len(rows) == 15
    assert [row["case_id"] for row in schedule[:15]] == [row["case_id"] for row in rows]
    assert all(
        next(case for case in value["cases"] if case["id"] == row["case_id"])["study_split"]
        == "training"
        for row in schedule
    )


def test_schedule_rejects_dev_duplicate_and_reordering() -> None:
    value = payload()
    value["cases"][0]["study_split"] = "one_use_internal_validation"
    # Target the actual first scheduled case rather than relying on corpus order.
    first = value["training_order"][0]["case_id"]
    next(case for case in value["cases"] if case["id"] == first)["study_split"] = "one_use_internal_validation"
    with pytest.raises(probe.ProbeError, match="DEV"):
        probe._validate_schedule(value)

    value = payload()
    value["training_order"][1]["case_id"] = value["training_order"][0]["case_id"]
    with pytest.raises(probe.ProbeError, match="unique TRAIN"):
        probe._validate_schedule(value)

    value = payload()
    value["training_order"][0], value["training_order"][1] = (
        value["training_order"][1], value["training_order"][0]
    )
    with pytest.raises(probe.ProbeError, match="schedule changed"):
        probe._validate_schedule(value)


def test_replay_checks_all_five_fields_at_absolute_1e_5() -> None:
    expected = {field: float(index + 1) for index, field in enumerate(probe.REPLAY_FIELDS)}
    measured = {field: value + 0.9e-5 for field, value in expected.items()}
    result = probe.compare_replay(measured, expected)
    assert result["passed"] is True
    assert max(result["absolute_deltas"].values()) < 1e-5

    measured["normalized_prefix_cache_mse"] += 0.2e-5
    with pytest.raises(probe.ProbeError, match="numerical replay changed"):
        probe.compare_replay(measured, expected)
    measured["normalized_prefix_cache_mse"] = math.nan
    with pytest.raises(probe.ProbeError, match="nonfinite"):
        probe.compare_replay(measured, expected)


def test_step16_observation_keeps_metrics_without_replay_gate() -> None:
    row = {
        "step": 16,
        "case_id": "train-16",
        "teacher_full_prefix_proof": {"prefix_tokens": 705},
        **{field: float(index) for index, field in enumerate(probe.REPLAY_FIELDS)},
    }
    memory = {
        "before": {}, "before_barrier": {}, "after_barrier": {},
        "process_sampling": {}, "after_process": {},
    }
    record = probe.observation_record(row, memory, None)
    assert record["replay"] is None
    assert record["measured_metrics"] == {
        field: row[field] for field in probe.REPLAY_FIELDS
    }
    assert set(record["measured_metrics"]) == set(probe.REPLAY_FIELDS)


class FakeCuda:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synchronize(self) -> None:
        self.calls.append("synchronize")

    def empty_cache(self) -> None:
        self.calls.append("empty_cache")

    def memory_allocated(self) -> int:
        return 11

    def memory_reserved(self) -> int:
        return 12

    def max_memory_allocated(self) -> int:
        return 21

    def max_memory_reserved(self) -> int:
        return 22


def test_lifetime_barrier_has_exact_cuda_order(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = FakeCuda()
    garbage: list[str] = []
    monkeypatch.setattr(probe.gc, "collect", lambda: garbage.append("gc") or 0)
    result = probe.lifetime_barrier(SimpleNamespace(cuda=cuda))
    assert garbage == ["gc"]
    assert cuda.calls == ["synchronize", "empty_cache", "synchronize"]
    assert result == {
        "allocated_bytes": 11,
        "reserved_bytes": 12,
        "peak_allocated_bytes": 21,
        "peak_reserved_bytes": 22,
    }


def test_stage_timeout_restores_handler_and_timer() -> None:
    previous = signal.getsignal(signal.SIGALRM)
    with probe.stage_timeout(2):
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 0 < remaining <= 2
        assert interval == 0
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)

    signal.setitimer(signal.ITIMER_REAL, 1.0)
    try:
        with pytest.raises(probe.ProbeError, match="active process timeout"):
            with probe.stage_timeout(2):
                pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)


def test_process_sampler_reports_hard_and_prospective_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    values = iter([
        {"own_bytes": 42 << 30, "processes": [], "unix": 1.0},
        {"own_bytes": probe.ABORT_MARGIN_BYTES + 1, "processes": [], "unix": 2.0},
        {"own_bytes": probe.PROCESS_CEILING_BYTES + 1, "processes": [], "unix": 3.0},
    ])
    monkeypatch.setattr(probe, "_sample_process", lambda _protocol: next(values))
    sampler = probe.ProcessSampler({})
    for _ in range(3):
        try:
            sampler.samples.append(probe._sample_process({}))
        except StopIteration:
            pass
    result = sampler.result()
    assert result["maximum_own_bytes"] == probe.PROCESS_CEILING_BYTES + 1
    assert result["abort_margin_exceeded"] is True
    assert result["hard_ceiling_exceeded"] is True


def test_cleanup_clears_exception_frame_and_preserves_primary() -> None:
    class TensorLike:
        pass

    class PrimaryError(RuntimeError):
        pass

    holder: dict[str, Any] = {}

    def fail_mid_step() -> None:
        tensor = TensorLike()
        holder["reference"] = weakref.ref(tensor)
        raise PrimaryError("mid-step failure")

    try:
        fail_mid_step()
    except PrimaryError as primary:
        cleanup_seen: list[bool] = []
        cleanup_errors: list[Any] = []

        def cleanup() -> dict[str, bool]:
            cleanup_seen.append(holder["reference"]() is None)
            raise RuntimeError("cleanup also failed")

        with pytest.raises(PrimaryError, match="mid-step failure"):
            probe.cleanup_preserving_primary(primary, cleanup, cleanup_errors.append)
        assert cleanup_seen == [True]
        assert cleanup_errors[0]["type"] == "RuntimeError"
        assert cleanup_errors[0]["error"] == "cleanup also failed"


def test_source_loader_rejects_identity_even_when_file_binding_is_valid(tmp_path: Path) -> None:
    torch = SimpleNamespace(load=lambda *_args, **_kwargs: {
        "source": object(), "case_id": "wrong", "article_sha256": "article",
        "source_geometry": {}, "prefix_ids": [1], "prefix_sha256": "digest",
    })
    path = tmp_path / "capture.pt"
    path.write_bytes(b"bound")
    record = probe.binding(path)
    with pytest.raises(probe.ProbeError, match="identity"):
        probe._load_source(record, torch, case_id="expected", article_sha256="article")
