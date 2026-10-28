"""Slow paths are loud: ``kvt.slow.report`` logs once, lands in the step's file, becomes a status alert and is refused
under ``[speed] slow_paths = "refuse"``; kernel fallbacks and eager decode report through it."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt import paths, slow
from kvt.engine.padded import eager_reason
from kvt.models import kernels
from kvt.pipeline import status as S
from kvt.pipeline.ledger import Ledger
from tests.pipeline.test_pipeline_runner import drive, env, make_dag, make_runner, pipe  # noqa: F401 - env fixture


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slow, "_SEEN", set())
    monkeypatch.setattr(kernels, "_VERDICTS", {})
    monkeypatch.delenv(paths.ENV_SLOW_LOG, raising=False)
    monkeypatch.delenv(paths.ENV_SLOW_PATHS, raising=False)


def test_report_logs_once_writes_the_file_and_refuses_on_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    f = tmp_path / "x.slow.jsonl"
    monkeypatch.setenv(paths.ENV_SLOW_LOG, str(f))
    with caplog.at_level(logging.WARNING, logger="kvt.slow"):
        for _ in range(3):
            slow.report("eager decode", "layer split over 2 devices", refusable=True)
        slow.report("kernel inductor fusion", "compile failed")
    assert [r.getMessage() for r in caplog.records] == ["SLOW PATH eager decode: layer split over 2 devices",
                                                        "SLOW PATH kernel inductor fusion: compile failed"]
    got = slow.read(f)
    assert [(r["what"], r["why"], r["refusable"]) for r in got] == [
        ("eager decode", "layer split over 2 devices", True), ("kernel inductor fusion", "compile failed", False)]
    monkeypatch.setenv(paths.ENV_SLOW_PATHS, "refuse")
    slow.report("kernel inductor fusion", "compile failed")          # not refusable: runs
    with pytest.raises(slow.SlowPathRefused, match="eager decode"):
        slow.report("eager decode", "layer split over 2 devices", refusable=True)
    assert slow.read(tmp_path / "missing.jsonl") == []


def test_kernel_fallback_reports_and_a_working_path_does_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "k.slow.jsonl"
    monkeypatch.setenv(paths.ENV_SLOW_LOG, str(f))
    assert kernels.decide("fast thing", "cpu", lambda d: None) is True
    assert kernels.decide("broken thing", "cpu", lambda d: "max error 1 > 0.02", refusable=True) is False
    assert kernels.decide("quiet thing", "cpu", lambda d: "nope", slow_path=False) is False
    kernels.record("cuda graphs", "cpu", "capture failed: x")
    assert [(r["what"], r["why"], r["refusable"]) for r in slow.read(f)] == [
        ("kernel broken thing", "max error 1 > 0.02", True), ("kernel cuda graphs", "capture failed: x", False)]


class _Adapter:
    def __init__(self, devices: tuple[str, ...], family: object = None) -> None:
        self.layer_devices = devices
        self.family = family


class _State:
    def __init__(self, graphable: bool) -> None:
        self.graphable = graphable


def test_eager_reason_names_the_cause() -> None:
    from kvt.models.gqa import GqaFamily

    one = ("cuda:0", "cuda:0")
    dev = torch.device("cuda", 0)
    assert eager_reason(_Adapter(("cuda:0", "cuda:1")), _State(False), dev) == "layer split over 2 devices"
    assert "GqaFamily.graphs" in eager_reason(_Adapter(one, GqaFamily("moe_x", graphs=False)), _State(False), dev)
    kernels._VERDICTS[("triton paged decode", "cuda:0")] = "triton is too old"
    assert eager_reason(_Adapter(one), _State(False), dev) == \
        "no Triton paged decode (triton paged decode @ cuda:0: triton is too old)"
    kernels._VERDICTS[("cuda graphs", "cuda:0")] = "capture failed: y"
    assert eager_reason(_Adapter(one), _State(True), dev) == "capture failed: y"
    del kernels._VERDICTS[("cuda graphs", "cuda:0")]
    assert "tensor-parallel rank" in eager_reason(_Adapter(one), _State(True), dev)


def test_status_alerts_aggregate_slow_paths_over_steps(env: Path) -> None:  # noqa: F811
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"a": {"plan": ["slow"]}, "b": {"plan": ["slow"]}, "c": {}}, led)
    r = make_runner(env, dag, led, pipe(1))
    r.start()
    r.loop()   # writes the final status
    snap, _ = S.read("fake")
    assert snap is not None
    got = [a for a in snap["alerts"] if a.startswith("slow path")]
    assert got == [f"slow path fake path: a test reason [refusable] (2 steps, e.g. {keys['a']})"]


def test_refuse_fails_the_step(env: Path) -> None:  # noqa: F811
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"a": {"plan": ["slow"]}}, led)
    p = pipe(1, retries=0)
    r = make_runner(env, dag, led, replace(p, speed=replace(p.speed, slow_paths="refuse")))
    assert drive(r) != 0
    assert led.row(keys["a"])["status"] == "failed"
