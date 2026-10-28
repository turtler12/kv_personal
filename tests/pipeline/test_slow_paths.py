"""Slow paths are refused or loud: ``kvt.slow.report`` logs once, lands in the step's file, becomes a status alert +
SLOW badge, and a hot one fails the step unless ``[speed] allow_slow`` / ``KVT_ALLOW_FALLBACK`` allows it; kernel
fallbacks and eager decode report through it; engine heartbeats feed decode alerts."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt import paths, slow
from kvt.engine.padded import eager_reason
from kvt.gen.base import Heartbeat
from kvt.models import kernels
from kvt.pipeline import status as S
from kvt.pipeline.ledger import Ledger
from tests.pipeline.test_pipeline_runner import drive, env, make_dag, make_runner, pipe  # noqa: F401 - env fixture


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slow, "_SEEN", set())
    monkeypatch.setattr(slow, "_ALLOW", [])
    monkeypatch.setattr(kernels, "_VERDICTS", {})
    for v in (paths.ENV_SLOW_LOG, paths.ENV_ALLOW_SLOW, paths.ENV_SLOW_ANY):
        monkeypatch.delenv(v, raising=False)


def test_report_logs_once_files_and_refuses_hot_paths_unless_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       caplog: pytest.LogCaptureFixture) -> None:
    f = tmp_path / "x.slow.jsonl"
    monkeypatch.setenv(paths.ENV_SLOW_LOG, str(f))
    with caplog.at_level(logging.WARNING, logger="kvt.slow"):
        for _ in range(2):
            with pytest.raises(slow.SlowPathError, match=r'allow_slow = \["eager decode"\]'):
                slow.report("eager decode", "layer split over 2 devices")
        slow.report("DeltaNet conv", "causal_conv1d not installed", hot=False)     # cold: runs
    assert [r.getMessage() for r in caplog.records] == [
        "SLOW PATH eager decode: layer split over 2 devices (refused)",
        "SLOW PATH DeltaNet conv: causal_conv1d not installed"]
    assert [(r["what"], r["hot"], r["allowed"]) for r in slow.read(f)] == [
        ("eager decode", True, False), ("DeltaNet conv", False, True)]
    slow.configure(["eager *"])
    slow.report("eager decode", "layer split over 2 devices")
    slow.configure([])
    monkeypatch.setenv(paths.ENV_ALLOW_SLOW, "kernel sdpa,eager decode")
    slow.report("eager decode", "another reason")
    monkeypatch.delenv(paths.ENV_ALLOW_SLOW)
    monkeypatch.setenv(paths.ENV_SLOW_ANY, "1")
    slow.report("kernel anything", "x")
    assert slow.read(tmp_path / "missing.jsonl") == []


def test_kernel_fallbacks_report_on_cuda_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "k.slow.jsonl"
    monkeypatch.setenv(paths.ENV_SLOW_LOG, str(f))
    assert kernels.decide("fast thing", "cpu", lambda d: None) is True
    assert kernels.decide("cpu thing", "cpu", lambda d: "no CUDA") is False      # a CPU run is not a fallback
    kernels.record("cuda graphs", "cpu", "capture failed: cpu")
    assert slow.read(f) == []
    with pytest.raises(slow.SlowPathError, match="kernel cuda graphs"):
        kernels.record("cuda graphs", "cuda:0", "capture failed: x")
    monkeypatch.setenv(paths.ENV_ALLOW_SLOW, "kernel cuda graphs")
    kernels.record("cuda graphs", "cuda:1", "capture failed: y")
    assert [(r["what"], r["why"], r["allowed"]) for r in slow.read(f)] == [
        ("kernel cuda graphs", "capture failed: x", False), ("kernel cuda graphs", "capture failed: y", True)]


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
    p = pipe(1)
    r = make_runner(env, dag, led, replace(p, speed=replace(p.speed, allow_slow=("fake *",))))
    r.start()
    r.loop()   # writes the final status
    snap, _ = S.read("fake")
    assert snap is not None
    got = [a for a in snap["alerts"] if a.startswith("slow path")]
    assert got == [f"slow path fake path: a test reason [allowed] (2 steps, e.g. {keys['a']})"]
    assert [s.get("slow") for s in snap["steps"]] == [1, 1, None]
    view = "\n".join(S.lines(S.checked(snap, "hot")))
    assert "slow path fake path" in view


def test_hot_slow_path_fails_the_step_unless_allowed(env: Path) -> None:  # noqa: F811
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"a": {"plan": ["slow"]}}, led)
    assert drive(make_runner(env, dag, led, pipe(1, retries=0))) != 0
    assert led.row(keys["a"])["status"] == "failed"


def test_plan_and_status_name_hf_backends_that_fastest_would_move() -> None:
    from kvt.models.placement import Gpus
    from kvt.pipeline.dag import backend_notes, load_context, plan, plan_lines

    path = Path(__file__).resolve().parents[2] / "configs/pipelines/qwen3-32b-natives-full.toml"
    dag = plan(load_context(path, gpus=Gpus.parse("8x141")))
    lines = plan_lines(dag)
    note = "native qwen3-32b on hf although vLLM server qwen3-32b-h200 serves qwen3-32b"
    assert any(ln.startswith(f"  SLOWER: {note}") for ln in lines), lines
    assert any(ln.startswith("  native qwen3-32b: hf") for ln in lines)
    alerts = S.Monitor().backend_alerts(dag, {})
    assert any(a.startswith(f"slower backend: {note}") for a in alerts)
    assert S.Monitor().backend_alerts(dag, {k: "done" for k in dag.steps}) == []
    assert all(n is None for v in backend_notes(dag).values() for _, n in v if _.startswith("native qwen3-1.7b"))


def test_heartbeat_lines_parse_into_decode_alerts(capsys: pytest.CaptureFixture[str]) -> None:
    from kvt.config.load import load_globals

    t = [0.0]
    beat = Heartbeat("qwen3-32b", clock=lambda: t[0])
    assert beat.tick(rows=0, tokens=0, width_sum=0, samples=0, slots=1, queued=40) is None
    t[0] = 960.0
    line = beat.tick(rows=4, tokens=9600, width_sum=950, samples=950, slots=1, queued=36)
    assert line == ("engine heartbeat qwen3-32b: rows 4 (0.25/min, 0.25/min overall), decode 10 tok/s, "
                    "mean width 1.0 of 1 slots, queued 36, up 960s")
    assert line in capsys.readouterr().out
    m = S._BEAT.search("x\n" + line + "\n")
    assert m is not None and m[1] == "qwen3-32b" and m[9] == "960"
    d = {"engine": "qwen3-32b", "rows": 4, "rows_per_min": 0.25, "overall_per_min": 0.25, "tok_s": 10.0,
         "width": 1.0, "slots": 1, "queued": 36, "up_s": 960}
    rules = load_globals().runner
    got = S.decode_alerts([{"key": "eval-x", "status": "running", "decode": d}], rules)
    assert got[0] == "decode width 1.0 of 1 slots while 36 rows queued: eval-x"
    assert got[1].startswith("decode 0.25 rows/min < floor 0.5 after ")
    wide = {**d, "width": 31.5, "slots": 32, "overall_per_min": 12.0}
    assert S.decode_alerts([{"key": "eval-x", "status": "running", "decode": wide}], rules) == []
    assert S.decode_alerts([{"key": "eval-x", "status": "done", "decode": d}], rules) == []
