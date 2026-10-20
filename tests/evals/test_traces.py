"""Trace / target readers: the rows of the first n task items in item order, looped traces dropped, a missing row an
error, generate targets merged with their retry; the traces protocol runs locally only."""

from __future__ import annotations

import pytest
from h_evals_util import ChatTok, FakeBench, Scripted, item, make_spec

from kvt.config.schema import BackendId, OpenRouterEndpoint, SpeedConfig
from kvt.evals import benches
from kvt.evals.base import ArmId
from kvt.evals.benches.core import BenchBase
from kvt.evals.generate import RowContext
from kvt.evals.run import Loaded, run_loaded
from kvt.evals.traces import load_target_rows, load_traces, receiver_arm, run_traces
from kvt.models.chat import for_spec
from tests.fakes.fake_adapter import FakeConfig, fake_spec

MODEL = fake_spec(FakeConfig())
TOK = ChatTok(61)
TRACES = make_spec(id="fake_traces", mode="traces", budget_retry=None, scorer=None)
GEN = make_spec(id="fake_gen")


def script(req):  # noqa: ANN001, ANN201
    i = req.row_id.split("|")[0]
    if i == "it11":
        return [7, 8, 9, 10] * 6, "loop", "length"
    if req.row_id == "it12|first":
        return list(range(100, 116)), "long", "length"
    return [11, 2], "Answer: B<|im_end|>", "stop"


@pytest.fixture
def setup(roots, monkeypatch):
    b = FakeBench(name="fakebench", kind="letter", task="fake",
                  tasks={"task_train": [item(10 + i) for i in range(4)], "task_val": [item(20)]})
    monkeypatch.setitem(benches.BENCHES, "fakebench", b)
    return b


def run(spec, n, part="task_train"):  # noqa: ANN001, ANN201
    return run_loaded(spec, receiver_arm(MODEL), Loaded(model=MODEL, tok=TOK, generator=Scripted(script)),
                      models={MODEL.name: MODEL}, n=n, items=part, shard=None, n_shards=1, speed=SpeedConfig(),
                      filter_tok=None)


def test_load_traces(setup):
    run(TRACES, 3)
    rows = load_traces(TRACES, MODEL, "task_train", n=3)
    assert [r.id for r in rows] == ["it10", "it12"]                     # it11 looped: dropped
    assert all(r.gen_ids for r in rows)
    with pytest.raises(FileNotFoundError, match="traces missing"):
        load_traces(TRACES, MODEL, "task_train", n=4)
    with pytest.raises(ValueError, match="split has"):
        load_traces(TRACES, MODEL, "task_train", n=9)
    with pytest.raises(ValueError, match="not a traces eval"):
        load_traces(GEN, MODEL, "task_train", n=1)


def test_load_target_rows_merges_retry(setup):
    run(GEN, 4)
    rows = load_target_rows(GEN, MODEL, "task_train", n=4)
    assert [r.id for r in rows] == ["it10", "it11", "it12", "it13"]
    assert rows[2].pass_ == "retry" and rows[1].looped and rows[2].gen_ids is not None


def test_traces_refuse_remote_backend(setup):
    ep = OpenRouterEndpoint(name="ep", model=MODEL.name, slug="x", provider="p", quantization="fp8", reasoning={},
                            rpm=1, workers=1)
    arm = ArmId(kind="native", label="native:receiver", model=MODEL.name,
                backend=BackendId(kind="openrouter", endpoint=ep))
    bench: BenchBase = setup
    ctx = RowContext(spec=TRACES, arm=arm, bench=bench, fmt=for_spec(MODEL), tok=TOK, keep_ids=True)
    with pytest.raises(ValueError, match="locally"):
        run_traces(ctx, [], Scripted(script), stop_ids=frozenset({2}), have={}, sink=lambda r: None)
