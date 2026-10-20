"""Trace / target readers: the rows of the first n task items in item order (filters are the consumer's), a missing
row an error, generate targets merged with their retry."""

from __future__ import annotations

import pytest
from h_evals_util import RULES, ChatTok, FakeBench, Scripted, item, make_spec

from kvt.config.schema import SpeedConfig
from kvt.evals import benches
from kvt.evals.run import Loaded, run_loaded
from kvt.evals.traces import load_target_rows, load_traces, receiver_arm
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
    b = FakeBench(name="fakebench", task="fake",
                  tasks={"task_train": [item(10 + i) for i in range(4)], "task_val": [item(20)]})
    monkeypatch.setitem(benches.BENCHES, "fakebench", b)
    return b


def run(spec, n, part="task_train"):  # noqa: ANN001, ANN201
    return run_loaded(spec, receiver_arm(MODEL), Loaded(model=MODEL, tok=TOK, generator=Scripted(script)),
                      models={MODEL.name: MODEL}, n=n, items=part, shard=None, n_shards=1, speed=SpeedConfig(),
                      rules=RULES, filter_tok=None)


def test_load_traces(setup):
    run(TRACES, 3)
    rows = load_traces(TRACES, MODEL, "task_train", n=3, rules=RULES)
    assert [r.id for r in rows] == ["it10", "it11", "it12"] and rows[1].looped
    assert all(r.gen_ids for r in rows)
    with pytest.raises(FileNotFoundError, match="rows missing"):
        load_traces(TRACES, MODEL, "task_train", n=4, rules=RULES)
    with pytest.raises(ValueError, match="split has"):
        load_traces(TRACES, MODEL, "task_train", n=9, rules=RULES)
    with pytest.raises(ValueError, match="not a traces eval"):
        load_traces(GEN, MODEL, "task_train", n=1, rules=RULES)


def test_load_target_rows_merges_retry(setup):
    run(GEN, 4)
    rows = load_target_rows(GEN, MODEL, "task_train", n=4, rules=RULES)
    assert [r.id for r in rows] == ["it10", "it11", "it12", "it13"]
    assert rows[2].pass_ == "retry" and rows[1].looped and rows[2].gen_ids is not None
