"""Task-trace examples equal the old ``task_stage2.build_trace_items`` on real ZebraLogic task items (golden from
~/kvt_ref; synthetic traces rows, ``gen_ids`` = the re-tokenised text): prefix / continuation split, the supervised
trace rows, thinking-off stop stripping, and the looped / empty / out-of-budget / missing accounting."""

from __future__ import annotations

from dataclasses import replace

import pytest
from g_data_util import golden

from kvt.config.load import load_evals, load_model
from kvt.config.schema import ContinuationConfig, TraceData
from kvt.data.examples import TraceExample, trace_examples
from kvt.evals.base import ResultRow
from kvt.evals.traces import task_items
from kvt.train.batching import supervised_rows

GOLD = golden("traces")
T = golden("inputs")["params"]["trace_tokens"]


def row(item_id: str, rec: dict, tok) -> ResultRow:  # noqa: ANN001
    ids = tuple(tok.encode(rec["text"], add_special_tokens=False))
    return ResultRow(id=item_id, doc="d", arm="native:receiver", pass_="first", pred=None, gold=None, correct=None,
                     score=None, finish="stop" if rec["finished"] else "length", looped=rec["looped"],
                     think_closed=False, think_tokens=0, gen_tokens=len(ids), prompt_tokens=0, context_tokens=0,
                     max_new=1088, text=rec["text"], gen_ids=ids, option_nll=None, option_mass=None,
                     sampler="continuous-v1")


@pytest.mark.parametrize("mode", ["think", "nothink"])
def test_traces_equal_old(task_hot, qwen_tok, mode) -> None:
    spec = load_evals().evals["zebralogic_traces"]
    if mode == "nothink":
        spec = replace(spec, thinking=False)
    items = task_items(spec, "task_train", len(GOLD["items"]))
    assert [it.id for it in items] == GOLD["items"]
    rows = [row(i, r, qwen_tok) for i, r in GOLD["rows"].items()]
    data = TraceData(task="zebralogic", traces_eval=spec.id, n_train=len(items), n_heldout=2, context_len=32768,
                     trace_tokens=T)
    cont = ContinuationConfig(source="stored", heldout_source="same", mode="natural", length=T)
    receiver = load_model("qwen3-8b")
    built = trace_examples(data, cont, spec, items, items, rows, rows, receiver, qwen_tok, train_key="a" * 16,
                           val_key="b" * 16)
    g = GOLD[mode]
    got = [{"id": e.id, "doc": e.group, "ids": [*e.prefix, *e.cont], "split": len(e.prefix),
            "q_len": len(e.cont) - (e.loss_rows[1] - e.loss_rows[0]), "t_len": e.loss_rows[1] - e.loss_rows[0],
            "rows": list(e.loss_rows)} for e in built.data.train]
    assert got == g["examples"]
    rep = built.report["train"]
    assert rep["dropped"] == g["info"]["missing_trace"] and rep["looped"] == g["info"]["looped"]
    assert rep["empty"] == g["info"]["empty"] and rep["out_of_budget"] == g["info"]["out_of_budget"]
    assert all(isinstance(e, TraceExample) and e.thinking is (mode == "think") for e in built.data.train)
    assert supervised_rows(built.data.train[0]) == tuple(g["examples"][0]["rows"])     # D's batching reads them
    assert built.data.inputs_key == '{"train":"' + "a" * 16 + '","val":"' + "b" * 16 + '"}'


def test_trace_refusals(task_hot, qwen_tok) -> None:
    spec = load_evals().evals["zebralogic_traces"]
    items = task_items(spec, "task_train", 3)
    rows = [row(it.id, {"text": "x y z", "finished": True, "looped": False}, qwen_tok) for it in items]
    data = TraceData(task="zebralogic", traces_eval=spec.id, n_train=3, n_heldout=1, context_len=32768,
                     trace_tokens=T)
    cont = ContinuationConfig(source="stored", heldout_source="same", mode="natural", length=T)
    recv = load_model("qwen3-8b")
    kw = {"train_key": "a", "val_key": "b"}
    with pytest.raises(ValueError, match="trace_tokens"):
        trace_examples(data, replace(cont, length=T + 1), spec, items, items, rows, rows, recv, qwen_tok, **kw)
    with pytest.raises(ValueError, match="names traces eval"):
        trace_examples(replace(data, traces_eval="other"), cont, spec, items, items, rows, rows, recv, qwen_tok, **kw)
    with pytest.raises(ValueError, match="gen_ids"):
        bad = [replace(r, gen_ids=None) for r in rows]
        trace_examples(data, cont, spec, items, items, bad, bad, recv, qwen_tok, **kw)
    with pytest.raises(ValueError, match="context_len"):
        trace_examples(replace(data, context_len=100), cont, spec, items, items, rows, rows, recv, qwen_tok, **kw)
    with pytest.raises(ValueError, match="items <"):
        trace_examples(replace(data, n_train=9), cont, spec, items, items, rows, rows, recv, qwen_tok, **kw)
