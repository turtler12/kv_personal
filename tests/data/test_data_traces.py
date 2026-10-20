"""Task-trace examples equal the old ``task_stage2.build_trace_items`` on real ZebraLogic task items (golden from
~/kvt_ref; synthetic traces rows, ``gen_ids`` = the re-tokenised text; the eval prompts are the golden's own ids):
prefix / continuation split, thinking-off stop stripping, the looped / empty / out-of-budget / missing accounting, and
the supervised rows pinned to the old ``TraceItem.rows`` = ``(q_len - 1, q_len - 1 + t_len)`` (DECISIONS #39: the last
prompt row predicts trace[0], the row after the last kept trace token is not supervised)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
from g_data_util import RULES, golden

from kvt.config.load import load_model
from kvt.config.schema import ContinuationConfig, TraceData
from kvt.data.examples import trace_examples
from kvt.data.kinds import stage2_inputs
from kvt.evals.base import BenchItem, ResultRow
from kvt.models.chat import for_spec, prompt_ids

GOLD = golden("traces")
T = golden("inputs")["params"]["trace_tokens"]
CONT = ContinuationConfig(source="stored", mode="natural", length=T, supervise="both", window="turn_prefix",
                          supervise_question=False, on_unclosed="drop")
ITEMS = [BenchItem(id=i, doc=i.split("#")[0], context="", question="", options=(), gold="") for i in GOLD["items"]]
RECEIVER = load_model("qwen3-8b")


@dataclass(frozen=True)
class Prompt:      # the fields trace_examples reads of kvt.evals.protocol.Prompt
    ids: tuple[int, ...]
    context_len: int
    thinking: bool


def row(item_id: str, rec: dict, tok) -> ResultRow:  # noqa: ANN001
    ids = tuple(tok.encode(rec["text"], add_special_tokens=False))
    return ResultRow(id=item_id, doc="d", arm="native:receiver", pass_="first", pred=None, gold=None, correct=None,
                     score=None, finish="stop" if rec["finished"] else "length", looped=rec["looped"],
                     think_closed=False, think_tokens=0, gen_tokens=len(ids), prompt_tokens=0, context_tokens=0,
                     max_new=1088, text=rec["text"], gen_ids=ids, option_nll=None, option_mass=None,
                     sampler="continuous-v1")


def run(prompt, items, rows, tok, *, n_train=None, context_len=32768, cont=CONT, rules=RULES.traces):  # noqa: ANN001, ANN201
    data = TraceData(task="zebralogic", traces_eval="zebralogic_traces", n_train=n_train or len(items), n_heldout=1,
                     context_len=context_len, trace_tokens=T)
    return trace_examples(data, cont, rules, prompt, items, items, rows, rows, RECEIVER, tok, train_key="a" * 16,
                          val_key="b" * 16)


@pytest.mark.parametrize("mode", ["think", "nothink"])
def test_traces_equal_old(qwen_tok, mode) -> None:
    g = GOLD[mode]
    prompts = {x["id"]: Prompt(tuple(x["ids"][: x["split"] + x["q_len"]]), x["split"], mode == "think")
               for x in g["examples"]}
    built = run(lambda it: prompts.get(it.id, Prompt((0,), 0, mode == "think")), ITEMS,
                [row(i, r, qwen_tok) for i, r in GOLD["rows"].items()], qwen_tok)
    got = []
    for e in built.train:
        sup = [j for j, b in enumerate(e.mask) if b]
        got.append({"id": e.id, "doc": e.group, "ids": [*e.prefix, *e.cont], "split": len(e.prefix),
                    "q_len": len(e.cont) - len(sup), "t_len": len(sup), "rows": [sup[0], sup[-1] + 1]})
        assert sup == list(range(sup[0], sup[-1] + 1)) and e.thinking is (mode == "think")
    assert got == g["examples"]
    rep = built.notes["train"]
    assert rep.get("dropped_missing", []) == g["info"]["missing_trace"]
    assert rep.get("dropped_looped", []) == g["info"]["looped"] and rep.get("dropped_empty", []) == g["info"]["empty"]
    assert rep["out_of_budget"] == g["info"]["out_of_budget"]
    assert stage2_inputs(built) == {"train": "a" * 16, "val": "b" * 16}


def test_trace_rules_and_refusals(qwen_tok) -> None:
    ids, split = prompt_ids(for_spec(RECEIVER), qwen_tok, first="Some context.\n\n", rest="Which one?", thinking=True)
    prompt = lambda it: Prompt(tuple(ids), split, True)  # noqa: E731
    items = ITEMS[:3]
    rows = [row(it.id, {"text": "x y z", "finished": i != 1, "looped": False}, qwen_tok) for i, it in enumerate(items)]
    strict = replace(RULES.traces, keep_out_of_budget=False)
    assert run(prompt, items, rows, qwen_tok, rules=strict).notes["train"]["dropped_out_of_budget"] == [items[1].id]
    q = run(prompt, items, rows, qwen_tok, cont=replace(CONT, supervise_question=True)).train[0]
    n_q = len(qwen_tok.encode("Which one?", add_special_tokens=False))
    tail = len(ids) - split - n_q
    want = list(range(n_q - 1)) + list(range(n_q + tail - 1, n_q + tail - 1 + 3))   # question[1:] + the 3 trace rows
    assert [j for j, b in enumerate(q.mask) if b] == want
    with pytest.raises(ValueError, match="gen_ids"):
        run(prompt, items, [replace(r, gen_ids=None) for r in rows], qwen_tok)
    with pytest.raises(ValueError, match="context_len"):
        run(prompt, items, rows, qwen_tok, context_len=10)
    with pytest.raises(ValueError, match="items <"):
        run(prompt, items, rows, qwen_tok, n_train=9)
