"""Every stage-2 builder sets ``Example.head`` to the head the mapped evals serve natively (``head_ids``); the
examples cache keeps every Example field."""

from __future__ import annotations

import io
from dataclasses import MISSING, fields

import numpy as np
import pytest
from g_data_util import RULES, tokenizer

from kvt.config.load import load_evals, load_model
from kvt.config.schema import ContinuationConfig, CorpusData, TraceData
from kvt.data.base import Doc, Example
from kvt.data.examples import corpus_examples, stage2_data, trace_examples
from kvt.evals.base import BenchItem, ResultRow
from kvt.evals.protocol import Prompt, head_ids
from kvt.fit import _examples_npz, _read_examples
from kvt.models.chat import encode, for_spec, prompt_ids


def test_examples_cache_round_trips_every_field() -> None:
    every = [Example(id="a", prefix=(1, 2, 3), cont=(4, 5), thinking=True, group="g", loss_rows=(False, True),
                     source_prefix=(7, 8, 9), head=2),
             Example(id="b", prefix=(1, 2), cont=(3,), thinking=None, group="h"),
             Example(id="c", prefix=(5,), cont=(6, 7), thinking=False, group="g", head=1)]
    for f in fields(Example):           # a new field must get a non-default value above, so a dropped one fails
        if f.default is not MISSING:
            assert any(getattr(e, f.name) != f.default for e in every), f.name
    data = stage2_data("traces", every[:2], every[2:], {"train": "k"}, {"note": [1]})
    back = _read_examples(np.load(io.BytesIO(_examples_npz(data))))
    assert (back.kind, back.inputs_key, back.sha, back.notes) == (data.kind, data.inputs_key, data.sha, data.notes)
    for a, b in zip((*data.train, *data.heldout), (*back.train, *back.heldout), strict=True):
        for f in fields(Example):
            assert getattr(a, f.name) == getattr(b, f.name), (a.id, f.name)


def _trace_row(item_id: str, ids: tuple[int, ...]) -> ResultRow:
    return ResultRow(id=item_id, doc="d", arm="native:receiver", pass_="first", pred=None, gold=None, correct=None,
                     score=None, finish="stop", looped=False, think_closed=False, think_tokens=0, gen_tokens=len(ids),
                     prompt_tokens=0, context_tokens=0, max_new=64, text="", gen_ids=ids, option_nll=None,
                     option_mass=None, sampler="continuous-v1")


@pytest.mark.parametrize("model", ["qwen3-8b", "gemma-4-31b"])
def test_trace_examples_carry_the_eval_head(model: str) -> None:
    receiver, tok = load_model(model), tokenizer(model)
    spec = load_evals().evals["quality_chat@off"]
    ids, split = prompt_ids(for_spec(receiver), tok, first="Some context.\n\n", rest="Which one?", thinking=False)
    head = head_ids(spec, receiver, tok, False)
    items = [BenchItem(id=f"t{i}", doc=f"d{i}", context="", question="", options=(), gold="") for i in range(3)]
    rows = [_trace_row(it.id, tuple(encode(tok, " x y z"))) for it in items]
    merged = (*head[:-1], 5, *ids[len(head):])                  # a prefix that does not open with the head
    prompts = {"t0": Prompt(tuple(ids), split, ()), "t1": Prompt(tuple(ids), split, ()),
               "t2": Prompt(merged, split, ())}
    cont = ContinuationConfig(source="stored", mode="natural", length=16, supervise="both", window="turn_prefix",
                              supervise_question=False, on_unclosed="drop")
    data = TraceData(task="zebralogic", traces_eval="zebralogic_traces", n_train=3, n_heldout=1, context_len=4096,
                     trace_tokens=16)
    built = trace_examples(data, cont, RULES.traces, lambda it: prompts[it.id], items, items, rows, rows, receiver, tok,
                           train_key="a" * 16, val_key="b" * 16)
    assert [e.id for e in built.train] == ["t0", "t1"] and built.notes["train"]["dropped_head_merge"] == ["t2"]
    for e in (*built.train, *built.heldout):
        assert e.head == len(head) > 0 and e.prefix[:e.head] == head


@pytest.mark.parametrize("model", ["qwen3-8b", "gemma-4-31b"])
def test_corpus_examples_carry_the_eval_head(model: str) -> None:
    receiver, tok = load_model(model), tokenizer(model)
    head = head_ids(load_evals().evals["arc@off"], receiver, tok, False)
    assert head == tuple(tok.convert_tokens_to_ids(t) for t in receiver.seq_prefix)
    docs = [Doc(id=f"d{i}", ids=(*head, *range(100 + 20 * i, 112 + 20 * i)), family=None) for i in range(5)]
    cdata = CorpusData(source="pool", name="toy", families={}, n_train=3, n_heldout=2, context_len=12 + len(head),
                       scan_limit=100, doc_overlap="allow", prefix_mix=(), pair_shuffle="none")
    cont = ContinuationConfig(source="document", mode="fixed", length=4, supervise="both", window="turn_prefix",
                              supervise_question=False, on_unclosed="drop")
    built = corpus_examples(cdata, cont, docs[:3], docs[3:], receiver, tok)
    for e in (*built.train, *built.heldout):
        assert e.head == len(head) and e.prefix[:e.head] == head
    if head:
        bad = [Doc(id="x", ids=(*range(100, 100 + len(head) + 12),), family=None), *docs[1:3]]
        got = corpus_examples(cdata, cont, bad, docs[3:], receiver, tok)
        assert [e.id for e in got.train] == ["d1", "d2"] and got.notes["dropped_head_merge"] == ["x"]
