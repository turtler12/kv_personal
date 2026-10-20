"""Corpus examples (old ``distill`` document layout: last ``length`` tokens supervised, ``prefix_mix`` cuts, the
``cross_doc`` null-map pairing), stage-1 exclusion by doc id, Stage2Data hashing, and the hf source (spec parsing;
its key order equals a pool's with the same key parameters)."""

from __future__ import annotations

import pytest
from g_data_util import write_pin

from kvt.config.load import load_model
from kvt.config.schema import ContinuationConfig, CorpusData, DocSetConfig
from kvt.data.base import Doc, DocSet, Example
from kvt.data.corpora import corpus_docs
from kvt.data.examples import CrossDocExample, TraceExample, corpus_examples, stage2_data
from kvt.data.sources import HF_NAMESPACE, HfSource, HfSpec, PoolSource
from kvt.train.batching import source_prefix
from tests.fakes.fake_adapter import FakeTokenizer

TOK = FakeTokenizer(300)


def cdata(**kw) -> CorpusData:
    base = {"source": "pool", "name": "toy", "families": {}, "n_train": 3, "n_heldout": 2, "context_len": 12,
            "doc_overlap": "allow", "prefix_mix": (), "pair_shuffle": "none"}
    return CorpusData(**{**base, **kw})


CONT = ContinuationConfig(source="document", heldout_source="same", mode="fixed", length=4)


def docs(n: int, start: int = 0, length: int = 12) -> list[Doc]:
    return [Doc(id=f"d{start + i}", ids=tuple(range(100 * (start + i), 100 * (start + i) + length)), family=None)
            for i in range(n)]


def test_corpus_layout() -> None:
    tr, he = docs(3), docs(2, 3)
    b = corpus_examples(cdata(), CONT, tr, he)
    e = b.data.train[0]
    assert e.prefix == tr[0].ids[:8] and e.cont == tr[0].ids[8:] and e.thinking is None and e.group == "d0"
    assert [x.id for x in b.data.heldout] == ["d3", "d4"]
    mix = corpus_examples(cdata(prefix_mix=(3, 6)), CONT, tr, he)
    assert [len(x.prefix) for x in mix.data.train] == [3, 6, 3] and [len(x.prefix) for x in mix.data.heldout] == [3, 6]
    assert mix.data.train[1].cont == tr[1].ids[6:10]
    shuf = corpus_examples(cdata(pair_shuffle="cross_doc"), CONT, tr, he)
    x = shuf.data.train[2]
    assert isinstance(x, CrossDocExample) and x.source_prefix == tr[0].ids[:8]       # partner (i + 1) mod n
    assert shuf.data.heldout[0].source_prefix == he[1].ids[:8]                        # within its own block
    assert source_prefix(x) == tr[0].ids[:8]                                          # D's batching reads it
    with pytest.raises(ValueError, match="partner doc is shorter"):
        corpus_examples(cdata(pair_shuffle="cross_doc", prefix_mix=(3, 6)), CONT, tr, he)
    with pytest.raises(ValueError, match="document"):
        corpus_examples(cdata(), ContinuationConfig(source="stored", heldout_source="same", mode="fixed", length=4),
                        tr, he)
    with pytest.raises(ValueError, match="n_train"):
        corpus_examples(cdata(), CONT, tr[:2], he)
    assert b.data.inputs_key == mix.data.inputs_key and b.data.sha != mix.data.sha   # same docs, other examples


def test_stage2_sha_covers_every_field() -> None:
    a = Example(id="x", prefix=(1, 2), cont=(3, 4, 5), thinking=True, group="g")
    t1 = TraceExample(id="x", prefix=(1, 2), cont=(3, 4, 5), thinking=True, group="g", loss_rows=(0, 3))
    t2 = TraceExample(id="x", prefix=(1, 2), cont=(3, 4, 5), thinking=True, group="g", loss_rows=(1, 3))
    shas = {stage2_data("traces", [e], [a], "k").sha for e in (a, t1, t2)}
    assert len(shas) == 3
    with pytest.raises(ValueError, match="held-out"):
        stage2_data("traces", [a], [], "k")


def test_corpus_exclude_stage1_ids(roots) -> None:
    rows = [{"id": f"r{i}", "family": "a", "text": f"doc {i} " + "y" * 20} for i in range(12)]
    write_pin(roots, "toy", rows, selection={"namespace": "n", "dataset_name": "toy", "split": "train"})
    s1 = PoolSource().select(DocSetConfig(source="pool", name="toy", families={}, n_train=2, n_select=1,
                                          context_len=12, stride=1, scan_limit=100, token_cap=0), TOK, ())
    q = load_model("qwen3-1.7b"), load_model("qwen3-8b")
    tr, he = corpus_docs(cdata(doc_overlap="exclude"), *q, TOK, s1)
    used = {d.id for d in (*s1.train, *s1.select)}
    assert not used & {d.id for d in (*tr, *he)}
    tr2, he2 = corpus_docs(cdata(doc_overlap="allow"), *q, TOK, s1)
    assert [d.id for d in he2] == [d.id for d in s1.train]          # allow: the first docs in key order
    assert isinstance(s1, DocSet)


def test_hf_source(roots) -> None:
    spec = HfSpec.parse("org/ds/cfg@0123456789abcdef:train:body:uid")
    assert (spec.dataset, spec.config, spec.split, spec.text_field, spec.id_field) == ("org/ds", "cfg", "train",
                                                                                         "body", "uid")
    assert spec.dataset_name == "org/ds/cfg" and HfSpec.parse("org/ds@0123456789abcd:train:text").id_field is None
    for bad in ("org@0123456789abcd:train:text", "org/ds@abc:train:text", "org/ds@0123456789abcd:train"):
        with pytest.raises(ValueError):
            HfSpec.parse(bad)
    recs = [{"uid": f"u{i}", "body": f"text {i} " + "z" * (i % 9 + 6)} for i in range(25)] + [{"uid": "e", "body": 3}]
    src = HfSource(loader=lambda s: iter(recs))
    cfg = DocSetConfig(source="hf", name="org/ds/cfg@0123456789abcdef:train:body:uid", families={}, n_train=4,
                       n_select=2, context_len=10, stride=1, scan_limit=20, token_cap=0)
    got = src.select(cfg, TOK, ())
    # the same rows as a pool with the hf key parameters select identically
    write_pin(roots, "twin", [{"id": r["uid"], "family": None, "text": r["body"]} for r in recs[:20]],
              selection={"namespace": HF_NAMESPACE, "dataset_name": "org/ds/cfg", "split": "train"})
    twin = PoolSource().select(DocSetConfig(source="pool", name="twin", families={}, n_train=4, n_select=2,
                                            context_len=10, stride=1, scan_limit=20, token_cap=0), TOK, ())
    assert [d.ids for d in got.train] == [d.ids for d in twin.train] and got.sha == twin.sha
    with pytest.raises(ValueError, match="scan window"):
        src.corpus(cdata(source="hf"), TOK, (), frozenset())
