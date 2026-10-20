"""Pool doc sets: canonical key order, own-tokenizer eligibility, seq_prefix truncation and the corpus split equal the
old ``calibration.select_calibration_tokens`` / ``disjoint_docs`` by token id (synthetic generic-mix fixture, golden
from ~/kvt_ref); family quotas, scan window, exclusion, the token cache and the pin checks."""

from __future__ import annotations

import json

import pytest
from g_data_util import POOL_PROV, RULES, SELECTION, CountingTok, golden, tokenizer, write_pin

from kvt.config.load import load_model
from kvt.config.schema import CorpusData, DocSetConfig
from kvt.data.corpora import corpus_docs, stage1_docs
from kvt.data.sources import PoolSource, rank, selection_key
from kvt.models.base import StartTokenError
from kvt.models.chat import for_spec
from tests.fakes.fake_adapter import FakeTokenizer

INPUTS = golden("inputs")
P = INPUTS["params"]
PAIRS = {"qwen3": ("qwen3-1.7b", "qwen3-8b"), "mistral3": ("ministral-3b", "mistral-128b")}


def docset(**kw) -> DocSetConfig:
    base = {"source": "pool", "name": "generic-mix-v1", "families": {}, "n_train": P["pool_train"],
            "n_select": P["pool_select"], "context_len": P["pool_l"], "stride": 1, "scan_limit": 1000, "token_cap": 0}
    return DocSetConfig(**{**base, **kw})


def corpus(**kw) -> CorpusData:
    base = {"source": "pool", "name": "generic-mix-v1", "families": {}, "n_train": P["corpus_train"],
            "n_heldout": P["corpus_held"], "context_len": P["corpus_l"], "scan_limit": 1000, "doc_overlap": "allow",
            "prefix_mix": (),
            "pair_shuffle": "none"}
    return CorpusData(**{**base, **kw})


@pytest.fixture
def pool(roots):
    write_pin(roots, "generic-mix-v1", INPUTS["pool"], provenance=POOL_PROV)
    return roots


@pytest.mark.parametrize("rec", golden("pool"), ids=lambda r: r["tokenizer"])
def test_pool_selection_equals_old(pool, rec) -> None:
    src_name, recv_name = PAIRS[rec["tokenizer"]]
    tok = tokenizer(src_name)
    src, recv = load_model(src_name), load_model(recv_name)
    ds = stage1_docs(docset(), src, recv, tok, RULES.docs)
    assert [list(d.ids) for d in ds.train] == rec["train"]
    assert [list(d.ids) for d in ds.select] == rec["select"]
    assert ds.spec == "pool:generic-mix-v1" and len(ds.sha) == 16
    tr, held = corpus_docs(corpus(), src, recv, tok, ds, RULES.docs)
    assert [list(d.ids) for d in tr] == rec["corpus_train"]
    assert [list(d.ids) for d in held] == rec["corpus_heldout"]
    # a second selection reads the token cache: only the selected docs are encoded again
    counting = CountingTok(tok)
    again = stage1_docs(docset(), src, recv, counting, RULES.docs)  # type: ignore[arg-type]
    assert again == ds and counting.calls == P["pool_train"] + P["pool_select"]


# ------------------------------------------------------------------------------------------------- rules (fake tok)
TOK = FakeTokenizer(300)
SRC = PoolSource(RULES.docs, for_spec(load_model("qwen3-8b")))


def rows(n: int = 30) -> list[dict]:
    fams = ("a", "b", "c")
    return [{"id": f"r{i}", "family": fams[i % 3], "text": f" doc {i} " + "x" * (5 + (i * 7) % 20) + " "}
            for i in range(n)]


def ranked_ids(rs: list[dict], min_len: int, fams: set[str] | None = None) -> list[str]:
    from kvt.data.sources import Record

    recs = [Record(row=i, id=r["id"], text=r["text"].strip(), family=r["family"],
                   key=selection_key(**SELECTION, row=i, example_id=r["id"], text=r["text"].strip()))
            for i, r in enumerate(rs)]
    return [r.id for r in rank(recs) if len(r.text) >= min_len and (fams is None or r.family in fams)]


def test_split_rules(roots) -> None:
    rs = rows()
    write_pin(roots, "toy", rs, provenance=POOL_PROV)
    order = ranked_ids(rs, 12)
    ds = SRC.select(docset(name="toy", n_train=5, n_select=3, context_len=12), TOK, ())
    assert [d.id for d in ds.train] == order[:5] and [d.id for d in ds.select] == order[5:8]
    assert all(len(d.ids) == 12 for d in (*ds.train, *ds.select))
    # quotas: only listed families; select = the next eligible docs after the last train doc
    q = SRC.select(docset(name="toy", families={"a": 2, "b": 1}, n_train=3, n_select=2, context_len=12),
                            TOK, ())
    ab = ranked_ids(rs, 12, {"a", "b"})
    want, left = [], {"a": 2, "b": 1}
    fam = {r["id"]: r["family"] for r in rs}
    for i in ab:
        if left[fam[i]]:
            left[fam[i]] -= 1
            want.append(i)
        if len(want) == 3:
            break
    assert [d.id for d in q.train] == want
    assert [d.id for d in q.select] == ab[ab.index(want[-1]) + 1:][:2]
    # scan window: only rows < scan_limit are candidates
    s = SRC.select(docset(name="toy", n_train=2, n_select=1, context_len=12, scan_limit=9), TOK, ())
    assert {int(d.id[1:]) for d in (*s.train, *s.select)} <= set(range(9))
    # corpus: held-out first, then train, excluded ids skipped
    tr, he = SRC.corpus(corpus(name="toy", n_train=3, n_heldout=2, context_len=12), TOK, (),
                                 frozenset(order[:2]))
    assert [d.id for d in he] == order[2:4] and [d.id for d in tr] == order[4:7]


def test_seq_prefix_and_refusals(roots) -> None:
    rs = rows()
    write_pin(roots, "toy", rs, provenance=POOL_PROV)
    order = ranked_ids(rs, 12)   # eligibility is on the content: a prefix never changes which docs are used
    ds = SRC.select(docset(name="toy", n_train=2, n_select=1, context_len=12), TOK, (1,))
    assert [d.id for d in ds.train] == order[:2]
    assert all(d.ids[0] == 1 and len(d.ids) == 12 for d in ds.train)
    with pytest.raises(StartTokenError):          # every content opens with "d": the prefix would appear twice
        SRC.select(docset(name="toy", n_train=2, n_select=1, context_len=12), TOK, tuple(TOK.encode("d")))
    with pytest.raises(ValueError, match="only .* eligible"):
        SRC.select(docset(name="toy", n_train=20, n_select=10, context_len=12), TOK, ())
    with pytest.raises(ValueError, match="no family"):
        SRC.select(docset(name="toy", families={"zz": 2}, n_train=2, n_select=1, context_len=12), TOK, ())
    with pytest.raises(ValueError, match="scan_limit"):
        SRC.select(docset(name="toy", scan_limit=0), TOK, ())


def test_pin_checks(roots) -> None:
    write_pin(roots, "toy", rows(), provenance=None)
    with pytest.raises(ValueError, match="provenance"):
        SRC.select(docset(name="toy"), TOK, ())
    write_pin(roots, "toy", rows(), provenance={})
    with pytest.raises(ValueError, match="selection"):
        SRC.select(docset(name="toy"), TOK, ())
    write_pin(roots, "toy", rows(), provenance={"selection": {**SELECTION, "namespace": "other"}})
    with pytest.raises(ValueError, match="namespace"):
        SRC.select(docset(name="toy"), TOK, ())
    root = write_pin(roots, "toy", rows(), provenance=POOL_PROV)
    (root / "toy.jsonl").write_bytes((root / "toy.jsonl").read_bytes() + b"\n{}")
    with pytest.raises(ValueError, match="sha256"):
        SRC.select(docset(name="toy"), TOK, ())
    write_pin(roots, "dup", [{"id": "x", "family": "a", "text": "t1"}, {"id": "x", "family": "a", "text": "t2"}],
              provenance=POOL_PROV)
    with pytest.raises(ValueError, match="duplicate"):
        SRC.select(docset(name="dup"), TOK, ())


def test_pair_prefix_must_match(pool) -> None:
    with pytest.raises(ValueError, match="seq_prefix"):
        stage1_docs(docset(), load_model("ministral-3b"), load_model("qwen3-8b"), TOK, RULES.docs)


def test_tokcache_file(roots) -> None:
    from kvt.data.tokcache import TokCache

    c = TokCache("pool:toy@abc", TOK)
    c.put(0, "ab", 2)
    c.put(1, "abc", 3)
    c.flush()
    data = json.loads(c.path.read_text())
    assert data["pin"] == "pool:toy@abc" and len(data["counts"]) == 2
    c2 = TokCache("pool:toy@abc", TOK)
    assert c2.get(1, "abc") == 3 and c2.get(1, "abd") is None    # keyed by row AND text
