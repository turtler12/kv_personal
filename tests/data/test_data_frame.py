"""Chat-framed stage-1 docs (``DocSetConfig.frame = "user_turn"``): every train and select doc = the receiver's
thinking-off user-turn head ids + the raw doc's content ids, exactly ``context_len`` tokens, the same docs as ``raw``;
``raw`` (the default) is byte-identical to the old docs and keys; refused when the pair's tokenizers or heads differ."""

from __future__ import annotations

import pytest
from g_data_util import POOL_PROV, RULES, tokenizer, write_pin

from kvt.config.keys import canonical_json, plain
from kvt.config.load import load_model
from kvt.config.schema import ConfigError, DocSetConfig
from kvt.data.corpora import check_frame, stage1_docs
from kvt.data.sources import HfSource, PoolSource
from kvt.models.chat import encode, for_spec
from tests.fakes.fake_adapter import N_FAKE_SPECIAL, FakeTokenizer

SRC_SPEC, RCV_SPEC = load_model("gemma-4-e2b"), load_model("gemma-4-31b")
HEAD = "<bos><|turn>user\n"                       # the gemma4 thinking-off user-turn head (start token <bos>)


class FrameTok(FakeTokenizer):
    """FakeTokenizer whose ``<bos>`` is the single special id 1 (Gemma's start token; everything else char-level), with
    the vocabulary surface :func:`kvt.models.registry.tokenizer_fingerprint` reads."""

    special = ("<pad>", "<bos>", "<eos>", "<unk>")
    added_tokens_decoder: dict = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for i, piece in enumerate(text.split("<bos>")):
            out += [1] * (i > 0) + super().encode(piece, add_special_tokens)
        return out

    def get_vocab(self) -> dict[str, int]:
        return {**{t: i for i, t in enumerate(self.special)},
                **{f"c{i}": i for i in range(N_FAKE_SPECIAL, self.vocab_size)}}


TOK = FrameTok(300)


def docset(**kw) -> DocSetConfig:
    base = {"source": "pool", "name": "toy", "families": {}, "n_train": 4, "n_select": 3, "context_len": 24,
            "stride": 1, "scan_limit": 1000, "token_cap": 0}
    return DocSetConfig(**{**base, **kw})


def rows(n: int = 30) -> list[dict]:
    return [{"id": f"r{i}", "family": "abc"[i % 3], "text": f" doc {i} " + "xyz" * (8 + (i * 7) % 20) + " "}
            for i in range(n)]


@pytest.fixture
def toy(roots):
    write_pin(roots, "toy", rows(), provenance=POOL_PROV)
    return roots


def test_default_is_raw_and_key_neutral() -> None:
    cfg = docset()
    assert cfg.frame == "raw" and "frame" not in plain(cfg)
    assert canonical_json(cfg) == ('{"context_len":24,"families":{},"n_select":3,"n_train":4,"name":"toy",'
                                   '"scan_limit":1000,"source":"pool","stride":1,"token_cap":0}')
    framed = plain(docset(frame="user_turn"))
    assert framed == {**plain(cfg), "frame": "user_turn"}            # hashed only when set
    with pytest.raises(ConfigError, match="frame"):
        docset(source="task", name="deveval", scan_limit=0, token_cap=100, frame="user_turn")
    with pytest.raises(ConfigError):
        docset(frame="system")


def test_raw_docs_unchanged(toy) -> None:
    """``raw`` = seq_prefix + content[:L - 1], exactly the old construction (the golden pool tests pin the ids)."""
    ds = stage1_docs(docset(), SRC_SPEC, RCV_SPEC, TOK, RULES.docs)
    texts = {r["id"]: r["text"].strip() for r in rows()}
    for d in (*ds.train, *ds.select):
        assert d.ids == (1, *TOK.encode(texts[d.id])[:23])
    assert ds == stage1_docs(docset(), SRC_SPEC, RCV_SPEC, TOK, RULES.docs, source_tok=FrameTok(301))  # raw: unused


def test_user_turn_docs(toy) -> None:
    raw = stage1_docs(docset(), SRC_SPEC, RCV_SPEC, TOK, RULES.docs)
    ds = stage1_docs(docset(frame="user_turn"), SRC_SPEC, RCV_SPEC, TOK, RULES.docs, source_tok=TOK)
    head = TOK.encode(for_spec(RCV_SPEC).head_for(False))
    n = len(head)
    assert for_spec(RCV_SPEC).head_for(False) == HEAD and head[0] == 1 and head.count(1) == 1 and n == 13
    assert [d.id for d in ds.train] == [d.id for d in raw.train]      # same docs (eligibility is on the content)
    assert [d.id for d in ds.select] == [d.id for d in raw.select] and len(ds.select) == 3
    assert ds.sha != raw.sha and ds.spec == raw.spec + "+user_turn" and raw.spec == "pool:toy"
    for f, r in zip((*ds.train, *ds.select), (*raw.train, *raw.select), strict=True):
        assert len(f.ids) == 24 and list(f.ids[:n]) == head            # train AND select docs framed, exact length
        assert f.ids[n:] == r.ids[1:1 + 24 - n]                         # the raw docs' content ids, shifted
    # count_prefix off would lengthen a raw doc; the frame's head is always counted
    from dataclasses import replace

    loose = PoolSource(replace(RULES.docs, count_prefix=False), for_spec(RCV_SPEC))
    assert all(len(d.ids) == 24 for d in loose.select(docset(frame="user_turn"), TOK, ()).train)
    assert all(len(d.ids) == 25 for d in loose.select(docset(), TOK, (1,)).train)


def test_user_turn_hf_docs() -> None:
    """The hf source frames its train and select docs the same way."""
    recs = [{"body": r["text"], "uid": r["id"]} for r in rows()]
    src = HfSource(RULES.docs, for_spec(RCV_SPEC), loader=lambda spec: iter(recs))
    cfg = docset(source="hf", name="org/ds@0123456789abcdef:train:body:uid")
    raw, framed = src.select(cfg, TOK, (1,)), src.select(docset(**{**plain(cfg), "frame": "user_turn"}), TOK, ())
    head = TOK.encode(HEAD)
    for f, r in zip((*framed.train, *framed.select), (*raw.train, *raw.select), strict=True):
        assert f.id == r.id and len(f.ids) == 24 and list(f.ids[:13]) == head and f.ids[13:] == r.ids[1:12]


def test_refusals(toy) -> None:
    cfg = docset(frame="user_turn")
    with pytest.raises(ValueError, match="source tokenizer"):
        stage1_docs(cfg, SRC_SPEC, RCV_SPEC, TOK, RULES.docs)
    with pytest.raises(ValueError, match="share a tokenizer"):
        stage1_docs(cfg, SRC_SPEC, RCV_SPEC, TOK, RULES.docs, source_tok=FrameTok(310))
    check_frame(cfg, SRC_SPEC, RCV_SPEC, TOK, FrameTok(300))            # an equal tokenizer (same fingerprint) passes
    with pytest.raises(ValueError, match="heads tokenize differently"):  # Qwen3's <|im_start|> head vs Gemma's
        check_frame(cfg, load_model("qwen3-1.7b"), RCV_SPEC, TOK, TOK)
    check_frame(docset(), load_model("qwen3-1.7b"), RCV_SPEC, TOK, None)  # raw: nothing to check


def test_gemma_tokenizer_frame(roots) -> None:
    """The real pair: both pinned Gemma 4 tokenizers pass the check, the head is <bos> + '<|turn>user\\n' ids and the
    framed docs are exactly context_len tokens (skips without the tokenizer files)."""
    src_tok, rcv_tok = tokenizer("gemma-4-e2b"), tokenizer("gemma-4-31b")
    words = ("river", "stone", "market", "violet", "engine", "harbor", "lantern", "orchard", "copper", "meadow")
    write_pin(roots, "toy", [{"id": f"r{i}", "family": "a", "text": " ".join(f"{words[(i + j) % 10]} {i * j}"
                                                                          for j in range(40))} for i in range(12)],
              provenance=POOL_PROV)
    cfg = docset(frame="user_turn", context_len=40)
    check_frame(cfg, SRC_SPEC, RCV_SPEC, rcv_tok, src_tok)
    head = encode(rcv_tok, HEAD)
    assert head[0] == rcv_tok.convert_tokens_to_ids("<bos>") and head.count(head[0]) == 1
    raw = stage1_docs(docset(context_len=40), SRC_SPEC, RCV_SPEC, rcv_tok, RULES.docs)
    ds = stage1_docs(cfg, SRC_SPEC, RCV_SPEC, rcv_tok, RULES.docs, source_tok=src_tok)
    for f, r in zip((*ds.train, *ds.select), (*raw.train, *raw.select), strict=True):
        assert len(f.ids) == 40 and list(f.ids[:len(head)]) == head and f.ids[len(head):] == r.ids[1:41 - len(head)]
