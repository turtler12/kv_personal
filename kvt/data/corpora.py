"""Stage-1 doc sets and corpus-mode stage-2 docs of a model pair, through the DocSource plug-ins
(``kvt/data/sources.py``) and the token-count cache.

Both models of a pair read the SAME token ids (they share a tokenizer, checked by fingerprint at ``kvt run --plan``),
so selection runs once with that tokenizer. Raw sequences (pool / hf docs, corpus docs) open with the models'
``seq_prefix``, which must therefore be identical on both sides; task docs are chat sequences in the DECODING model's
chat format (the receiver's), as its eval prompts are. Chat-framed stage-1 docs (``DocSetConfig.frame = "user_turn"``)
open with the receiver's thinking-off user-turn head; the source reads the same ids, so :func:`check_frame` refuses a
pair whose tokenizers differ or whose two thinking-off heads tokenize differently.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from kvt.data.base import Doc, DocSet
from kvt.data.sources import doc_source
from kvt.models.chat import encode, for_spec, seq_prefix_ids

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocRules, DocSetConfig, ModelSpec

__all__ = ["check_frame", "corpus_docs", "raw_prefix", "stage1_docs"]


def raw_prefix(source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase) -> tuple[int, ...]:
    """The ``seq_prefix`` ids every raw sequence of the pair opens with (refused when the two models differ)."""
    if tuple(source.seq_prefix) != tuple(receiver.seq_prefix):
        raise ValueError(f"{source.name} seq_prefix {list(source.seq_prefix)} != {receiver.name} "
                         f"{list(receiver.seq_prefix)}: the pair's raw sequences would differ")
    return seq_prefix_ids(source, tok)


def check_frame(cfg: DocSetConfig, source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase,
                source_tok: PreTrainedTokenizerBase | None) -> None:
    """Refuse a chat-framed doc set (``cfg.frame != "raw"``) the two models would not read alike: ``source_tok`` (the
    source's own pinned tokenizer) is required and must be ``tok`` or have its fingerprint
    (``kvt.models.registry.tokenizer_fingerprint``), and the source's thinking-off user-turn head must encode to the
    receiver's head ids. A ``raw`` doc set passes untouched."""
    if cfg.frame == "raw":
        return
    what = f"stage-1 docs frame {cfg.frame!r} ({source.name} -> {receiver.name})"
    if source_tok is None:
        raise ValueError(f"{what}: needs the source tokenizer to check that the pair shares one")
    if source_tok is not tok:
        from kvt.models.registry import tokenizer_fingerprint

        if tokenizer_fingerprint(source_tok) != tokenizer_fingerprint(tok):
            raise ValueError(f"{what}: the pair does not share a tokenizer (fingerprints differ)")
    src_head = encode(source_tok, for_spec(source).head_for(False))
    rcv_head = encode(tok, for_spec(receiver).head_for(False))
    if src_head != rcv_head:
        raise ValueError(f"{what}: the thinking-off user-turn heads tokenize differently ({src_head} vs {rcv_head})")


def stage1_docs(cfg: DocSetConfig, source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase,
                rules: DocRules, *, source_tok: PreTrainedTokenizerBase | None = None) -> DocSet:
    """The stage-1 DocSet of ``cfg`` for the pair (``tok`` = the shared tokenizer, ``rules`` = globals ``docs``).
    ``frame = "raw"``: raw sequences opened with the pair's ``seq_prefix``; ``"user_turn"``: opened with the receiver's
    thinking-off user-turn head (:func:`check_frame` first; ``source_tok`` = the source's own tokenizer, required)."""
    if cfg.frame == "raw":
        return doc_source(cfg.source, rules, for_spec(receiver)).select(cfg, tok, raw_prefix(source, receiver, tok))
    check_frame(cfg, source, receiver, tok, source_tok)
    return doc_source(cfg.source, rules, for_spec(receiver)).select(cfg, tok, ())


def corpus_docs(cfg: CorpusData, source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase,
                stage1: DocSet, rules: DocRules) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
    """(train, held-out) corpus docs; ``doc_overlap = "exclude"`` drops every stage-1 doc (train + select) by doc id,
    ``"allow"`` takes the first docs in key order whether or not stage 1 used them."""
    exclude = frozenset(d.id for d in (*stage1.train, *stage1.select)) if cfg.doc_overlap == "exclude" else frozenset()
    return doc_source(cfg.source, rules, for_spec(receiver)).corpus(cfg, tok, raw_prefix(source, receiver, tok),
                                                                    exclude)
