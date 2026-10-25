"""Stage-1 doc sets and corpus-mode stage-2 docs of a model pair, through the DocSource plug-ins and the token-count
cache. Both models read the SAME token ids (shared tokenizer), so raw sequences open with an identical ``seq_prefix``;
task docs are chats in the receiver's chat format."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kvt.data.base import Doc, DocSet
from kvt.data.sources import doc_source
from kvt.models.chat import for_spec, seq_prefix_ids

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocRules, DocSetConfig, ModelSpec

__all__ = ["corpus_docs", "raw_prefix", "stage1_docs"]


def raw_prefix(source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase) -> tuple[int, ...]:
    """The ``seq_prefix`` ids every raw sequence of the pair opens with (refused when the two models differ)."""
    if tuple(source.seq_prefix) != tuple(receiver.seq_prefix):
        raise ValueError(f"{source.name} seq_prefix {list(source.seq_prefix)} != {receiver.name} "
                         f"{list(receiver.seq_prefix)}: the pair's raw sequences would differ")
    return seq_prefix_ids(source, tok)


def stage1_docs(cfg: DocSetConfig, source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase,
                rules: DocRules) -> DocSet:
    """The stage-1 DocSet of ``cfg`` for the pair (``tok`` = the shared tokenizer, ``rules`` = globals ``docs``)."""
    return doc_source(cfg.source, rules, for_spec(receiver)).select(cfg, tok, raw_prefix(source, receiver, tok))


def corpus_docs(cfg: CorpusData, source: ModelSpec, receiver: ModelSpec, tok: PreTrainedTokenizerBase,
                stage1: DocSet, rules: DocRules) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
    """(train, held-out) corpus docs; ``doc_overlap = "exclude"`` drops every stage-1 doc by doc id, ``"allow"`` keeps
    them."""
    exclude = frozenset(d.id for d in (*stage1.train, *stage1.select)) if cfg.doc_overlap == "exclude" else frozenset()
    return doc_source(cfg.source, rules, for_spec(receiver)).corpus(cfg, tok, raw_prefix(source, receiver, tok),
                                                                    exclude)
