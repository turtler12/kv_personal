"""Stage-1 doc sets and corpus-mode stage-2 docs for a model pair (generic-mix-v1, task:<bench>, hf:...), via the
DocSource plug-ins and the token-count cache. Owner: agent G (phase 2). STUB."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kvt.data.base import Doc, DocSet

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocSetConfig, ModelSpec

_OWNER = "agent G: kvt/data/corpora.py"


def stage1_docs(cfg: DocSetConfig, source: ModelSpec, tok: PreTrainedTokenizerBase) -> DocSet:
    """The stage-1 DocSet (``seq_prefix`` of the source model; source and receiver share the tokenizer)."""
    raise NotImplementedError(_OWNER)


def corpus_docs(cfg: CorpusData, source: ModelSpec, tok: PreTrainedTokenizerBase,
                stage1: DocSet) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
    """(train, held-out) corpus docs, disjoint from ``stage1`` when ``doc_overlap == "exclude"``."""
    raise NotImplementedError(_OWNER)
