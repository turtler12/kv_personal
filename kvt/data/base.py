"""Data types: stage-1 documents and doc sets, stage-2 examples, prompt sets, and the ``DocSource`` plug-in protocol.
Owner: phase 1 (types); ``kvt/data/*`` (agent G) implements sources, corpora, prompts and example builders.

Token ids here are what the models see: raw sequences (stage-1 docs, corpus examples) already carry the model's
``seq_prefix`` ids (``exactly_one_start`` checked); chat sequences carry the chat head's own start ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol

from kvt.config.keys import h16

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocSetConfig


@dataclass(frozen=True)
class Doc:
    """One stage-1 / corpus document: stable id (pool row id, hf row key, task item doc id), its token ids and the
    pool family (None outside pools)."""

    id: str
    ids: tuple[int, ...]
    family: str | None


def tokens_sha(docs: Sequence[Doc]) -> str:
    """sha256 (16 hex) of canonical JSON ``[[id, [ids...]], ...]`` in order (``kvt.config.keys.canonical_json``, so
    non-ASCII doc ids hash as UTF-8 like every other key): the doc-set identity."""
    return h16([[d.id, list(d.ids)] for d in docs])


@dataclass(frozen=True)
class DocSet:
    """A resolved stage-1 doc set: ``train`` (moments) and ``select`` (held-out: select_k / NRMSE), both in canonical
    selection order. ``sha`` = ``tokens_sha(train + select)`` (enters stats_key and run_key); ``spec`` =
    ``DocSetConfig.spec_str()``."""

    spec: str
    train: tuple[Doc, ...]
    select: tuple[Doc, ...]
    sha: str

    @classmethod
    def of(cls, spec: str, train: Sequence[Doc], select: Sequence[Doc]) -> DocSet:
        return cls(spec=spec, train=tuple(train), select=tuple(select), sha=tokens_sha(tuple(train) + tuple(select)))


@dataclass(frozen=True)
class Example:
    """One stage-2 / control example. ``prefix`` = tokens the SOURCE prefills and the map transfers; ``cont`` = tokens
    the receiver runs natively, teacher-forced; the loss covers the next-token predictions of ``cont`` (positions of
    the last prefix token through cont[-2]). ``thinking`` = the row's thinking flag (None: not a chat example).
    ``group`` = the clustering unit (doc id) for held-out reporting."""

    id: str
    prefix: tuple[int, ...]
    cont: tuple[int, ...]
    thinking: bool | None
    group: str


@dataclass(frozen=True)
class PromptRow:
    """One prompt of a pinned prompt set (generic-selfstudy-v1): ``context`` (the mapped piece) + ``instruction``,
    the per-row ``thinking`` flag (ModelSpec.thinking == "toggle" uses it) and the source ``family``."""

    id: str
    context: str
    instruction: str
    thinking: bool
    family: str


@dataclass(frozen=True)
class PromptSet:
    """A pinned prompt set: ``name`` (``generic-selfstudy-v1``), ``sha`` of the pinned file, rows in canonical order
    (held-out = the first n_heldout rows of a SelfStudyData config, train = the next n_train)."""

    name: str
    sha: str
    rows: tuple[PromptRow, ...]


class DocSource(Protocol):
    """A stage-1 / corpus document source plug-in (``kvt/data/sources.py``): ``pool`` (pinned JSONL with family
    column), ``hf`` (``<dataset>@<rev>:<split>:<field>``, streamed), ``task`` (a bench's task-train docs, natural
    length, token cap). Selection is deterministic (canonical key order) and uses the token-count cache."""

    kind: ClassVar[Literal["pool", "hf", "task"]]

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        """The stage-1 doc set of ``cfg`` (n_train + n_select docs) for this tokenizer and raw-sequence prefix."""
        ...

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        """(train, held-out) corpus docs of ``cfg`` (held-out first in key order); ``exclude`` = stage-1 doc ids when
        ``cfg.doc_overlap == "exclude"``."""
        ...
