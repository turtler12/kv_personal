"""Data types: stage-1 documents and doc sets, stage-2 examples, prompt sets, and the ``DocSource`` plug-in protocol.
Owner: phase 1 (types); ``kvt/data/*`` (agent G) implements sources, corpora, prompts and example builders.

Token ids here are what the models see: raw sequences (stage-1 docs, corpus examples) already carry the model's
``seq_prefix`` ids (``exactly_one_start`` checked); chat sequences carry the chat head's own start ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Protocol

from kvt.config.keys import h16

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocSetConfig
    from kvt.models.chat import Message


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
    """One stage-2 / control example. ``prefix`` = tokens the receiver sees as a mapped prefix (the source prefills
    them and the map transfers their KV); ``cont`` = tokens the receiver runs natively, teacher-forced. ``thinking`` =
    the row's resolved thinking flag (None: not a chat example); ``group`` = the clustering unit (doc id) for held-out
    reporting.

    Supervised rows (the ONLY place a loss mask comes from; built by ``kvt/data/examples.py`` from
    ``ChatFormat.split_turn`` and ``ContinuationConfig``): row j of the continuation = the receiver's next-token
    distribution AFTER ``cont[j]`` (``globals.toml [stage2] rows``: the last row predicts the token after the
    continuation; the prediction of ``cont[0]`` from the last prefix token is not a row). ``loss_rows`` = the per-row
    bool mask (one entry per continuation row, at least one True), so every supervise / mapped combination is
    expressible (DECISIONS #44); None = every row (generic self-study under ``supervise = "both"``, corpus examples).
    Task traces supervise the rows predicting the first ``trace_tokens`` trace tokens: rows ``q_len - 1 ..
    q_len - 2 + T`` of ``question + header + trace`` (DECISIONS #39; the last header row predicts trace[0]).

    ``source_prefix`` = the tokens the SOURCE prefills when they differ from ``prefix`` (same length; the corpus
    ``pair_shuffle = "cross_doc"`` null-map control prefills doc sigma(d)'s prefix while student and teacher use doc
    d); None = ``prefix``.

    ``head`` = the leading prefix tokens that are the receiver's chat head (``ChatFormat.head_for(thinking)``): their
    cache rows are the receiver's own native prefill, not the map's (the mapping protocol D27, ``SelfStudyData.mapped =
    "context_only"``; ``kvt.maps.bridge.HeadRows``); 0 = the whole prefix mapped (key-neutral at 0)."""

    id: str
    prefix: tuple[int, ...]
    cont: tuple[int, ...]
    thinking: bool | None
    group: str
    loss_rows: tuple[bool, ...] | None = None
    source_prefix: tuple[int, ...] | None = None
    head: int = field(default=0, metadata={"key_neutral": True})

    def __post_init__(self) -> None:
        if self.loss_rows is not None and (len(self.loss_rows) != len(self.cont) or not any(self.loss_rows)
                                           or not all(isinstance(b, bool) for b in self.loss_rows)):
            raise ValueError(f"example {self.id}: loss_rows must be one bool per continuation row "
                             f"({len(self.cont)}), at least one True")
        if not 0 <= self.head <= len(self.prefix):
            raise ValueError(f"example {self.id}: head {self.head} outside its {len(self.prefix)}-token prefix")
        if self.source_prefix is not None and len(self.source_prefix) != len(self.prefix):
            raise ValueError(f"example {self.id}: source_prefix has {len(self.source_prefix)} tokens, prefix "
                             f"{len(self.prefix)}")

    @property
    def mask(self) -> tuple[bool, ...]:
        """The supervised-row mask (``loss_rows``, or every row): what batching, the loss and ``teacher_key`` read."""
        return (True,) * len(self.cont) if self.loss_rows is None else self.loss_rows

    @property
    def source_ids(self) -> tuple[int, ...]:
        """The tokens the source prefills (``source_prefix`` or ``prefix``)."""
        return self.prefix if self.source_prefix is None else self.source_prefix


@dataclass(frozen=True)
class PromptRow:
    """One prompt of a pinned prompt set (generic-selfstudy-v1): ``context`` (the mapped piece) + ``instruction``,
    the per-row ``thinking`` flag (ModelSpec.thinking == "toggle" uses it) and the source ``family``.

    ``history`` (lily-merge 2026-10-23, decision 6b): a chat row's conversation as REAL prior turns (rendered in the
    receiver's chat format by ``kvt.models.chat.conversation_ids``: the mapped prefix); its ``context`` is then "" and
    ``instruction`` is the self-study question, a NEW final user turn, always native (F3 / D17)."""

    id: str
    context: str
    instruction: str
    thinking: bool
    family: str
    history: tuple[Message, ...] = ()


@dataclass(frozen=True)
class PromptSet:
    """A pinned prompt set: ``name`` (``generic-selfstudy-v1``), ``sha`` of the pinned file, rows in canonical order
    (held-out = the first n_heldout rows of a SelfStudyData config, train = the next n_train)."""

    name: str
    sha: str
    rows: tuple[PromptRow, ...]


class DocSource(Protocol):
    """A stage-1 / corpus document source plug-in (``kvt/data/sources.py``, registered by ``kind`` in its
    ``DOC_SOURCES`` registry): ``pool`` (pinned JSONL with family column), ``hf`` (``<dataset>@<rev>:<split>:<field>``,
    streamed), ``task`` (a bench's task-train docs, natural length, token cap). Selection is deterministic
    (canonical key order), counts tokens with the selecting model's own tokenizer (DECISIONS #34) and uses the
    token-count cache."""

    kind: ClassVar[str]

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        """The stage-1 doc set of ``cfg`` (n_train + n_select docs) for this tokenizer and raw-sequence prefix."""
        ...

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        """(train, held-out) corpus docs of ``cfg`` (held-out first in key order); ``exclude`` = the identities of the
        stage-1 docs when ``cfg.doc_overlap == "exclude"`` (the identity rule is the source's, recorded in its
        config; the old code compared the first 256 tokens, hidden_constants B1)."""
        ...
