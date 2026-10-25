"""Data types: stage-1 documents and doc sets, stage-2 examples, prompt sets, and the ``DocSource`` plug-in protocol.

Token ids are what the models see: raw sequences already carry the model's ``seq_prefix`` ids; chat sequences carry
the chat head's own start ids.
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
    """One stage-1 / corpus document: stable id, token ids and pool family (None outside pools)."""

    id: str
    ids: tuple[int, ...]
    family: str | None


def tokens_sha(docs: Sequence[Doc]) -> str:
    """sha256 (16 hex) of canonical JSON ``[[id, [ids...]], ...]`` in order: the doc-set identity."""
    return h16([[d.id, list(d.ids)] for d in docs])


@dataclass(frozen=True)
class DocSet:
    """A resolved stage-1 doc set: ``train`` (moments) and ``select`` (held-out), in canonical selection order;
    ``sha`` = ``tokens_sha(train + select)``."""

    spec: str
    train: tuple[Doc, ...]
    select: tuple[Doc, ...]
    sha: str

    @classmethod
    def of(cls, spec: str, train: Sequence[Doc], select: Sequence[Doc]) -> DocSet:
        return cls(spec=spec, train=tuple(train), select=tuple(select), sha=tokens_sha(tuple(train) + tuple(select)))


@dataclass(frozen=True)
class Example:
    """One stage-2 / control example: ``prefix`` is mapped (source prefills it), ``cont`` is run natively,
    teacher-forced.

    Row j of the continuation is the receiver's distribution AFTER ``cont[j]``; ``loss_rows`` (None = all rows) is the
    only source of a loss mask. ``source_prefix`` (same length, None = ``prefix``) is what the source prefills;
    ``head`` = leading prefix tokens served by the receiver's own native prefill (0 = whole prefix mapped)."""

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
    """One prompt of a pinned prompt set: ``context`` (mapped) + ``instruction``, per-row ``thinking`` and ``family``.

    ``history``: a chat row's prior turns (the mapped prefix); ``context`` is then "" and ``instruction`` the new final
    user turn, always native."""

    id: str
    context: str
    instruction: str
    thinking: bool
    family: str
    history: tuple[Message, ...] = ()


@dataclass(frozen=True)
class PromptSet:
    """A pinned prompt set: ``name``, ``sha`` of the pinned file, rows in canonical order (held-out first, then
    train)."""

    name: str
    sha: str
    rows: tuple[PromptRow, ...]


class DocSource(Protocol):
    """A stage-1 / corpus document source plug-in, registered by ``kind``; selection is deterministic and counts
    tokens with the selecting model's own tokenizer."""

    kind: ClassVar[str]

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        """The stage-1 doc set of ``cfg`` (n_train + n_select docs) for this tokenizer and raw-sequence prefix."""
        ...

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        """(train, held-out) corpus docs of ``cfg``; ``exclude`` = stage-1 doc identities when ``cfg.doc_overlap ==
        "exclude"``."""
        ...
