"""DocSource plug-ins: ``pool`` (pinned JSONL with family column, per-family quotas), ``hf``
(``<dataset>@<rev>:<split>:<field>`` streamed; the one small builder replacing the FineWeb code), ``task`` (a bench's
task-train documents at natural length under a token cap). Owner: agent G (phase 2). STUB."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

from kvt.data.base import Doc, DocSet, DocSource

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocSetConfig

_OWNER = "agent G: kvt/data/sources.py"


class _Source:
    kind: ClassVar[Literal["pool", "hf", "task"]]

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        raise NotImplementedError(_OWNER)

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        raise NotImplementedError(_OWNER)


class PoolSource(_Source):
    kind: ClassVar[Literal["pool", "hf", "task"]] = "pool"


class HfSource(_Source):
    kind: ClassVar[Literal["pool", "hf", "task"]] = "hf"


class TaskSource(_Source):
    kind: ClassVar[Literal["pool", "hf", "task"]] = "task"


def doc_source(kind: Literal["pool", "hf", "task"]) -> DocSource:
    raise NotImplementedError(_OWNER)
