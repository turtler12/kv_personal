"""The shared bench machinery: :class:`BenchBase` (a ``kvt.evals.base.Bench``) and the task-split reader.

A bench is ``letter`` (an option bench whose generated answer is a letter, checked in run) or ``free`` (free text,
scored after generation by ``EvalSpec.scorer``). Eval items come from the bench's loader (``_load_eval``, cached per
filter tokenizer); task items (``task_train`` / ``task_val``) from the frozen task-split file
``taskdata/<task>-v1.json`` of the raw data pin (old ``kvt/taskdata.py`` format: train in seeded order, capped at the
first 1,280 items; val in seeded order). Task items carry their chat question already rendered (the old builders
wrote the eval's thinking-on / -off question text into the file), marked ``meta["rendered"] = "chat"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from kvt.evals.base import BenchItem, ItemSet
from kvt.evals.benches import sources
from kvt.evals.benches.extract import letter_extractor
from kvt.evals.benches.templates import Templates, load_templates, version

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["RENDERED", "TASK_TRAIN_CAP", "BenchBase", "task_items"]

TASK_TRAIN_CAP = 1280          # old taskdata.TRAIN_CAP: the used train list = the first 1,280 seeded items
TASK_VERSION = "v1"
RENDERED = "rendered"           # meta key: "chat" = BenchItem.question is the final chat question


def task_items(task: str, part: Literal["task_train", "task_val"]) -> list[BenchItem]:
    """Items of a frozen task-split file (old ``taskdata.task_items``): ``doc`` = the file's ``doc_id``, ``gold`` = its
    answer ("" when the file has none), question rendered."""
    rec = sources.raw_json(f"taskdata/{task}-{TASK_VERSION}.json")
    ctx = {d["doc_id"]: d["context"] for d in rec["docs"]}
    rows = rec["train"][:TASK_TRAIN_CAP] if part == "task_train" else rec["val"]
    out = []
    for r in rows:
        meta = {"doc_id": r["doc_id"], RENDERED: "chat", "split": part}
        if "group" in r:
            meta["group"] = str(r["group"])
        out.append(BenchItem(id=r["id"], doc=r["doc_id"], context=ctx[r["doc_id"]], question=r["question"],
                             options=(), gold="" if r["answer"] is None else str(r["answer"]), meta=meta))
    return out


@dataclass
class BenchBase:
    """Common bench behaviour; subclasses implement :meth:`_load_eval`. ``task`` = the task-split file stem (None:
    no task splits); ``round_robin_chat`` = in the chat format the eval items are interleaved across documents (old
    ``<bench>_think`` order: question 1 of every document, then 2, ...); ``uses_filter`` = the eval set has a length
    filter counted with the filter tokenizer (critic #13)."""

    name: str
    kind: Literal["letter", "free"]
    task: str | None = None
    round_robin_chat: bool = False
    uses_filter: bool = False
    templates: Templates = field(init=False)
    version: str = field(init=False)
    _cache: dict[str, list[BenchItem]] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.templates = load_templates(self.name)
        self.version = version(self.templates)

    @property
    def task_splits(self) -> bool:
        return self.task is not None

    def items(self, which: ItemSet, filter_tok: PreTrainedTokenizerBase | None = None) -> Sequence[BenchItem]:
        """Eval items in the bench's canonical order, or the task split's items."""
        if which == "eval":
            key = f"eval-{sources.tokenizer_digest(self.need_filter(filter_tok))}" if self.uses_filter else "eval"
            if key not in self._cache:
                self._cache[key] = self._load_eval(filter_tok)
                ids = [it.id for it in self._cache[key]]
                if len(set(ids)) != len(ids):
                    raise ValueError(f"{self.name}: duplicate item ids")
            return self._cache[key]
        if self.task is None:
            raise ValueError(f"{self.name} has no task splits")
        if which not in ("task_train", "task_val"):
            raise ValueError(f"unknown item set {which!r}")
        if which not in self._cache:
            self._cache[which] = task_items(self.task, which)
        return self._cache[which]

    def _load_eval(self, filter_tok: PreTrainedTokenizerBase | None) -> list[BenchItem]:
        raise NotImplementedError

    def extract(self, text: str) -> str | None:
        """Letter benches: the option letter (old ``_letter``); free benches: the stripped reply or None."""
        if self.kind == "letter":
            return letter_extractor()(text)
        return text.strip() or None

    def check(self, pred: str | None, item: BenchItem) -> bool | None:
        """Letter benches: ``pred == gold``; free benches: None (a separate scorer decides)."""
        if self.kind == "letter":
            return pred is not None and pred == item.gold
        return None

    def need_filter(self, filter_tok: PreTrainedTokenizerBase | None) -> PreTrainedTokenizerBase:
        if filter_tok is None:
            raise ValueError(f"{self.name}: the eval set has a length filter; pass the filter tokenizer")
        return filter_tok
