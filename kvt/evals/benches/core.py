"""The shared bench machinery: :class:`BenchBase` (a ``kvt.evals.base.Bench``), the raw :class:`Record` a loader
yields, and the task-split reader.

A loader (``_load_eval``) yields the eval set's raw records in the bench's canonical order: the template fields, the
options, the gold (an option index or a text) and the clustering unit. :meth:`BenchBase.items` renders them with the
EVAL's prompt templates (``EvalSpec.prompt``, DECISIONS #16), so two evals of one bench may show different texts; the
record list is loaded once per filter tokenizer and the rendering once per prompt. Bench limits (caps, splits) come
from ``globals.toml [benches.<name>]``, the selection namespace from ``[items]``.

Task items (``task_train`` / ``task_val``) come from the frozen task-split file ``taskdata/<task>-v1.json`` of the
raw data pin (old ``kvt/taskdata.py`` format: train in seeded order, the first ``items.train_cap`` used; val in seeded
order). They carry their chat question already rendered (the old builders wrote the eval's question text into the
file), marked ``meta["rendered"] = "chat"``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from kvt.evals.base import BenchItem, ItemSet
from kvt.evals.benches import sources

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig, PromptTemplate
    from kvt.models.chat import Message

__all__ = ["RENDERED", "BenchBase", "Record", "salted_sha", "task_items"]

RENDERED = "rendered"           # meta key: "chat" = BenchItem.question is the final chat question


def salted_sha(salt: str, key: str) -> str:
    """sha256(salt NUL key): every hash order of the old loaders (items, documents, puzzles, patients)."""
    return hashlib.sha256(f"{salt}\0{key}".encode()).hexdigest()


@dataclass(frozen=True)
class Record:
    """One raw eval item: ``fields`` fill the prompt's ``context`` / ``question`` templates; ``gold`` = the correct
    option's index (lettered by the prompt) or the reference text; ``doc`` = the clustering unit (None: ``doc:`` +
    sha1 of the rendered context, else question, 12 hex: the old option-bench cluster); ``frozen`` = the (context,
    question) a frozen eval file stores, which the rendering must reproduce byte for byte."""

    id: str
    fields: Mapping[str, object]
    options: tuple[str, ...] = ()
    gold: int | str = ""
    doc: str | None = None
    meta: Mapping[str, str] = field(default_factory=dict)
    frozen: tuple[str, str] | None = None
    history: tuple[Message, ...] = ()        # a multi-turn item's prior turns (BenchItem.history)


def task_items(task: str, part: str, train_cap: int) -> list[BenchItem]:
    """Items of a frozen task-split file (old ``taskdata.task_items``): ``doc`` = the file's ``doc_id``, ``gold`` = its
    answer ("" when the file has none), question rendered; train capped at the first ``train_cap``."""
    rec = sources.raw_json(f"taskdata/{task}-v1.json")
    ctx = {d["doc_id"]: d["context"] for d in rec["docs"]}
    rows = rec["train"][:train_cap] if part == "task_train" else rec["val"]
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
    """Common bench behaviour; subclasses implement :meth:`_load_eval`. ``task`` = the task-split file stem (None: no
    task splits); ``version`` = the loader logic's version (bumped by hand when a loader's item set or record fields change; the
    templates are hashed with the eval, the limits with the globals)."""

    name: str
    task: str | None = None
    version: str = "v1"
    _raw: dict[object, list[Record]] = field(init=False, default_factory=dict, repr=False)
    _items: dict[object, list[BenchItem]] = field(init=False, default_factory=dict, repr=False)

    @property
    def task_splits(self) -> bool:
        return self.task is not None

    def items(self, which: ItemSet, *, prompt: PromptTemplate, rules: GlobalsConfig) -> Sequence[BenchItem]:
        """Eval items in the bench's canonical order rendered with ``prompt``, or the task split's items. No item set
        depends on a tokenizer (lily-merge 2026-10-23: the filter tokenizer is gone; per-pair windows are applied
        later, in each model's own tokenizer, ``kvt.evals.lengths``)."""
        if which != "eval":
            if self.task is None:
                raise ValueError(f"{self.name} has no task splits")
            if which not in self._items:
                self._items[which] = task_items(self.task, which, rules.items.train_cap)
            return self._items[which]
        if "eval" not in self._raw:
            self._raw["eval"] = self._load_eval(rules)
            ids = [r.id for r in self._raw["eval"]]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{self.name}: duplicate item ids")
        if ("eval", prompt) not in self._items:
            self._items[("eval", prompt)] = [self._render(prompt, r) for r in self._raw["eval"]]
        return self._items[("eval", prompt)]

    def _render(self, t: PromptTemplate, r: Record) -> BenchItem:
        context, question = t.context.format_map(r.fields), t.question.format_map(r.fields)
        if r.frozen is not None and (context, question) != r.frozen:
            raise ValueError(f"{self.name} item {r.id}: the templates do not reproduce the frozen prompt")
        doc = r.doc or "doc:" + hashlib.sha1((context or question).encode()).hexdigest()[:12]
        gold = t.letters[r.gold] if isinstance(r.gold, int) else r.gold
        if r.history and context:
            raise ValueError(f"{self.name} item {r.id}: a multi-turn item's context is its history (template \"\")")
        return BenchItem(id=r.id, doc=doc, context=context, question=question, options=r.options, gold=gold,
                         meta=r.meta, history=r.history)

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        raise NotImplementedError

    def namespace(self, rules: GlobalsConfig, name: str) -> str:
        """The item-sampling namespace of the old spec ``name`` (``globals [items].namespace``)."""
        return rules.items.namespace.format(name=name)

    def limits(self, rules: GlobalsConfig) -> Mapping[str, object]:
        """This bench's ``globals [benches.<name>]`` table."""
        return rules.bench(self.name)
