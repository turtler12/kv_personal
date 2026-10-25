"""Shared bench machinery: :class:`BenchBase`, the raw :class:`Record` a loader yields, and the task-split reader.

Loaders yield raw records in canonical order; :meth:`BenchBase.items` renders them with the eval's prompt templates.
Task items come pre-rendered (``meta["rendered"] = "chat"``) from the frozen ``taskdata/<task>-v1.json`` split file.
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
    """sha256(salt NUL key): the hash order used for item/document sampling."""
    return hashlib.sha256(f"{salt}\0{key}".encode()).hexdigest()


@dataclass(frozen=True)
class Record:
    """One raw eval item. ``gold`` = correct option index or reference text; ``doc`` = clustering unit (None: hash of
    the rendered context); ``frozen`` = the stored (context, question) the rendering must reproduce byte for byte."""

    id: str
    fields: Mapping[str, object]
    options: tuple[str, ...] = ()
    gold: int | str = ""
    doc: str | None = None
    meta: Mapping[str, str] = field(default_factory=dict)
    frozen: tuple[str, str] | None = None
    history: tuple[Message, ...] = ()        # a multi-turn item's prior turns (BenchItem.history)


def task_items(task: str, part: str, train_cap: int) -> list[BenchItem]:
    """Items of a frozen task-split file; ``gold`` "" when the file has no answer; train capped at ``train_cap``."""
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
    """Common bench behaviour; subclasses implement :meth:`_load_eval`. ``task`` = task-split file stem (None: none);
    bump ``version`` by hand when a loader's item set or record fields change."""

    name: str
    task: str | None = None
    version: str = "v1"
    _raw: dict[object, list[Record]] = field(init=False, default_factory=dict, repr=False)
    _items: dict[object, list[BenchItem]] = field(init=False, default_factory=dict, repr=False)

    @property
    def task_splits(self) -> bool:
        return self.task is not None

    def items(self, which: ItemSet, *, prompt: PromptTemplate, rules: GlobalsConfig) -> Sequence[BenchItem]:
        """Eval items in canonical order rendered with ``prompt``, or the task split's items; tokenizer-independent."""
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
        """The item-sampling namespace for ``name`` (``globals [items].namespace``)."""
        return rules.items.namespace.format(name=name)

    def limits(self, rules: GlobalsConfig) -> Mapping[str, object]:
        """This bench's ``globals [benches.<name>]`` table."""
        return rules.bench(self.name)
