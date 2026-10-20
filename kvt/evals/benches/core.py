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
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import GlobalsConfig, PromptTemplate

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
    task splits); ``uses_filter`` = the eval set has a length filter counted with the filter tokenizer (critic #13);
    ``version`` = the loader logic's version (bumped by hand when a loader's item set or record fields change; the
    templates are hashed with the eval, the limits with the globals)."""

    name: str
    task: str | None = None
    uses_filter: bool = False
    version: str = "v1"
    _raw: dict[object, list[Record]] = field(init=False, default_factory=dict, repr=False)
    _items: dict[object, list[BenchItem]] = field(init=False, default_factory=dict, repr=False)

    @property
    def task_splits(self) -> bool:
        return self.task is not None

    def items(self, which: ItemSet, *, prompt: PromptTemplate, rules: GlobalsConfig,
              filter_tok: PreTrainedTokenizerBase | None = None) -> Sequence[BenchItem]:
        """Eval items in the bench's canonical order rendered with ``prompt``, or the task split's items."""
        if which != "eval":
            if self.task is None:
                raise ValueError(f"{self.name} has no task splits")
            if which not in self._items:
                self._items[which] = task_items(self.task, which, rules.items.train_cap)
            return self._items[which]
        tok_key = sources.tokenizer_digest(self.need_filter(filter_tok)) if self.uses_filter else None
        if tok_key not in self._raw:
            self._raw[tok_key] = self._load_eval(rules, filter_tok)
            ids = [r.id for r in self._raw[tok_key]]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{self.name}: duplicate item ids")
        if (tok_key, prompt) not in self._items:
            self._items[(tok_key, prompt)] = [self._render(prompt, r) for r in self._raw[tok_key]]
        return self._items[(tok_key, prompt)]

    def _render(self, t: PromptTemplate, r: Record) -> BenchItem:
        context, question = t.context.format_map(r.fields), t.question.format_map(r.fields)
        if r.frozen is not None and (context, question) != r.frozen:
            raise ValueError(f"{self.name} item {r.id}: the templates do not reproduce the frozen prompt")
        doc = r.doc or "doc:" + hashlib.sha1((context or question).encode()).hexdigest()[:12]
        gold = t.letters[r.gold] if isinstance(r.gold, int) else r.gold
        return BenchItem(id=r.id, doc=doc, context=context, question=question, options=r.options, gold=gold,
                         meta=r.meta)

    def _load_eval(self, rules: GlobalsConfig, filter_tok: PreTrainedTokenizerBase | None) -> list[Record]:
        raise NotImplementedError

    def need_filter(self, filter_tok: PreTrainedTokenizerBase | None) -> PreTrainedTokenizerBase:
        if filter_tok is None:
            raise ValueError(f"{self.name}: the eval set has a length filter; pass the filter tokenizer")
        return filter_tok

    def namespace(self, rules: GlobalsConfig, name: str) -> str:
        """The item-sampling namespace of the old spec ``name`` (``globals [items].namespace``)."""
        return rules.items.namespace.format(name=name)

    def limits(self, rules: GlobalsConfig) -> Mapping[str, object]:
        """This bench's ``globals [benches.<name>]`` table."""
        return rules.bench(self.name)
