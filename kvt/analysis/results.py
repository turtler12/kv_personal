"""The one result reader: per (eval, arm) the exact result file derived from config (no globbing), shards unioned,
first pass and out-of-budget retry merged, score rows joined, unscored items counted as pending, ``too_long`` items
set apart (the plots drop them for every arm).

:func:`pairing` gives the bootstrap order and clusters: canonical order with ``BenchItem.doc`` clusters, except
short-QA choice evals (``split = "full"``), paired in sorted-id order with every item its own cluster.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec
from kvt.evals.base import ArmId, BenchItem, ItemSet, ResultRow
from kvt.scoring.common import text_sha
from kvt.store.rowlog import read_rowlog, read_with_shards

__all__ = ["SCORE_KEY_FIELDS", "ArmValues", "ItemList", "item_list", "item_list_of", "merge_retry", "pairing",
           "read_result", "read_scores", "result_base", "score_path", "values"]

log = logging.getLogger(__name__)

SCORE_KEY_FIELDS = ("format", "result_key", "scorer", "harness_lock")   # header "settings" is informational
ENV_FIELDS = ("gpu", "tf", "torch", "host")


# -- items
@dataclass(frozen=True)
class ItemList:
    """An eval's items in canonical order: ``docs`` = item -> cluster, ``n_options`` = item -> option count (0: free
    text)."""

    ids: tuple[str, ...]
    docs: Mapping[str, str]
    n_options: Mapping[str, int]
    meta: Mapping[str, Mapping[str, str]] = field(default_factory=dict)   # item -> BenchItem.meta

    def prefix(self, n: int) -> tuple[str, ...]:
        return self.ids[:n]


def item_list_of(items: Sequence[BenchItem]) -> ItemList:
    """The item list of ``items`` (cluster = ``BenchItem.doc``)."""
    return ItemList(ids=tuple(it.id for it in items), docs={it.id: it.doc for it in items},
                    n_options={it.id: len(it.options) for it in items}, meta={it.id: dict(it.meta) for it in items})


def item_list(spec: EvalSpec, *, rules: GlobalsConfig) -> ItemList:
    """The eval's items in eval order."""
    from kvt.evals.benches import bench
    from kvt.evals.protocol import eval_items

    b = bench(spec.bench)
    return item_list_of(eval_items(spec, b, "eval", rules=rules))


def pairing(spec: EvalSpec, items: ItemList, keep: Collection[str]) -> tuple[tuple[str, ...], dict[str, str]]:
    """(paired item ids, item -> cluster) of the eval's items in ``keep`` (module doc)."""
    want = set(keep)
    ids = tuple(i for i in items.ids if i in want)
    if len(ids) != len(want):
        raise KeyError(f"{spec.id}: {len(want) - len(ids)} item(s) are not items of the eval")
    if spec.mode == "choice" and spec.split == "full":
        ids = tuple(sorted(ids))
        return ids, {i: i for i in ids}
    return ids, {i: items.docs[i] for i in ids}


# -- files
def result_base(spec: EvalSpec, arm: ArmId, *, models: Mapping[str, ModelSpec], rules: GlobalsConfig,
                bench_version: str, items: ItemSet = "eval", root: Path | None = None) -> Path:
    """The base result file of (eval, arm) under ``root`` (default: hot)."""
    key = result_key(spec=spec, bench_version=bench_version, items=items, arm=arm_fields(arm, models),
                     sampling=models[arm.model].sampling, rules=rules)
    rel = paths.result_rel(spec.id, arm.path_segment(), key)
    return (Path(root) / rel) if root is not None else paths.hot(rel)


def score_path(base: Path, scorer: str) -> Path:
    """``<result_key>.scores/<scorer>.jsonl`` beside the base result file; ``scorer`` = ``"<name>@<version>"``."""
    base = Path(base)
    return base.parent / f"{base.name.removesuffix('.jsonl')}.scores" / f"{scorer}.jsonl"


def read_result(base: Path) -> tuple[dict[str, object], dict[str, ResultRow]]:
    """(header, rows by rid) of a result RowLog and its shards; ``({}, {})`` when nothing exists."""
    header, raw = read_with_shards(Path(base))
    return header, {rid: ResultRow.from_json(r) for rid, r in raw.items()}


def read_scores(path: Path) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """(header, score rows by rid) of a score RowLog; ``({}, {})`` when it does not exist."""
    try:
        return read_rowlog(Path(path))
    except FileNotFoundError:
        return {}, {}


def merge_retry(rows: Mapping[str, ResultRow]) -> tuple[dict[str, ResultRow], dict[str, ResultRow], set[str]]:
    """(merged row per item, first-pass row per item, items whose out-of-budget first pass has no retry row yet)."""
    first = {r.id: r for r in rows.values() if r.pass_ == "first"}
    retry = {r.id: r for r in rows.values() if r.pass_ == "retry"}
    merged, waiting = {}, set()
    for i, r in first.items():
        oob = not r.looped and r.finish not in ("stop", "too_long", None)
        if oob and i in retry:
            merged[i] = retry[i]
        else:
            merged[i] = r
            if oob:
                waiting.add(i)
    return merged, first, waiting


# -- values
@dataclass(frozen=True)
class ArmValues:
    """One arm's per-item values on the wanted items: ``too_long`` = those with a ``too_long`` row, ``pending`` = the
    others without a scored value, ``retry_pending`` = scored from an out-of-budget first pass whose retry is missing."""

    values: dict[str, float]
    pending: int
    env: dict[str, list[str]]
    retry_pending: int
    harness_locks: tuple[str | None, ...]
    result_key: str
    notes: tuple[str, ...]
    too_long: frozenset[str] = frozenset()


def _value(row: ResultRow, scores: Mapping[str, Mapping[str, object]] | None,
           locks: set[str | None]) -> float | None:
    if scores is None:
        return None if row.correct is None else float(row.correct)
    if row.text is None:
        return None
    s = scores.get(f"{row.id}|{row.pass_}|{text_sha(row.text)}")
    if s is None:
        return None
    locks.add(s.get("harness_lock"))  # type: ignore[arg-type]
    if s.get("score") is not None:
        return float(s["score"])  # type: ignore[arg-type]
    return None if s.get("correct") is None else float(bool(s["correct"]))


def _env(header: Mapping[str, object], rows: Sequence[ResultRow], arm: ArmId) -> dict[str, list[str]]:
    seen: dict[str, set[str]] = {k: set() for k in (*ENV_FIELDS, "code_commit", "backend", "served")}
    env = header.get("env")
    if isinstance(env, Mapping):
        for k in ENV_FIELDS:
            if env.get(k):
                seen[k].add(str(env[k]))
    if header.get("code_commit"):
        seen["code_commit"].add(str(header["code_commit"]))
    seen["backend"].add(arm.backend.spec_str())
    pin = header.get("served_pin")
    if isinstance(pin, Mapping):
        seen["served"].add("/".join(str(pin.get(k, "")) for k in ("slug", "provider", "quantization")))
    for r in rows:
        for k in ("gpu", "tf", "torch"):
            if r.served.get(k):
                seen[k].add(str(r.served[k]))
    return {k: sorted(v) for k, v in seen.items()}


def values(spec: EvalSpec, arm: ArmId, *, wanted: Sequence[str], models: Mapping[str, ModelSpec],
           rules: GlobalsConfig, bench_version: str, root: Path | None = None,
           score_file: str | None = None) -> ArmValues:
    """The arm's values on ``wanted`` from its exact result file (scores from ``score_file`` = ``<name>@<version>``
    when given). With ``rules.plot.require_retry_complete`` an out-of-budget first pass without its retry is pending,
    else scored and counted in ``retry_pending``; without a ``budget_retry`` it is final."""
    base = result_base(spec, arm, models=models, rules=rules, bench_version=bench_version, root=root)
    header, rows = read_result(base)
    scores: dict[str, dict[str, object]] | None = None
    if spec.scorer is not None:
        from kvt.scoring.base import score_file_name

        _, scores = read_scores(score_path(base, score_file or score_file_name(spec.scorer)))
    merged, _first, waiting = merge_retry(rows)
    if spec.budget_retry is None:  # no retry pass: an out-of-budget first pass is final
        waiting = set()
    locks: set[str | None] = set()
    vals = {}
    long = frozenset(i for i in wanted if i in merged and merged[i].finish == "too_long")
    for i in wanted:
        r = merged.get(i)
        if r is None or i in long or (i in waiting and rules.plot.require_retry_complete):
            continue
        v = _value(r, scores, locks)
        if v is not None:
            vals[i] = v
    used = [merged[i] for i in wanted if i in merged]
    notes = header.get("notes") or ()
    return ArmValues(values=vals, pending=sum(1 for i in wanted if i not in vals and i not in long),
                     env=_env(header, used, arm) if header else {}, retry_pending=len(waiting & vals.keys()),
                     harness_locks=tuple(sorted(locks, key=lambda x: (x is None, x or ""))),
                     result_key=str(header.get("result_key") or base.name.removesuffix(".jsonl")),
                     notes=tuple(str(x) for x in notes), too_long=long)  # type: ignore[union-attr]
