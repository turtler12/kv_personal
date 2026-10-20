"""The one result reader: per (eval, arm) the EXACT result file derived from config (``EvalSpec`` + ``ArmId`` -> its
result key -> ``results/<eval>/<arm_seg>/<result_key>.jsonl``; no globbing, no "most rows wins"), first pass and
out-of-budget retry merged, score rows joined, unscored items counted as pending, and the items' document clusters.

* **Files.** The base RowLog plus its shards ``<key>.shard<i>.jsonl`` for i < the headers' ``n_shards`` (exact paths),
  unioned and deduplicated by rid (``kvt.store.rowlog.read_union``).
* **Retry merge** (old ``kvt.reason.merge_retry``): per item, the ``retry`` row replaces the ``first`` row when the
  first pass ran out of budget (not looped, finish != stop) and a retry row exists; otherwise the first row stands (an
  out-of-budget first pass without its retry row scores as stored and is counted in ``retry_pending``).
* **Values.** ``EvalSpec.scorer`` None: the row's in-run ``correct``. Otherwise the score row of the merged row from
  ``<key>.scores/<scorer>@<version>.jsonl``, matched on (id, pass, text_sha); its ``score`` when set, else
  ``correct``. An item without a merged row or without its score row is pending.
* **Items and clusters** (old ``kvt.analysis.doc_clusters`` / ``reason_ci.item_cluster``): the eval's items in
  canonical order (``kvt.evals.protocol.eval_items``) with ``BenchItem.doc`` as the bootstrap cluster (document /
  patient / paper / puzzle / meeting / repo). :func:`pairing` turns a set of items (one arm's, or the items common to
  the arms a paired statistic compares) into the list the plots bootstrap over: the eval's canonical order, except
  short-QA choice evals (``split = "full"``: items without a context document), which the old thinking-off analyzer
  (``sweep1013_report.analyze_off``) paired in sorted-id order with every item its own cluster (a documented rule:
  ``mode = "choice"`` and ``split = "full"``). Only the partition and first-appearance order of clusters enter the
  statistics.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import EvalSpec, ModelSpec
from kvt.evals.base import ArmId, BenchItem, ItemSet, ResultRow
from kvt.scoring.common import text_sha
from kvt.store.rowlog import read_rowlog, read_union, shard_path

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["SCORE_KEY_FIELDS", "ArmValues", "ItemList", "doc_clusters", "item_cluster", "item_list", "item_list_of",
           "merge_retry", "pairing", "read_result", "read_scores", "result_base", "score_path", "values"]

log = logging.getLogger(__name__)

SCORE_KEY_FIELDS = ("format", "result_key", "scorer", "harness_lock")
ENV_FIELDS = ("gpu", "tf", "torch", "host")


# ------------------------------------------------------------------------------------------------- items
@dataclass(frozen=True)
class ItemList:
    """An eval's items in canonical order: ``docs`` = item -> cluster, ``n_options`` = item -> option count (0 for
    free-text items; chance lines)."""

    ids: tuple[str, ...]
    docs: Mapping[str, str]
    n_options: Mapping[str, int]

    def prefix(self, n: int) -> tuple[str, ...]:
        return self.ids[:n]


def item_cluster(item: BenchItem) -> str:
    """The bootstrap cluster of an item: its document (``BenchItem.doc``)."""
    return item.doc


def doc_clusters(items: Sequence[BenchItem]) -> dict[str, str]:
    """item id -> cluster (:func:`item_cluster`)."""
    return {it.id: item_cluster(it) for it in items}


def item_list_of(items: Sequence[BenchItem]) -> ItemList:
    return ItemList(ids=tuple(it.id for it in items), docs=doc_clusters(items),
                    n_options={it.id: len(it.options) for it in items})


def item_list(spec: EvalSpec, filter_tok: PreTrainedTokenizerBase | None) -> ItemList:
    """The eval's items in eval order (``kvt.evals.protocol.eval_items`` on the ``eval`` item set)."""
    from kvt.evals.benches import bench
    from kvt.evals.protocol import eval_items

    return item_list_of(eval_items(spec, bench(spec.bench), "eval", filter_tok))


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


# ------------------------------------------------------------------------------------------------- files
def result_base(spec: EvalSpec, arm: ArmId, *, models: Mapping[str, ModelSpec], bench_version: str,
                items: ItemSet = "eval", root: Path | None = None) -> Path:
    """The base result file of (eval, arm) under ``root`` (default: hot)."""
    key = result_key(spec=spec, bench_version=bench_version, items=items, arm=arm_fields(arm, models))
    rel = paths.result_rel(spec.id, arm.path_segment(), key)
    return (Path(root) / rel) if root is not None else paths.hot(rel)


def score_path(base: Path, scorer: str) -> Path:
    """``<result_key>.scores/<scorer>.jsonl`` beside the base result file; ``scorer`` = ``"<name>@<version>"``."""
    base = Path(base)
    return base.parent / f"{base.name.removesuffix('.jsonl')}.scores" / f"{scorer}.jsonl"


def read_result(base: Path) -> tuple[dict[str, object], dict[str, ResultRow]]:
    """(header, rows by rid) of a result RowLog and its shards (exact paths: ``n_shards`` from the headers);
    ``({}, {})`` when nothing exists."""
    base = Path(base)
    heads = []
    for p in (base, shard_path(base, 0)):
        try:
            h, _ = read_rowlog(p)
        except FileNotFoundError:
            continue
        if h:
            heads.append(h)
    n_shards = max((int(h.get("n_shards") or 1) for h in heads), default=1)
    files = [base] + ([shard_path(base, i) for i in range(n_shards)] if n_shards > 1 or len(heads) > 1 else [])
    header, raw = read_union(files)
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
        oob = not r.looped and r.finish not in ("stop", None)
        if oob and i in retry:
            merged[i] = retry[i]
        else:
            merged[i] = r
            if oob:
                waiting.add(i)
    return merged, first, waiting


# ------------------------------------------------------------------------------------------------- values
@dataclass(frozen=True)
class ArmValues:
    """One arm's per-item values on the wanted items. ``values`` = merged (first + retry), ``first`` = first pass
    alone; ``clusters`` = item -> document from the rows; ``pending`` = wanted items without a (scored) value;
    ``retry_pending`` = wanted items scored from an out-of-budget first pass whose retry row is missing; ``env`` =
    provenance values seen (``gpu``, ``tf``, ``torch``, ``host``, ``code_commit``, ``backend``, ``served``);
    ``harness_locks`` = distinct locks of the score rows used; ``exists`` = the result file exists; ``notes`` = the
    result header's provenance notes (a migrated file: how it differs from the clean code, DECISIONS #35)."""

    values: dict[str, float]
    clusters: dict[str, str]
    pending: int
    env: dict[str, list[str]]
    first: dict[str, float] = field(default_factory=dict)
    retry_pending: int = 0
    harness_locks: tuple[str | None, ...] = ()
    path: Path | None = None
    result_key: str = ""
    exists: bool = False
    notes: tuple[str, ...] = ()

    def cover(self, order: Sequence[str]) -> int:
        """Length of the prefix of ``order`` that has values."""
        k = 0
        for i in order:
            if i not in self.values:
                break
            k += 1
        return k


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
           bench_version: str, root: Path | None = None) -> ArmValues:
    """The arm's values on ``wanted`` (item ids), read from its exact result file (module doc)."""
    base = result_base(spec, arm, models=models, bench_version=bench_version, root=root)
    header, rows = read_result(base)
    scores: dict[str, dict[str, object]] | None = None
    if spec.scorer is not None:
        from kvt.scoring.base import score_file_name

        _, scores = read_scores(score_path(base, score_file_name(spec.scorer)))
    merged, first_rows, waiting = merge_retry(rows)
    want = set(wanted)
    locks: set[str | None] = set()
    vals, first_vals, clusters = {}, {}, {}
    for i in wanted:
        r = merged.get(i)
        if r is None:
            continue
        clusters[i] = r.doc
        v = _value(r, scores, locks)
        if v is not None:
            vals[i] = v
        f = _value(first_rows[i], scores, set())
        if f is not None:
            first_vals[i] = f
    used = [merged[i] for i in wanted if i in merged]
    return ArmValues(values=vals, clusters=clusters, pending=sum(1 for i in wanted if i not in vals),
                     env=_env(header, used, arm) if header else {}, first=first_vals,
                     retry_pending=sum(1 for i in waiting if i in want and i in vals),
                     harness_locks=tuple(sorted(locks, key=lambda x: (x is None, x or ""))), path=base,
                     result_key=str(header.get("result_key") or base.name.removesuffix(".jsonl")),
                     exists=bool(header), notes=tuple(str(x) for x in header.get("notes") or ()))  # type: ignore[union-attr]
