"""The score step body: score every not-yet-scored row of one result file and append to
``<result_key>.scores/<scorer>@<version>.jsonl``.

Incremental and kill-safe: a row is scored iff no score row with its (id, pass, text_sha) exists. The file header
pins ``(format, result_key, scorer, harness_lock)``, so rows from another scorer environment are refused, never
mixed."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from kvt.analysis.results import SCORE_KEY_FIELDS, read_result, score_path
from kvt.config.schema import EvalSpec, GlobalsConfig
from kvt.evals.base import SCORES_FORMAT, BenchItem, ScoreRow
from kvt.scoring.base import LENIENT, score_file_name, scorer_fn, scorer_info, scorer_module
from kvt.scoring.common import Reply, text_sha
from kvt.store.rowlog import RowLog

__all__ = ["ScoreSummary", "score_result"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoreSummary:
    """Counts of one score step: ``rows`` scorable (within ``ids``), ``had`` already scored, ``new`` scored now,
    ``pending`` still unscored."""

    path: Path
    scorer: str
    harness_lock: str | None
    rows: int
    had: int
    new: int
    pending: int


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def score_result(spec: EvalSpec, base: Path, *, items: Mapping[str, BenchItem], rules: GlobalsConfig,
                 harness: Path | None = None, ids: Collection[str] | None = None, lenient: bool = False,
                 rids: Collection[str] | None = None,
                 **options: object) -> ScoreSummary:
    """Score the result file ``base`` (+ shards) of eval ``spec``; ``ids`` restricts to those items, ``lenient``
    writes the scorer's format-lenient side score instead, and ``rids`` can restrict exact result rows within those
    items. ``options`` = run-time scorer objects (never settings)."""
    if spec.scorer is None:
        raise ValueError(f"{spec.id}: no scorer (choice rows are scored in run; traces are never scored)")
    info = scorer_info(spec.scorer)
    module = scorer_module(spec.scorer)
    score_fn = cast(Callable[..., Iterator[ScoreRow]], scorer_fn(spec.scorer))
    name = score_file_name(spec.scorer)
    if lenient:
        if spec.scorer not in LENIENT:
            raise ValueError(f"{spec.id}: scorer {spec.scorer!r} has no lenient score")
        score_fn, name = module.score_lenient, LENIENT[spec.scorer]
    settings = dict(rules.scorers.get(spec.scorer, {}))
    header, rows = read_result(base)
    if not header:
        raise FileNotFoundError(f"{base}: no result rows to score")
    if header.get("eval_id") != spec.id:
        raise ValueError(f"{base}: result file of eval {header.get('eval_id')!r}, not {spec.id!r}")
    if info.harness and harness is None:
        from kvt.scoring.harness import default_env

        harness = default_env(spec.scorer)
    lock = module.harness_lock(harness)
    reply = Reply.of(header, spec)
    wanted = [r for r in rows.values() if r.text is not None and r.finish is not None
              and (ids is None or r.id in ids) and (rids is None or r.rid in rids)]
    out = score_path(base, name)
    head = {"format": SCORES_FORMAT, "result_key": header["result_key"], "scorer": name, "harness_lock": lock,
            "settings": settings, "created": _now()}
    with RowLog(out, head, key_fields=SCORE_KEY_FIELDS) as slog:
        have = slog.present()
        todo = [r for r in wanted if f"{r.id}|{r.pass_}|{text_sha(r.text or '')}" not in have]
        new = 0
        if info.endpoint is not None and "served_pin" not in options:
            # an endpoint scorer keeps the served endpoint of the file's first judged row (drift is refused)
            options["served_pin"] = next((d["served"] for d in (row.get("detail") for row in slog.rows().values())
                                          if isinstance(d, Mapping) and d.get("served")), None)
        if todo:
            for sr in score_fn(todo, items, harness=harness, reply=reply, **settings, **options):
                if sr.scorer != name or sr.harness_lock != lock:
                    raise RuntimeError(f"{name}: scorer yielded a row of {sr.scorer} / lock {sr.harness_lock}")
                new += int(slog.append(sr.to_json()))
        present = slog.present()
    pending = sum(1 for r in wanted if f"{r.id}|{r.pass_}|{text_sha(r.text or '')}" not in present)
    if pending:
        log.warning("%s: %d of %d rows still unscored", out, pending, len(wanted))
    return ScoreSummary(path=out, scorer=name, harness_lock=lock, rows=len(wanted), had=len(wanted) - len(todo),
                        new=new, pending=pending)
