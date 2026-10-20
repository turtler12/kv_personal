"""Legacy eval rows -> result RowLogs ``results/<eval>/<arm_seg>/<result_key>.jsonl`` (SCHEMAS.md section 3) and legacy
score rows -> score RowLogs ``<result_key>.scores/<scorer>@<version>.jsonl`` (section 9).

**Which rows.** Exactly what the old plot read for an (eval, arm): for generated evals the first-pass file old
``reason_ci.discover`` picks (:func:`kvt.migrate.legacy.discover`) plus its out-of-budget retry file; for choice evals
the evaluate-benchmark cache rows of the arm's components (old ``analysis._rowvals``: benchmark key, dtype, arm label,
model id / mapper digest); for traces the unique trace file of old ``task_stage2.trace_file``. Rows of items outside
the eval's item set are dropped (the old readers dropped them too) and counted.

**Row mapping** (old ``reason.run`` row -> ``ResultRow``): ``finished`` -> ``finish`` stop | length, ``pass`` = first
(first-pass file) | retry (retry file), ``doc`` = the item's cluster, ``max_new`` = the row's own budget (retry rows) or
the first-pass budget, ``gen_ids`` kept where the old row has them; traces / task-split rows without them are
re-tokenised from the text with the receiver tokenizer (the old trace builder re-encoded the text too; counted).
Letter benches get ``pred`` / ``correct`` re-parsed from the stored text with the bench's own parser (the old readers
re-extracted at read time as well); free-text benches leave them to the scorer. Choice rows: ``pred`` / ``gold`` =
the option letters of the old option indices, ``option_nll`` (option-text format) / ``option_mass`` (letters).

**Headers.** ``result_key`` from the eval, its bench version, the item set and the arm's keyed fields; the backend of a
native row file is what served it: local ``hf``; the OpenRouter endpoint of the old ``api.provider`` tag; or, for a
model the pair declares in ``backends.legacy["native:<model>"]``, that legacy multi-provider set (every file of it). ``code_commit`` = ``legacy`` and
``env`` values ``legacy`` (the old files did not record them); OpenRouter files pin the served dated slug of their
first row.

**Scores.** Legacy score rows of the plotted scorer key (DevEval ``deveval-score-v2-clean`` + its ``arm_key``; BCB /
MATH-500 ``<version>+env-<lock>``; QMSum ``qmsum-score-v1``) become ``ScoreRow``s keyed (id, pass, text_sha); the
value is the old ``gen_analyze.score_of`` (``score`` when present, else ``pass``). A score row whose text hash does not
match the migrated row's text is refused. Letter evals had no score files: they are scored by the new letter scorer
(``kvt.scoring.score.score_result``), which re-parses exactly as the old analyzers did.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import EvalSpec, ModelSpec, OpenRouterEndpoint
from kvt.evals.base import RESULTS_FORMAT, SCORES_FORMAT, ArmId, BenchItem, ItemSet, ResultRow, ScoreRow
from kvt.evals.benches.extract import final_part, letter_extractor
from kvt.migrate.answers import backend_of_endpoints, endpoint_of_tag
from kvt.migrate.legacy import ScoreFileRule, read_reason, score_rows, text_sha256
from kvt.models.chat import ChatFormat
from kvt.scoring.base import score_file_name
from kvt.scoring.common import text_sha
from kvt.store.rowlog import RowLog

LEGACY = "legacy"
LETTERS = "ABCDEFGHIJ"
ENGINE_SAMPLER = "continuous-v1"


class ResultMigrationError(ValueError):
    """Legacy rows that cannot be filed under the new keys as they are."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass(frozen=True)
class EvalTarget:
    """One new result file: the eval, its item set (+ the items in order), the bench (parser / version) and the arm.
    ``backend_identity`` overrides the arm's declared backend in the key (a legacy file served elsewhere)."""

    spec: EvalSpec
    items_set: ItemSet
    items: Sequence[BenchItem]
    bench_version: str
    letter: bool
    arm: ArmId
    fmt: ChatFormat | None = None              # the decoding model's chat format (generated rows)
    backend_identity: Mapping[str, object] | None = None

    def keyed_arm(self, models: Mapping[str, ModelSpec]) -> dict[str, object]:
        af = arm_fields(self.arm, models)
        if self.backend_identity is not None and "backend" in af:
            af["backend"] = dict(self.backend_identity)
        return af

    def key(self, models: Mapping[str, ModelSpec]) -> str:
        return result_key(spec=self.spec, bench_version=self.bench_version, items=self.items_set,
                          arm=self.keyed_arm(models))

    def base(self, models: Mapping[str, ModelSpec], root: Path | None = None) -> Path:
        rel = paths.result_rel(self.spec.id, self.arm.path_segment(), self.key(models))
        return (Path(root) / rel) if root is not None else paths.hot(rel)


@dataclass
class Converted:
    """Rows of one target (first and retry passes), the header extras and a report."""

    rows: list[ResultRow]
    served_pin: Mapping[str, str] | None = None
    report: dict[str, object] = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------- generated rows
@dataclass(frozen=True)
class ServedRule:
    """How the ``served`` provenance of a legacy row is filled: local rows record the model revision; OpenRouter rows
    the endpoint of the old provider tag and the served dated slug."""

    revision: str | None = None
    endpoints: Mapping[str, OpenRouterEndpoint] | None = None
    model: str | None = None

    def openrouter(self, settings: Mapping[str, Any]) -> OpenRouterEndpoint | None:
        api = settings.get("api")
        if not isinstance(api, Mapping):
            return None
        if self.endpoints is None or self.model is None:
            raise ResultMigrationError("an OpenRouter result file needs the endpoints and the model name")
        return endpoint_of_tag(str(api.get("provider")), self.endpoints, self.model)


def convert_generated(t: EvalTarget, first: Path, retry: Path | None, *, rule: ServedRule,
                      retok: Callable[[str], list[int]] | None, declared_legacy: Sequence[str] | None = None) -> Converted:
    """The rows of one generated (or traces) eval target from its legacy first-pass (+ retry) file (module doc).
    ``retok`` (traces / task-split targets) re-tokenises texts of rows without ``gen_ids``."""
    by_id = {it.id: it for it in t.items}
    counts = {"outside_items": 0, "retokenized": 0, "first": 0, "retry": 0, "letter_changed": 0}
    rows: list[ResultRow] = []
    served_pin = None
    used_eps: dict[str, OpenRouterEndpoint] = {}
    for path, pass_ in ((first, "first"), (retry, "retry")):
        if path is None:
            continue
        head, legacy = read_reason(path)
        settings = head.get("settings") or {}
        ep = rule.openrouter(settings)
        if ep is not None:
            used_eps[ep.name] = ep
        budget = int(settings["max_new"])
        for rid, r in legacy.items():
            item = by_id.get(rid)
            if item is None:
                counts["outside_items"] += 1
                continue
            finished = bool(r["finished"])
            pred, correct = None, None
            if t.letter:
                assert t.fmt is not None
                pred = letter_extractor()(final_part(r["text"], t.fmt)) if finished else None
                correct = bool(finished and pred is not None and pred == item.gold)
                counts["letter_changed"] += int(bool(correct) != bool(r.get("correct")))
            gen_ids = r.get("gen_ids")
            if gen_ids is None and retok is not None:
                gen_ids = retok(r["text"])
                counts["retokenized"] += 1
            if ep is not None:
                api = r.get("api") or {}
                served = {"slug": str(api.get("model") or "unknown"), "provider": ep.provider,
                          "quantization": ep.quantization}
                if served_pin is None:
                    served_pin = dict(served)
            else:
                served = {"revision": rule.revision or LEGACY, "gpu": LEGACY, "tf": LEGACY, "torch": LEGACY}
            rows.append(ResultRow(
                id=rid, doc=item.doc, arm=t.arm.label, pass_=pass_, pred=pred,  # type: ignore[arg-type]
                gold=item.gold or None, correct=correct, score=None, finish="stop" if finished else "length",
                looped=bool(r.get("looped")), think_closed=bool(r.get("think_closed")),
                think_tokens=int(r.get("think_tokens") or 0), gen_tokens=int(r["gen_tokens"]),
                prompt_tokens=int(r["prompt_tokens"]), context_tokens=int(r.get("context_tokens") or 0),
                max_new=int(r.get("max_new") or budget), text=str(r["text"]),
                gen_ids=None if gen_ids is None else tuple(int(x) for x in gen_ids), option_nll=None,
                option_mass=None, sampler=str(r.get("sampler") or ENGINE_SAMPLER), served=served))
            counts[pass_] += 1
    out = Converted(rows=rows, served_pin=served_pin, report=dict(counts))
    if used_eps:
        out.report["endpoints"] = sorted(used_eps)
        out.report["backend"] = backend_of_endpoints(list(used_eps.values()), declared_legacy,
                                                     rule.endpoints or {})
    return out


# ------------------------------------------------------------------------------------------------- choice rows
def convert_choice(t: EvalTarget, cache: Mapping[str, Mapping[str, Any]]) -> Converted:
    """Choice rows from the selected legacy cache rows (exact_id -> {components, value})."""
    by_id = {it.id: it for it in t.items}
    counts = {"outside_items": 0, "first": 0, "gold_mismatch": 0}
    rows = []
    for eid, entry in cache.items():
        item = by_id.get(eid)
        if item is None:
            counts["outside_items"] += 1
            continue
        v = entry["value"]
        pred = None if v.get("predicted") is None else LETTERS[int(v["predicted"])]
        gold = LETTERS[int(v["label"])] if v.get("label") is not None else item.gold
        if gold != item.gold:
            counts["gold_mismatch"] += 1
            raise ResultMigrationError(f"{t.spec.id} {eid}: legacy gold {gold} != item gold {item.gold}")
        nll = v.get("choice_nll")
        rows.append(ResultRow(
            id=eid, doc=item.doc, arm=t.arm.label, pass_="first", pred=pred, gold=gold, correct=bool(v["correct"]),
            score=None, finish=None, looped=False, think_closed=False, think_tokens=0, gen_tokens=0, prompt_tokens=0,
            context_tokens=0, max_new=None, text=None, gen_ids=None,
            option_nll=tuple(float(x) for x in nll) if (t.spec.format == "option_nll" and nll is not None) else None,
            option_mass=(None if v.get("option_mass") is None else float(v["option_mass"]))
            if t.spec.format == "letters" else None,
            sampler=None, served={}))
        counts["first"] += 1
    return Converted(rows=rows, report=dict(counts, note="legacy choice caches recorded no token counts (0)"))


# ------------------------------------------------------------------------------------------------- writing
def header(t: EvalTarget, models: Mapping[str, ModelSpec], served_pin: Mapping[str, str] | None) -> dict[str, object]:
    return {"format": RESULTS_FORMAT, "result_key": t.key(models), "eval_id": t.spec.id, "bench": t.spec.bench,
            "bench_version": t.bench_version, "items": t.items_set, "protocol": t.spec.protocol(),
            "arm": t.keyed_arm(models), "arm_label": t.arm.label, "shard": None, "n_shards": 1,
            "code_commit": LEGACY, "env": {"gpu": LEGACY, "tf": LEGACY, "torch": LEGACY, "host": LEGACY},
            "served_pin": None if served_pin is None else dict(served_pin), "created": _now()}


def write_rows(t: EvalTarget, conv: Converted, models: Mapping[str, ModelSpec], *,
               root: Path | None = None) -> tuple[Path, list[str]]:
    """Append the converted rows to the target's RowLog (an existing file must carry the same key; rows already
    present are kept, so re-running is a no-op). Returns (base path, rids whose stored row differs from this
    conversion's: one native file is shared by every pair of its model, so two legacy studies may disagree)."""
    base = t.base(models, root)
    conflicts = []
    with RowLog(base, header(t, models, conv.served_pin)) as log:
        have = log.rows()
        for r in sorted(conv.rows, key=lambda x: (x.pass_ != "first", x.id)):
            row = r.to_json()
            old = have.get(r.rid)
            if old is not None:
                if {k: v for k, v in old.items() if k != "served"} != {k: v for k, v in row.items() if k != "served"}:
                    conflicts.append(r.rid)
                continue
            log.append(row)
    return base, conflicts


# ------------------------------------------------------------------------------------------------- scores
@dataclass(frozen=True)
class LegacyScorer:
    """The plotted legacy key of one scorer and where its rows live (``kvt.scoring.base.SCORERS[...].legacy_version``
    + the old ``+env-<lock>`` suffix = the new ``harness_lock``)."""

    scorer: str                       # new registry name
    rule: ScoreFileRule
    harness_lock: str | None


def legacy_scorer(name: str, *, lock: str | None) -> LegacyScorer:
    """The legacy score-file rule of a registered scorer (DevEval: sibling file, keyed by arm; BCB / MATH-500 key =
    ``<legacy_version>+env-<lock>``; QMSum judge ``scorer_version`` field)."""
    from kvt.scoring.base import scorer_info

    info = scorer_info(name)
    if info.legacy_version is None:
        raise ResultMigrationError(f"scorer {name} has no legacy score files")
    if name == "deveval":
        return LegacyScorer(name, ScoreFileRule(sibling=True, field="scorer", value=info.legacy_version,
                                                arm_keyed=True), lock)
    if name in ("bcb", "math500"):
        if lock is None:
            raise ResultMigrationError(f"{name}: the plotted legacy key needs its env lock")
        return LegacyScorer(name, ScoreFileRule(sibling=False, field="scorer",
                                                value=f"{info.legacy_version}+env-{lock}"), lock)
    if name == "qmsum_judge":
        return LegacyScorer(name, ScoreFileRule(sibling=False, field="scorer_version", value=info.legacy_version),
                            None)
    raise ResultMigrationError(f"no legacy score rule for {name}")


def convert_scores(rows: Sequence[ResultRow], files: Mapping[str, Path], ls: LegacyScorer) -> tuple[list[ScoreRow],
                                                                                                      dict[str, int]]:
    """Score rows of the migrated rows (``files`` = pass -> the legacy result file that pass came from)."""
    name = score_file_name(ls.scorer)
    out, counts = [], {"scored": 0, "unscored": 0, "missing_judgment": 0}
    legacy = {p: score_rows(f, ls.rule) for p, f in files.items()}
    for r in rows:
        if r.text is None:
            continue
        s = legacy.get(r.pass_, {}).get((r.id, text_sha256(r.text)))
        if s is None:
            counts["unscored"] += 1
            continue
        if s.get("score") is None and "pass" not in s:
            counts["missing_judgment"] += 1
            continue
        sha = text_sha(r.text)
        if str(s["text_sha256"])[:16] != sha:
            raise ResultMigrationError(f"{r.id}|{r.pass_}: legacy score text hash does not match the row")
        value = float(s["score"]) if s.get("score") is not None else float(bool(s["pass"]))
        correct = bool(s["pass"]) if "pass" in s else None
        detail = {k: v for k, v in s.items() if k not in ("id", "text_sha256", "pass", "score")}
        out.append(ScoreRow(id=r.id, pass_=r.pass_, text_sha=sha, scorer=name, harness_lock=ls.harness_lock,  # type: ignore[arg-type]
                            correct=correct, score=value, detail=detail))
        counts["scored"] += 1
    return out, counts


def write_scores(base: Path, result_key_: str, ls: LegacyScorer, scores: Sequence[ScoreRow]) -> Path:
    from kvt.analysis.results import SCORE_KEY_FIELDS, score_path

    name = score_file_name(ls.scorer)
    out = score_path(base, name)
    head = {"format": SCORES_FORMAT, "result_key": result_key_, "scorer": name, "harness_lock": ls.harness_lock,
            "created": _now()}
    with RowLog(out, head, key_fields=SCORE_KEY_FIELDS) as log:
        for s in scores:
            log.append(s.to_json())
    return out


__all__ = ["Converted", "EvalTarget", "LegacyScorer", "ResultMigrationError", "ServedRule", "convert_choice",
           "convert_generated", "convert_scores", "header", "legacy_scorer", "write_rows", "write_scores"]
