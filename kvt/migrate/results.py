"""Legacy eval rows -> result RowLogs ``results/<eval>/<arm_seg>/<result_key>.jsonl`` (SCHEMAS.md section 3) and legacy
score rows -> score RowLogs ``<result_key>.scores/<scorer>@<version>.jsonl`` (section 9), under the new keys.

**Which rows.** Exactly what the old plot read for an (eval, arm): for generated evals the first-pass file old
``reason_ci.discover`` picks (:func:`kvt.migrate.legacy.discover`) plus its out-of-budget retry file; for choice evals
the evaluate-benchmark cache rows of the arm's components (old ``analysis._rowvals``); for traces the unique trace file
of old ``task_stage2.trace_file``. Rows of items outside the eval's item set are dropped and counted.

**Row mapping** (old ``reason.run`` row -> ``ResultRow``): ``finished`` -> ``finish`` stop | length, ``pass`` = first |
retry, ``doc`` = the item's cluster, ``max_new`` = the row's own budget (retry rows) or the first-pass budget;
``gen_ids`` only on task-split rows (traces and SFT ``eval_rows`` targets), re-tokenised from the text when the old row
has none (the old trace builder re-encoded the text too; counted). Generated rows carry no ``pred`` / ``correct``: the
eval's scorer fills them (letter evals: the new letter scorer re-parses the stored text, as the old readers did at read
time; free text: the migrated legacy score rows). Choice rows: ``pred`` / ``gold`` = the option letters of the old
option indices, ``option_nll`` (option-text format) / ``option_mass`` (letters).

**Headers.** ``result_key`` from the eval, its bench version, the item set, the globals it reads and the arm's keyed
fields; the backend of a native row file is what served it: local ``hf``; the OpenRouter endpoint of the old
``api.provider`` tag; or the pair's declared legacy multi-provider set. ``code_commit`` / ``env`` = ``legacy``;
``notes`` name the legacy files.

**Scores.** Legacy score rows of the plotted scorer key (DevEval ``deveval-score-v2-clean`` + its ``arm_key``; BCB /
MATH-500 ``<version>+env-<lock>``; QMSum ``qmsum-score-v1``) become ``ScoreRow``s keyed (id, pass, text_sha); the
value is the old ``gen_analyze.score_of`` (``score`` when present, else ``pass``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.config.keys import arm_fields, plain, result_globals, result_key
from kvt.config.schema import EvalSpec, GlobalsConfig, ModelSpec, OpenRouterEndpoint
from kvt.evals.base import RESULTS_FORMAT, SCORES_FORMAT, ArmId, BenchItem, ItemSet, ResultHeader, ResultRow, ScoreRow
from kvt.migrate.answers import backend_of_endpoints, endpoint_of_tag
from kvt.migrate.legacy import ScoreFileRule, read_reason, score_rows, text_sha256
from kvt.scoring.base import score_file_name, scorer_info
from kvt.scoring.common import text_sha
from kvt.store.rowlog import RowLog

LEGACY = "legacy"
LETTERS = "ABCDEFGHIJ"


class ResultMigrationError(ValueError):
    """Legacy rows that cannot be filed under the new keys as they are."""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass(frozen=True)
class EvalTarget:
    """One new result file: the eval, its item set (+ the items), the bench version, the arm and the globals.
    ``backend_identity`` overrides the arm's declared backend in the key (a legacy file served elsewhere)."""

    spec: EvalSpec
    items_set: ItemSet
    items: Sequence[BenchItem]
    bench_version: str
    arm: ArmId
    rules: GlobalsConfig
    backend_identity: Mapping[str, object] | None = None

    def keyed_arm(self, models: Mapping[str, ModelSpec]) -> dict[str, object]:
        af = arm_fields(self.arm, models)
        if self.backend_identity is not None and "backend" in af:
            af["backend"] = dict(self.backend_identity)
        return af

    def key(self, models: Mapping[str, ModelSpec]) -> str:
        return result_key(spec=self.spec, bench_version=self.bench_version, items=self.items_set,
                          arm=self.keyed_arm(models), sampling=models[self.arm.model].sampling, rules=self.rules)

    def base(self, models: Mapping[str, ModelSpec], root: Path) -> Path:
        return Path(root) / paths.result_rel(self.spec.id, self.arm.path_segment(), self.key(models))


@dataclass
class Converted:
    """Rows of one target (first and retry passes), the header extras and a report."""

    rows: list[ResultRow]
    served_pin: Mapping[str, str] | None = None
    notes: tuple[str, ...] = ()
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
    ``retok`` (task-split targets) re-tokenises texts of rows without ``gen_ids``."""
    by_id = {it.id: it for it in t.items}
    counts = {"outside_items": 0, "retokenized": 0, "rows_first": 0, "rows_retry": 0}
    rows: list[ResultRow] = []
    served_pin = None
    used: dict[str, OpenRouterEndpoint] = {}
    task_split = t.items_set != "eval"
    for path, pass_ in ((first, "first"), (retry, "retry")):
        if path is None:
            continue
        head, legacy = read_reason(path)
        settings = head.get("settings") or {}
        ep = rule.openrouter(settings)
        if ep is not None:
            used[ep.name] = ep
        for rid, r in legacy.items():
            item = by_id.get(rid)
            if item is None:
                counts["outside_items"] += 1
                continue
            gen_ids = r.get("gen_ids") if task_split else None
            if task_split and gen_ids is None and retok is not None:
                gen_ids = retok(r["text"])
                counts["retokenized"] += 1
            if ep is not None:
                served = {"slug": str((r.get("api") or {}).get("model") or "unknown"), "provider": ep.provider,
                          "quantization": ep.quantization}
                served_pin = served_pin or dict(served)
            else:
                served = {"revision": rule.revision or LEGACY, "gpu": LEGACY, "tf": LEGACY, "torch": LEGACY}
            rows.append(ResultRow(
                id=rid, doc=item.doc, arm=t.arm.label, pass_=pass_, pred=None,  # type: ignore[arg-type]
                gold=item.gold or None, correct=None, score=None, finish="stop" if r["finished"] else "length",
                looped=bool(r.get("looped")), think_closed=bool(r.get("think_closed")),
                think_tokens=int(r.get("think_tokens") or 0), gen_tokens=int(r["gen_tokens"]),
                prompt_tokens=int(r["prompt_tokens"]), context_tokens=int(r.get("context_tokens") or 0),
                max_new=int(r.get("max_new") or settings["max_new"]), text=str(r["text"]),
                gen_ids=None if gen_ids is None else tuple(int(x) for x in gen_ids), option_nll=None,
                option_mass=None, sampler=str(r.get("sampler") or t.rules.sampling.sampler), served=served))
            counts[f"rows_{pass_}"] += 1
    out = Converted(rows=rows, served_pin=served_pin, report=dict(counts),
                    notes=tuple(f"legacy {p}: {f}" for p, f in (("first", first), ("retry", retry)) if f))
    if used:
        out.report["backend"] = backend_of_endpoints(list(used.values()), declared_legacy,
                                                     rule.endpoints or {}).identity()
    return out


# ------------------------------------------------------------------------------------------------- choice rows
def convert_choice(t: EvalTarget, cache: Mapping[str, Mapping[str, Any]], *, source: str = "") -> Converted:
    """Choice rows from the selected legacy cache rows (exact_id -> {components, value})."""
    by_id = {it.id: it for it in t.items}
    counts = {"outside_items": 0, "rows_first": 0}
    rows = []
    for eid, entry in cache.items():
        item = by_id.get(eid)
        if item is None:
            counts["outside_items"] += 1
            continue
        v = entry["value"]
        gold = LETTERS[int(v["label"])] if v.get("label") is not None else item.gold
        if gold != item.gold:
            raise ResultMigrationError(f"{t.spec.id} {eid}: legacy gold {gold} != item gold {item.gold}")
        nll = v.get("choice_nll")
        rows.append(ResultRow(
            id=eid, doc=item.doc, arm=t.arm.label, pass_="first",
            pred=None if v.get("predicted") is None else LETTERS[int(v["predicted"])], gold=gold,
            correct=bool(v["correct"]), score=None, finish=None, looped=False, think_closed=False, think_tokens=0,
            gen_tokens=0, prompt_tokens=0, context_tokens=0, max_new=None, text=None, gen_ids=None,
            option_nll=tuple(float(x) for x in nll) if (t.spec.format == "option_nll" and nll is not None) else None,
            option_mass=(None if v.get("option_mass") is None else float(v["option_mass"]))
            if t.spec.format == "letters" else None, sampler=None, served={}))
        counts["rows_first"] += 1
    return Converted(rows=rows, report=dict(counts),
                     notes=(f"legacy cache: {source}", "legacy choice caches recorded no token counts (0)"))


# ------------------------------------------------------------------------------------------------- writing
def header(t: EvalTarget, models: Mapping[str, ModelSpec], conv: Converted) -> dict[str, object]:
    return plain(ResultHeader(
        format=RESULTS_FORMAT, result_key=t.key(models), eval_id=t.spec.id, bench=t.spec.bench,
        bench_version=t.bench_version, items=t.items_set, protocol=t.spec.protocol(), arm=t.keyed_arm(models),
        arm_label=t.arm.label, shard=None, n_shards=1, code_commit=LEGACY,
        env={"gpu": LEGACY, "tf": LEGACY, "torch": LEGACY, "host": LEGACY}, served_pin=conv.served_pin,
        created=now(), globals=t.rules.part(*result_globals(t.spec), sampling=models[t.arm.model].sampling),
        notes=conv.notes))  # type: ignore[return-value]


def write_rows(t: EvalTarget, conv: Converted, models: Mapping[str, ModelSpec], *, root: Path) -> tuple[Path, list[str]]:
    """Append the converted rows to the target's RowLog (an existing file must carry the same key; rows already present
    are kept, so re-running is a no-op). Returns (base path, rids whose stored row differs from this conversion's: one
    native file is shared by every pair of its model, so two legacy studies may disagree)."""
    base = t.base(models, root)
    conflicts = []
    with RowLog(base, header(t, models, conv)) as log:
        have = log.rows()
        for r in sorted(conv.rows, key=lambda x: (x.pass_ != "first", x.id)):
            row, old = r.to_json(), have.get(r.rid)
            if old is None:
                log.append(row)
            elif {k: v for k, v in old.items() if k != "served"} != {k: v for k, v in row.items() if k != "served"}:
                conflicts.append(r.rid)
    return base, conflicts


# ------------------------------------------------------------------------------------------------- scores
@dataclass(frozen=True)
class LegacyScorer:
    """The plotted legacy key of one scorer and where its rows live (``SCORERS[...].legacy_version`` + the old
    ``+env-<lock>`` suffix = the new ``harness_lock``)."""

    scorer: str
    rule: ScoreFileRule
    harness_lock: str | None


def legacy_scorer(name: str, *, lock: str | None) -> LegacyScorer:
    """The legacy score-file rule of a registered scorer (DevEval: sibling file, keyed by arm; BCB / MATH-500 key =
    ``<legacy_version>+env-<lock>``; QMSum judge ``scorer_version`` field)."""
    v = scorer_info(name).legacy_version
    if v is None:
        raise ResultMigrationError(f"scorer {name} has no legacy score files")
    if name == "deveval":
        return LegacyScorer(name, ScoreFileRule(sibling=True, field="scorer", value=v, arm_keyed=True), lock)
    if name in ("bcb", "math500"):
        if lock is None:
            raise ResultMigrationError(f"{name}: the plotted legacy key needs its env lock")
        return LegacyScorer(name, ScoreFileRule(sibling=False, field="scorer", value=f"{v}+env-{lock}"), lock)
    if name == "qmsum_judge":
        return LegacyScorer(name, ScoreFileRule(sibling=False, field="scorer_version", value=v), None)
    raise ResultMigrationError(f"no legacy score rule for {name}")


def convert_scores(rows: Sequence[ResultRow], files: Mapping[str, Path],
                   ls: LegacyScorer) -> tuple[list[ScoreRow], dict[str, int]]:
    """Score rows of the migrated rows (``files`` = pass -> the legacy result file that pass came from)."""
    name = score_file_name(ls.scorer)
    out, counts = [], {"scored": 0, "unscored": 0, "missing_judgment": 0}
    legacy = {p: score_rows(f, ls.rule) for p, f in files.items()}
    for r in rows:
        if r.text is None:
            continue
        s = legacy.get(r.pass_, {}).get((r.id, text_sha256(r.text)))
        if s is None or (s.get("score") is None and "pass" not in s):
            counts["unscored" if s is None else "missing_judgment"] += 1
            continue
        value = float(s["score"]) if s.get("score") is not None else float(bool(s["pass"]))
        detail = {k: v for k, v in s.items() if k not in ("id", "text_sha256", "pass", "score")}
        out.append(ScoreRow(id=r.id, pass_=r.pass_, text_sha=text_sha(r.text), scorer=name,  # type: ignore[arg-type]
                            harness_lock=ls.harness_lock, correct=bool(s["pass"]) if "pass" in s else None,
                            score=value, detail=detail))
        counts["scored"] += 1
    return out, counts


def write_scores(base: Path, result_key_: str, ls: LegacyScorer, scores: Sequence[ScoreRow],
                 rules: GlobalsConfig) -> Path:
    """The score RowLog of the migrated rows; its header carries the scorer's globals settings like a new one."""
    from kvt.analysis.results import SCORE_KEY_FIELDS, score_path

    name = score_file_name(ls.scorer)
    out = score_path(base, name)
    head = {"format": SCORES_FORMAT, "result_key": result_key_, "scorer": name, "harness_lock": ls.harness_lock,
            "settings": dict(rules.scorers.get(ls.scorer, {})), "created": now()}
    with RowLog(out, head, key_fields=SCORE_KEY_FIELDS) as log:
        have = log.rows()
        for s in scores:
            if s.rid not in have:
                log.append(s.to_json())
    return out
