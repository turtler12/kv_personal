"""The config-driven bar plot of a ``[[plots]]`` entry: one bar group per eval, 95% document-clustered bootstrap CIs,
paired statistics on the items common to the compared arms (``-withbreakdown``: one sub-group per ``plot_split`` value).

:func:`build_table` computes every number, :func:`write_csv` writes the tidy table and :func:`draw` renders the PNG
from that CSV only; the line plots :func:`render_by_length` (score vs prefill length) and :func:`render_by_bucket` (score
vs each split eval's ``plot_split`` category) draw one panel per eval and colour lines by arm (:data:`LINE_ROLES`).
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from kvt.analysis.results import ArmValues, ItemList, pairing, values
from kvt.analysis.stats import ClusterBoot, Stat
from kvt.config.keys import h16
from kvt.config.schema import (
    EvalRegistry,
    EvalSpec,
    GlobalsConfig,
    JobConfig,
    MethodConfig,
    ModelSpec,
    PairConfig,
    PipelineConfig,
    PlotConfig,
    PlotStats,
)
from kvt.evals.base import ArmId
from kvt.evals.lengths import ItemLength, pair_window

__all__ = ["Bar", "Group", "PairArtifacts", "PlotInputs", "Table", "anchor_flags", "breakdown_path", "build_table",
           "by_bucket_path", "by_length_path", "draw", "draw_by_bucket", "draw_by_length", "job_evals", "length_spans",
           "plot", "read_csv", "render", "render_by_bucket", "render_by_length", "trained_len", "write_csv"]

Phase = Literal["screen", "full"]
Role = Literal["source", "map", "control", "extra", "receiver", "qonly"]
PENDING = "-"  # an arm whose map / control has no artifact yet

SECTIONS = {"short": "short context", "long": "long context"}  # EvalSpec.input -> section header
RECEIVER_HUES = ("#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00")  # Okabe-Ito, one per receiver
MAP_TINTS = (0.55, 0.3, 0.75)  # 1st / 2nd / 3rd generic map of a pair: tints of its hue
HATCH = {"task": "//", "control": "xx"}
EXTRA_NATIVE_COLOR = "#9e9e9e"
QONLY_COLOR = "#404040"
BUCKET_EDGES = tuple(round(1024 * 2 ** (k + 0.5)) for k in range(11))  # 1.4k ... 1.4M: by-length start buckets between
#   the power-of-2 nominal lengths (RULER 4k / 8k / 16k each fall inside one bucket)
BY_LENGTH_MIN_N = 15   # items per by-length point: smaller buckets merge with a neighbour (or drop)
BY_LENGTH_EVALS = ("ruler", "mrcr", "locomo", "quality_chat", "longbench2_chat", "gsminf", "longreason",
                   "docmath")   # by-length dataset families, in panel order
LINE_SOURCE = "#0072B2"     # line plots (by-length, -bybucket): source native blue
LINE_RECEIVER = "#C0392B"   # receiver native red
LINE_MAP = "#7B3294"        # map purple
LINE_MAP_SHADES = (LINE_MAP, "#B07CC6", "#40004B", "#D5B3E0")   # 1st / 2nd / ... map arm of a figure
LINE_QONLY = "#808080"      # receiver no-context mid grey (dashed; chance is CHANCE_COLOR solid)
LINE_EXTRA = "#404040"      # another model's native, a control: dark grey
TRAINED_COLOR = "#555555"   # the vertical "map trained <= L" marker of the by-length panels
LINE_ROLES = {"source": (LINE_SOURCE, ":", "o"), "receiver": (LINE_RECEIVER, "--", "o"),
              "qonly": (LINE_QONLY, "--", "v"), "extra": (LINE_EXTRA, ":", "^"),
              "control": (LINE_EXTRA, "-.", "x")}   # role -> (colour, line style, marker); maps: _arm_lines


def by_length_family(dataset: str) -> str | None:
    """The by-length family of ``dataset`` (``<family>`` or a ``<family>_<variant>``), None if not drawn there."""
    return next((f for f in BY_LENGTH_EVALS if dataset == f or dataset.startswith(f + "_")), None)


def _k(t: int) -> str:
    if t >= 1048576 and t % 1048576 == 0:
        return f"{t // 1048576}M"
    return f"{t // 1024}k" if t % 1024 == 0 else f"{t / 1024:.3g}k"


def _edge(tokens: int) -> int:
    """Index of the start bucket of ``tokens`` (0 = ``<= 1.41k``, len(BUCKET_EDGES) = ``> 1.45M``)."""
    return next((j for j, e in enumerate(BUCKET_EDGES) if tokens <= e), len(BUCKET_EDGES))


def _median(xs: Sequence[float]) -> float:
    v = sorted(xs)
    return float(v[len(v) // 2]) if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def length_spans(tokens: Mapping[str, int], min_n: int | None = None) -> dict[str, str]:
    """item -> by-length bucket label: start buckets (one power of two each) merged upward until each holds >= ``min_n``
    items (a short last bucket joins the one before; fewer than ``min_n`` items in all: no buckets)."""
    min_n = BY_LENGTH_MIN_N if min_n is None else min_n
    if len(tokens) < min_n:
        return {}
    by: dict[int, list[str]] = {}
    for i, t in tokens.items():
        by.setdefault(_edge(t), []).append(i)
    spans: list[tuple[int, int, list[str]]] = []   # (first, last start bucket, items)
    cur: list[str] = []
    first = None
    for j in sorted(by):
        first = j if not cur else first
        cur += by[j]
        if len(cur) >= min_n:
            spans.append((first, j, cur))   # type: ignore[arg-type]
            cur = []
    if cur:
        a, _, items = spans.pop()
        spans.append((a, j, items + cur))
    out: dict[str, str] = {}
    for a, b, items in spans:
        lo = BUCKET_EDGES[a - 1] if a else 0
        top = b == len(BUCKET_EDGES)
        label = ("all" if top else f"<={_k(BUCKET_EDGES[b])}") if not lo else f">{_k(lo)}" if top else \
            f"{_k(lo)}-{_k(BUCKET_EDGES[b])}"
        out.update(dict.fromkeys(items, label))
    return out


CHANCE_COLOR = "#b0b0b0"
LENIENT_COLOR = "#d9d9d9"   # strict mean -> format-lenient mean, drawn when it is > 0.01 higher
LENIENT_LABEL = "format-lenient (unboxed answers)"
PARTIAL_LABEL = "partial: mean of the items answered so far (k/N)"
FLAG_COLOR = "#D00000"
FLAG_LABEL = "! map near / above the receiver native or below the source (JSON anchors)"
MIX_FIELDS = ("gpu", "tf", "torch", "code_commit")
MAX_WIDTH_IN = 20.0  # inches


# --- inputs ---
@dataclass(frozen=True)
class PairArtifacts:
    """The fitted artifacts of one pair: map / control name -> ``ArtifactRef``; a missing map is drawn "not fitted"."""

    maps: Mapping[str, object] = field(default_factory=dict)
    controls: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PlotInputs:
    """What the plot reads besides configs: artifacts, item lists, bench versions, roots, and the
    ``lengths_of`` / ``refused_of`` lookups (None: lengths unknown / nothing refused).
    """

    artifacts: Mapping[str, PairArtifacts]
    items_of: Callable[[EvalSpec], ItemList]
    bench_version: Callable[[str], str]
    root: Path | None = None
    configs: Path | None = None
    lengths_of: Callable[[EvalSpec, str], Mapping[str, ItemLength]] | None = None
    refused_of: Callable[[EvalSpec, str], Collection[str]] | None = None


# --- table ---
@dataclass(frozen=True)
class Bar:
    """One bar (or qonly line): the arm's mean over the target items it has, its ``status`` and paired ``diffs``
    (each Stat on its own common items).
    """

    arm: str
    pair: str
    role: Role
    label: str
    face: str
    edge: str
    hatch: str
    stat: Stat | None
    status: str
    env: Mapping[str, Sequence[str]]
    have: int = 0
    want: int = 0
    result_key: str = ""
    diffs: Mapping[str, Stat | None] = field(default_factory=dict)
    retry_pending: int = 0
    notes: tuple[str, ...] = ()
    by_length: Mapping[str, Stat] = field(default_factory=dict)
    trained: int | None = None
    lenient: float | None = None   # the format-lenient side score's mean on the same items
    flags: tuple[str, ...] = ()    # sanity-anchor flags of a map cell (:func:`anchor_flags`); numbers unchanged
    values: Mapping[str, float] = field(default_factory=dict, repr=False, compare=False)  # item -> value (have)

    @property
    def n_label(self) -> str:
        """``n=k`` when complete, else ``n=k/N``."""
        return f"n={self.have}" if self.have == self.want else f"n={self.have}/{self.want}"


@dataclass(frozen=True)
class Group:
    """One eval's bar group: labels, section, n / N, the q-only lines and why it draws no numbers (``refused``)."""

    eval_id: str
    label: str
    detail: str
    dataset: str
    section: str
    reasoning: bool
    output: str
    n: int
    N: int
    clusters: int
    chance: float | None
    bars: tuple[Bar, ...]
    qonly: tuple[Bar, ...]
    scorer: str | None
    harness_lock: str | None
    note: str
    refused: str | None = None
    window: int | None = None
    beyond: int = 0
    over_prefill: int = 0
    buckets: Mapping[str, Mapping[str, float]] = field(default_factory=dict)   # receiver -> by-length bucket -> x
    category: str | None = None   # the ``plot_split`` value of a breakdown sub-group


@dataclass(frozen=True)
class Table:
    plot: str
    phase: Phase
    title: str
    subtitle: tuple[str, ...]
    groups: tuple[Group, ...]
    footer: tuple[str, ...]
    warnings: tuple[str, ...]
    rule_box: str
    inputs_sha: str
    stats: PlotStats
    omitted: tuple[str, ...] = ()
    pairs: Mapping[str, tuple[str, str, int]] = field(default_factory=dict)  # pair -> (source, receiver, window)
    names: Mapping[str, str] = field(default_factory=dict)   # model -> display name
    anchors: tuple[str, ...] = ()   # one line per flagged map cell (:func:`anchor_flags`)

    def to_json(self) -> dict[str, object]:
        def stat(s: Stat | None) -> object:
            return None if s is None else s.to_json()

        def bar(b: Bar) -> dict[str, object]:
            return {"arm": b.arm, "pair": b.pair, "role": b.role, "label": b.label,
                    "status": b.status, "stat": stat(b.stat), "have": b.have, "want": b.want,
                    "result_key": b.result_key, "retry_pending": b.retry_pending,
                    "diffs": {k: stat(v) for k, v in b.diffs.items()}, "env": {k: list(v) for k, v in b.env.items()},
                    "notes": list(b.notes), "by_length": {k: stat(v) for k, v in b.by_length.items()},
                    "trained": b.trained, "lenient": b.lenient, "flags": list(b.flags)}

        return {"plot": self.plot, "phase": self.phase, "title": self.title,
                "inputs_sha": self.inputs_sha, "stats": dataclasses.asdict(self.stats),
                "warnings": list(self.warnings), "anchors": list(self.anchors), "footer": list(self.footer),
                "omitted": list(self.omitted),
                "groups": [{"eval": g.eval_id, "label": g.label, "detail": g.detail, "dataset": g.dataset,
                            "section": g.section, "reasoning": g.reasoning, "output": g.output, "n": g.n, "N": g.N,
                            "screen": g.N < g.n, "clusters": g.clusters, "chance": g.chance, "scorer": g.scorer,
                            "harness_lock": g.harness_lock, "refused": g.refused, "window": g.window,
                            "beyond": g.beyond, "over_prefill": g.over_prefill,
                            "buckets": {r: dict(v) for r, v in g.buckets.items()},
                            **({} if g.category is None else {"category": g.category}),
                            "bars": [bar(b) for b in g.bars],
                            "qonly": [bar(q) for q in g.qonly]} for g in self.groups]}


# --- config helpers ---
def job_evals(jobs: Sequence[JobConfig], registry: EvalRegistry, full: int) -> list[tuple[str, int]]:
    """(eval id, n) over ``jobs`` in first-seen order, the largest n when several jobs run an eval."""
    out: dict[str, int] = {}
    for j in jobs:
        for i in j.eval_ids(registry):
            out[i] = max(out.get(i, 0), j.n_for(registry.evals[i], full))
    return list(out.items())


def merged_job(pipeline: PipelineConfig, pair: str) -> tuple[list[JobConfig], JobConfig]:
    """The pipeline's jobs of ``pair`` merged into one job (first-seen order): what the plot draws of that pair."""
    jobs = [j for j in pipeline.jobs if j.pair == pair]
    if not jobs:
        raise ValueError(f"pair {pair} is in no job of pipeline {pipeline.name} (a plot draws its jobs' evals, arms)")

    def union(attr: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(x for j in jobs for x in getattr(j, attr)))

    return jobs, JobConfig(pair=pair, maps=union("maps"), controls=union("controls"), evals=union("evals"),
                           think=union("think"), arms=union("arms"),
                           natives={k: v for j in jobs for k, v in j.natives.items()})


def trained_len(m: MethodConfig) -> int:
    """The longest sequence a map recipe trains on: its stage-1 doc length and its stage-2 data length."""
    return max(m.stage1.docs.context_len, m.stage2.data.context_len if m.stage2 is not None else 0)


def method_label(m: MethodConfig) -> str:
    return "KVLingo" if m.stage2 is not None else "rel-depth ridge"


def _tint(hex_color: str, f: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(round(c + (255 - c) * f) for c in (r, g, b)))


# --- arm specs ---
@dataclass(frozen=True)
class _ArmSpec:
    arm: ArmId
    key: str  # Bar.arm
    pair: str
    role: Role
    label: str
    face: str
    edge: str
    hatch: str
    missing: str | None  # "not fitted" / "not trained": no artifact
    trained: int | None = None


def _refs(names: Sequence[str], have: Mapping[str, object]) -> dict[str, object]:
    from kvt.evals.arms import ArtifactRef

    return {n: have.get(n) or ArtifactRef(key=PENDING, digest=PENDING) for n in names}


def _name(models: Mapping[str, ModelSpec], model: str) -> str:
    """The display name of a model (``ModelSpec.label``, else its config name)."""
    return models[model].label or model


def _arm_specs(pairs: Sequence[tuple[PairConfig, JobConfig]], spec: EvalSpec, cfg: PlotConfig,
               inp: PlotInputs, registry: EvalRegistry, endpoints: Mapping[str, object],
               models: Mapping[str, ModelSpec], *, many: tuple[bool, bool] = (False, False)
               ) -> tuple[list[_ArmSpec], list[tuple[str, str, str]]]:
    """The bars of one eval over ``pairs`` and the (bar, source native, receiver native) keys of its paired stats."""
    from kvt.evals.arms import resolve_arms

    hues: dict[str, str] = {}
    roles = ("source", "map", "control", "extra", "receiver", "qonly")  # bar order within a pair
    out: list[_ArmSpec] = []
    diffs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for pair, job in pairs:
        hue = hues.setdefault(pair.receiver, RECEIVER_HUES[len(hues) % len(RECEIVER_HUES)])
        arts = inp.artifacts.get(pair.name, PairArtifacts())
        arms = resolve_arms(pair, job, spec, maps=_refs(job.maps, arts.maps),            # type: ignore[arg-type]
                            controls=_refs(job.controls, arts.controls), endpoints=endpoints,  # type: ignore[arg-type]
                            evals=registry)
        S, R = _name(models, pair.source), _name(models, pair.receiver)
        to = f" → {R}" if many[1] else ""
        mine: list[_ArmSpec] = []
        n_generic = 0
        for a in arms:
            if a.kind in ("native", "qonly"):
                key = f"{a.kind}:{a.model}"
                if (("qonly" if a.kind == "qonly" else "natives") not in cfg.arms) or key in seen:
                    continue  # a model's native is drawn once per group
                disp = _name(models, a.model)
                role, face, edge = ("qonly", QONLY_COLOR, QONLY_COLOR) if a.kind == "qonly" else \
                    ("source", "white", "black") if a.model == pair.source else \
                    ("receiver", hue, hue) if a.model == pair.receiver else ("extra", EXTRA_NATIVE_COLOR, "black")
                nc = (f"{R} no-context" if many[1] else "receiver no-context") if a.model == pair.receiver else \
                    f"{disp} no-context"
                label = nc if a.kind == "qonly" else \
                    (f"{S} native" if many[0] else "source native") if role == "source" else \
                    (f"{R} native" if many[1] else "receiver native") if role == "receiver" else f"{disp} native"
                mine.append(_ArmSpec(a, key, pair.name, role, label, face, edge, "", None))
            elif a.kind == "mapped":
                name = a.entry
                method = pair.maps[name].method
                task = method.task() is not None
                if ("task" if task else "generic") not in cfg.arms:
                    continue
                tint = MAP_TINTS[0] if task else MAP_TINTS[n_generic % len(MAP_TINTS)]
                n_generic += not task
                mine.append(_ArmSpec(a, f"{a.label}@{pair.name}", pair.name, "map",
                                     f"{'task map' if task else 'map'} {name}{to}",
                                     _tint(hue, tint), hue, HATCH["task"] if task else "",
                                     "not fitted" if a.map_digest == PENDING else None, trained_len(method)))
            elif "controls" in cfg.arms:
                name = a.entry
                mine.append(_ArmSpec(a, f"control:{name}@{pair.name}", pair.name, "control",
                                     f"control {name}{to}",
                                     _tint(hue, MAP_TINTS[0]), hue, HATCH["control"],
                                     "not trained" if a.ckpt_digest == PENDING else None))
        mine.sort(key=lambda s: roles.index(s.role))  # stable: config order within a role
        seen.update(s.key for s in mine)
        out += mine
        diffs += [(s.key, f"native:{pair.source}", f"native:{pair.receiver}") for s in mine
                  if s.role in ("map", "control", "extra")]
    return out, diffs


# --- one group ---
def _chance(spec: EvalSpec, items: ItemList, ids: Sequence[str]) -> float | None:
    if spec.chance is not None:
        return spec.chance
    k = [items.n_options.get(i, 0) for i in ids]
    if not k or not all(k):
        return None
    return sum(1.0 / x for x in k) / len(k)


class _Boots:
    """One :class:`ClusterBoot` per distinct paired item list of a group, sharing ``n_boot`` / ``boot_seed``."""

    def __init__(self, spec: EvalSpec, items: ItemList, stats: PlotStats) -> None:
        self.spec, self.items, self.stats = spec, items, stats
        self.cache: dict[tuple[str, ...], ClusterBoot] = {}

    def of(self, keep: set[str]) -> ClusterBoot:
        ids, clusters = pairing(self.spec, self.items, keep)
        if ids not in self.cache:
            self.cache[ids] = ClusterBoot(ids, clusters, n_boot=self.stats.n_boot, seed=self.stats.boot_seed)
        return self.cache[ids]


def _diffs(arm: str, low: str, high: str, have: Mapping[str, set[str]], vals: Mapping[str, ArmValues],
           boots: _Boots, stats: PlotStats) -> dict[str, Stat | None]:
    """Paired differences of ``arm`` vs the ``low`` / ``high`` natives and its gap recovered, on common items."""
    out: dict[str, Stat | None] = {}
    for other in (low, high):
        common = have[arm] & have.get(other, set())
        if other and common:
            out[f"vs {other}"] = boots.of(common).diff_ci(vals[arm].values, vals[other].values)
    common3 = have[arm] & have.get(low, set()) & have.get(high, set())
    if low and high and common3:
        out["gap_recovered"] = boots.of(common3).gap_recovered(
            vals[arm].values, vals[low].values, vals[high].values, require_sig=stats.gap_require_sig,
            require_positive=stats.gap_require_positive)
    return out


def _group(spec: EvalSpec, n: int, specs: Sequence[_ArmSpec], inp: PlotInputs, models: Mapping[str, ModelSpec],
           rules: GlobalsConfig, screen_n: int | None, *, diff_pairs: Sequence[tuple[str, str, str]],
           windows: Mapping[str, tuple[str, int]], sources: Mapping[str, str], max_prefill: int | None = None,
           common: bool = False, category: str | None = None) -> Group:
    """One eval's :class:`Group`; ``screen_n`` None = the full phase. The target = the items every pair answers within
    its window and ``max_prefill`` (and, with ``category``, whose ``plot_split`` meta value is that category), less
    those any arm recorded ``too_long`` (answered by none).
    """
    from kvt.evals.lengths import pair_walk, strata_of
    from kvt.scoring.base import LENIENT, score_file_name, scorer_info

    items = inp.items_of(spec)
    strata = strata_of(spec, items.ids, items.meta)
    N = n if screen_n is None else min(screen_n, n)
    lens: dict[str, Mapping[str, ItemLength]] = {}
    if inp.lengths_of is not None:
        for p, (receiver, _) in windows.items():
            for m in (sources[p], receiver):
                if m not in lens:
                    lens[m] = inp.lengths_of(spec, m)
    if lens:  # each pair's first N answered items; the group plots the shared ones
        walks = [pair_walk(items.ids, N, w, [lens[sources[p]], lens[r]],
                           inp.refused_of(spec, p) if inp.refused_of is not None else (), strata)
                 for p, (r, w) in windows.items()]
        shared = set.intersection(*(set(kept) for kept, _ in walks))
        target = [i for i in walks[0][0] if i in shared]
        beyond = max(skipped for _, skipped in walks)
    elif strata is not None:
        target, beyond = pair_walk(items.ids, N, 0, [], strata=strata)[0], 0
    else:
        target, beyond = list(items.prefix(N)), 0
    # the eval ran out of items within the window (or the pairs' sets differ)
    short = (N if strata is None else N * len(set(strata.values()))) - len(target)
    used = target
    if max_prefill is not None and lens:
        used = [i for i in used if all(lens[r][i].context <= max_prefill for r, _ in windows.values())]
    over = len(target) - len(used)
    if category is not None:
        used = [i for i in used if items.meta.get(i, {}).get(spec.plot_split or "") == category]
    wanted = tuple(used)
    version = inp.bench_version(spec.bench)
    stats = rules.plot
    vals: dict[str, ArmValues] = {}
    for s in specs:
        if s.missing is None:
            vals[s.key] = values(spec, s.arm, wanted=wanted, models=models, rules=rules, bench_version=version,
                                 root=inp.root)
    lenient = {s.key: values(spec, s.arm, wanted=wanted, models=models, rules=rules, bench_version=version,
                             root=inp.root, score_file=LENIENT[spec.scorer])
               for s in specs if s.missing is None and spec.scorer in LENIENT}
    long = set().union(*(v.too_long for v in vals.values()))
    wanted = tuple(i for i in wanted if i not in long)
    have = {k: set(v.values) - long for k, v in vals.items()}
    if common:  # every bar on the items every arm with rows has (PlotConfig.common)
        shared = set.intersection(*(h for h in have.values() if h)) if any(have.values()) else set()
        have = {k: h & shared for k, h in have.items()}
    lock, refused = None, None
    if spec.scorer is not None and scorer_info(spec.scorer).harness:
        locks = {x for k, v in vals.items() if have[k] for x in v.harness_locks}
        if len(locks) > 1:
            refused = f"{spec.id}: score rows under harness locks {sorted(map(str, locks))}; re-score every arm in " \
                      f"one environment"
        else:
            lock = next(iter(locks), None)
    boots = _Boots(spec, items, stats)
    bucket_of: dict[str, dict[str, str]] = {}   # receiver -> item -> by-length bucket (the by-length evals only)
    centres: dict[str, dict[str, float]] = {}   # receiver -> bucket -> median context-piece tokens of its items
    if category is None and by_length_family(spec.dataset) is not None:
        for r in {r for r, _ in windows.values()} & lens.keys():
            arms = [have[x.key] for x in specs if x.pair in windows and windows[x.pair][0] == r
                    and x.role != "qonly" and have.get(x.key)]
            on = set.intersection(*arms) if arms else set()   # every line on the items all its arms answered
            bucket_of[r] = length_spans({i: lens[r][i].context for i in on})
            mid = {lab: _median([lens[r][i].context for i, x in bucket_of[r].items() if x == lab])
                   for lab in set(bucket_of[r].values())}
            centres[r] = dict(sorted(mid.items(), key=lambda kv: kv[1]))
    bars, qonly = [], []
    for s in specs:
        v = vals.get(s.key)
        k = len(have.get(s.key, ()))
        stat: Stat | None = None
        diffs: dict[str, Stat | None] = {}
        by_length: dict[str, Stat] = {}
        len_mean: float | None = None
        if s.missing is not None:
            status = s.missing
        elif refused is not None:
            status = "refused"
        else:
            status = "ok" if k and k == len(wanted) and not (v.retry_pending if v is not None else 0) else \
                "partial" if k else "pending"
            if k:
                stat = boots.of(have[s.key]).mean_ci(v.values)  # type: ignore[union-attr]
                lv = lenient[s.key].values if s.key in lenient else {}
                if have[s.key] <= lv.keys():
                    len_mean = sum(lv[i] for i in have[s.key]) / k
                for arm, low, high in diff_pairs:
                    if arm == s.key:
                        diffs = _diffs(arm, low, high, have, vals, boots, stats)
                if s.pair in windows and windows[s.pair][0] in bucket_of:
                    where = bucket_of[windows[s.pair][0]]
                    for b in centres[windows[s.pair][0]]:
                        ids = {i for i in have[s.key] if where.get(i) == b}
                        if len(ids) >= BY_LENGTH_MIN_N:
                            by_length[b] = boots.of(ids).mean_ci(v.values)  # type: ignore[union-attr]
        b = Bar(arm=s.key, pair=s.pair, role=s.role, label=s.label, face=s.face, edge=s.edge, hatch=s.hatch,
                stat=stat, status=status, env=v.env if v is not None else {}, have=k, want=len(wanted),
                result_key=v.result_key if v is not None else "", diffs=diffs,
                retry_pending=v.retry_pending if v is not None else 0, notes=v.notes if v is not None else (),
                by_length=by_length, trained=s.trained, lenient=len_mean,
                values={i: v.values[i] for i in have.get(s.key, ())} if v is not None else {})
        (qonly if s.role == "qonly" else bars).append(b)
    G = len({items.docs[i] for i in wanted})
    window = min((w for _, w in windows.values()), default=None) if lens else None
    detail = f"n={len(wanted)}" + (f" of {n}" if N < n and category is None else "")
    cut = ([f"n < {N}: ran out"] if short else []) + \
          ([f"{len(long)} too long for a backend"] if long else []) + \
          ([f"{beyond} > {_k(window)} skipped"] if beyond and window is not None else []) + \
          ([f"{over} > {_k(max_prefill)} prefill"] if over and max_prefill is not None else [])
    if cut:
        detail += "\n" + ", ".join(cut)
    open_ = [b for b in bars if b.status not in ("ok", "refused")]
    note = refused or (f"{len(open_)} arm(s) incomplete" if open_ else "")
    shown = f"{category} {spec.plot_split}" if category is not None and category.isdigit() else category  # 2 needles
    label = spec.label if category is None else f"{spec.label}: {shown} (n={len(wanted)})"
    return Group(eval_id=spec.id, label=label, detail=detail, dataset=spec.dataset,
                 section=SECTIONS[spec.input], reasoning=spec.thinking, output=spec.output_len, n=n, N=N, clusters=G,
                 chance=_chance(spec, items, wanted), bars=tuple(bars), qonly=tuple(qonly),
                 scorer=score_file_name(spec.scorer) if spec.scorer else None, harness_lock=lock, note=note,
                 refused=refused, window=window, beyond=beyond, over_prefill=over, buckets=centres, category=category)


# --- sanity anchors ---
ABOVE_RECEIVER = "above receiver native"
NEAR_RECEIVER = "within receiver native CI"
BELOW_SOURCE = "below source native"


def anchor_flags(groups: Sequence[Group], pairs: Mapping[str, tuple[str, str, int]], min_evals: int
                 ) -> tuple[list[Group], list[str]]:
    """``groups`` with each map cell's flags, and one line per flag: above the receiver native's CI, or within it while
    the map is at or above it on >= ``min_evals`` evals (injection missing?); below the source native (paired CI
    excludes 0). Breakdown sub-groups are not flagged."""
    def ok(st: Stat | None) -> bool:
        return st is not None and math.isfinite(st.lo) and math.isfinite(st.hi)

    marks: dict[tuple[int, int], list[tuple[str, str]]] = {}   # cell -> (flag, the numbers behind it)
    near: dict[str, list[tuple[int, int, str]]] = {}   # map arm -> its cells at or above the receiver native's CI
    for gi, g in enumerate(groups):
        if g.category is not None or g.refused:
            continue
        by_arm = {b.arm: b for b in g.bars}
        for bi, b in enumerate(g.bars):
            if b.role != "map" or b.stat is None or b.pair not in pairs:
                continue
            src, rcv, _ = pairs[b.pair]
            r, d = by_arm.get(f"native:{rcv}"), b.diffs.get(f"vs native:{src}")
            if r is not None and r.stat is not None and ok(r.stat) and b.stat.mean >= r.stat.lo:
                why = f"map {b.stat.mean:.3f}, receiver native {r.stat.mean:.3f} [{r.stat.lo:.3f}, {r.stat.hi:.3f}]"
                if b.stat.mean > r.stat.hi:
                    marks.setdefault((gi, bi), []).append((ABOVE_RECEIVER, why))
                near.setdefault(b.arm, []).append((gi, bi, why))
            if d is not None and ok(d) and d.hi < 0:
                why = f"paired diff {d.mean:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}]"
                marks.setdefault((gi, bi), []).append((BELOW_SOURCE, why))
    for cells in near.values():
        if len(cells) >= min_evals:
            for gi, bi, why in cells:
                if not any(f == ABOVE_RECEIVER for f, _ in marks.get((gi, bi), ())):
                    marks.setdefault((gi, bi), []).insert(
                        0, (f"{NEAR_RECEIVER} ({len(cells)} evals at or above it)", why))
    out, lines = list(groups), []
    for (gi, bi), flags in sorted(marks.items()):
        g = out[gi]
        b = g.bars[bi]
        lines += [f"{b.label} on {g.eval_id}: {f} ({why})" + ("" if f == BELOW_SOURCE else "; injection missing?")
                  for f, why in flags]
        bars = list(g.bars)
        bars[bi] = dataclasses.replace(b, flags=tuple(f for f, _ in flags))
        out[gi] = dataclasses.replace(g, bars=tuple(bars))
    return out, lines


# --- footer ---
def _footer(groups: Sequence[Group], omitted: Sequence[Group]) -> tuple[list[str], list[str]]:
    per: dict[str, dict[str, set[str]]] = {}
    for g in groups:
        for b in (*g.bars, *g.qonly):
            d = per.setdefault(b.label, {})
            for k, vs in b.env.items():
                d.setdefault(k, set()).update(vs)
            if b.notes:
                d.setdefault("notes", set()).update(b.notes)
    lines, warns = [], []
    same: dict[str, list[str]] = {}  # one line per distinct provenance, naming the arms that share it
    for label, d in per.items():
        if not d:
            continue
        parts = [f"backend {'/'.join(sorted(d.get('backend', set()))) or '?'}",
                 f"GPU {', '.join(sorted(d.get('gpu', set()))) or '?'}",
                 f"tf {'/'.join(sorted(d.get('tf', set()))) or '?'}",
                 f"torch {'/'.join(sorted(d.get('torch', set()))) or '?'}",
                 f"commit {', '.join(sorted(d.get('code_commit', set()))) or '?'}"]
        if d.get("served"):
            parts.append(f"served {', '.join(sorted(d['served']))}")
        same.setdefault("; ".join(parts), []).append(label)
        if d.get("notes"):
            lines.append(f"{label}: read from migrated files ({len(d['notes'])} provenance note(s) in the JSON)")
        for k in MIX_FIELDS:
            if len(d.get(k, ())) > 1:
                warns.append(f"WARNING: {label} mixes {k} {', '.join(sorted(d[k]))}")
    lines[:0] = [f"{'every arm' if len(same) == 1 < len(arms) else ', '.join(arms)}: {env}"
                 for env, arms in same.items()]
    if omitted:
        lines.append("omitted (no rows in this pass): " + ", ".join(
            f"{g.label} (reasoning {'on' if g.reasoning else 'off'}; {g.eval_id})" for g in omitted))
    scorers = {}
    for g in groups:
        if g.scorer:
            scorers.setdefault(g.scorer, set()).add(g.harness_lock or "-")
    if scorers:
        lines.append("scorers: " + "; ".join(f"{s} (harness lock {', '.join(sorted(locks))})"
                                             for s, locks in sorted(scorers.items())))
    warns += [f"WARNING: refused {g.refused}" for g in groups if g.refused]
    return lines, warns


def _inputs_sha(groups: Sequence[Group]) -> str:
    rows = sorted([g.eval_id, b.arm, b.result_key, g.scorer or "", g.N, b.want, b.have]
                  for g in groups for b in (*g.bars, *g.qonly))
    return h16(rows)


# --- build ---
def _load(inp: PlotInputs) -> tuple[EvalRegistry, dict[str, ModelSpec], dict[str, object], GlobalsConfig]:
    from kvt.config.load import load_endpoints, load_evals, load_globals, load_models

    root = inp.configs
    return (load_evals(root=root), load_models(root=root), load_endpoints(root=root),  # type: ignore[return-value]
            load_globals(root=root))


def _map_caption(pair: PairConfig, names: set[str]) -> list[str]:
    out = []
    for name in sorted(names):
        e = pair.maps[name]
        ov = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in e.override.items())
        out.append(f"{name} = {method_label(e.method)}, preset {e.preset}" + (f" + {ov}" if ov else "")
                   + f"; trained <= {trained_len(e.method)} tokens")
    return out


_SIZE_WORDS = ("small", "medium", "large", "xlarge")


def _category_rank(v: str) -> float | None:
    """Sort key of a category: its leading number (``k`` / ``M`` scaled) or its size word, else None."""
    m = re.match(r"(\d+)([kM]?)", v)
    if m:
        return int(m[1]) * {"": 1, "k": 1e3, "M": 1e6}[m[2]]
    return float(_SIZE_WORDS.index(v)) if v in _SIZE_WORDS else None


def _categories(spec: EvalSpec, items: ItemList) -> list[str]:
    """The eval's ``plot_split`` values: ranked (numbers, size words) when every value has a rank, else first seen."""
    seen = dict.fromkeys(v for i in items.ids if (v := items.meta.get(i, {}).get(spec.plot_split or "")))
    ranks = {v: _category_rank(v) for v in seen}
    return sorted(seen, key=ranks.__getitem__) if None not in ranks.values() else list(seen)  # type: ignore[arg-type]


def build_table(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Phase, inputs: PlotInputs,
                breakdown: bool = False) -> Table:
    """Every plotted number of ``cfg``; ``breakdown`` = one sub-group per ``plot_split`` category of an eval."""
    from kvt.config.load import load_pipeline_pairs

    registry, models, endpoints, rules = _load(inputs)
    if rules.plot.ci != "percentile95" or rules.plot.cluster_by != "doc":
        raise ValueError(f"plot statistics {rules.plot.ci} / cluster_by {rules.plot.cluster_by} are not implemented")
    screen_n = None if phase == "full" else (pipeline.screen_n or rules.runner.screen_n)
    all_pairs = load_pipeline_pairs(pipeline, root=inputs.configs)
    pairs = [all_pairs[p] for p in cfg.pairs]
    jobs = {p.name: merged_job(pipeline, p.name) for p in pairs}
    per_pair = {p.name: dict(job_evals(jobs[p.name][0], registry, rules.runner.full_n)) for p in pairs}
    order: dict[str, int] = {}  # eval -> the smallest n the plotted pairs give it, first-seen order
    for ns in per_pair.values():
        for eid, n in ns.items():
            order[eid] = min(order.get(eid, n), n)
    groups: list[Group] = []
    many = (len({p.source for p in pairs}) > 1, len({p.receiver for p in pairs}) > 1)
    for eid, n in order.items():
        spec = registry.evals[eid]
        here = [(p, jobs[p.name][1]) for p in pairs if eid in per_pair[p.name]]
        specs, dp = _arm_specs(here, spec, cfg, inputs, registry, endpoints, models, many=many)
        windows = {p.name: (p.receiver, pair_window(p, models, rules)) for p, _ in here}
        sources = {p.name: p.source for p, _ in here}
        cats: list[str | None] = [None]
        if breakdown and spec.plot_split is not None:
            cats = [*_categories(spec, inputs.items_of(spec))] or [None]
        for cat in cats:
            g = _group(spec, n, specs, inputs, models, rules, screen_n, diff_pairs=dp, windows=windows,
                       sources=sources, max_prefill=cfg.max_prefill, common=cfg.common, category=cat)
            if cat is None or any(b.want for b in g.bars):   # a category with no target items is not drawn
                groups.append(g)
    groups, omitted = _arrange(groups)
    pair_info = {p.name: (p.source, p.receiver, pair_window(p, models, rules)) for p in pairs}
    groups, anchors = anchor_flags(groups, pair_info, rules.plot.anchor_min_evals)
    sources = dict.fromkeys(_name(models, p.source) for p in pairs)
    route = (f"{next(iter(sources))} -> {' / '.join(_name(models, p.receiver) for p in pairs)}" if len(sources) == 1
             else " / ".join(f"{_name(models, p.source)} -> {_name(models, p.receiver)}" for p in pairs))
    title = f"{route}  (n={max((b.want for g in groups for b in g.bars), default=0)})"
    if cfg.max_prefill is not None or cfg.common:
        title += " — " + ", ".join(([f"items with prefill <= {_k(cfg.max_prefill)} tokens"]
                                    if cfg.max_prefill is not None else [])
                                   + (["every arm on the same items"] if cfg.common else []))
    used = {b.arm for g in groups for b in g.bars if b.role == "map"}
    sub = [f"{_name(models, p.source)}→{_name(models, p.receiver)}: " + "; ".join(names) for p in pairs
           if (names := _map_caption(p, {m for m in p.maps if f"map:{m}@{p.name}" in used}))]
    rule = ["white = source native, solid = receiver native, light = map (one hue per receiver)"]
    if {"task", "controls"} & set(cfg.arms):
        rule.append("hatched: // task-specific map, xx control")
    footer, warns = _footer(groups, omitted)
    return Table(plot=cfg.name, phase=phase, title=title, subtitle=tuple(sub), groups=tuple(groups),
                 footer=tuple(footer), warnings=tuple(warns), rule_box="\n".join(rule),
                 inputs_sha=_inputs_sha(groups), stats=rules.plot, omitted=tuple(g.eval_id for g in omitted),
                 pairs=pair_info, names={m: _name(models, m) for p in pairs for m in (p.source, p.receiver)},
                 anchors=tuple(anchors))


def _arrange(groups: Sequence[Group]) -> tuple[list[Group], list[Group]]:
    """(drawn, omitted) groups in section / dataset / reasoning order; evals with no rows this pass are omitted."""
    rank = {name: i for i, name in enumerate(SECTIONS.values())}
    first: dict[str, int] = {}
    for g in groups:
        first.setdefault(g.dataset, len(first))
    drawn, omitted = [], []
    for g in sorted(groups, key=lambda g: (rank[g.section], first[g.dataset], g.reasoning)):
        (drawn if any(b.have for b in (*g.bars, *g.qonly)) else omitted).append(g)
    return drawn, omitted


# --- compare ---
def compare(table: Table, inputs: PlotInputs, *, base: str | None = None, evals: Collection[str] = (),
            arms: Collection[str] = ()) -> list[str]:
    """Lines per eval: n, mean [95% CI] per arm and the paired difference vs ``base`` (``*`` when its CI excludes 0)."""
    from fnmatch import fnmatchcase

    registry, _, _, rules = _load(inputs)

    def match(b: Bar, pats: Collection[str]) -> bool:
        return not pats or any(fnmatchcase(b.arm, x) or fnmatchcase(b.label, x) for x in pats)

    out: list[str] = []
    for g in table.groups:
        if evals and not any(fnmatchcase(g.eval_id, x) for x in evals):
            continue
        bars = [b for b in (*g.bars, *g.qonly) if b.stat is not None]
        ref = next((b for b in bars if match(b, [base])), None) if base else \
            next((b for b in bars if b.role == "receiver"), None)
        out.append(f"{g.eval_id}  {g.label}  (N={g.N}" + (f"; base {ref.label}" if ref else "; no base") + ")")
        boots = _Boots(registry.evals[g.eval_id], inputs.items_of(registry.evals[g.eval_id]), rules.plot)
        for b in (*g.bars, *g.qonly):
            if not match(b, arms) and b is not ref:
                continue
            st = b.stat
            line = f"  {b.label:<32} {b.n_label:<12} " + (
                f"{st.mean:.3f} [{st.lo:.3f}, {st.hi:.3f}]" if st is not None else b.status)
            common = set(b.values) & set(ref.values) if ref is not None and b is not ref else set()
            if common and st is not None:
                d = boots.of(common).diff_ci(b.values, ref.values)   # type: ignore[union-attr]
                sig = "*" if d.lo > 0 or d.hi < 0 else " "
                line += f"   diff {d.mean:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}]{sig} n={len(common)}"
            out.append(line + (f"   FLAG {'; '.join(b.flags)}" if b.flags else ""))
    return out


# --- csv + draw ---
CSV_FIELDS = ("eval", "name", "arm", "role", "label", "n", "N", "mean", "lo", "hi", "status", "color", "edge", "hatch",
              "lenient", "flags")


def _num(x: float | None) -> str:
    return "" if x is None or not math.isfinite(x) else repr(float(x))


def table_rows(table: Table) -> list[dict[str, object]]:
    """The tidy rows of ``table``: one per bar / qonly line (in drawing order) and one ``chance`` row per group."""
    labels = [g.label for g in table.groups]
    rows: list[dict[str, object]] = []
    for g in table.groups:
        name = g.label if labels.count(g.label) == 1 else f"{g.label} ({'think' if g.reasoning else 'no think'})"
        cat = {} if g.category is None else {"category": g.category}
        for b in (*g.bars, *g.qonly):
            st = b.stat
            rows.append({"eval": g.eval_id, **cat, "name": name, "arm": b.arm, "role": b.role, "label": b.label,
                         "n": b.have, "N": b.want, "mean": _num(st.mean if st else None),
                         "lo": _num(st.lo if st else None), "hi": _num(st.hi if st else None), "status": b.status,
                         "color": b.face, "edge": b.edge, "hatch": b.hatch, "lenient": _num(b.lenient),
                         "flags": "; ".join(b.flags)})
        if g.chance is not None:
            rows.append({"eval": g.eval_id, **cat, "name": name, "arm": "chance", "role": "chance", "label": "chance",
                         "n": "", "N": "", "mean": _num(g.chance), "lo": "", "hi": "", "status": "ok",
                         "color": CHANCE_COLOR, "edge": CHANCE_COLOR, "hatch": "", "lenient": "", "flags": ""})
    return rows


def write_csv(table: Table, path: Path) -> Path:
    """The tidy table of ``table`` (a ``# title`` line, then :data:`CSV_FIELDS` rows; + ``category`` if split)."""
    import csv
    import io

    buf = io.StringIO()
    buf.write(f"# {table.title}\n")
    split = any(g.category is not None for g in table.groups)
    fields = (CSV_FIELDS[0], "category", *CSV_FIELDS[1:]) if split else CSV_FIELDS
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n", restval="")
    w.writeheader()
    w.writerows(table_rows(table))
    from kvt.store.atomic import write_bytes_atomic

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, buf.getvalue().encode("utf-8"))
    return path


def read_csv(path: Path) -> tuple[str, list[dict[str, str]]]:
    """(title, rows) of a plot CSV."""
    import csv

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    title = lines[0][2:] if lines and lines[0].startswith("# ") else ""
    return title, list(csv.DictReader(lines[1:] if title else lines))


def draw(csv_path: Path, out: Path) -> Path:
    """Render the bar chart PNG ``out`` from a plot CSV only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    title, rows = read_csv(csv_path)
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}   # (eval, breakdown category) -> rows
    for r in rows:
        groups.setdefault((r["eval"], r.get("category") or ""), []).append(r)
    bars = {e: [r for r in rs if r["role"] not in ("qonly", "chance")] for e, rs in groups.items()}
    n_bars = sum(len(b) for b in bars.values())
    cap = max(MAX_WIDTH_IN, 1.1 * len(groups))
    width = min(cap, max(7.0, 0.16 * n_bars + 0.45 * len(groups) + 2.0))
    fig, ax = plt.subplots(figsize=(width, 5.0))
    x = 0.0
    keys = list(groups)
    ticks, names = [], []
    spans: dict[str, tuple[str, list[float]]] = {}   # split eval id -> (its label, x extents of its category groups)
    legend: dict[str, object] = {}
    lenient_seen = partial_seen = flag_seen = False
    for k, e in enumerate(keys):
        rs = groups[e]
        g0 = x
        for r in bars[e]:
            if r["mean"]:
                m = float(r["mean"])
                part = r["status"] == "partial"
                partial_seen |= part
                edge = (r["edge"] if r["edge"] not in ("white", "#ffffff") else "black") if part else r["edge"]
                ax.bar(x, m, width=0.82, color="none" if part else r["color"], edgecolor=edge,
                       hatch="//" if part else r["hatch"], linewidth=1.0 if part else 0.6, zorder=3)
                if r.get("lenient") and float(r["lenient"]) > m + 0.01:
                    ax.bar(x, float(r["lenient"]) - m, bottom=m, width=0.82, color=LENIENT_COLOR, linewidth=0,
                           zorder=2)
                    lenient_seen = True
                if r["lo"] and r["hi"]:
                    ax.errorbar(x, m, yerr=[[max(0.0, m - float(r["lo"]))], [max(0.0, float(r["hi"]) - m)]],
                                fmt="none", ecolor="black", elinewidth=0.8, capsize=2.0, zorder=5)
                if part:
                    ax.text(x, min(0.98, float(r["hi"] or m) + 0.01), f"partial {r['n']}/{r['N']}", rotation=90,
                            fontsize=9, ha="center", va="bottom", color="black")
                elif r["n"] != r["N"]:
                    ax.text(x, min(0.98, float(r["hi"] or m) + 0.01), f"n={r['n']}/{r['N']}", rotation=90,
                            fontsize=6, ha="center", va="bottom", color="#555555")
                if r.get("flags"):
                    ax.text(x, 0.01, "!", fontsize=10, fontweight="bold", ha="center", va="bottom", color=FLAG_COLOR,
                            zorder=7)
                    flag_seen = True
            else:
                ax.text(x, 0.01, "n/a" if r["status"] in ("pending", "partial") else r["status"], rotation=90,
                        fontsize=6, ha="center", va="bottom", color="#777777")
            legend.setdefault(r["label"], Patch(facecolor=r["color"], edgecolor=r["edge"], hatch=r["hatch"],
                                                label=r["label"]))
            x += 1.0
        for r in rs:
            if r["role"] == "chance" and r["mean"]:
                ax.hlines(float(r["mean"]), g0 - 0.5, x - 0.5, colors=CHANCE_COLOR, linewidth=1.5, zorder=6)
                legend.setdefault("chance", Line2D([0], [0], color=CHANCE_COLOR, linewidth=1.5, label="chance"))
            elif r["role"] == "qonly" and r["mean"]:
                ax.hlines(float(r["mean"]), g0 - 0.5, x - 0.5, colors=QONLY_COLOR, linestyles="--", linewidth=1.5,
                          zorder=6)
                legend.setdefault(r["label"], Line2D([0], [0], color=QONLY_COLOR, linestyle="--", linewidth=1.5,
                                                     label=r["label"]))
        ticks.append((g0 + x - 1) / 2)
        name = rs[0]["name"]
        cut = name[:name.rfind(" (n=")].rfind(": ") if e[1] else -1   # "<eval>: <category> (n=k)"
        names.append(name[cut + 2:] if cut >= 0 else name)
        if cut >= 0:
            spans.setdefault(e[0], (name[:cut], []))[1].extend((g0 - 0.4, x - 0.6))
        gap = 0.6 if k + 1 < len(keys) and keys[k + 1][0] == e[0] else 1.2   # an eval's categories sit closer
        x += gap
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, rotation=30 if len(names) > 6 else 0, ha="right" if len(names) > 6 else "center",
                       fontsize=9)
    ax.set_xlim(-0.8, max(x - gap, 0.5) - 0.2)
    if spans:  # each split eval's name under a bracket spanning its categories, below the tick labels
        fig.canvas.draw()
        low = min(t.get_window_extent().y0 for t in ax.get_xticklabels())
        y = ax.transAxes.inverted().transform((0, low))[1] - 0.02
        for ev, xs in spans.values():
            tr = ax.get_xaxis_transform()
            ax.plot([min(xs), max(xs)], [y, y], color="#555555", linewidth=0.9, transform=tr, clip_on=False)
            ax.text((min(xs) + max(xs)) / 2, y - 0.015, ev, transform=tr, ha="center", va="top", fontsize=9.5,
                    fontweight="bold", clip_on=False)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score")
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12)
    if lenient_seen:
        legend[LENIENT_LABEL] = Patch(facecolor=LENIENT_COLOR, edgecolor="none", label=LENIENT_LABEL)
    if partial_seen:
        legend[PARTIAL_LABEL] = Patch(facecolor="none", edgecolor="black", hatch="//", label=PARTIAL_LABEL)
    if flag_seen:
        legend[FLAG_LABEL] = Line2D([0], [0], linestyle="none", marker="$!$", color=FLAG_COLOR, label=FLAG_LABEL)
    ax.legend(handles=list(legend.values()), loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8.5)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def render(table: Table, out: Path) -> Path:
    """Write ``table`` as CSV and JSON beside ``out`` and draw the PNG from the CSV."""
    from kvt.store.atomic import write_json_atomic

    out = Path(out)
    draw(write_csv(table, out.with_suffix(".csv")), out)
    write_json_atomic(out.with_suffix(".json"), table.to_json())
    return out


def breakdown_path(out: Path) -> Path:
    """The ``-withbreakdown`` PNG beside the plot PNG ``out``."""
    return Path(out).with_name(Path(out).stem + "-withbreakdown.png")


def plot(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Phase, out: Path, inputs: PlotInputs) -> Path:
    """Build and draw one plot of ``pipeline`` (bar chart, by-length figures, ``-withbreakdown`` bar chart + CSV,
    ``-bybucket`` line plot + CSV)."""
    table = build_table(cfg, pipeline, phase=phase, inputs=inputs)
    out = render(table, out)
    render_by_length(table, by_length_path(out))
    split = build_table(cfg, pipeline, phase=phase, inputs=inputs, breakdown=True)
    split = dataclasses.replace(split, title=split.title + " — by category")
    draw(write_csv(split, breakdown_path(out).with_suffix(".csv")), breakdown_path(out))
    render_by_bucket(split, by_bucket_path(out))
    return out


def by_bucket_path(out: Path) -> Path:
    """The ``-bybucket`` PNG beside the plot PNG ``out``."""
    return Path(out).with_name(Path(out).stem + "-bybucket.png")


def render_by_bucket(split: Table, out: Path) -> Path | None:
    """Write the category sub-groups of the breakdown table ``split`` as CSV beside ``out`` and draw them from that CSV
    only; None (and no stale file left) when no eval of the plot has a ``plot_split``."""
    groups = tuple(g for g in split.groups if g.category is not None)
    out = Path(out)
    if not groups:
        out.unlink(missing_ok=True)
        out.with_suffix(".csv").unlink(missing_ok=True)
        return None
    return draw_by_bucket(write_csv(dataclasses.replace(split, groups=groups), out.with_suffix(".csv")), out)


LINE_COLS = 4   # panels per row of the line plots
MAP_MARKERS = ("o", "s", "^", "D", "v", "P")  # one per map arm of a line plot


def _arm_lines(rows: Sequence[Mapping[str, str]]) -> dict[str, tuple[str, str, str]]:
    """arm -> (colour, line style, marker) of a line plot's rows: :data:`LINE_ROLES` by role; map arms solid in
    :data:`LINE_MAP_SHADES` with :data:`MAP_MARKERS` (first-seen order); chance rows have none."""
    out: dict[str, tuple[str, str, str]] = {}
    maps = 0
    for r in rows:
        if r["arm"] in out or r["role"] == "chance":
            continue
        if r["role"] == "map":
            out[r["arm"]] = (LINE_MAP_SHADES[maps % len(LINE_MAP_SHADES)], "-", MAP_MARKERS[maps % len(MAP_MARKERS)])
            maps += 1
        else:
            out[r["arm"]] = LINE_ROLES.get(r["role"], LINE_ROLES["extra"])
    return out


LEGEND_ORDER = ("source", "receiver", "map", "control", "extra", "qonly", "chance", "trained")   # line-plot legend


def _legend(entries: Mapping[str, tuple[str, object]]) -> list[object]:
    """The handles of ``entries`` (label -> (role, handle)) in :data:`LEGEND_ORDER`, first-seen order within a role."""
    return [h for _, h in sorted(entries.values(), key=lambda rh: LEGEND_ORDER.index(rh[0]))]


def _panels(n: int, height: float) -> tuple[Any, Any]:
    """(figure, axes grid) of ``n`` line-plot panels, :data:`LINE_COLS` per row (unused cells hidden)."""
    import matplotlib.pyplot as plt

    ncols = min(n, LINE_COLS)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols + 2.6, height * nrows + 0.6), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("score")
    for ax in axes.flat[:n]:
        ax.set_ylim(0, 1.0)
        ax.yaxis.grid(True, color="#dddddd", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return fig, axes


def _bucket_series(rows: Sequence[Mapping[str, str]]) -> tuple[str, list[str], dict[str, str], dict[str, int],
                                                                  dict[str, list[Mapping[str, str] | None]]]:
    """(eval label, categories in rank order, category -> shown name, category -> n, arm -> its row per category or
    None) of one eval's breakdown rows; categories keep first-seen order unless every one has a
    :func:`_category_rank`."""
    cats = list(dict.fromkeys(r["category"] for r in rows))
    ranks = {c: _category_rank(c) for c in cats}
    if None not in ranks.values():
        cats.sort(key=ranks.__getitem__)  # type: ignore[arg-type]
    label = rows[0]["name"]
    shown: dict[str, str] = {}
    ns: dict[str, int] = {}
    for r in rows:
        m = re.match(r"(.*): (.*) \(n=(\d+)\)", r["name"])   # "<eval label>: <shown category> (n=k)"
        label = m[1] + r["name"][m.end():] if m else label   # + " (think)" when an eval runs both ways
        shown.setdefault(r["category"], m[2] if m else r["category"])
        ns.setdefault(r["category"], int(m[3]) if m else int(r["N"] or 0))
    arms: dict[str, list[Mapping[str, str] | None]] = {}
    for r in rows:
        if r["role"] != "chance":
            arms.setdefault(r["arm"], [None] * len(cats))[cats.index(r["category"])] = r
    return label, cats, shown, ns, arms


def draw_by_bucket(csv_path: Path, out: Path) -> Path:
    """Render the ``-bybucket`` PNG from its CSV: one panel per split eval, score vs category (rank order) with one line
    per arm (:func:`_arm_lines` colours, the table's labels), 95% CI error bars, n per category on the ticks; an arm
    without a category leaves a gap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    title, rows = read_csv(csv_path)
    evals: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        evals.setdefault(r["eval"], []).append(r)
    style = _arm_lines(rows)
    fig, axes = _panels(len(evals), 3.7)
    legend: dict[str, tuple[str, Line2D]] = {}
    for ax, rs in zip(axes.flat, evals.values(), strict=False):
        label, cats, shown, ns, arms = _bucket_series(rs)
        for j, (arm, series) in enumerate(arms.items()):
            first = next(r for r in series if r is not None)
            role = first["role"]
            col, ls, mk = style[arm]
            face = "white" if role == "source" else col
            dodge = 0.05 * (j - (len(arms) - 1) / 2)   # arms on one category do not hide each other's CIs
            xs = [k + dodge for k in range(len(cats))]
            ys = [float(r["mean"]) if r is not None and r["mean"] else math.nan for r in series]
            ax.plot(xs, ys, ls, color=col, marker=mk, markersize=5, markerfacecolor=face, markeredgecolor=col,
                    linewidth=2.2 if role == "map" else 1.4, label=first["label"], zorder=4 if role == "map" else 3)
            for x, y, r in zip(xs, ys, series, strict=True):
                if r is None or math.isnan(y):
                    continue
                if r["lo"] and r["hi"]:
                    ax.errorbar(x, y, yerr=[[max(0.0, y - float(r["lo"]))], [max(0.0, float(r["hi"]) - y)]],
                                fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, alpha=0.8, zorder=2)
                if r["n"] != r["N"]:
                    ax.annotate(f"n={r['n']}/{r['N']}", (x, y), fontsize=6, color="#555555", xytext=(4, 3),
                                textcoords="offset points", zorder=5)
            legend.setdefault(first["label"], (role, Line2D([0], [0], linestyle=ls, color=col, marker=mk,
                                                            markersize=5, markerfacecolor=face, markeredgecolor=col,
                                                            linewidth=2.2 if role == "map" else 1.4,
                                                            label=first["label"])))
        chance = {r["category"]: float(r["mean"]) for r in rs if r["role"] == "chance" and r["mean"]}
        if len(set(chance.values())) == 1:
            ax.axhline(next(iter(chance.values())), color=CHANCE_COLOR, linewidth=1.2, zorder=1)
        elif chance:   # per category: chance depends on the category's items
            ax.plot(range(len(cats)), [chance.get(c, math.nan) for c in cats], color=CHANCE_COLOR, linewidth=1.2,
                    marker="_", markersize=10, zorder=1, label="chance")
        if chance:
            legend.setdefault("chance", ("chance", Line2D([0], [0], color=CHANCE_COLOR, linewidth=1.2, label="chance")))
        ax.set_xticks(range(len(cats)), [f"{shown[c]}\nn={ns[c]}" for c in cats], fontsize=8.5)
        ax.set_xlim(-0.4, len(cats) - 0.6)
        ax.set_title(label, loc="left", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.legend(handles=_legend(legend), loc="upper left", bbox_to_anchor=(1.0, 0.95), frameon=False,
               fontsize=8.5, title="95% CI; n = items per category", title_fontsize=8)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


BY_LENGTH_FIELDS = ("pair", "source", "receiver", "window", "eval", "dataset", "name", "arm", "role", "trained",
                    "bucket", "x", "n", "mean", "lo", "hi")


def by_length_path(out: Path) -> Path:
    """The ``-by-length`` PNG beside the plot PNG ``out``."""
    return Path(out).with_name(Path(out).stem + "-by-length.png")


def by_length_rows(table: Table) -> list[dict[str, object]]:
    """One row per (pair, by-length eval, arm drawn there, bucket): the maps, receiver and source natives, receiver
    no-context; + the eval's ``chance`` per bucket."""
    labels = [g.label for g in table.groups]
    rows: list[dict[str, object]] = []
    for pair, (source, receiver, window) in table.pairs.items():
        for g in table.groups:
            xs = g.buckets.get(receiver, {})
            name = g.label if labels.count(g.label) == 1 else f"{g.label} ({'think' if g.reasoning else 'no think'})"
            head = {"pair": pair, "source": table.names.get(source, source),
                    "receiver": table.names.get(receiver, receiver), "window": window, "eval": g.eval_id,
                    "dataset": g.dataset, "name": name}
            for b in (*g.bars, *g.qonly):
                role = "map" if b.role == "map" and b.pair == pair and not b.hatch else \
                    "receiver" if b.arm == f"native:{receiver}" else "source" if b.arm == f"native:{source}" else \
                    "qonly" if b.arm == f"qonly:{receiver}" else None
                for k, st in b.by_length.items() if role else ():
                    rows.append({**head, "arm": b.arm, "role": role, "trained": b.trained or "", "bucket": k,
                                 "x": _num(xs[k]), "n": st.n, "mean": _num(st.mean), "lo": _num(st.lo),
                                 "hi": _num(st.hi)})
            for k, x in xs.items() if g.chance is not None else ():
                rows.append({**head, "arm": "chance", "role": "chance", "trained": "", "bucket": k, "x": _num(x),
                             "n": "", "mean": _num(g.chance), "lo": "", "hi": ""})
    return rows


def render_by_length(table: Table, out: Path) -> list[Path]:
    """Write the by-length CSV beside ``out`` and draw its figures from that CSV only."""
    import csv
    import io

    from kvt.store.atomic import write_bytes_atomic

    out = Path(out)
    buf = io.StringIO()
    buf.write(f"# {table.plot} ({table.phase}); inputs {table.inputs_sha}\n")
    w = csv.DictWriter(buf, fieldnames=BY_LENGTH_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(by_length_rows(table))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(out.with_suffix(".csv"), buf.getvalue().encode("utf-8"))
    return draw_by_length(out.with_suffix(".csv"), out)


def draw_by_length(csv_path: Path, out: Path) -> list[Path]:
    """One figure per pair from a by-length CSV: one panel per eval, score vs context-piece length (shared log2 x),
    one line per arm (:func:`_arm_lines`; maps with 95% CIs and n), chance grey, the map's trained length dash-dot;
    several pairs write ``<out stem>-<pair>.png``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    note, rows = read_csv(csv_path)
    out = Path(out)
    pairs = list(dict.fromkeys(r["pair"] for r in rows))
    written: list[Path] = []
    for pair in pairs:
        rs = [r for r in rows if r["pair"] == pair]
        source, receiver, window = rs[0]["source"], rs[0]["receiver"], int(rs[0]["window"])
        rank = {d: k for k, d in enumerate(BY_LENGTH_EVALS)}
        evals = sorted(dict.fromkeys((r["eval"], r["name"], r["dataset"]) for r in rs),
                       key=lambda e: rank.get(by_length_family(e[2]) or "", len(rank)))
        style = _arm_lines(rs)
        maps = [a for a in style if any(r["arm"] == a and r["role"] == "map" for r in rs)]
        trained = sorted({int(r["trained"]) for r in rs if r["trained"]})
        xs_all = [float(r["x"]) for r in rs]
        lo, hi = min(xs_all) / 1.6, max([*xs_all, *trained]) * 1.6
        ticks = [1024 * 2 ** k for k in range(-1, 12) if lo <= 1024 * 2 ** k <= hi]
        fig, axes = _panels(len(evals), 3.4)
        labels = {"receiver": f"{receiver} native", "source": f"{source} native", "qonly": f"{receiver} no-context"}
        legend: dict[str, tuple[str, Line2D]] = {}
        for ax, (eid, name, _) in zip(axes.flat, evals, strict=False):
            here = [r for r in rs if r["eval"] == eid]
            for arm in dict.fromkeys(r["arm"] for r in here if r["role"] != "chance"):
                pts = sorted((float(r["x"]), r) for r in here if r["arm"] == arm)
                role = pts[0][1]["role"]
                col, ls, mk = style[arm]
                xs, ys = [x for x, _ in pts], [float(r["mean"]) for _, r in pts]
                face = "white" if role == "source" else col
                lw = 2.2 if role == "map" else 1.4
                ax.plot(xs, ys, ls, color=col, marker=mk, markersize=5 if role == "map" else 4, markerfacecolor=face,
                        markeredgecolor=col, linewidth=lw, zorder=4 if role == "map" else 3)
                if role == "map":
                    for x, r in pts:
                        if r["lo"] and r["hi"]:
                            ax.errorbar(x, float(r["mean"]), yerr=[[float(r["mean"]) - float(r["lo"])],
                                                                   [float(r["hi"]) - float(r["mean"])]],
                                        fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, alpha=0.6, zorder=3)
                        ax.annotate(r["n"], (x, float(r["mean"])), fontsize=6.5, color="#555555", xytext=(4, 3),
                                    textcoords="offset points", zorder=5)
                    lab = (f"map {arm.removeprefix('map:').split('@')[0]}" if len(maps) > 1 else "map") + \
                        " (95% CI, n)"
                else:
                    lab = labels.get(role, arm)
                legend.setdefault(lab, (role, Line2D([0], [0], linestyle=ls, color=col, marker=mk, markersize=4,
                                                     markerfacecolor=face, markeredgecolor=col, linewidth=lw,
                                                     label=lab)))
            chance = sorted((float(r["x"]), float(r["mean"])) for r in here if r["role"] == "chance" and r["mean"])
            if chance:
                if len({c for _, c in chance}) == 1:
                    ax.axhline(chance[0][1], color=CHANCE_COLOR, linewidth=1.2, zorder=1)
                else:
                    ax.plot(*zip(*chance, strict=True), color=CHANCE_COLOR, linewidth=1.2, zorder=1)
                legend.setdefault("chance", ("chance", Line2D([0], [0], color=CHANCE_COLOR, linewidth=1.2,
                                                              label="chance")))
            if window < hi:
                ax.axvspan(window, hi, color="#eeeeee", zorder=0)
                ax.text(window, 0.98, f"beyond the {_k(window)} window ", fontsize=7, rotation=90, va="top",
                        ha="right", color="#777777", transform=ax.get_xaxis_transform())
            for t in trained:   # named in the legend: a label in the panel would cross the lines
                ax.axvline(t, color=TRAINED_COLOR, linestyle="-.", linewidth=1.0, zorder=1)
                legend.setdefault(f"map trained <= {_k(t)}", ("trained", Line2D(
                    [0], [0], color=TRAINED_COLOR, linestyle="-.", linewidth=1.0, label=f"map trained <= {_k(t)}")))
            ax.set_xscale("log", base=2)
            ax.set_xticks(ticks, [_k(t) for t in ticks], fontsize=8)
            ax.minorticks_off()
            ax.set_xlim(lo, hi)
            ax.xaxis.grid(True, color="#eeeeee", linewidth=0.6)
            ax.set_title(name, loc="left", fontsize=10)
        fig.suptitle(f"{source} -> {receiver}: score vs context length", x=0.01, ha="left", fontsize=11)
        fig.supxlabel("context-piece (prefill) length, receiver tokens (point = median of its bucket)", fontsize=9)
        fig.text(0.01, 0.0, f"{note}; buckets merged to >= {BY_LENGTH_MIN_N} items; every line on the items all "
                 f"arms answered", fontsize=7, color="#555555", va="top")
        fig.legend(handles=_legend(legend), loc="upper left", bbox_to_anchor=(1.0, 0.92), frameon=False,
                   fontsize=8.5)
        fig.tight_layout()
        dst = out if len(pairs) == 1 else out.with_name(f"{out.stem}-{pair}.png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(dst)
    return written


def render_nu_sweep(rows: Sequence[Mapping[str, object]], out: Path, *, title: str, footer: str) -> Path:
    """The stage-1 nu sweep knee plot: held-out boundary NLL and NRMSE vs log2 nu, one panel each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, mark = "#333333", RECEIVER_HUES[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, label in ((axes[0], "heldout_nll", "mean held-out boundary NLL (nats)"),
                           (axes[1], "nrmse", "pooled held-out NRMSE")):
        pts = [(int(r["nu"]), float(r[key])) for r in rows if r[key] is not None]   # type: ignore[arg-type]
        if pts:
            ax.plot(*zip(*pts, strict=True), color=mark, linewidth=2, marker="o", markersize=8)
            nu, v = min(pts, key=lambda p: (p[1], p[0]))
            ax.annotate(f"nu={nu}: {v:.4g}", (nu, v), textcoords="offset points", xytext=(6, 8), color=ink,
                        fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([int(r["nu"]) for r in rows], [str(r["nu"]) for r in rows])   # type: ignore[call-overload]
        ax.minorticks_off()
        ax.set_xlabel("nu (source layers per target layer)", color=ink)
        ax.set_ylabel(label, color=ink)
        ax.grid(True, color="#e0e0e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title, fontsize=11, color=ink)
    fig.text(0.01, 0.01, footer, fontsize=7, color="#666666", wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
