"""The one config-driven bar plot (old ``tools/plot_1013_p1.py`` look): one bar group per eval with 95%
document-clustered bootstrap CIs, over the ``pairs`` of a ``[[plots]]`` entry (:class:`~kvt.config.schema.PlotConfig`):
one pair = a pair plot, one source into several receivers = a receiver ladder, any other grouping = another entry.

**What is drawn** comes only from config: per pair, the evals = the pipeline jobs' evals of that pair
(``JobConfig.eval_ids`` + ``n_for``; :func:`job_evals`) and the bars = those jobs' ``arms`` over their ``maps`` /
``controls``, resolved per eval by ``kvt.evals.arms.resolve_arms`` (each map / control on the evals its entry's
``evals`` scope allows), kept when their class is in ``PlotConfig.arms`` (``natives``, ``generic`` / ``task`` maps,
``controls``, ``qonly``). An eval's group holds every pair that runs it, in config order: per pair its source native
(once per model per group), maps (generic, then task-specific), controls, other natives, receiver native; a ``qonly``
arm is a dashed line over its pair's bars. Colours: one hue per receiver; light = a map of that receiver (task maps
hatched ``//``, controls ``xx``), solid = its native, white = a source native, grey = another native. Models are named
by ``ModelSpec.label``.

Sections (headers + dashed separators) = the dataset's input length (``EvalSpec.input``): short context / long
context; within a section the groups of one dataset (``EvalSpec.dataset``) sit side by side under one name, reasoning
off before on, each with a small "reasoning on / off" label (``EvalSpec.thinking``). The background of each group =
its output length (``EvalSpec.output_len``: green short, red long). An eval none of whose arms has a row in the
plotted pass is left out (named in the footer). Chance = ``EvalSpec.chance``, else the mean of 1 / options over the
group's target items. Every number comes from :mod:`kvt.analysis.results` (exact result files, retry merged, scores
joined) and :class:`~kvt.analysis.stats.ClusterBoot` with ``GlobalsConfig.plot`` (``n_boot``, ``boot_seed``, the gap
rule, ``require_retry_complete``).

**Items (DECISIONS #38, D29; windows: ``kvt.evals.lengths``).** A group's target = the D29 item set of every plotted
pair (``pair_walk``: the first N ANSWERED items of the eval's canonical order, walking past the items whose prompt +
largest decode exceeds the pair window in its source's or receiver's own tokenizer; ``full``: N = the smallest n the
plotted pairs' jobs give the eval, ``globals [runner] full_n`` = 500 by default; ``screen``: N =
``PipelineConfig.screen_n`` else ``GlobalsConfig.runner.screen_n``, 100), the items every pair shares, so no arm is
judged on a different item set. The detail under the eval's name reports n (items used), the items skipped on the
way (beyond the window) and "n < N: ran out" when the eval holds fewer such items. ``PlotConfig.max_prefill``
further keeps items whose context piece is at most that long. Each bar = that arm's mean over EVERY used item it has, with its own
document-clustered CI and a tiny ``n=k`` (complete) or ``n=k/N`` (items still pending) under it; there is no forced
intersection unless ``PlotConfig.common``. Paired statistics
(differences of a map / control / other native vs its pair's source and receiver natives, and gap recovered) are
computed on the items COMMON to the arms compared, each with its own resamples, and every such number carries its own
n. A map / control without an artifact is "not fitted" / "not trained".

**Footer.** Per arm (arms with identical values share one line): backend, GPU, transformers / torch and code commit
(``kvt.evals.run.git_commit``) seen in its rows and headers, with a warning when an arm mixes GPUs, versions or
commits (keys never contain them; rule 8 stays explicit), and a note for arms read from migrated files (their header
notes go into the JSON). Score rows of a harness scorer must share one harness lock within a group: a group with mixed
locks is drawn empty with a warning ("refused"), the other groups are unaffected (critic #21). Each map's caption says
"trained <= L tokens" (DECISIONS #32). The plotted numbers are also written as JSON next to the PNG (``inputs_sha`` =
h16 of every (eval, arm, result key, scorer, N, items used, items present) read).

**By length** (:func:`render_by_length`, ``<plot>-by-length.png``, ``<plot>-by-length-<pair>.png`` for several pairs):
one figure per pair, score against the items' context-piece length (powers of two, counted with the pair's receiver),
one colour per eval: solid = the pair's map, dashed = its receiver native, dotted = its source native; the region
beyond the pair's window shaded and the map's training length marked: the same items and values as the bars, sliced
by prefill length.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import textwrap
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal

from kvt.analysis.results import ArmValues, ItemList, pairing, values
from kvt.analysis.stats import ClusterBoot, Stat
from kvt.config.keys import h16
from kvt.config.schema import (
    AttnCalibConfig,
    EvalRegistry,
    EvalSpec,
    GlobalsConfig,
    JobConfig,
    KLDistillConfig,
    LoraKLControl,
    MethodConfig,
    ModelSpec,
    PairConfig,
    PipelineConfig,
    PlotConfig,
    PlotStats,
    RecolorConfig,
    ReldepthRidgeConfig,
    RwridgeConfig,
    SftControl,
    TopkRidgeConfig,
)
from kvt.evals.base import ArmId
from kvt.evals.lengths import ItemLength, pair_window

__all__ = ["Bar", "Group", "PairArtifacts", "PlotInputs", "Table", "build_table", "job_evals", "length_bucket", "plot",
           "render", "render_by_length", "trained_len"]

Phase = Literal["screen", "full"]
Role = Literal["source", "map", "control", "extra", "receiver", "qonly"]
PENDING = "-"                      # digest / key of an arm whose map / control has no artifact yet

SECTIONS = {"short": "short context", "long": "long context"}          # EvalSpec.input -> section header
OUTPUT_BG = {"short": "#e8f5e9", "long": "#fdecea"}
BG_RULE = "background = output length: green short, red long"
RECEIVER_HUES = ("#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00")   # Okabe-Ito, one per receiver
MAP_TINTS = (0.55, 0.3, 0.75)      # the 1st / 2nd / 3rd generic map of a pair: lighter or darker tints of its hue
HATCH = {"task": "//", "control": "xx"}
EXTRA_NATIVE_COLOR = "#9e9e9e"
QONLY_COLOR = "#404040"
BUCKET_EDGES = tuple(1024 * 2 ** k for k in range(11))   # 1k ... 1M: length buckets (context-piece tokens)


def _k(t: int) -> str:
    return f"{t // 1048576}M" if t >= 1048576 and t % 1048576 == 0 else f"{t // 1024}k" if t % 1024 == 0 else str(t)


def length_bucket(tokens: int) -> str:
    """The by-length bucket of a context piece of ``tokens`` tokens: ``<=1k``, ``1k-2k``, ..., ``512k-1M``, ``>1M``."""
    if tokens <= BUCKET_EDGES[0]:
        return f"<={_k(BUCKET_EDGES[0])}"
    for lo, hi in zip(BUCKET_EDGES, BUCKET_EDGES[1:], strict=False):
        if tokens <= hi:
            return f"{_k(lo)}-{_k(hi)}"
    return f">{_k(BUCKET_EDGES[-1])}"


BUCKETS = (length_bucket(0), *(length_bucket(e + 1) for e in BUCKET_EDGES))   # every bucket, in order
CHANCE_COLOR = "#b0b0b0"
METRICS = {"deveval": "pass@1", "bcb": "pass@1", "qmsum_judge": "key-fact recall", "math500": "accuracy (math_verify)"}
NOUNS = {"zebralogic": "puzzles", "zebralogic_cot": "puzzles", "longhealth_test": "patients",
         "bamboo_paperqa_16k": "papers", "qmsum": "meetings", "deveval": "repos", "bcb": "library groups",
         "math500": "problems", "hellaswag": "items", "piqa": "items", "arc_challenge": "items"}
MIX_FIELDS = ("gpu", "tf", "torch", "code_commit")
LEGACY_COMMIT = "legacy"                 # code_commit of migrated rows (kvt/migrate/results.py)


# ------------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class PairArtifacts:
    """The fitted artifacts of one pair: map name / control name -> ``kvt.evals.arms.ArtifactRef`` (directory key +
    digest). A configured map without an entry is drawn as "not fitted"."""

    maps: Mapping[str, object] = field(default_factory=dict)
    controls: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PlotInputs:
    """What the plot reads besides configs: the pairs' artifacts, each eval's item list (canonical order + clusters),
    each bench's version, the results root (None = hot), the configs root (None = the repo's ``configs/``) and
    ``lengths_of(spec, model)`` = item id -> :class:`~kvt.evals.lengths.ItemLength` of the eval's items for decoding
    model ``model`` (None: lengths unknown, every item fits and no length plot is drawn); ``refused_of(spec, pair)`` = the
    eval-set ids a native endpoint of the pair refuses (``kvt.evals.lengths.pair_refused``; None: none)."""

    artifacts: Mapping[str, PairArtifacts]
    items_of: Callable[[EvalSpec], ItemList]
    bench_version: Callable[[str], str]
    root: Path | None = None
    configs: Path | None = None
    lengths_of: Callable[[EvalSpec, str], Mapping[str, ItemLength]] | None = None
    refused_of: Callable[[EvalSpec, str], Collection[str]] | None = None

    @classmethod
    def default(cls, artifacts: Mapping[str, PairArtifacts], *, root: Path | None = None) -> PlotInputs:
        """Item lists from the bench loaders (data pins; tokenizer-free), versions from the benches."""
        from kvt.analysis.results import item_list
        from kvt.config.load import load_endpoints, load_globals, load_model, load_pair
        from kvt.evals.benches import bench
        from kvt.evals.lengths import LazyLengths, pair_refused
        from kvt.evals.protocol import eval_items
        from kvt.models.registry import load_tokenizer

        rules = load_globals()
        tok_of = cache(lambda model: load_tokenizer(load_model(model)))

        def lengths_of(spec: EvalSpec, model: str) -> Mapping[str, ItemLength]:
            b = bench(spec.bench)
            items = eval_items(spec, b, "eval", rules=rules)
            return LazyLengths(spec, items, load_model(model), tok_of(model), bench_version=b.version)

        def refused_of(spec: EvalSpec, pair: str) -> Collection[str]:
            items = eval_items(spec, bench(spec.bench), "eval", rules=rules)
            return pair_refused(spec, items, load_pair(pair), load_endpoints())

        return cls(artifacts=artifacts, items_of=lambda spec: item_list(spec, rules=rules),
                   bench_version=lambda b: bench(b).version, root=root, lengths_of=lengths_of, refused_of=refused_of)


# ------------------------------------------------------------------------------------------------- table
@dataclass(frozen=True)
class Bar:
    """One bar (or a qonly line): ``arm`` = its key in the group (``native:<model>``, ``qonly:<model>``,
    ``map:<name>@<pair>``, ``control:<name>@<pair>``), ``pair`` = the pair it belongs to (a native shared by several
    pairs: the first), ``label`` = tick and legend label; ``stat`` = the arm's mean over the ``have`` of the group's
    ``want`` target items it has (None when it has none, or the group is refused); ``status`` = ``ok`` (every target
    item) | ``partial`` | ``pending`` (none yet) | ``not fitted`` | ``not trained`` | ``refused``; ``diffs`` = paired
    differences / gap recovered on the common items (each Stat has its own n); ``want`` = the target items used (within
    the window); ``by_length`` = length bucket -> the arm's mean on its items in that bucket; ``trained`` = a map's
    training length (DECISIONS #32)."""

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

    @property
    def n_label(self) -> str:
        """``n=k`` when complete, else ``n=k/N`` (DECISIONS #38)."""
        return f"n={self.have}" if self.have == self.want else f"n={self.have}/{self.want}"

    @property
    def legacy(self) -> str:
        """``all`` when every plotted row was migrated (``code_commit`` ``legacy``), ``part`` when some were, else
        ``none``."""
        commits = set(self.env.get("code_commit", ()))
        return "none" if LEGACY_COMMIT not in commits else "all" if commits == {LEGACY_COMMIT} else "part"

    @property
    def tick_label(self) -> str:
        """``label`` plus `` (LEGACY)`` / `` (part LEGACY)`` for migrated rows."""
        return self.label + {"all": " (LEGACY)", "part": " (part LEGACY)", "none": ""}[self.legacy]


@dataclass(frozen=True)
class Group:
    """One eval: ``label`` = its dataset's display name, ``detail`` = the item count / metric lines under it;
    ``section`` = its input-length section (:data:`SECTIONS`), ``reasoning`` = thinking on, ``output`` = output length
    (the background); ``n`` = the plotted pairs' (smallest) n for this eval, ``N`` = the phase's target item count
    (screen: the screen size), ``clusters`` = documents among the used items; ``qonly`` = one line per pair that has
    one; ``refused`` = why the group draws no numbers (mixed harness locks), else None; ``window`` = the smallest
    plotted pair window (None: lengths unknown), ``beyond`` = items skipped (D29: walked past, beyond the window),
    ``over_prefill`` = target items longer than ``PlotConfig.max_prefill``; ``buckets`` = the length buckets with items, in order."""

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
    buckets: tuple[str, ...] = ()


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
    pairs: Mapping[str, tuple[str, str, int]] = field(default_factory=dict)   # pair -> (source, receiver, window)

    def to_json(self) -> dict[str, object]:
        def stat(s: Stat | None) -> object:
            return None if s is None else s.to_json()

        def bar(b: Bar) -> dict[str, object]:
            return {"arm": b.arm, "pair": b.pair, "role": b.role, "label": b.tick_label, "legacy": b.legacy,
                    "status": b.status, "stat": stat(b.stat), "have": b.have, "want": b.want,
                    "result_key": b.result_key, "retry_pending": b.retry_pending,
                    "diffs": {k: stat(v) for k, v in b.diffs.items()}, "env": {k: list(v) for k, v in b.env.items()},
                    "notes": list(b.notes), "by_length": {k: stat(v) for k, v in b.by_length.items()},
                    "trained": b.trained}

        return {"plot": self.plot, "phase": self.phase, "title": self.title,
                "inputs_sha": self.inputs_sha, "stats": dataclasses.asdict(self.stats),
                "warnings": list(self.warnings), "footer": list(self.footer), "omitted": list(self.omitted),
                "groups": [{"eval": g.eval_id, "label": g.label, "detail": g.detail, "dataset": g.dataset,
                            "section": g.section, "reasoning": g.reasoning, "output": g.output, "n": g.n, "N": g.N,
                            "screen": g.N < g.n, "clusters": g.clusters, "chance": g.chance, "scorer": g.scorer,
                            "harness_lock": g.harness_lock, "refused": g.refused, "window": g.window,
                            "beyond": g.beyond, "over_prefill": g.over_prefill, "buckets": list(g.buckets),
                            "bars": [bar(b) for b in g.bars],
                            "qonly": [bar(q) for q in g.qonly]} for g in self.groups]}


# ------------------------------------------------------------------------------------------------- config helpers
def job_evals(jobs: Sequence[JobConfig], registry: EvalRegistry, full: int) -> list[tuple[str, int]]:
    """(eval id, n) over ``jobs`` (``JobConfig.eval_ids`` / ``n_for`` with ``full`` = ``globals [runner] full_n``) in
    first-seen order, the largest n of an eval
    several jobs run (their nodes merge with the largest n)."""
    out: dict[str, int] = {}
    for j in jobs:
        for i in j.eval_ids(registry):
            out[i] = max(out.get(i, 0), j.n_for(registry.evals[i], full))
    return list(out.items())


def merged_job(pipeline: PipelineConfig, pair: str) -> tuple[list[JobConfig], JobConfig]:
    """The pipeline's jobs of ``pair`` and their union as one job (maps, controls, evals, think, arms, natives in
    first-seen order): what the plot draws of that pair."""
    jobs = [j for j in pipeline.jobs if j.pair == pair]
    if not jobs:
        raise ValueError(f"pair {pair} is in no job of pipeline {pipeline.name} (a plot draws its jobs' evals, arms)")

    def union(attr: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(x for j in jobs for x in getattr(j, attr)))

    return jobs, JobConfig(pair=pair, maps=union("maps"), controls=union("controls"), evals=union("evals"),
                           think=union("think"), arms=union("arms"),
                           natives={k: v for j in jobs for k, v in j.natives.items()})


def trained_len(m: MethodConfig) -> int:
    """The longest sequence a map recipe trains on (DECISIONS #32 "trained <= L tokens"): its stage-1 doc length and
    its stage-2 data length."""
    return max(m.stage1.docs.context_len, m.stage2.data.context_len if m.stage2 is not None else 0)


def method_label(m: MethodConfig) -> str:
    if isinstance(m.stage2, KLDistillConfig):
        return "KVLingo"
    if isinstance(m.stage2, AttnCalibConfig):
        return "HeteroFold"
    s1 = m.stage1
    if isinstance(s1, TopkRidgeConfig):
        return "ridge"
    if isinstance(s1, RwridgeConfig):
        return "rwridge"
    if isinstance(s1, ReldepthRidgeConfig):
        return "rel-depth ridge"
    if isinstance(s1, RecolorConfig):
        return "Recolor"
    return type(s1).__name__


def control_label(c: object) -> str:
    if isinstance(c, LoraKLControl):
        return f"LoRA r{c.rank}"
    if isinstance(c, SftControl):
        return "FT gold" if c.target == "gold" else "FT distill"
    return type(c).__name__


def _tint(hex_color: str, f: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(round(c + (255 - c) * f) for c in (r, g, b)))


# ------------------------------------------------------------------------------------------------- arm specs
@dataclass(frozen=True)
class _ArmSpec:
    arm: ArmId
    key: str                     # Bar.arm
    pair: str
    role: Role
    label: str
    face: str
    edge: str
    hatch: str
    missing: str | None          # "not fitted" / "not trained": no artifact
    trained: int | None = None   # a map's training length (trained_len)


def _refs(names: Sequence[str], have: Mapping[str, object]) -> dict[str, object]:
    from kvt.evals.arms import ArtifactRef

    return {n: have.get(n) or ArtifactRef(key=PENDING, digest=PENDING) for n in names}


def _name(models: Mapping[str, ModelSpec], model: str) -> str:
    """The display name of a model (``ModelSpec.label``, else its config name)."""
    return models[model].label or model


def _arm_specs(pairs: Sequence[tuple[PairConfig, JobConfig]], spec: EvalSpec, cfg: PlotConfig,
               inp: PlotInputs, registry: EvalRegistry, endpoints: Mapping[str, object],
               models: Mapping[str, ModelSpec]) -> tuple[list[_ArmSpec], list[tuple[str, str, str]]]:
    """The bars of one eval over ``pairs`` (each with its merged job; module doc) and the (bar, source native, receiver
    native) keys of its paired statistics."""
    from kvt.evals.arms import resolve_arms

    hues: dict[str, str] = {}
    roles = ("source", "map", "control", "extra", "receiver", "qonly")     # bar order within a pair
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
        mine: list[_ArmSpec] = []
        n_generic = 0
        for a in arms:
            if a.kind in ("native", "qonly"):
                key = f"{a.kind}:{a.model}"
                if (("qonly" if a.kind == "qonly" else "natives") not in cfg.arms) or key in seen:
                    continue                                   # a model's native is drawn once per group
                disp = _name(models, a.model)
                role, face, edge = ("qonly", QONLY_COLOR, QONLY_COLOR) if a.kind == "qonly" else \
                    ("source", "white", "black") if a.model == pair.source else \
                    ("receiver", hue, hue) if a.model == pair.receiver else ("extra", EXTRA_NATIVE_COLOR, "black")
                label = f"{disp} without context" if a.kind == "qonly" else f"{disp} native"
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
                                     f"{S}→{R} {'task map' if task else 'map'} ({name})",
                                     _tint(hue, tint), hue, HATCH["task"] if task else "",
                                     "not fitted" if a.map_digest == PENDING else None, trained_len(method)))
            elif "controls" in cfg.arms:
                name = a.entry
                mine.append(_ArmSpec(a, f"control:{name}@{pair.name}", pair.name, "control",
                                     f"{S} + {control_label(pair.controls[name].control)} ({name}, for {R})",
                                     _tint(hue, MAP_TINTS[0]), hue, HATCH["control"],
                                     "not trained" if a.ckpt_digest == PENDING else None))
        mine.sort(key=lambda s: roles.index(s.role))            # stable: config order within a role
        seen.update(s.key for s in mine)
        out += mine
        diffs += [(s.key, f"native:{pair.source}", f"native:{pair.receiver}") for s in mine
                  if s.role in ("map", "control", "extra")]
    return out, diffs


# ------------------------------------------------------------------------------------------------- one group
def _chance(spec: EvalSpec, items: ItemList, ids: Sequence[str]) -> float | None:
    if spec.chance is not None:
        return spec.chance
    k = [items.n_options.get(i, 0) for i in ids]
    if not k or not all(k):
        return None
    return sum(1.0 / x for x in k) / len(k)


class _Boots:
    """One :class:`ClusterBoot` per distinct paired item list of a group (an arm's own items, or the items common to
    the arms a paired statistic compares), all with the plot's ``n_boot`` / ``boot_seed``."""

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
    """Paired differences of ``arm`` vs the ``low`` / ``high`` natives and its gap recovered, each on the items common
    to the arms it compares (DECISIONS #38)."""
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
           common: bool = False, split: tuple[str, str] | None = None) -> Group:
    """``screen_n`` None = the full phase; ``diff_pairs`` = (bar key, low native key, high native key): paired
    differences + gap recovered; ``windows`` = pair -> (its receiver, its window), ``sources`` = pair -> its source,
    for every pair of the group (module doc: the target = the D29 items every pair answers, at most ``max_prefill``
    context tokens)."""
    from kvt.evals.lengths import pair_walk
    from kvt.scoring.base import score_file_name, scorer_info

    items = inp.items_of(spec)
    N = n if screen_n is None else min(screen_n, n)
    lens: dict[str, Mapping[str, ItemLength]] = {}
    if inp.lengths_of is not None:
        for p, (receiver, _) in windows.items():
            for m in (sources[p], receiver):
                if m not in lens:
                    lens[m] = inp.lengths_of(spec, m)
    if lens:                                 # D29: each pair's first N answered items; the group plots the shared ones
        walks = [pair_walk(items.ids, N, w, [lens[sources[p]], lens[r]],
                           inp.refused_of(spec, p) if inp.refused_of is not None else ())
                 for p, (r, w) in windows.items()]
        shared = set.intersection(*(set(kept) for kept, _ in walks))
        target = [i for i in walks[0][0] if i in shared]
        beyond = max(skipped for _, skipped in walks)
    else:
        target, beyond = list(items.prefix(N)), 0
    short = N - len(target)                  # the eval ran out of items within the window (or the pairs' sets differ)
    if split is not None:                    # one value of EvalSpec.plot_split: this group's share of the target
        key, value = split
        target = [i for i in target if items.meta.get(i, {}).get(key) == value]
    used = target
    if max_prefill is not None and lens:
        used = [i for i in used if all(lens[r][i].context <= max_prefill for r, _ in windows.values())]
    over = len(target) - len(used)
    wanted = tuple(used)
    version = inp.bench_version(spec.bench)
    stats = rules.plot
    vals: dict[str, ArmValues] = {}
    for s in specs:
        if s.missing is None:
            vals[s.key] = values(spec, s.arm, wanted=wanted, models=models, rules=rules, bench_version=version,
                                 root=inp.root)
    have = {k: set(v.values) for k, v in vals.items()}
    if common:                       # every bar on the items every arm with rows has (PlotConfig.common)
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
    bucket_of: dict[str, dict[str, str]] = {r: {i: length_bucket(L[i].context) for i in wanted}
                                           for r, L in lens.items()}
    bars, qonly = [], []
    for s in specs:
        v = vals.get(s.key)
        k = len(have.get(s.key, ()))
        stat: Stat | None = None
        diffs: dict[str, Stat | None] = {}
        by_length: dict[str, Stat] = {}
        if s.missing is not None:
            status = s.missing
        elif refused is not None:
            status = "refused"
        else:
            status = "ok" if k and k == len(wanted) else "partial" if k else "pending"
            if k:
                stat = boots.of(have[s.key]).mean_ci(v.values)  # type: ignore[union-attr]
                for arm, low, high in diff_pairs:
                    if arm == s.key:
                        diffs = _diffs(arm, low, high, have, vals, boots, stats)
                if s.pair in windows and windows[s.pair][0] in bucket_of:
                    where = bucket_of[windows[s.pair][0]]
                    for b in BUCKETS:
                        ids = {i for i in have[s.key] if where[i] == b}
                        if ids:
                            by_length[b] = boots.of(ids).mean_ci(v.values)  # type: ignore[union-attr]
        b = Bar(arm=s.key, pair=s.pair, role=s.role, label=s.label, face=s.face, edge=s.edge, hatch=s.hatch,
                stat=stat, status=status, env=v.env if v is not None else {}, have=k, want=len(wanted),
                result_key=v.result_key if v is not None else "", diffs=diffs,
                retry_pending=v.retry_pending if v is not None else 0, notes=v.notes if v is not None else (),
                by_length=by_length, trained=s.trained)
        (qonly if s.role == "qonly" else bars).append(b)
    G = len({items.docs[i] for i in wanted})
    window = min((w for _, w in windows.values()), default=None) if lens else None
    metric = METRICS.get(spec.scorer or "")
    detail = f"n={len(wanted)}" + (f" of {n}" if N < n else "")           # short: one line per group slot
    detail += f", {G} {NOUNS.get(spec.bench, 'documents')}" if metric else ""
    cut = ([f"n < {N}: ran out"] if short and split is None else []) + \
          ([f"{beyond} > {_k(window)} skipped"] if beyond and window is not None else []) + \
          ([f"{over} > {_k(max_prefill)} prefill"] if over and max_prefill is not None else [])
    if cut:
        detail += "\n" + ", ".join(cut)
    detail += (f"\n{metric}" if metric else "")
    open_ = [b for b in bars if b.status not in ("ok", "refused")]
    note = refused or (f"{len(open_)} arm(s) incomplete" if open_ else "")
    buckets = tuple(b for b in BUCKETS if any(b in x.by_length for x in (*bars, *qonly)))
    eval_id, label = ((spec.id, spec.label) if split is None
                      else (f"{spec.id}[{split[1]}]", f"{re.sub(r' [(][^)]*[)]$', '', spec.label)}: {split[1]}"))
    return Group(eval_id=eval_id, label=label, detail=detail,
                 dataset=spec.dataset if split is None else f"{spec.dataset}[{split[1]}]",
                 section=SECTIONS[spec.input], reasoning=spec.thinking, output=spec.output_len, n=n, N=N, clusters=G,
                 chance=_chance(spec, items, wanted), bars=tuple(bars), qonly=tuple(qonly),
                 scorer=score_file_name(spec.scorer) if spec.scorer else None, harness_lock=lock, note=note,
                 refused=refused, window=window, beyond=beyond, over_prefill=over, buckets=buckets)


# ------------------------------------------------------------------------------------------------- footer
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
    same: dict[str, list[str]] = {}            # one line per distinct provenance, naming the arms that share it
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


# ------------------------------------------------------------------------------------------------- build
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


def build_table(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Phase, inputs: PlotInputs) -> Table:
    """Every plotted number of ``cfg`` (module doc)."""
    from kvt.config.load import load_pipeline_pairs

    registry, models, endpoints, rules = _load(inputs)
    if rules.plot.ci != "percentile95" or rules.plot.cluster_by != "doc":
        raise ValueError(f"plot statistics {rules.plot.ci} / cluster_by {rules.plot.cluster_by} are not implemented")
    screen_n = None if phase == "full" else (pipeline.screen_n or rules.runner.screen_n)
    all_pairs = load_pipeline_pairs(pipeline, root=inputs.configs)
    pairs = [all_pairs[p] for p in cfg.pairs]
    jobs = {p.name: merged_job(pipeline, p.name) for p in pairs}
    per_pair = {p.name: dict(job_evals(jobs[p.name][0], registry, rules.runner.full_n)) for p in pairs}
    order: dict[str, int] = {}                  # eval -> the smallest n the plotted pairs give it, first-seen order
    for ns in per_pair.values():
        for eid, n in ns.items():
            order[eid] = min(order.get(eid, n), n)
    groups: list[Group] = []
    for eid, n in order.items():
        spec = registry.evals[eid]
        here = [(p, jobs[p.name][1]) for p in pairs if eid in per_pair[p.name]]
        specs, dp = _arm_specs(here, spec, cfg, inputs, registry, endpoints, models)
        windows = {p.name: (p.receiver, pair_window(p, models, rules)) for p, _ in here}
        sources = {p.name: p.source for p, _ in here}
        splits: list[tuple[str, str] | None] = [None]
        if spec.plot_split is not None:      # one group per value (e.g. RULER's task categories), in first-seen order
            items = inputs.items_of(spec)
            values = dict.fromkeys(items.meta.get(i, {}).get(spec.plot_split, "") for i in items.ids)
            splits = [(spec.plot_split, v) for v in values if v]
        for sp in splits:
            groups.append(_group(spec, n, specs, inputs, models, rules, screen_n, diff_pairs=dp, windows=windows,
                                 sources=sources, max_prefill=cfg.max_prefill, common=cfg.common, split=sp))
    groups, omitted = _arrange(groups)
    sources = dict.fromkeys(_name(models, p.source) for p in pairs)
    route = (f"{next(iter(sources))} → {' / '.join(_name(models, p.receiver) for p in pairs)}" if len(sources) == 1
             else " / ".join(f"{_name(models, p.source)}→{_name(models, p.receiver)}" for p in pairs))
    title = f"KV-cache transfer, accuracy per benchmark: {route}"
    if phase == "screen":
        title += " — screen (each pair's first screen_n answered items)"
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
                 footer=tuple(footer), warnings=tuple(warns), rule_box="\n".join([*rule, BG_RULE]),
                 inputs_sha=_inputs_sha(groups), stats=rules.plot, omitted=tuple(g.eval_id for g in omitted),
                 pairs={p.name: (p.source, p.receiver, pair_window(p, models, rules)) for p in pairs})


def _arrange(groups: Sequence[Group]) -> tuple[list[Group], list[Group]]:
    """(drawn, omitted): the groups in section order (:data:`SECTIONS`), within a section by dataset (first seen),
    reasoning off before on; an eval none of whose arms has a row in this pass is omitted."""
    rank = {name: i for i, name in enumerate(SECTIONS.values())}
    first: dict[str, int] = {}
    for g in groups:
        first.setdefault(g.dataset, len(first))
    drawn, omitted = [], []
    for g in sorted(groups, key=lambda g: (rank[g.section], first[g.dataset], g.reasoning)):
        (drawn if any(b.have for b in (*g.bars, *g.qonly)) else omitted).append(g)
    return drawn, omitted


# ------------------------------------------------------------------------------------------------- draw
def _runs(groups: Sequence[Group], key: Callable[[Group], object]) -> list[tuple[int, int]]:
    """[k0, k1) index ranges of consecutive groups with the same ``key``."""
    cuts = [k for k in range(1, len(groups)) if key(groups[k]) != key(groups[k - 1])]
    return list(zip([0, *cuts], [*cuts, len(groups)], strict=True)) if groups else []


def render(table: Table, out: Path) -> Path:
    """Draw ``table`` as the old 1013_p1 bar chart (PNG) and write its numbers as JSON beside it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory

    n_bars = sum(len(g.bars) for g in table.groups)
    width = min(60.0, max(22.0, 0.2 * n_bars + 0.35 * len(table.groups) + 4))
    st = table.stats
    foot = list(table.warnings) + list(table.footer) + [
        f"inputs {table.inputs_sha}; CIs: 95% document-cluster bootstrap ({st.ci}), {st.n_boot} resamples, seed "
        f"{st.boot_seed}; items = each plotted pair's first N answered items of the eval's canonical order (D29: "
        f"prompt + largest decode <= the pair window = min context_max, in each model's own tokenizer; never "
        f"truncated; the items walked past counted under the eval as 'skipped'); each bar = every such item that arm has (n under the bar; n=k/N: items pending); paired "
        f"statistics on the items common to the arms compared (n in the JSON)"]
    foot_in = 0.14 * len(foot) + 0.1            # inches of footer text below the group labels
    label_in = foot_in + 0.9                    # top of the group labels (dataset name + up to 4 detail lines)
    tick_in = 0.06 * max((len(b.tick_label) for g in table.groups for b in g.bars), default=0) + 0.5   # + n labels
    bottom_in = label_in + 0.1 + tick_in
    height = 5.1 + bottom_in                    # 5.1 in = axes + title, subtitle, legend
    fig, ax = plt.subplots(figsize=(width, height))
    x, ticks, ticklabels, extent = 0.0, [], [], []
    w, gap = 0.82, 1.6
    legend: dict[str, Bar] = {}                 # label -> its first bar (the legend swatch)
    qonly_drawn = False
    for g in table.groups:
        g0 = x
        xs: dict[str, list[float]] = {}         # pair -> its bars' x (a qonly line spans them)
        for b in g.bars:
            xs.setdefault(b.pair, []).append(x)
            if b.stat is not None and math.isfinite(b.stat.mean):
                st = b.stat
                ax.bar(x, st.mean, width=w, color=b.face, edgecolor=b.edge, hatch=b.hatch, linewidth=0.8, zorder=3)
                if math.isfinite(st.lo) and math.isfinite(st.hi):
                    ax.errorbar(x, st.mean, yerr=[[max(0.0, st.mean - st.lo)], [max(0.0, st.hi - st.mean)]], fmt="none", ecolor="black",
                                elinewidth=1.0, capsize=2.5, zorder=5)
                legend.setdefault(b.label, b)
            else:
                ax.text(x, 0.01, b.status, rotation=90, fontsize=6, ha="center", va="bottom", color="#777777")
            if b.status not in ("not fitted", "not trained", "refused"):       # tiny n under the bar (DECISIONS #38)
                ax.text(x, -0.008, b.n_label, rotation=90, fontsize=5.5, ha="center", va="top", color="#333333",
                        transform=blended_transform_factory(ax.transData, ax.transAxes))
            ticks.append(x)
            ticklabels.append(b.tick_label)
            x += 1.0
        if g.chance is not None:
            ax.hlines(g.chance, g0 - 0.5, x - 0.5, colors=CHANCE_COLOR, linewidth=2.0, zorder=6)
        for q in g.qonly:
            if q.stat is not None and math.isfinite(q.stat.mean) and xs.get(q.pair):
                ax.hlines(q.stat.mean, min(xs[q.pair]) - 0.5, max(xs[q.pair]) + 0.5, colors=QONLY_COLOR,
                          linestyles="--", linewidth=1.8, zorder=6)
                qonly_drawn = True
        extent.append((g0, x - 1))
        x += gap
    right = x - gap + 0.5
    # each group's span reaches halfway to its neighbours: its background, the section separators
    bounds = [-1.0] + [(a[1] + b[0]) / 2 for a, b in zip(extent, extent[1:], strict=False)] + [right]
    xaxis, under = ax.get_xaxis_transform(), blended_transform_factory(ax.transData, fig.transFigure)
    label_y = label_in / height
    chars_per_unit = 0.96 * width / (max(right, 0.5) + 1) / (8.5 * 0.55 / 72)   # axes span (subplots_adjust) / char

    def fit(text: str, span: float) -> str:
        """``text`` wrapped to the characters a slot of ``span`` x units holds at 8.5 pt (never mid-word)."""
        cols = max(6, int(span * chars_per_unit))
        return "\n".join(textwrap.fill(line, cols, break_long_words=False) for line in text.split("\n"))

    for k, g in enumerate(table.groups):
        ax.axvspan(bounds[k], bounds[k + 1], color=OUTPUT_BG[g.output], zorder=0, linewidth=0)
        mid = sum(extent[k]) / 2
        ax.text(mid, 1.006, f"reasoning {'on' if g.reasoning else 'off'}", ha="center", va="bottom", fontsize=8,
                color="#555555", transform=xaxis)
        ax.text(mid, label_y, "\n" * (1 + fit(g.label, bounds[k + 1] - bounds[k]).count("\n"))
                + fit(g.detail, bounds[k + 1] - bounds[k]), ha="center", va="top", fontsize=8.5, transform=under)
    for k0, k1 in _runs(table.groups, lambda g: g.section):           # section headers + dashed separators
        ax.text((extent[k0][0] + extent[k1 - 1][1]) / 2, 1.07, table.groups[k0].section, ha="center", va="bottom",
                fontsize=11, fontweight="bold", transform=xaxis)
        if k0:
            ax.axvline(bounds[k0], color="#444444", linewidth=1.2, linestyle="--", zorder=1)
    for k0, k1 in _runs(table.groups, lambda g: (g.section, g.dataset)):   # one dataset name over its groups
        ax.text((extent[k0][0] + extent[k1 - 1][1]) / 2, label_y,
                fit(table.groups[k0].label, bounds[k1] - bounds[k0]), ha="center", va="top", fontsize=8.5,
                transform=under)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, rotation=90, fontsize=7)
    ax.tick_params(axis="x", pad=30)                     # room for the n labels between the axis and the ticks
    ax.set_xlim(-1, max(right, 0.5))
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score (accuracy / pass@1 / key-fact recall)")
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle(table.title, fontsize=12.5, x=0.01, y=0.995, ha="left")         # left: clear of the rule box
    y = 0.955
    for line in table.subtitle:
        fig.text(0.43, y, line, ha="center", fontsize=9.5, color="#333333")
        y -= 0.015
    fig.text(0.995, 0.995, table.rule_box, ha="right", va="top", fontsize=11, fontweight="bold", linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#444444", linewidth=1.2))
    handles: list[object] = [Patch(facecolor=b.face, edgecolor=b.edge, hatch=b.hatch, label=lab)
                             for lab, b in legend.items()]
    handles.append(Line2D([0], [0], color=CHANCE_COLOR, linewidth=2.0,
                          label="chance (uniform guess over each question's options)"))
    if qonly_drawn:
        handles.append(Line2D([0], [0], color=QONLY_COLOR, linestyle="--", linewidth=1.8, label="without context"))
    handles += [Patch(facecolor=OUTPUT_BG["short"], edgecolor="none", label="short output (background)"),
                Patch(facecolor=OUTPUT_BG["long"], edgecolor="none", label="long output (background)")]
    entry_in = 0.6 + 0.075 * max(len(str(h.get_label())) for h in handles)    # ~inches per entry at 9.5 pt
    ncol = max(1, min(len(handles), int(0.95 * width / entry_in)))
    fig.legend(handles=handles, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, y), frameon=False, fontsize=9.5)
    legend_in = 0.2 * math.ceil(len(handles) / ncol) + 0.7                   # legend rows + the section headers
    fig.text(0.01, 0.005, "\n".join(foot), ha="left", va="bottom", fontsize=7, color="#333333", family="monospace")
    fig.subplots_adjust(left=0.035, right=0.995, top=min(0.84, y - legend_in / height),
                        bottom=bottom_in / height)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    from kvt.store.atomic import write_json_atomic

    write_json_atomic(out.with_suffix(".json"), table.to_json())
    return out


def plot(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Phase, out: Path,
         inputs: PlotInputs | None = None) -> Path:
    """Build and draw one plot of ``pipeline``. ``inputs`` None = :meth:`PlotInputs.default` with no artifact
    known (every map / control "not fitted"): the runner passes every fitted artifact."""
    if inputs is None:
        inputs = PlotInputs.default({})
    table = build_table(cfg, pipeline, phase=phase, inputs=inputs)
    out = render(table, out)
    render_by_length(table, Path(out).with_name(Path(out).stem + "-by-length.png"))
    return out


EVAL_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#882255", "#999933",
               "#44AA99", "#AA4499", "#117733")   # one per eval on the by-length figures
MAP_MARKERS = ("o", "s", "^", "D", "v", "P")   # one per map of a pair on the by-length figures (first map: "o")


def _bucket_pos(tokens: int) -> float:
    """x of a token count on the by-length axis (bucket j centred at j; log2 inside a bucket)."""
    j = BUCKETS.index(length_bucket(tokens))
    lo = BUCKET_EDGES[j - 1] if j else BUCKET_EDGES[0] // 2
    hi = BUCKET_EDGES[j] if j < len(BUCKET_EDGES) else BUCKET_EDGES[-1] * 2
    t = min(max(tokens, lo), hi)
    return j - 0.5 + (math.log2(t) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))


def render_by_length(table: Table, out: Path) -> list[Path]:
    """One figure per pair (module doc): score against context-piece length, one colour per eval (solid map, dashed
    receiver native, dotted source native), with n per map point; several maps of a pair (side-by-side recipes) differ by
    marker (:data:`MAP_MARKERS`, in bar order; one map: "o", as always). ``out`` names the figure of a one-pair plot;
    with several pairs each gets ``<out stem>-<pair>.png``. No file for a pair whose evals have no lengths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out = Path(out)
    written: list[Path] = []
    groups = [g for g in table.groups if g.buckets]
    colour = {g.eval_id: EVAL_COLORS[k % len(EVAL_COLORS)] for k, g in enumerate(groups)}
    for pair, (source, receiver, window) in table.pairs.items():
        lines: list[tuple[str, str, str, Mapping[str, Stat], int | None]] = []   # eval, colour, style, points, trained
        marks: list[str | None] = []                                               # per line: the map's marker
        maps = list(dict.fromkeys(b.arm for g in groups for b in g.bars
                                  if b.role == "map" and b.pair == pair and not b.hatch))
        marker = {a: MAP_MARKERS[k % len(MAP_MARKERS)] for k, a in enumerate(maps)}
        for g in groups:
            name = f"{g.label} ({'on' if g.reasoning else 'off'})"
            for b in g.bars:
                if b.role == "map" and b.pair == pair and not b.hatch:
                    lines.append((name, colour[g.eval_id], "-", b.by_length, b.trained))
                    marks.append(marker[b.arm])
                elif b.arm == f"native:{receiver}":
                    lines.append((name, colour[g.eval_id], "--", b.by_length, None))
                    marks.append(None)
                elif b.arm == f"native:{source}":
                    lines.append((name, colour[g.eval_id], ":", b.by_length, None))
                    marks.append(None)
        if not any(pts for *_, pts, _ in lines):
            continue
        used = [BUCKETS.index(k) for *_, pts, _ in lines for k in pts]
        trained = sorted({t for *_, t in lines if t})
        lo = min(used) - 0.5
        hi = max([*used, _bucket_pos(window), *(_bucket_pos(t) for t in trained)]) + 0.5
        fig, ax = plt.subplots(figsize=(11, 6.2))
        for (_, col, style, pts, _t), mk in zip(lines, marks, strict=True):
            xs = sorted((BUCKETS.index(k), st) for k, st in pts.items())
            if not xs:
                continue
            ax.plot([x for x, _ in xs], [st.mean for _, st in xs], style, color=col, marker=mk,
                    markersize=4, linewidth=2.0 if style == "-" else 1.2, alpha=1.0 if style == "-" else 0.8)
            if style == "-":
                for x, st in xs:
                    if math.isfinite(st.lo) and math.isfinite(st.hi):
                        ax.vlines(x, st.lo, st.hi, color=col, linewidth=0.8, alpha=0.5)
                    ax.annotate(f"{st.n}", (x, st.mean), fontsize=6, color="#555555", xytext=(3, 3),
                                textcoords="offset points")
        w = _bucket_pos(window)
        if w < hi:
            ax.axvspan(w, hi, color="#eeeeee", zorder=0)
            ax.text(w, 0.99, f" beyond the {_k(window)} window (not run)", fontsize=8, va="top", color="#777777",
                    transform=ax.get_xaxis_transform())
        for t in trained:
            ax.axvline(_bucket_pos(t), color="#555555", linestyle="-.", linewidth=1.0)
            ax.text(_bucket_pos(t), 0.02, f" map trained <= {_k(t)}", fontsize=8, rotation=90, va="bottom",
                    color="#555555", transform=ax.get_xaxis_transform())
        ticks = list(range(math.ceil(lo), math.floor(hi) + 1))
        ax.set_xticks(ticks)
        ax.set_xticklabels([BUCKETS[t] for t in ticks], fontsize=8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 1)
        ax.set_xlabel("context-piece (prefill) length, tokens of the receiver's tokenizer")
        ax.set_ylabel("score (accuracy / pass@1 / recall / similarity)")
        ax.grid(True, color="#eeeeee", linewidth=0.6)
        names = dict.fromkeys(n for n, *_ in lines)
        handles = [Line2D([0], [0], color=c, linewidth=2.0, label=n)
                   for n, c in dict.fromkeys((n, col) for n, col, *_ in lines)]
        if len(maps) > 1:
            handles += [Line2D([0], [0], color="#333333", linestyle="-", marker=marker[a], linewidth=1.6,
                               label=f"map {a.removeprefix('map:').split('@')[0]} (n per point)") for a in maps]
        styles = (("--", f"{receiver} native"), (":", f"{source} native"))
        handles += [Line2D([0], [0], color="#333333", linestyle=s_, linewidth=1.6, label=lab)
                    for s_, lab in ((("-", "map (n per point)"),) if len(maps) <= 1 else ()) + styles]
        ax.legend(handles=handles, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        ax.set_title(f"{source} -> {receiver}: score vs prefill length, one line per eval "
                     f"({len(names)} evals; {table.phase})", fontsize=11)
        fig.text(0.01, 0.005, f"inputs {table.inputs_sha}; same items and values as the bar plot "
                 f"({table.plot}); points = mean over that bucket's items (95% document-cluster CI on the map)",
                 fontsize=7, color="#333333")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        dst = out if len(table.pairs) == 1 else out.with_name(f"{out.stem}-{pair}.png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=130)
        plt.close(fig)
        written.append(dst)
    return written


def render_nu_sweep(rows: Sequence[Mapping[str, object]], out: Path, *, title: str, footer: str) -> Path:
    """The knee plot of a stage-1 nu sweep (``kvt fit --stage1-only``): mean held-out boundary NLL (left) and pooled
    held-out NRMSE (right) against nu on a log2 axis, one panel per measure (never two y-scales), the lowest NLL
    labelled. ``rows`` = the sweep table (``nu``, ``heldout_nll``, ``nrmse``; an invalid nu has NLL None)."""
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
