"""The one config-driven plot (old ``tools/plot_1013_p1.py`` look): one bar group per eval with 95% document-clustered
bootstrap CIs, ``kind = "pair"`` (one pair's arms) or ``kind = "ladder"`` (one source, several receivers, one map).

**What is drawn** comes only from config: the evals = the pair's selection (``EvalSelection``: suite + add - drop,
substitute; n per eval), restricted to the pipeline jobs' evals of that pair; the bars = the pair's ``arms``, with maps
and controls restricted to the jobs' ``maps`` / ``controls`` and resolved per eval by ``kvt.evals.arms.resolve_arms``
(own-task arms only on their own bench); display names from ``PairConfig.plot``. Bar order per group: source native |
maps (config order) | controls | other natives | receiver native; a ``qonly`` arm is a dashed line across its group.
Supergroups follow ``EvalSpec.group`` (short / long context x reasoning off / on, generation), with the old green
(short output) / red (long output) backgrounds, separators and the rule box. Chance = ``EvalSpec.chance``, else the
mean of 1 / options over the plotted items. Every number comes from :mod:`kvt.analysis.results` (exact result files,
retry merged, scores joined) and one :class:`~kvt.analysis.stats.ClusterBoot` per group (seed 0, 10,000 resamples)
over the group's common paired item list.

**Phases.** ``full``: every bar on the eval's first n items; an arm lacking any is "pending k/N". ``screen``: N = the
largest common prefix that every arm with at least ``screen_n`` items covers (``PipelineConfig.screen_n`` else
``EvalSpec.screen_n``; old ``reason_ci.analyze_think`` rule); arms below N are "pending k/N"; the label says
"(screen)" when N < n. A map / control without an artifact is "not fitted" / "not trained".

**Footer.** Per arm: backend, GPU, transformers / torch and code commit seen in its rows and headers, with a warning
when an arm mixes GPUs, versions or commits (keys never contain them; rule 8 stays explicit). Score files of a harness
scorer must share one harness lock within a plotted group (:class:`MixedHarnessLock` otherwise, critic #21). The
plotted numbers are also written as JSON next to the PNG (``inputs_sha`` = h16 of every (eval, arm, result key,
scorer, N) read).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from kvt.analysis.results import ArmValues, ItemList, pairing, values
from kvt.analysis.stats import N_BOOT, ClusterBoot, Stat
from kvt.config.keys import h16
from kvt.config.schema import (
    AttnCalibConfig,
    EvalRegistry,
    EvalSpec,
    KLDistillConfig,
    LoraKLControl,
    MethodConfig,
    ModelSpec,
    PairConfig,
    PipelineConfig,
    PlotConfig,
    RecolorConfig,
    ReldepthRidgeConfig,
    RwridgeConfig,
    SftControl,
    TopkRidgeConfig,
)
from kvt.evals.base import ArmId, ArmRef

__all__ = ["Bar", "Group", "MixedHarnessLock", "PairArtifacts", "PlotInputs", "Table", "build_table",
           "pair_evals", "plot", "render"]

Phase = Literal["screen", "full"]
Role = Literal["source", "map", "control", "extra", "receiver", "qonly"]
PENDING = "-"                      # digest / key of an arm whose map / control has no artifact yet

SUPER = {"short-off": ("short context · reasoning off", "short"), "short-on": ("short context · reasoning on", "long"),
         "long-off": ("long context · reasoning off", "short"), "long-on": ("long context · reasoning on", "long"),
         "gen-off": ("generation · reasoning off", "long"), "gen-on": ("generation · reasoning on", "long")}
SHORT_OUT_BG, LONG_OUT_BG = "#e8f5e9", "#fdecea"
METHOD_COLORS = {"KVLingo": "#2ca02c", "HeteroFold": "#ff7f0e", "ridge": "#1f77b4", "rel-depth ridge": "#1f77b4",
                 "Recolor": "#ff7f0e", "rwridge": "#17becf"}
SECOND_SHADE = {"KVLingo": "#145a14"}          # a second generic map of one method (old V2B_COLOR)
CONTROL_COLORS = {"FT distill": "#e377c2", "FT gold": "#9467bd", "LoRA": "#8c564b"}
EXTRA_NATIVE_COLOR = "#9e9e9e"
QONLY_COLOR = "#404040"
CHANCE_COLOR = "#b0b0b0"
TASK_ALPHA = 0.38
LADDER_COLORS = ("#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00")   # Okabe-Ito
METRICS = {"deveval": "pass@1", "bcb": "pass@1", "qmsum_judge": "key-fact recall", "math500": "accuracy (math_verify)"}
NOUNS = {"zebralogic": "puzzles", "zebralogic_cot": "puzzles", "longhealth_test": "patients",
         "bamboo_paperqa_16k": "papers", "qmsum": "meetings", "deveval": "repos", "bcb": "library groups",
         "math500": "problems", "hellaswag": "items", "piqa": "items", "arc_challenge": "items"}
MIX_FIELDS = ("gpu", "tf", "torch", "code_commit")


class MixedHarnessLock(RuntimeError):
    """A plotted group reads score rows of one harness scorer under different environment locks."""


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
    each bench's version, the results root (None = hot) and the configs root (None = the repo's ``configs/``)."""

    artifacts: Mapping[str, PairArtifacts]
    items_of: Callable[[EvalSpec], ItemList]
    bench_version: Callable[[str], str]
    root: Path | None = None
    configs: Path | None = None

    @classmethod
    def default(cls, artifacts: Mapping[str, PairArtifacts], *, root: Path | None = None) -> PlotInputs:
        """Item lists from the bench loaders (data pins + the eval's filter tokenizer), versions from the benches."""
        from kvt.analysis.results import item_list
        from kvt.config.load import load_model
        from kvt.evals.benches import bench
        from kvt.models.registry import load_tokenizer

        toks: dict[str, object] = {}

        def items_of(spec: EvalSpec) -> ItemList:
            if spec.filter_tokenizer not in toks:
                toks[spec.filter_tokenizer] = load_tokenizer(load_model(spec.filter_tokenizer))
            return item_list(spec, toks[spec.filter_tokenizer])  # type: ignore[arg-type]

        return cls(artifacts=artifacts, items_of=items_of, bench_version=lambda b: bench(b).version, root=root)


# ------------------------------------------------------------------------------------------------- table
@dataclass(frozen=True)
class Bar:
    """One bar (or the qonly line): ``label`` = tick label, ``legend`` = legend entry, ``status`` = ``ok`` |
    ``pending k/N`` | ``not fitted`` | ``not trained``; ``diffs`` = paired differences / gap recovered."""

    arm: str
    role: Role
    label: str
    legend: str
    face: str
    edge: str
    alpha: float
    stat: Stat | None
    status: str
    env: Mapping[str, Sequence[str]]
    result_key: str = ""
    diffs: Mapping[str, Stat | None] = field(default_factory=dict)
    retry_pending: int = 0


@dataclass(frozen=True)
class Group:
    eval_id: str
    label: str
    group: str
    n: int                       # the eval's n for this plot
    N: int                       # items actually plotted (screen: the common prefix)
    clusters: int
    chance: float | None
    bars: tuple[Bar, ...]
    qonly: Bar | None
    scorer: str | None
    harness_lock: str | None
    note: str


@dataclass(frozen=True)
class Table:
    plot: str
    kind: str
    phase: Phase
    title: str
    subtitle: tuple[str, ...]
    groups: tuple[Group, ...]
    footer: tuple[str, ...]
    warnings: tuple[str, ...]
    rule_box: str
    inputs_sha: str

    def to_json(self) -> dict[str, object]:
        def stat(s: Stat | None) -> object:
            return None if s is None else s.to_json()

        def bar(b: Bar) -> dict[str, object]:
            return {"arm": b.arm, "role": b.role, "label": b.label, "status": b.status, "stat": stat(b.stat),
                    "result_key": b.result_key, "retry_pending": b.retry_pending,
                    "diffs": {k: stat(v) for k, v in b.diffs.items()}, "env": {k: list(v) for k, v in b.env.items()}}

        return {"plot": self.plot, "kind": self.kind, "phase": self.phase, "title": self.title,
                "inputs_sha": self.inputs_sha, "n_boot": N_BOOT, "warnings": list(self.warnings),
                "footer": list(self.footer),
                "groups": [{"eval": g.eval_id, "label": g.label, "group": g.group, "n": g.n, "N": g.N,
                            "screen": g.N < g.n, "clusters": g.clusters, "chance": g.chance, "scorer": g.scorer,
                            "harness_lock": g.harness_lock, "bars": [bar(b) for b in g.bars],
                            "qonly": None if g.qonly is None else bar(g.qonly)} for g in self.groups]}


# ------------------------------------------------------------------------------------------------- config helpers
def pair_evals(pair: PairConfig, registry: EvalRegistry) -> list[tuple[str, int]]:
    """(eval id, n) of a pair's selection: suite + add - drop, then substitute; n = ``n[id]`` | ``n_all`` |
    ``EvalSpec.n`` (clipped to the eval's n)."""
    sel = pair.evals
    ids = [i for i in (*registry.suites[sel.suite], *sel.add) if i not in sel.drop]
    ids = list(dict.fromkeys(sel.substitute.get(i, i) for i in ids))
    out = []
    for i in ids:
        spec = registry.evals[i]
        n = sel.n.get(i, sel.n_all if sel.n_all is not None else spec.n)
        out.append((i, min(int(n), spec.n)))
    return out


def _jobs(pipeline: PipelineConfig, pair: str) -> tuple[set[str] | None, set[str] | None, set[str] | None]:
    """(eval ids, maps, controls) the pipeline's jobs run for ``pair``; None = no restriction."""
    jobs = [j for j in pipeline.jobs if j.pair == pair]
    if not jobs:
        return None, None, None
    evals = None if any(not j.evals for j in jobs) else {e for j in jobs for e in j.evals}
    return evals, {m for j in jobs for m in j.maps}, {c for j in jobs for c in j.controls}


def _restrict(pair: PairConfig, maps: set[str] | None, controls: set[str] | None,
              arms: Sequence[str] | None = None) -> PairConfig:
    """``pair`` with only the given maps / controls (None: all) and the arms that still match something."""
    keep_m = {k: v for k, v in pair.maps.items() if maps is None or k in maps}
    keep_c = {k: v for k, v in pair.controls.items() if controls is None or k in controls}
    kept = []
    for text in (arms if arms is not None else pair.evals.arms):
        ref = ArmRef.parse(text)
        names = keep_m if ref.kind == "map" else keep_c if ref.kind == "control" else None
        if names is None or any(ref.matches(n) for n in names):
            kept.append(text)
    return replace(pair, maps=keep_m, controls=keep_c, evals=replace(pair.evals, arms=tuple(kept)))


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


def _tint(hex_color: str, f: float = 0.55) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(round(c + (255 - c) * f) for c in (r, g, b)))


def _shade(hex_color: str, f: float = 0.45) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(round(c * (1 - f)) for c in (r, g, b)))


# ------------------------------------------------------------------------------------------------- arm specs
@dataclass(frozen=True)
class _ArmSpec:
    arm: ArmId
    role: Role
    label: str
    legend: str
    face: str
    edge: str
    alpha: float
    missing: str | None          # "not fitted" / "not trained": no artifact


def _refs(names: Sequence[str], have: Mapping[str, object]) -> dict[str, object]:
    from kvt.evals.arms import ArtifactRef

    return {n: have.get(n) or ArtifactRef(key=PENDING, digest=PENDING) for n in names}


def _pair_arm_specs(pair: PairConfig, spec: EvalSpec, arts: PairArtifacts, registry: EvalRegistry,
                    endpoints: Mapping[str, object]) -> list[_ArmSpec]:
    from kvt.evals.arms import map_scope, resolve_arms

    arms = resolve_arms(pair, spec, maps=_refs(list(pair.maps), arts.maps),
                        controls=_refs(list(pair.controls), arts.controls), endpoints=endpoints,  # type: ignore[arg-type]
                        evals=registry)
    names = pair.plot
    out: list[_ArmSpec] = []
    method_seen: dict[str, int] = {}
    for a in arms:
        if a.kind in ("native", "qonly"):
            disp = names.source if a.model == pair.source else names.receiver if a.model == pair.receiver \
                else names.models.get(a.model, a.model)
            if a.kind == "qonly":
                out.append(_ArmSpec(a, "qonly", f"{disp} w/o context", f"{disp} without context", QONLY_COLOR,
                                    QONLY_COLOR, 1.0, None))
            elif a.model == pair.source:
                out.append(_ArmSpec(a, "source", f"{disp} native", f"{disp} native", "white", "black", 1.0, None))
            elif a.model == pair.receiver:
                out.append(_ArmSpec(a, "receiver", f"{disp} native", f"{disp} native", "black", "black", 1.0, None))
            else:
                out.append(_ArmSpec(a, "extra", f"{disp} native", f"{disp} native", EXTRA_NATIVE_COLOR, "black", 1.0,
                                    None))
        elif a.kind == "mapped":
            name = a.label.split(":", 1)[1]
            method = pair.maps[name].method
            m = method_label(method)
            task = map_scope(method, registry) is not None
            color = METHOD_COLORS.get(m, "#7f7f7f")
            if not task:
                k = method_seen.get(m, 0)
                method_seen[m] = k + 1
                if k:
                    color = SECOND_SHADE.get(m, _shade(color)) if k == 1 else _shade(color, 0.2 * k)
            legend = f"{m} (task-specific)" if task else f"{m} generic ({name})"
            out.append(_ArmSpec(a, "map", f"{m} {'task' if task else 'generic'} ({name})", legend, color, "black",
                                TASK_ALPHA if task else 1.0, "not fitted" if a.map_digest == PENDING else None))
        else:
            name = a.label.split(":", 1)[1]
            c = control_label(pair.controls[name])
            color = CONTROL_COLORS.get(c.split(" r")[0], "#ddd0ea")
            out.append(_ArmSpec(a, "control", f"A + {c} (task)", f"A + {c} (task)", color, "black", TASK_ALPHA,
                                "not trained" if a.ckpt_digest == PENDING else None))
    order = {"source": 0, "map": 1, "control": 2, "extra": 3, "receiver": 4, "qonly": 5}
    return sorted(out, key=lambda s: order[s.role])          # stable: config order within a role


# ------------------------------------------------------------------------------------------------- one group
def _chance(spec: EvalSpec, items: ItemList, ids: Sequence[str]) -> float | None:
    if spec.chance is not None:
        return spec.chance
    k = [items.n_options.get(i, 0) for i in ids]
    if not k or not all(k):
        return None
    return sum(1.0 / x for x in k) / len(k)


def _group(spec: EvalSpec, n: int, specs: Sequence[_ArmSpec], inp: PlotInputs, models: Mapping[str, ModelSpec],
           phase: Phase, screen_n: int | None, *, diff_pairs: Sequence[tuple[str, str, str]]) -> Group:
    """``diff_pairs`` = (bar arm, low native arm, high native arm): paired differences + gap recovered."""
    from kvt.scoring.base import score_file_name, scorer_info

    items = inp.items_of(spec)
    n = min(n, len(items.ids))
    wanted = items.prefix(n)
    version = inp.bench_version(spec.bench)
    vals: dict[str, ArmValues] = {}
    for s in specs:
        if s.missing is None:
            vals[s.arm.label] = values(spec, s.arm, wanted=wanted, models=models, bench_version=version,
                                       root=inp.root)
    covers = {k: v.cover(wanted) for k, v in vals.items()}
    if phase == "full":
        N = n
    else:
        floor = min(screen_n if screen_n is not None else spec.screen_n, n)
        ok = [c for c in covers.values() if c >= floor]
        N = min(ok) if ok else floor
    ids, clusters = pairing(spec, items, N)
    boot = ClusterBoot(ids, clusters)
    included = {k for k, v in vals.items() if N and all(i in v.values for i in ids)}
    lock = None
    if spec.scorer is not None and scorer_info(spec.scorer).harness:
        locks = {x for k in included for x in vals[k].harness_locks}
        if len(locks) > 1:
            raise MixedHarnessLock(f"{spec.id}: score rows under harness locks {sorted(map(str, locks))}; re-score "
                                   f"every arm in one environment")
        lock = next(iter(locks), None)
    stats = {k: boot.mean_ci({i: vals[k].values[i] for i in ids}) for k in included}
    bars, qonly = [], None
    for s in specs:
        v = vals.get(s.arm.label)
        if s.missing is not None:
            status = s.missing
        elif s.arm.label in included:
            status = "ok"
        else:
            status = f"pending {sum(1 for i in ids if v is not None and i in v.values)}/{N}"
        diffs: dict[str, Stat | None] = {}
        for arm, low, high in diff_pairs:
            if arm != s.arm.label or arm not in included:
                continue
            sub = {k: {i: vals[k].values[i] for i in ids} for k in (arm, low, high) if k in included}
            if low in sub:
                diffs[f"vs {low}"] = boot.diff_ci(sub[arm], sub[low])
            if high in sub:
                diffs[f"vs {high}"] = boot.diff_ci(sub[arm], sub[high])
            if low in sub and high in sub:
                diffs["gap_recovered"] = boot.gap_recovered(sub[arm], sub[low], sub[high])
        b = Bar(arm=s.arm.label, role=s.role, label=s.label, legend=s.legend, face=s.face, edge=s.edge, alpha=s.alpha,
                stat=stats.get(s.arm.label), status=status, env=v.env if v is not None else {},
                result_key=v.result_key if v is not None else "", diffs=diffs,
                retry_pending=v.retry_pending if v is not None else 0)
        if s.role == "qonly":
            qonly = b
        else:
            bars.append(b)
    metric = METRICS.get(spec.scorer or "")
    if metric:      # free-text generation (old gen groups): items, clusters and the metric
        label = f"{spec.label}\nn={N} items, {boot.G} {NOUNS.get(spec.bench, 'documents')}"
    else:
        label = f"{spec.label}\nn={N} questions"
    label += (f" (screen of {n})" if N < n else "") + (f"\n{metric}" if metric else "")
    pending = [b for b in bars if b.status != "ok"]
    note = f"{len(pending)} arm(s) pending" if pending else ""
    return Group(eval_id=spec.id, label=label, group=spec.group, n=n, N=N, clusters=boot.G,
                 chance=_chance(spec, items, ids), bars=tuple(bars), qonly=qonly,
                 scorer=score_file_name(spec.scorer) if spec.scorer else None, harness_lock=lock, note=note)


# ------------------------------------------------------------------------------------------------- footer
def _footer(groups: Sequence[Group]) -> tuple[list[str], list[str]]:
    per: dict[str, dict[str, set[str]]] = {}
    for g in groups:
        for b in (*g.bars, *((g.qonly,) if g.qonly else ())):
            d = per.setdefault(b.label, {})
            for k, vs in b.env.items():
                d.setdefault(k, set()).update(vs)
    lines, warns = [], []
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
        lines.append(f"{label}: " + "; ".join(parts))
        for k in MIX_FIELDS:
            if len(d.get(k, ())) > 1:
                warns.append(f"WARNING: {label} mixes {k} {', '.join(sorted(d[k]))}")
    scorers = {}
    for g in groups:
        if g.scorer:
            scorers.setdefault(g.scorer, set()).add(g.harness_lock or "-")
    if scorers:
        lines.append("scorers: " + "; ".join(f"{s} (harness lock {', '.join(sorted(locks))})"
                                             for s, locks in sorted(scorers.items())))
    return lines, warns


def _inputs_sha(groups: Sequence[Group]) -> str:
    rows = sorted([g.eval_id, b.arm, b.result_key, g.scorer or "", g.N]
                  for g in groups for b in (*g.bars, *((g.qonly,) if g.qonly else ())))
    return h16(rows)


# ------------------------------------------------------------------------------------------------- build
def _load(inp: PlotInputs) -> tuple[EvalRegistry, dict[str, ModelSpec], dict[str, object]]:
    from kvt.config.load import load_endpoints, load_evals, load_models

    return load_evals(root=inp.configs), load_models(root=inp.configs), load_endpoints(root=inp.configs)  # type: ignore[return-value]


def _map_caption(pair: PairConfig, names: set[str]) -> list[str]:
    out = []
    for name in sorted(names):
        e = pair.maps[name]
        ov = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in e.override.items())
        out.append(f"{name} = preset {e.preset}" + (f" + {ov}" if ov else "")
                   + (f" (legacy {e.legacy_run_key})" if e.legacy_run_key else ""))
    return out


def build_table(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Phase, inputs: PlotInputs) -> Table:
    """Every plotted number of ``cfg`` (module doc)."""
    from kvt.config.load import load_pair

    registry, models, endpoints = _load(inputs)
    groups: list[Group] = []
    sub: list[str] = []
    if cfg.kind == "pair":
        assert cfg.pair is not None
        pair = load_pair(cfg.pair, root=inputs.configs)
        evals, maps, controls = _jobs(pipeline, pair.name)
        pair = _restrict(pair, maps, controls)
        arts = inputs.artifacts.get(pair.name, PairArtifacts())
        for eid, n in pair_evals(pair, registry):
            if evals is not None and eid not in evals:
                continue
            spec = registry.evals[eid]
            specs = _pair_arm_specs(pair, spec, arts, registry, endpoints)
            src = next((s.arm.label for s in specs if s.role == "source"), "")
            recv = next((s.arm.label for s in specs if s.role == "receiver"), "")
            dp = [(s.arm.label, src, recv) for s in specs if s.role in ("map", "control", "extra")]
            groups.append(_group(spec, n, specs, inputs, models, phase, pipeline.screen_n, diff_pairs=dp))
        S, R = pair.plot.source, pair.plot.receiver
        title = f"{S}→{R} KV-cache transfer: accuracy per benchmark (A = {S} alone, B = {R} alone)"
        used = {b.arm.split(":", 1)[1] for g in groups for b in g.bars if b.role == "map"}
        sub = _map_caption(pair, used)
        if pair.backends.legacy:
            sub.append("legacy multi-provider rows: " + "; ".join(f"{k} = {' + '.join(v)}"
                                                                  for k, v in pair.backends.legacy.items()))
        rule = "translucent = task specific, solid = generic\ngreen background = short output, red background = long output"
    else:
        assert cfg.source is not None and cfg.map is not None
        pairs = [load_pair(f"{cfg.source}__{r}", root=inputs.configs) for r in cfg.receivers]
        order: dict[str, int] = {}
        for p in pairs:
            evals, _m, _c = _jobs(pipeline, p.name)
            for eid, n in pair_evals(p, registry):
                if evals is None or eid in evals:
                    order[eid] = min(order.get(eid, n), n)
        for eid, n in order.items():
            spec = registry.evals[eid]
            specs: list[_ArmSpec] = []
            dp = []
            for k, p in enumerate(pairs):
                if eid not in dict(pair_evals(p, registry)):
                    continue
                q = _restrict(p, {cfg.map}, set(), arms=("native:source", f"map:{cfg.map}", "native:receiver"))
                got = _pair_arm_specs(q, spec, inputs.artifacts.get(p.name, PairArtifacts()), registry, endpoints)
                specs_k = _ladder_specs(got, p, cfg.map, LADDER_COLORS[k % len(LADDER_COLORS)])
                if not any(s.role == "source" for s in specs):
                    specs += [s for s in specs_k if s.role == "source"]
                specs += [s for s in specs_k if s.role != "source"]
                by_role = {s.role: s.arm.label for s in specs_k}
                if "map" in by_role:
                    dp.append((by_role["map"], by_role.get("source", ""), by_role.get("receiver", "")))
            groups.append(_group(spec, n, specs, inputs, models, phase, pipeline.screen_n, diff_pairs=dp))
        S = pairs[0].plot.source
        title = (f"Receiver-size ladder: one {S}-source map per receiver "
                 f"({S} → {' / '.join(p.plot.receiver for p in pairs)})")
        sub = [f"{p.plot.source}→{p.plot.receiver}: " + "; ".join(_map_caption(p, {cfg.map})) for p in pairs
               if cfg.map in p.maps]
        rule = "light = source→receiver map, solid = receiver native\n" \
               "green background = short output, red background = long output"
    if phase == "screen":
        title += " — screen (common prefix of all arms)"
    footer, warns = _footer(groups)
    return Table(plot=cfg.name, kind=cfg.kind, phase=phase, title=title, subtitle=tuple(sub), groups=tuple(groups),
                 footer=tuple(footer), warnings=tuple(warns), rule_box=rule, inputs_sha=_inputs_sha(groups))


def _ladder_specs(got: Sequence[_ArmSpec], pair: PairConfig, map_name: str, color: str) -> list[_ArmSpec]:
    """One receiver's ladder bars: its map (a light tint of the receiver's colour) and its native (solid), labelled
    per receiver so the arms of different pairs stay distinct; the shared source native keeps ``native:source``."""
    out = []
    S, R = pair.plot.source, pair.plot.receiver
    for s in got:
        if s.role == "map":
            s = replace(s, arm=dataclasses.replace(s.arm, label=f"map:{map_name}@{pair.receiver}"),
                        label=f"{S}→{R} map", legend=f"{S}→{R} map ({map_name})", face=_tint(color), edge=color,
                        alpha=1.0)
        elif s.role == "receiver":
            s = replace(s, arm=dataclasses.replace(s.arm, label=f"native:{pair.receiver}"), face=color, edge=color)
        elif s.role != "source":
            continue
        out.append(s)
    return out


# ------------------------------------------------------------------------------------------------- draw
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
    foot = list(table.warnings) + list(table.footer) + [f"inputs {table.inputs_sha}; CIs: 95% cluster bootstrap, "
                                                        f"{N_BOOT} resamples, seed 0"]
    foot_in = 0.14 * len(foot) + 0.1            # inches of footer text below the group labels
    height = 8.5 + foot_in
    fig, ax = plt.subplots(figsize=(width, height))
    x, ticks, ticklabels, group_mid, seps, spans = 0.0, [], [], [], [], []
    w, gap = 0.82, 1.6
    legend: dict[tuple[str, float, str], str] = {}
    qonly_drawn = False
    prev_super = None
    for g in table.groups:
        sname = SUPER.get(g.group, (g.group, "none"))
        if sname != prev_super:
            if spans:
                seps.append(x - gap / 2 - 0.5)
            spans.append([x - 0.6, x, sname[0], sname[1]])
            prev_super = sname
        g0 = x
        for b in g.bars:
            if b.stat is not None and math.isfinite(b.stat.mean):
                st = b.stat
                ax.bar(x, st.mean, width=w, color=b.face, alpha=b.alpha, edgecolor=b.edge, linewidth=0.8, zorder=3)
                if b.alpha < 1:
                    ax.bar(x, st.mean, width=w, fill=False, edgecolor="black", linewidth=0.8, zorder=4)
                if math.isfinite(st.lo) and math.isfinite(st.hi):
                    ax.errorbar(x, st.mean, yerr=[[st.mean - st.lo], [st.hi - st.mean]], fmt="none", ecolor="black",
                                elinewidth=1.0, capsize=2.5, zorder=5)
                legend.setdefault((b.face, b.alpha, b.edge), b.legend)
            else:
                ax.text(x, 0.01, b.status, rotation=90, fontsize=6, ha="center", va="bottom", color="#777777")
            ticks.append(x)
            ticklabels.append(b.label)
            x += 1.0
        if g.chance is not None:
            ax.hlines(g.chance, g0 - 0.5, x - 0.5, colors=CHANCE_COLOR, linewidth=2.0, zorder=6)
        if g.qonly is not None and g.qonly.stat is not None and math.isfinite(g.qonly.stat.mean):
            ax.hlines(g.qonly.stat.mean, g0 - 0.5, x - 0.5, colors=QONLY_COLOR, linestyles="--", linewidth=1.8,
                      zorder=6)
            qonly_drawn = True
        group_mid.append(((g0 + x - 1) / 2, g.label))
        spans[-1][1] = x
        x += gap
    edges = [-1.0] + seps + [x - gap + 0.5]
    for (_s0, _s1, _name, out_len), lo, hi in zip(spans, edges[:-1], edges[1:], strict=True):
        if out_len != "none":
            ax.axvspan(lo, hi, color=LONG_OUT_BG if out_len == "long" else SHORT_OUT_BG, zorder=0, linewidth=0)
    for sx in seps:
        ax.axvline(sx, color="#444444", linewidth=1.2, linestyle="--", zorder=1)
    for s0, s1, name, _o in spans:
        ax.text((s0 + s1 - 1) / 2, 1.035, name, ha="center", va="bottom", fontsize=11, fontweight="bold",
                transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, rotation=90, fontsize=7)
    for gx, lab in group_mid:
        ax.text(gx, (0.135 * 8.5 + foot_in) / height, lab, ha="center", va="top", fontsize=8.5,
                transform=blended_transform_factory(ax.transData, fig.transFigure))
    ax.set_xlim(-1, max(x - gap + 0.5, 0.5))
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score (accuracy / pass@1 / key-fact recall)")
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle(table.title, fontsize=14, x=0.43, y=0.995)
    y = 0.955
    for line in table.subtitle:
        fig.text(0.43, y, line, ha="center", fontsize=9.5, color="#333333")
        y -= 0.015
    fig.text(0.995, 0.995, table.rule_box, ha="right", va="top", fontsize=13, fontweight="bold", linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#444444", linewidth=1.2))
    handles: list[object] = [Patch(facecolor=face, alpha=alpha, edgecolor=edge if edge != "black" or face != "white"
                                   else "black", label=lab) for (face, alpha, edge), lab in legend.items()]
    handles.append(Line2D([0], [0], color=CHANCE_COLOR, linewidth=2.0,
                          label="chance (uniform guess over each question's options)"))
    if qonly_drawn:
        handles.append(Line2D([0], [0], color=QONLY_COLOR, linestyle="--", linewidth=1.8, label="without context"))
    handles += [Patch(facecolor=SHORT_OUT_BG, edgecolor="none", label="short output (reasoning off)"),
                Patch(facecolor=LONG_OUT_BG, edgecolor="none", label="long output (reasoning on, code, summary)")]
    fig.legend(handles=handles, ncol=min(len(handles), 8), loc="upper center", bbox_to_anchor=(0.5, y),
               frameon=False, fontsize=9.5)
    fig.text(0.01, 0.005, "\n".join(foot), ha="left", va="bottom", fontsize=7, color="#333333", family="monospace")
    fig.subplots_adjust(left=0.035, right=0.995, top=min(0.84, y - 0.095), bottom=(0.37 * 8.5 + foot_in) / height)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    from kvt.store.atomic import write_json_atomic

    write_json_atomic(out.with_suffix(".json"), table.to_json())
    return out


def plot(cfg: PlotConfig, pipeline: PipelineConfig, *, phase: Phase, out: Path,
         inputs: PlotInputs | None = None) -> Path:
    """Build and draw one plot of ``pipeline``. ``inputs`` None = :meth:`PlotInputs.default` with only the legacy
    (``MapEntry.legacy_run_key``) maps known: the runner passes every fitted artifact."""
    if inputs is None:
        inputs = PlotInputs.default(_legacy_artifacts(cfg))
    return render(build_table(cfg, pipeline, phase=phase, inputs=inputs), out)


def _legacy_artifacts(cfg: PlotConfig) -> dict[str, PairArtifacts]:
    """Artifacts known from config alone: legacy maps live at ``maps/<pair>/<legacy_run_key>/`` (digest read from the
    record)."""
    from kvt import paths
    from kvt.config.load import load_pair
    from kvt.evals.arms import ArtifactRef

    names = [cfg.pair] if cfg.kind == "pair" else [f"{cfg.source}__{r}" for r in cfg.receivers]
    out = {}
    for name in names:
        if name is None:
            continue
        pair = load_pair(name)
        maps = {}
        for m, e in pair.maps.items():
            if e.legacy_run_key is None:
                continue
            rec = paths.hot(paths.map_record_rel(pair.name, e.legacy_run_key))
            if rec.exists():
                maps[m] = ArtifactRef(key=e.legacy_run_key, digest=str(json.loads(rec.read_text())["digest"]))
        out[name] = PairArtifacts(maps=maps)
    return out
