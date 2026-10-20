"""The pipeline DAG: built on CPU from a ``PipelineConfig`` plus the pair, model, eval and endpoint configs, and checked
by ``kvt run --plan`` before anything runs.

**Nodes per job** (pair x its ``maps`` / ``controls`` / evals)::

    scorer_env(scorer)                              once per harness scorer
    answers(receiver answer set)  ─┐               maps with selfstudy data and stored continuations
    traces(<eval>, task_train|val) ┼→ fit(map) ──→ eval(map:<m>, e, screen) → eval(…, full)
    stats(docs)  ──────────────────┘               moments-based stage 1 (shared by every nu variant)
    traces / native eval_rows ───→ control(c) ──→ eval(control:<c>, e, screen) → eval(…, full)
    native(model, e, screen) → native(model, e, full)          independent of every fit (shared across pairs)
    score(e, screen) after its eval (and scorer_env); score(full) after eval(full) and score(screen)
    plot(<plot>, screen|full) after every terminal step of its pairs and phase
    parity(endpoint)                                optional local-vs-OpenRouter report, nothing depends on it

A full eval depends on its own screen (the two extend the same RowLog, so they never run at once) and a full score on
the screen score (same score file). Scores run only after their eval finished (rc 0 and ``done()``).

**Arms.** ``EvalSelection.arms`` restricted to the job: map / control globs only see the job's ``maps`` /
``controls``; natives always run. Per eval the arms come from :func:`kvt.evals.arms.resolve_arms` (own-task scoping
of task maps and controls, qonly only on context-split evals, choice evals local only), so the DAG and the plot agree.

**Step keys** are ``kvt.config.keys.step_key(kind, out, extent)`` where ``out`` is the node's *logical* output key:
an h16 of exactly the config fields the output is a function of (model identities, resolved method / control,
eval protocol, item set, backend identity, prompt set + cap + sampling). Real content keys (``answers_key`` needs the
prompt sha, ``run_key`` the stage-1 doc sha, a mapped ``result_key`` the map digest) need data or a finished fit, so
step bodies resolve them at run time; the logical key is fixed by configs alone, so the plan is stable across a fit
finishing and nodes with the same output collapse (natives shared by pairs, stats shared by nu variants). Nodes that
write the same output in the same phase are merged with the largest ``n`` (two writers never share a RowLog).

**Bodies.** What a node does (``outputs`` / ``inputs`` / ``done`` / ``run``) is a :class:`StepBody` made by the
factory registered for its kind in :data:`BODIES` (``kvt/pipeline/steps.py``, phase 3, registers them on import).
A node's ``spec.args`` carries everything a body needs, as plain JSON (pair, map, control, eval, arm label, model,
items, n, scorer, plot, endpoint).

**Plan checks** (:func:`plan`; errors stop ``kvt run``): pairs / maps / controls / job evals exist; method
capabilities (``kvt.methods.base.check_capabilities``); source and receiver share a tokenizer (fingerprint of the
pinned ``tokenizer.json`` vocab, or the same pinned tokenizer id; missing files are a warning); thinking modes
(``kvt.evals.protocol.resolve_thinking`` per decoding model); choice evals never on an OpenRouter backend; no legacy
endpoint as a backend; every paid OpenRouter call (answer sets, native arms, parity, the QMSum judge) needs
``allow_paid``; every trace consumer fits its traces eval (``trace_tokens`` + 64 when thinking <= ``budget_first``,
``n_train`` <= ``n``); trace / target evals have the right mode; every step's GPUs fit the pod.
"""

from __future__ import annotations

import importlib
import json
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol

from kvt import paths
from kvt.config import load
from kvt.config.keys import h16, plain, step_key
from kvt.config.schema import (
    BackendId,
    ConfigError,
    ControlConfig,
    EvalRegistry,
    EvalSpec,
    FrozenMap,
    KLDistillConfig,
    LoraKLControl,
    MapEntry,
    MethodConfig,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
    SelfStudyData,
    SftControl,
    TraceData,
)
from kvt.pipeline.base import Phase, Resources, StepContext, StepKey, StepKind

log = logging.getLogger(__name__)

PLAN_FORMAT = "kvt-plan-v1"
TRACE_THINK_MARGIN = 64
"""Old ``TRACE_MAX_NEW_MARGIN``: a thinking traces eval needs ``trace_tokens + 64`` new tokens."""
STEP_BODIES_MODULE = "kvt.pipeline.steps"
COST: dict[tuple[str, str | None], float] = {
    ("scorer_env", None): 0.5, ("answers", None): 2.0, ("traces", "full"): 2.0, ("stats", None): 2.0,
    ("fit", None): 4.0, ("control", None): 3.0, ("native", "screen"): 0.3, ("native", "full"): 1.5,
    ("eval", "screen"): 0.3, ("eval", "full"): 1.5, ("score", "screen"): 0.1, ("score", "full"): 0.2,
    ("plot", "screen"): 0.02, ("plot", "full"): 0.02, ("parity", None): 0.3,
}
"""Rough relative cost per (kind, phase), only for critical-path ordering (no timings are measured)."""
TIER: dict[tuple[str, str | None], int] = {
    ("scorer_env", None): 0, ("answers", None): 0, ("traces", "full"): 0, ("stats", None): 0, ("fit", None): 0,
    ("control", None): 0, ("native", "screen"): 1, ("eval", "screen"): 2, ("score", "screen"): 3,
    ("native", "full"): 4, ("eval", "full"): 4, ("score", "full"): 5, ("plot", "screen"): 6, ("plot", "full"): 6,
    ("parity", None): 7,
}
_PHASES: tuple[Phase, ...] = ("screen", "full")
_N_KINDS = frozenset({"eval", "native", "traces", "answers"})
"""Kinds merged by (kind, out, phase) with the largest n (answers: rows)."""


class PlanError(RuntimeError):
    """The pipeline cannot run: ``kvt run --plan`` found errors (listed in the message)."""


class NoStepBody(NotImplementedError):
    """No body factory is registered for a step kind (``kvt/pipeline/steps.py``)."""


# ------------------------------------------------------------------------------------------------- context
@dataclass
class PlanContext:
    """Every config the DAG and the step bodies read: the pipeline (and its file), the pairs of its jobs and plots,
    all models, the eval registry and the OpenRouter endpoints."""

    pipeline: PipelineConfig
    path: Path | None
    pairs: dict[str, PairConfig]
    models: dict[str, ModelSpec]
    evals: EvalRegistry
    endpoints: dict[str, OpenRouterEndpoint]
    config_root: Path | None = None

    def backend(self, spec: str) -> BackendId:
        return BackendId.parse(spec, self.endpoints)


def plot_pairs(pipe: PipelineConfig) -> dict[str, tuple[str, ...]]:
    """Plot name -> the pair names it draws."""
    out: dict[str, tuple[str, ...]] = {}
    for p in pipe.plots:
        if p.kind == "pair":
            out[p.name] = (str(p.pair),)
        else:
            out[p.name] = tuple(f"{p.source}__{r}" for r in p.receivers)
    return out


def load_context(path: Path, *, root: Path | None = None) -> PlanContext:
    """Load a pipeline TOML and every config its DAG needs (``root`` = another ``configs/`` dir)."""
    pipe = load.load_pipeline(Path(path))
    pairs_dir = (load.config_root() if root is None else Path(root)) / "pairs"
    pairs = {j.pair: load.load_pair(j.pair, root=root) for j in pipe.jobs}
    for n in (p for ps in plot_pairs(pipe).values() for p in ps):
        if n not in pairs and (pairs_dir / f"{n}.toml").is_file():
            pairs[n] = load.load_pair(n, root=root)
    return PlanContext(pipeline=pipe, path=Path(path).resolve(), pairs=pairs, models=load.load_models(root=root),
                       evals=load.load_evals(root=root), endpoints=load.load_endpoints(root=root), config_root=root)


# ------------------------------------------------------------------------------------------------- nodes
@dataclass(frozen=True)
class StepSpec:
    """What a node is, as plain data: kind, phase, logical output key, step-key extent and the body arguments."""

    kind: StepKind
    phase: Phase | None
    out: str
    extent: Mapping[str, object]
    args: Mapping[str, object]


class StepBody(Protocol):
    """The work of one node (made by a :data:`BODIES` factory; ``kvt/pipeline/steps.py``)."""

    def outputs(self) -> tuple[str, ...]: ...

    def inputs(self) -> tuple[str, ...]: ...

    def done(self) -> bool: ...

    def run(self, ctx: StepContext) -> None: ...


BodyFactory = Callable[["Node", PlanContext], StepBody]
BODIES: dict[str, BodyFactory] = {}
"""Step kind -> body factory (filled by ``kvt/pipeline/steps.py`` through :func:`register_body`)."""


def register_body(kind: str) -> Callable[[BodyFactory], BodyFactory]:
    """Decorator: register the body factory of a step kind."""
    def deco(fn: BodyFactory) -> BodyFactory:
        if kind in BODIES and BODIES[kind] is not fn:
            raise ValueError(f"step kind {kind!r} has two body factories")
        BODIES[kind] = fn
        return fn
    return deco


def load_bodies() -> None:
    """Import the step-body module (registration is an import side effect)."""
    importlib.import_module(STEP_BODIES_MODULE)


@dataclass(eq=False)
class Node:
    """One DAG node; implements ``kvt.pipeline.base.Step`` by delegating the work to its :class:`StepBody`."""

    key: StepKey
    deps: tuple[StepKey, ...]
    phase: Phase | None
    spec: StepSpec
    res: Resources
    label: str
    ctx: PlanContext | None = None
    _body: StepBody | None = field(default=None, repr=False)

    def resources(self) -> Resources:
        return self.res

    def body(self) -> StepBody:
        if self._body is None:
            factory = BODIES.get(self.key.kind)
            if factory is None:
                raise NoStepBody(f"no step body registered for kind {self.key.kind!r} ({STEP_BODIES_MODULE})")
            if self.ctx is None:
                raise NoStepBody(f"{self.key}: node has no PlanContext")
            self._body = factory(self, self.ctx)
        return self._body

    def outputs(self) -> tuple[str, ...]:
        return self.body().outputs()

    def inputs(self) -> tuple[str, ...]:
        return self.body().inputs()

    def done(self) -> bool:
        return self.body().done()

    def run(self, ctx: StepContext) -> None:
        self.body().run(ctx)

    def describe(self) -> str:
        return self.label


@dataclass(frozen=True)
class PlanIssue:
    level: Literal["error", "warning"]
    where: str
    msg: str

    def __str__(self) -> str:
        return f"{self.level.upper()} [{self.where}] {self.msg}"


@dataclass
class Dag:
    """Nodes by key (insertion order = build order) plus the plan issues found while building."""

    steps: dict[StepKey, Node]
    issues: list[PlanIssue] = field(default_factory=list)
    pipeline: str = ""

    def __post_init__(self) -> None:
        for n in self.steps.values():
            missing = [d for d in n.deps if d not in self.steps]
            if missing:
                raise ValueError(f"{n.key}: unknown deps {missing}")
        self.topo()

    def ready(self, done: frozenset[StepKey]) -> list[StepKey]:
        """Steps not done whose dependencies are all done."""
        return [k for k, n in self.steps.items() if k not in done and all(d in done for d in n.deps)]

    def children(self) -> dict[StepKey, list[StepKey]]:
        out: dict[StepKey, list[StepKey]] = {k: [] for k in self.steps}
        for k, n in self.steps.items():
            for d in n.deps:
                out[d].append(k)
        return out

    def descendants(self, key: StepKey) -> set[StepKey]:
        ch, seen, todo = self.children(), set(), [key]
        while todo:
            for c in ch[todo.pop()]:
                if c not in seen:
                    seen.add(c)
                    todo.append(c)
        return seen

    def topo(self) -> list[StepKey]:
        """Keys in dependency order (raises on a cycle)."""
        indeg = {k: len(n.deps) for k, n in self.steps.items()}
        ch = self.children()
        todo = [k for k, d in indeg.items() if d == 0]
        out: list[StepKey] = []
        while todo:
            k = todo.pop(0)
            out.append(k)
            for c in ch[k]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    todo.append(c)
        if len(out) != len(self.steps):
            raise ValueError(f"DAG has a cycle among {sorted(str(k) for k in self.steps if k not in set(out))}")
        return out

    def priorities(self) -> dict[StepKey, float]:
        """Critical-path length per node: its cost + the longest chain of costs below it."""
        ch, pri = self.children(), {}
        for k in reversed(self.topo()):
            n = self.steps[k]
            pri[k] = COST.get((k.kind, n.phase), 1.0) + max((pri[c] for c in ch[k]), default=0.0)
        return pri

    def order(self, keys: Iterable[StepKey]) -> list[StepKey]:
        """``keys`` in scheduling order: critical path, then kind tier, then key."""
        pri = self.priorities()
        return sorted(keys, key=lambda k: (-pri[k], TIER.get((k.kind, self.steps[k].phase), 9), str(k)))

    def errors(self) -> list[PlanIssue]:
        return [i for i in self.issues if i.level == "error"]

    def to_json(self) -> dict[str, object]:
        """The plan as JSON (``kvt run --plan --json``; the runner records its sha)."""
        return {"format": PLAN_FORMAT, "pipeline": self.pipeline,
                "steps": [{"key": str(k), "kind": k.kind, "phase": n.phase, "label": n.label, "out": n.spec.out,
                           "extent": plain(n.spec.extent), "args": plain(n.spec.args),
                           "deps": [str(d) for d in n.deps], "gpus": n.res.gpus, "tokens": dict(n.res.tokens)}
                          for k, n in self.steps.items()],
                "issues": [{"level": i.level, "where": i.where, "msg": i.msg} for i in self.issues]}

    def sha(self) -> str:
        return h16({"steps": self.to_json()["steps"]})


# ------------------------------------------------------------------------------------------------- logical keys
def _train_ident(m: ModelSpec) -> dict[str, object]:
    return {**m.identity(), "train": m.train_identity()}


def answers_out(receiver: ModelSpec, data: SelfStudyData, backend: BackendId) -> str:
    return h16({"format": "kvt-plan-answers-v1", "receiver": receiver.identity(), "prompts": data.prompts,
                "cap": data.answers_cap, "sampling": plain(data.answers_sampling), "thinking_rule": receiver.thinking,
                "backend": backend.identity()})


def stats_out(src: ModelSpec, tgt: ModelSpec, method: MethodConfig, target_cov: bool) -> str:
    return h16({"format": "kvt-plan-stats-v1", "source": src.identity(), "receiver": tgt.identity(),
                "adapters": [src.adapter, tgt.adapter], "docs": plain(method.stage1.docs), "target_cov": target_cov})


def fit_out(src: ModelSpec, tgt: ModelSpec, entry: MapEntry) -> str:
    if entry.legacy_run_key is not None:
        return h16({"format": "kvt-plan-legacy-map-v1", "legacy_run_key": entry.legacy_run_key,
                    "source": src.identity(), "receiver": tgt.identity()})
    return h16({"format": "kvt-plan-fit-v1", "method": plain(entry.method), "source": _train_ident(src),
                "receiver": _train_ident(tgt)})


def control_out(src: ModelSpec, tgt: ModelSpec, control: ControlConfig) -> str:
    return h16({"format": "kvt-plan-control-v1", "control": plain(control), "model": _train_ident(src),
                "receiver": tgt.identity()})


def result_out(spec: EvalSpec, items: str, arm: Mapping[str, object]) -> str:
    return h16({"format": "kvt-plan-result-v1", "eval": spec.id, "bench": spec.bench, "items": items,
                "protocol": spec.protocol(), "arm": dict(arm)})


# ------------------------------------------------------------------------------------------------- builder
@dataclass
class _Req:
    kind: StepKind
    out: str
    phase: Phase | None
    n: int | None
    extent: dict[str, object]
    args: dict[str, object]
    res: Resources
    deps: set[tuple] = field(default_factory=set)


def _gpu_res(gpus: int, *, io_heavy: bool = False, threads: int = 8) -> Resources:
    return Resources(gpus=gpus, cpu_threads=max(threads, 8 * gpus), host_ram_gb=float(32 * max(gpus, 1)),
                     tokens={"io_heavy": 1} if io_heavy else {})


def _cpu_res(threads: int, ram: float, tokens: Mapping[str, int] | None = None) -> Resources:
    return Resources(gpus=0, cpu_threads=threads, host_ram_gb=ram, tokens=dict(tokens or {}))


class _Builder:
    def __init__(self, ctx: PlanContext) -> None:
        self.ctx = ctx
        self.reqs: dict[tuple, _Req] = {}
        self.issues: list[PlanIssue] = []
        self.terminal: dict[tuple[str, Phase], list[tuple]] = defaultdict(list)

    def issue(self, level: Literal["error", "warning"], where: str, msg: str) -> None:
        i = PlanIssue(level, where, msg)
        if i not in self.issues:
            self.issues.append(i)

    def add(self, kind: StepKind, out: str, phase: Phase | None, *, args: Mapping[str, object], res: Resources,
            n: int | None = None, extent: Mapping[str, object] | None = None, deps: Iterable[tuple] = ()) -> tuple:
        """Add (or merge into) one node request; returns its group id."""
        if kind in _N_KINDS:
            gid: tuple = (kind, out, phase)
        elif kind == "score":
            gid = (kind, out, args["scorer"], phase)
        else:
            gid = (kind, out, json.dumps(plain(extent or {}), sort_keys=True))
        r = self.reqs.get(gid)
        if r is None:
            r = self.reqs[gid] = _Req(kind, out, phase, n, dict(extent or {}), dict(args), res)
        elif n is not None:
            r.n = max(r.n or 0, n)
        r.deps.update(deps)
        return gid

    # -- per-kind helpers ---------------------------------------------------------------------------------------------
    def model(self, name: str) -> ModelSpec:
        return self.ctx.models[name]

    def traces(self, pair: PairConfig, eval_id: str, n_train: int, n_val: int | None, where: str) -> list[tuple]:
        """Traces nodes (task_train n_train [+ task_val n_val]) of ``eval_id`` on the pair's receiver."""
        spec = self.ctx.evals.evals.get(eval_id)
        if spec is None:
            self.issue("error", where, f"unknown traces eval {eval_id!r}")
            return []
        if spec.mode != "traces":
            self.issue("error", where, f"{eval_id} is a {spec.mode} eval, not a traces eval")
            return []
        if n_train > spec.n:
            self.issue("error", where, f"{n_train} task-train items > {eval_id}.n = {spec.n}")
        recv = self.model(pair.receiver)
        self.thinking(spec, recv, where)
        arm = {"kind": "native", "model": recv.identity(), "backend": BackendId(kind="hf").identity()}
        out = []
        for items, n in (("task_train", n_train), ("task_val", n_val)):
            if n is None:
                continue
            out.append(self.add("traces", result_out(spec, items, arm), "full", n=n,
                                args={"eval": eval_id, "model": recv.name, "items": items, "pair": pair.name},
                                res=_gpu_res(recv.gpus)))
        return out

    def trace_fit(self, data: TraceData, where: str) -> None:
        spec = self.ctx.evals.evals.get(data.traces_eval)
        if spec is None or spec.mode != "traces" or spec.budget_first is None:
            return
        need = data.trace_tokens + (TRACE_THINK_MARGIN if spec.thinking else 0)
        if need > spec.budget_first:
            self.issue("error", where, f"trace_tokens {data.trace_tokens}{' + 64' if spec.thinking else ''} = {need} "
                       f"> {spec.id}.budget_first {spec.budget_first}")

    def thinking(self, spec: EvalSpec, model: ModelSpec, where: str) -> None:
        from kvt.evals.protocol import resolve_thinking

        try:
            resolve_thinking(spec, model)
        except ValueError as e:
            self.issue("error", where, str(e))

    def paid(self, what: str, where: str) -> None:
        if not self.ctx.pipeline.allow_paid:
            self.issue("error", where, f"{what} is a paid OpenRouter call; set allow_paid = true in the pipeline")

    # -- jobs ---------------------------------------------------------------------------------------------------------
    def fit(self, pair: PairConfig, name: str) -> tuple | None:
        """The fit node of map ``name`` (None for a read-only legacy map) with its stats / answers / traces deps."""
        entry, where = pair.maps[name], f"{pair.name}:map:{name}"
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        if entry.legacy_run_key is not None:
            self.issue("warning", where, f"read-only legacy map {entry.legacy_run_key}: never fitted; it must exist at "
                       f"maps/{pair.name}/{entry.legacy_run_key}/ (kvt migrate)")
            return None
        m = entry.method
        self.capabilities(m, src, tgt, where)
        deps: list[tuple] = []
        from kvt.methods.base import stage1_plugin

        try:
            s1 = stage1_plugin(m.stage1.kind)
        except ConfigError as e:
            self.issue("error", where, str(e))
            s1 = None
        if s1 is not None and s1.stats == "moments":
            deps.append(self.add("stats", stats_out(src, tgt, m, s1.target_cov), None,
                                 args={"pair": pair.name, "map": name}, res=_gpu_res(pair.layout.fit.gpus,
                                                                                     io_heavy=True)))
        s2 = m.stage2
        if s2 is not None and isinstance(s2.data, SelfStudyData) and isinstance(s2, KLDistillConfig) \
                and s2.cont.source == "stored":
            deps.append(self.answers(pair, s2.data, where))
        if s2 is not None and isinstance(s2.data, TraceData):
            self.trace_fit(s2.data, where)
            deps += self.traces(pair, s2.data.traces_eval, s2.data.n_train, s2.data.n_heldout, where)
        return self.add("fit", fit_out(src, tgt, entry), None, args={"pair": pair.name, "map": name},
                        res=_gpu_res(pair.layout.fit.gpus, io_heavy=True), deps=deps)

    def answers(self, pair: PairConfig, data: SelfStudyData, where: str) -> tuple:
        recv = self.model(pair.receiver)
        backend = self.ctx.backend(pair.backends.answers)
        if backend.kind == "openrouter":
            self.paid(f"answer set on {backend.spec_str()}", where)
            res = _cpu_res(2, 4.0, {f"openrouter:{backend.endpoint.name}": 1})  # type: ignore[union-attr]
        else:
            res = _gpu_res(recv.gpus)
        return self.add("answers", answers_out(recv, data, backend), None, n=data.n_heldout + data.n_train,
                        args={"pair": pair.name, "receiver": recv.name, "prompts": data.prompts,
                              "cap": data.answers_cap, "sampling": plain(data.answers_sampling),
                              "backend": backend.spec_str()}, res=res)

    def capabilities(self, m: MethodConfig, src: ModelSpec, tgt: ModelSpec, where: str) -> None:
        from kvt.methods.base import check_capabilities
        from kvt.models.base import CapabilityError
        from kvt.models.registry import adapter_class

        try:
            check_capabilities(m, adapter_class(src.adapter), adapter_class(tgt.adapter))
        except (CapabilityError, NotImplementedError, ConfigError, KeyError) as e:
            self.issue("error", where, f"capabilities: {e}")

    def control(self, pair: PairConfig, name: str) -> tuple:
        c, where = pair.controls[name], f"{pair.name}:control:{name}"
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        deps: list[tuple] = []
        if isinstance(c, LoraKLControl):
            self.trace_fit(c.data, where)
            deps += self.traces(pair, c.data.traces_eval, c.data.n_train, c.data.n_heldout, where)
        else:
            deps += self.sft_targets(pair, c, where)
        return self.add("control", control_out(src, tgt, c), None, args={"pair": pair.name, "control": name},
                        res=_gpu_res(pair.layout.fit.gpus, io_heavy=True), deps=deps)

    def sft_targets(self, pair: PairConfig, c: SftControl, where: str) -> list[tuple]:
        evals = self.ctx.evals.evals
        if c.prompts_eval not in evals:
            self.issue("error", where, f"unknown prompts_eval {c.prompts_eval!r}")
        else:
            self.thinking(evals[c.prompts_eval], self.model(pair.source), where)
        if c.target == "gold" or c.target_eval is None:
            return []
        if c.target == "traces":
            return self.traces(pair, c.target_eval, c.n_train, None, where)
        spec = evals.get(c.target_eval)
        if spec is None or spec.mode != "generate" or not spec.task_splits:
            self.issue("error", where, f"eval_rows target {c.target_eval!r} must be a generate eval with task splits")
            return []
        recv = self.model(pair.receiver)
        self.thinking(spec, recv, where)
        arm = {"kind": "native", "model": recv.identity(), "backend": BackendId(kind="hf").identity()}
        return [self.add("native", result_out(spec, "task_train", arm), "full", n=c.n_train,
                         args={"eval": spec.id, "model": recv.name, "arm": "native", "backend": "hf",
                               "items": "task_train", "pair": pair.name}, res=_gpu_res(recv.gpus))]

    def job_pair(self, pair: PairConfig, maps: tuple[str, ...], controls: tuple[str, ...]) -> PairConfig:
        """``pair`` restricted to the job's maps / controls, with the arms that still match something."""
        from kvt.evals.base import ArmRef

        keep_m = FrozenMap({k: v for k, v in pair.maps.items() if k in maps})
        keep_c = FrozenMap({k: v for k, v in pair.controls.items() if k in controls})
        arms = []
        for text in pair.evals.arms:
            ref = ArmRef.parse(text)
            names = keep_m if ref.kind == "map" else keep_c if ref.kind == "control" else None
            if names is None or any(ref.matches(n) for n in names):
                arms.append(text)
        return replace(pair, maps=keep_m, controls=keep_c, evals=replace(pair.evals, arms=tuple(arms)))

    def job(self, job_index: int) -> None:
        job = self.ctx.pipeline.jobs[job_index]
        where = f"jobs[{job_index}]:{job.pair}"
        pair = self.ctx.pairs.get(job.pair)
        if pair is None:
            self.issue("error", where, f"unknown pair {job.pair!r}")
            return
        for name, have in (("map", pair.maps), ("control", pair.controls)):
            for x in (job.maps if name == "map" else job.controls):
                if x not in have:
                    self.issue("error", where, f"unknown {name} {x!r} (pair has {sorted(have)})")
        maps = tuple(m for m in job.maps if m in pair.maps)
        controls = tuple(c for c in job.controls if c in pair.controls)
        self.tokenizers(pair, where)
        self.layout(pair, where)
        self.backends(pair, where)
        fits = {m: self.fit(pair, m) for m in maps}
        ctrls = {c: self.control(pair, c) for c in controls}
        if pair.backends.parity_n > 0:
            self.parity(pair, where)
        from kvt.analysis.plot import pair_evals

        try:
            selection = pair_evals(pair, self.ctx.evals)
        except KeyError as e:
            self.issue("error", where, f"eval selection: unknown suite / eval {e}")
            return
        ids = [i for i, _ in selection]
        extra = [e for e in job.evals if e not in ids]
        if extra:
            self.issue("error", where, f"job evals {extra} are not in the pair's selection {ids}")
        want = [(i, n) for i, n in selection if not job.evals or i in job.evals]
        jp = self.job_pair(pair, maps, controls)
        for eval_id, n in want:
            self.eval_arms(jp, self.ctx.evals.evals[eval_id], n, fits, ctrls, where)

    def eval_arms(self, pair: PairConfig, spec: EvalSpec, n: int, fits: Mapping[str, tuple | None],
                  ctrls: Mapping[str, tuple], where: str) -> None:
        from kvt.evals.arms import ArtifactRef, resolve_arms

        where = f"{where}:{spec.id}"
        if spec.mode == "traces":
            self.issue("error", where, "a traces eval has no arms (it is an input of task maps / controls)")
            return
        planned = ArtifactRef(key="planned", digest="planned")
        try:
            arms = resolve_arms(pair, spec, maps={m: planned for m in pair.maps},
                                controls={c: planned for c in pair.controls}, endpoints=self.ctx.endpoints,
                                evals=self.ctx.evals)
        except (ValueError, KeyError) as e:
            self.issue("error", where, f"arms: {e}")
            return
        screen_n = min(self.ctx.pipeline.screen_n or spec.screen_n, n)
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        for arm in arms:
            dec = self.model(arm.model)
            self.thinking(spec, dec, f"{where}:{arm.label}")
            if arm.kind in ("native", "qonly"):
                kind: StepKind = "native"
                out = result_out(spec, "eval", {"kind": arm.kind, "model": dec.identity(),
                                                "backend": arm.backend.identity()})
                args = {"eval": spec.id, "model": dec.name, "arm": arm.kind, "backend": arm.backend.spec_str(),
                        "items": "eval", "pair": pair.name}
                if arm.backend.kind == "openrouter":
                    self.paid(f"{arm.label} on {arm.backend.spec_str()}", f"{where}:{arm.label}")
                    res = _cpu_res(2, 4.0, {f"openrouter:{arm.backend.endpoint.name}": 1})  # type: ignore[union-attr]
                else:
                    res = _gpu_res(dec.gpus)
                deps: list[tuple] = []
            elif arm.kind == "mapped":
                kind = "eval"
                name = arm.label.split(":", 1)[1]
                entry = pair.maps[name]
                out = result_out(spec, "eval", {"kind": "mapped", "map": fit_out(src, tgt, entry),
                                                "source": src.identity(), "receiver": tgt.identity(),
                                                "map_dtype": spec.map_dtype})
                args = {"eval": spec.id, "pair": pair.name, "arm": arm.label, "items": "eval"}
                res = _gpu_res(pair.layout.eval.gpus)
                deps = [fits[name]] if fits.get(name) is not None else []  # type: ignore[list-item]
            else:
                kind = "eval"
                name = arm.label.split(":", 1)[1]
                out = result_out(spec, "eval", {"kind": "control", "model": src.identity(),
                                                "ckpt": control_out(src, tgt, pair.controls[name])})
                args = {"eval": spec.id, "pair": pair.name, "arm": arm.label, "items": "eval"}
                res = _gpu_res(src.gpus)
                deps = [ctrls[name]]
            screen = self.add(kind, out, "screen", n=screen_n, args=args, res=res, deps=deps)
            full = self.add(kind, out, "full", n=n, args=args, res=res, deps=[screen])
            self.score(pair, spec, out, args, screen, full, screen_n, n, where)

    def score(self, pair: PairConfig, spec: EvalSpec, out: str, eval_args: Mapping[str, object], screen: tuple,
              full: tuple, screen_n: int, n: int, where: str) -> None:
        if spec.scorer is None:
            self.terminal[(pair.name, "screen")].append(screen)
            self.terminal[(pair.name, "full")].append(full)
            return
        from kvt.scoring.base import SCORERS, score_file_name

        info = SCORERS[spec.scorer]
        tokens: dict[str, int] = {}
        if info.endpoint is not None:
            self.paid(f"scorer {info.name} (endpoint {info.endpoint})", where)
            tokens[f"openrouter:{info.endpoint}"] = 1
        env = []
        if info.harness:
            env = [self.add("scorer_env", score_file_name(info.name), None, extent={"scorer": info.name},
                            args={"scorer": info.name}, res=_cpu_res(4, 8.0))]
        args = {**eval_args, "scorer": info.name}
        res = _cpu_res(8 if info.harness else 2, 16.0 if info.harness else 4.0, tokens)
        s_screen = self.add("score", out, "screen", n=screen_n, args=args, res=res, deps=[screen, *env])
        s_full = self.add("score", out, "full", n=n, args=args, res=res, deps=[full, s_screen, *env])
        self.terminal[(pair.name, "screen")].append(s_screen)
        self.terminal[(pair.name, "full")].append(s_full)

    def parity(self, pair: PairConfig, where: str) -> None:
        b = pair.backends
        seen: set[str] = set()
        for model, spec in (*[(pair.receiver, b.answers)], *b.natives.items()):
            backend = self.ctx.backend(spec)
            if backend.endpoint is None or backend.endpoint.name in seen:
                continue
            seen.add(backend.endpoint.name)
            self.paid(f"parity report on {spec}", where)
            res = replace(_gpu_res(self.model(model).gpus), tokens={f"openrouter:{backend.endpoint.name}": 1})
            self.add("parity", h16({"format": "kvt-plan-parity-v1", "endpoint": backend.identity(),
                                    "model": self.model(model).identity()}), None,
                     extent={"endpoint": backend.endpoint.name, "n": b.parity_n},
                     args={"pair": pair.name, "model": model, "endpoint": backend.endpoint.name, "n": b.parity_n},
                     res=res)

    # -- pair-level checks --------------------------------------------------------------------------------------------
    def tokenizers(self, pair: PairConfig, where: str) -> None:
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        if (src.tokenizer_id, src.tokenizer_revision) == (tgt.tokenizer_id, tgt.tokenizer_revision):
            return
        fs, ft = tokenizer_fingerprint(src), tokenizer_fingerprint(tgt)
        if fs is None or ft is None:
            self.issue("warning", where, "tokenizer sharing unchecked: tokenizer.json not cached for "
                       f"{[m.name for m, f in ((src, fs), (tgt, ft)) if f is None]} (kvt weights fetches it)")
        elif fs != ft:
            self.issue("error", where, f"{src.name} and {tgt.name} do not share a tokenizer (fingerprints {fs} != {ft})")

    def layout(self, pair: PairConfig, where: str) -> None:
        g = self.ctx.pipeline.gpus
        for phase in ("fit", "eval"):
            need = getattr(pair.layout, phase).gpus
            if need > g:
                self.issue("error", where, f"layout.{phase} needs {need} GPUs, the pipeline has {g}")

    def backends(self, pair: PairConfig, where: str) -> None:
        b = pair.backends
        for art, spec in (("answers", b.answers), *[(f"native:{m}", s) for m, s in b.natives.items()]):
            try:
                ep = self.ctx.backend(spec).endpoint
            except ConfigError as e:
                self.issue("error", where, f"{art}: {e}")
                continue
            if ep is not None and ep.legacy:
                self.issue("error", where, f"{art} backend {spec!r} names a legacy (read-only) endpoint")

    # -- plots and finish ---------------------------------------------------------------------------------------------
    def plots(self) -> None:
        jobs = {j.pair for j in self.ctx.pipeline.jobs}
        for cfg in self.ctx.pipeline.plots:
            pairs = plot_pairs(self.ctx.pipeline)[cfg.name]
            for p in pairs:
                if p not in jobs:
                    self.issue("warning", f"plot:{cfg.name}", f"pair {p} is in no job: its bars come from existing "
                               "results only")
            for phase in _PHASES:
                deps = [g for p in pairs for g in self.terminal.get((p, phase), [])]
                self.add("plot", h16({"format": "kvt-plan-plot-v1", "plot": plain(cfg),
                                      "pipeline": self.ctx.pipeline.name}), phase,
                         extent={"plot": cfg.name, "phase": phase}, args={"plot": cfg.name},
                         res=_cpu_res(2, 4.0), deps=deps)

    def finish(self) -> Dag:
        def extent(r: _Req) -> dict[str, object]:
            if r.kind == "answers":
                return {"rows": r.n}
            if r.kind in _N_KINDS:
                return {"n": r.n, "phase": r.phase}
            if r.kind == "score":
                return {"scorer": r.args["scorer"], "n": r.n}
            return dict(r.extent)

        keys: dict[tuple, StepKey] = {}
        for gid, r in self.reqs.items():
            ext = extent(r)
            if r.kind in _N_KINDS or r.kind == "score":
                r.args["rows" if r.kind == "answers" else "n"] = r.n
            keys[gid] = StepKey(r.kind, step_key(r.kind, r.out, ext))
            r.extent = ext
        merged: dict[StepKey, _Req] = {}
        deps: dict[StepKey, set[StepKey]] = defaultdict(set)
        for gid, r in self.reqs.items():
            k = keys[gid]
            if k not in merged:
                merged[k] = r
            deps[k].update(keys[d] for d in r.deps)
        steps: dict[StepKey, Node] = {}
        g = self.ctx.pipeline.gpus
        for k, r in merged.items():
            label = _label(r)
            if r.res.gpus > g:
                self.issue("error", label, f"needs {r.res.gpus} GPUs, the pipeline has {g}")
            spec = StepSpec(kind=r.kind, phase=r.phase, out=r.out, extent=FrozenMap(r.extent),
                            args=FrozenMap(r.args))
            steps[k] = Node(key=k, deps=tuple(sorted(deps[k] - {k})), phase=r.phase, spec=spec, res=r.res,
                            label=label, ctx=self.ctx)
        return Dag(steps=steps, issues=list(self.issues), pipeline=self.ctx.pipeline.name)


def _label(r: _Req) -> str:
    a = r.args
    who = f"{a['arm']}:{a['model']}" if "model" in a and "arm" in a else a.get("arm")
    if r.kind in ("eval", "native"):
        extra = "" if a.get("items") == "eval" else f" {a['items']}"
        return f"{r.kind} {who} {a['eval']}{extra} {r.phase} n={r.n}"
    if r.kind == "traces":
        return f"traces {a['model']} {a['eval']} {a['items']} n={r.n}"
    if r.kind == "score":
        return f"score {a['scorer']} {who} {a['eval']} {r.phase} n={r.n}"
    if r.kind in ("fit", "stats"):
        return f"{r.kind} {a['pair']} {a['map']}"
    if r.kind == "control":
        return f"control {a['pair']} {a['control']}"
    if r.kind == "answers":
        return f"answers {a['receiver']} {a['prompts']} cap={a['cap']} rows={r.n} {a['backend']}"
    if r.kind == "plot":
        return f"plot {a['plot']} {r.phase}"
    if r.kind == "scorer_env":
        return f"scorer_env {a['scorer']}"
    return f"parity {a['model']} {a['endpoint']} n={a['n']}"


# ------------------------------------------------------------------------------------------------- tokenizers
_FINGERPRINTS: dict[tuple[str, str], str | None] = {}


def tokenizer_fingerprint(spec: ModelSpec) -> str | None:
    """h16 of the pinned ``tokenizer.json``'s model (type, vocab, merges) and added tokens (id, content), from the
    model's own HF cache or the default one; None when the file is not cached (no download here)."""
    key = (spec.tokenizer_id, spec.tokenizer_revision)
    if key in _FINGERPRINTS:
        return _FINGERPRINTS[key]
    from huggingface_hub import try_to_load_from_cache

    dirs: list[str | None] = []
    try:
        dirs.append(str(paths.weights_cache(spec.hf_cache)))
    except paths.RootNotSet:
        pass
    dirs.append(None)
    fp = None
    for d in dirs:
        hit = try_to_load_from_cache(spec.tokenizer_id, "tokenizer.json", revision=spec.tokenizer_revision,
                                     cache_dir=d)
        if isinstance(hit, str):
            tj = json.loads(Path(hit).read_text(encoding="utf-8"))
            fp = h16({"model": tj.get("model"),
                      "added": [[t.get("id"), t.get("content")] for t in tj.get("added_tokens", [])]})
            break
    _FINGERPRINTS[key] = fp
    return fp


# ------------------------------------------------------------------------------------------------- entry points
def plan(ctx: PlanContext) -> Dag:
    """Build the DAG and run every plan check (``dag.issues``; :meth:`Dag.errors` stop ``kvt run``)."""
    b = _Builder(ctx)
    for i in range(len(ctx.pipeline.jobs)):
        b.job(i)
    b.plots()
    return b.finish()


def build_dag(p: PipelineConfig, *, ctx: PlanContext | None = None) -> Dag:
    """The DAG of ``p``; configs are loaded from ``configs/`` unless ``ctx`` is given. Raises :class:`PlanError` on
    plan errors."""
    if ctx is None:
        pairs = {j.pair: load.load_pair(j.pair) for j in p.jobs}
        for names in plot_pairs(p).values():
            for n in names:
                if n not in pairs and (load.config_root() / "pairs" / f"{n}.toml").is_file():
                    pairs[n] = load.load_pair(n)
        ctx = PlanContext(pipeline=p, path=None, pairs=pairs, models=load.load_models(), evals=load.load_evals(),
                          endpoints=load.load_endpoints())
    dag = plan(ctx)
    if dag.errors():
        raise PlanError("\n".join(str(i) for i in dag.errors()))
    return dag


def plan_lines(dag: Dag, *, done: Mapping[StepKey, str] | None = None) -> list[str]:
    """Human plan listing: one line per step (dependency order) with GPUs, deps and done state, then the issues."""
    lines = [f"pipeline {dag.pipeline}: {len(dag.steps)} steps"]
    for k in dag.topo():
        n = dag.steps[k]
        state = "" if done is None else f" [{done.get(k, '?')}]"
        lines.append(f"  {k}  {n.label}  gpus={n.res.gpus}{state}"
                     + (f"  after {', '.join(str(d) for d in n.deps)}" if n.deps else ""))
    lines += [str(i) for i in dag.issues]
    return lines
