"""The pipeline DAG: built on CPU from a ``PipelineConfig`` plus the pair, model, eval, endpoint, prompt-set and globals
configs, and checked by ``kvt run --plan`` before anything runs.

**Nodes per job** (pair x the job's ``maps`` / ``controls`` / ``evals`` / ``arms``)::

    weights(model)                                  every model a step loads locally (io_heavy)
    scorer_env(scorer)                              once per harness scorer
    answers(receiver answer set)  ─┐               maps with selfstudy data and stored continuations
    traces(<eval>, task_train|val) ┼→ fit(map) ──→ eval(map:<m>, e, screen) → eval(…, full)
    stats(docs)  ──────────────────┘               moments-based stage 1 (shared by every nu variant; a map
                                                    with stage1.token_features: its own node per kind, which a
                                                    plain map of the same docs reads too: _Builder.moments_map)
    traces / native eval_rows ───→ control(c) ──→ eval(control:<c>, e, screen) → eval(…, full)
    native(model, e, screen) → native(model, e, full)          independent of every fit (shared across pairs)
    score(e, screen) after its eval (and scorer_env); score(full) after eval(full) and score(screen)
    plot(<plot>, screen|full) after every terminal step of its pairs and phase

A full eval depends on its own screen (both extend the same RowLog) and on the screen score (screen, score, then full);
a full score depends on the screen score (same score file). Plots are leaves. Every selected eval gets a screen;
``pass = "full"`` (pipeline, else globals ``runner``) adds its full eval, full score and the full plots,
``pass = "screen"`` stops there. A screen node's key never depends on the pass or on the other evals, so going screen
-> full adds only full nodes and adding evals adds only their nodes. A local full eval /
native / traces node is split into ``min(gpus // its gpus, n // screen size)`` shard nodes (extent ``shard = [i, S]``;
each writes ``.shard<i>`` rows of the same RowLog, unioned by readers); its dependents wait for every shard.

**Step ids** (ext A1 #13) are LOGICAL: ``StepKey(kind, name)`` with ``name`` = ``/``-joined config names, e.g.
``fit-<pair>/<map>``, ``eval-<pair>/map:sup1k/quality@off/screen``, ``native-<model>/<backend>/<arm>/<eval>/<items>/
<phase>``, ``plot-<plot>/<phase>``; ``kvt.config.keys.step_id`` (``<kind>/<name>``) is its log directory. Ids are fixed
by configs alone, so the plan is stable across a fit finishing; steps with the same id are one node (natives shared by
pairs, stats shared by nu variants) and n-kinds merge with the largest ``n``. Each node also carries ``out`` (h16 of
the config fields and globals sections its output is a function of) and ``digest`` = ``keys.step_key(kind, out,
extent)``; the frozen ``runs/<p>/plan.json`` records both, so an edit that changes what a node computes shows in
:func:`plan_diff`. Content keys (answers / run / result keys) need data or a finished fit: the step body resolves them
(``Step.result_key``).

**Bodies.** What a node does (``outputs`` / ``inputs`` / ``resume_rels`` / ``result_key`` / ``done`` / ``run``) is
made by the body factory of its kind (``kvt.pipeline.steps.STEP_KINDS``) from ``spec.args``, plain JSON.

**Plan checks** (errors stop ``kvt run``): every cross-file rule of ``kvt.config.validate`` (``check_pair`` per job
pair: effort, tokenizers; ``check_pipeline``, with ``check_job`` per job: evals, arms, scopes, trace budgets,
thinking, supervision, lengths, paid calls, layouts, plots), with the tokenizer fingerprints of the cached pinned
tokenizers (uncached is a warning); plus method capabilities, arm resolution (choice evals local only), the thinking
mode of traces / eval-rows generations, and every step's GPUs fit the pod.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

from kvt.config import load
from kvt.config.keys import h16, plain, result_globals, run_globals, step_id, step_key
from kvt.config.schema import (
    BackendId,
    ConfigError,
    ControlConfig,
    EvalRegistry,
    EvalSpec,
    FrozenMap,
    GlobalsConfig,
    JobConfig,
    KLDistillConfig,
    LoraKLControl,
    MapEntry,
    MethodConfig,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
    PromptSetConfig,
    SelfStudyData,
    SftControl,
    TraceData,
)
from kvt.models.placement import (
    Degree,
    Gpus,
    Layout,
    LayoutError,
    Work,
    answers_tokens,
    map_gpu_bytes,
    stage_tokens,
    step_need,
    tp_layout,
)
from kvt.pipeline.base import Phase, Resources, StepContext, StepKey, StepKind
from kvt.pipeline.steps import STEP_KINDS, NoStepBody, StepBody

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.data.base import PromptSet
    from kvt.methods.base import Stage1

T = TypeVar("T")

log = logging.getLogger(__name__)

PLAN_FORMAT = "kvt-plan-v2"
COST: dict[tuple[str, str | None], float] = {
    ("weights", None): 0.5, ("scorer_env", None): 0.5, ("answers", None): 2.0, ("traces", "full"): 2.0,
    ("stats", None): 2.0, ("fit", None): 4.0, ("control", None): 3.0, ("native", "screen"): 0.3,
    ("native", "full"): 1.5, ("eval", "screen"): 0.3, ("eval", "full"): 1.5, ("score", "screen"): 0.1,
    ("score", "full"): 0.2, ("plot", "screen"): 0.02, ("plot", "full"): 0.02,
}
"""Rough relative cost per (kind, phase), only for critical-path ordering (no timings are measured)."""
TIER: dict[tuple[str, str | None], int] = {
    ("weights", None): 0, ("scorer_env", None): 0, ("answers", None): 0, ("traces", "full"): 0, ("stats", None): 0,
    ("fit", None): 0, ("control", None): 0, ("native", "screen"): 1, ("eval", "screen"): 2, ("score", "screen"): 3,
    ("native", "full"): 4, ("eval", "full"): 4, ("score", "full"): 5, ("plot", "screen"): 6, ("plot", "full"): 6,
}
_N_KINDS = frozenset({"eval", "native", "traces", "answers"})
"""Kinds merged by id with the largest n (answers: rows)."""


# ------------------------------------------------------------------------------------------------- context
@dataclass
class PlanContext:
    """Every config the DAG and the step bodies read."""

    pipeline: PipelineConfig
    path: Path | None
    pairs: dict[str, PairConfig]
    models: dict[str, ModelSpec]
    evals: EvalRegistry
    endpoints: dict[str, OpenRouterEndpoint]
    prompts: dict[str, PromptSetConfig]
    rules: GlobalsConfig
    gpus: Gpus | None = None   # the pod's GPUs; None = Gpus.detect(pipeline.gpus) on first use
    memo: dict[object, object] = field(default_factory=dict, init=False, repr=False, compare=False)

    def devices(self) -> Gpus:
        """The GPUs this plan places steps on: ``gpus`` when given (``kvt run --plan --gpus 2x288``), else the
        visible CUDA devices of this host (``PipelineConfig.gpus``: a count or ``"auto"``)."""
        if self.gpus is None:
            self.gpus = Gpus.detect(self.pipeline.gpus if self.pipeline is not None else "auto")
        return self.gpus

    def backend(self, spec: str) -> BackendId:
        return BackendId.parse(spec, self.endpoints)

    def cached(self, key: object, make: Callable[[], T]) -> T:
        """``make()`` once per context and ``key``: what the configs and the immutable data pins decide (tokenizers,
        doc sets, fit inputs, eval items) is resolved once per process, not once per node."""
        if key not in self.memo:
            self.memo[key] = make()
        return self.memo[key]   # type: ignore[return-value]

    def tokenizer(self, model: str) -> PreTrainedTokenizerBase:
        """The pinned tokenizer of ``model`` (loaded once; tokenizers are never mutated)."""
        from kvt.models.registry import load_tokenizer

        return self.cached(("tokenizer", model), lambda: load_tokenizer(self.models[model]))

    def prompt_set(self, name: str) -> PromptSet:
        """The pinned prompt set ``name`` (read and assembled once)."""
        from kvt.data.prompts import prompt_set_of

        return self.cached(("prompts", name), lambda: prompt_set_of(self.prompts[name]))


def configs_root(path: Path | None) -> Path | None:
    """The configs root of a pipeline file: the directory holding its ``pipelines/`` dir (the repo's ``configs/`` for
    the repo pipelines, a test's own tree otherwise); None = the repo's ``configs/``."""
    p = None if path is None else Path(path).resolve()
    return p.parent.parent if p is not None and p.parent.name == "pipelines" else None


def load_context(path: Path, *, root: Path | None = None, gpus: Gpus | None = None) -> PlanContext:
    """Load a pipeline TOML and every config its DAG needs (``root`` default: :func:`configs_root` of ``path``;
    ``gpus``: plan for these GPUs instead of this host's, :meth:`PlanContext.devices`)."""
    root = configs_root(path) if root is None else root
    pipe = load.load_pipeline(Path(path))
    pairs = load.load_pipeline_pairs(pipe, root=root)
    return PlanContext(pipeline=pipe, path=Path(path).resolve(), pairs=pairs, models=load.load_models(root=root),
                       evals=load.load_evals(root=root), endpoints=load.load_endpoints(root=root),
                       prompts=load.load_prompt_sets(root=root), rules=load.load_globals(root=root), gpus=gpus)


# ------------------------------------------------------------------------------------------------- nodes
@dataclass(frozen=True)
class StepSpec:
    """What a node is, as plain data: kind, phase, logical output key, step-key extent and the body arguments."""

    kind: StepKind
    phase: Phase | None
    out: str
    extent: Mapping[str, object]
    args: Mapping[str, object]


@dataclass(eq=False)
class Node:
    """One DAG node; implements ``kvt.pipeline.base.Step`` by delegating the work to its body."""

    key: StepKey
    deps: tuple[StepKey, ...]
    phase: Phase | None
    spec: StepSpec
    res: Resources
    label: str
    ctx: PlanContext | None = None
    _body: StepBody | None = field(default=None, repr=False)

    @property
    def step_id(self) -> str:
        """``<kind>/<name>``: the log directory (``kvt.paths.run_log_rel``)."""
        return step_id(self.key.kind, *self.key.name.split("/"))

    @property
    def digest(self) -> str:
        return step_key(self.key.kind, self.spec.out, self.spec.extent)

    def resources(self) -> Resources:
        return self.res

    def body(self) -> StepBody:
        if self._body is None:
            info = STEP_KINDS.get(self.key.kind)
            if info is None or info.body is None:
                raise NoStepBody(f"no step body registered for kind {self.key.kind!r} (kvt/pipeline/steps.py)")
            if self.ctx is None:
                raise NoStepBody(f"{self.key}: node has no PlanContext")
            self._body = info.body(self, self.ctx)
        return self._body

    def outputs(self) -> tuple[str, ...]:
        return self.body().outputs()

    def inputs(self) -> tuple[str, ...]:
        return self.body().inputs()

    def resume_rels(self) -> tuple[str, ...]:
        return self.body().resume_rels()

    def result_key(self) -> str | None:
        return self.body().result_key()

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
    devices: str = ""                                  # the GPUs planned for (Gpus)
    layouts: tuple[str, ...] = ()                      # every derived layout, one line each
    eval_order: tuple[str, ...] = ()                   # eval ids in the pipeline's eval (suite) order: scheduling

    def __post_init__(self) -> None:
        for n in self.steps.values():
            missing = [d for d in n.deps if d not in self.steps]
            if missing:
                raise ValueError(f"{n.key}: unknown deps {missing}")
        self.topo()

    def ready(self, done: frozenset[StepKey]) -> list[StepKey]:
        """Steps not done whose dependencies are all done."""
        return [k for k, n in self.steps.items() if k not in done and all(d in done for d in n.deps)]

    def output_keys(self) -> list[str]:
        """The logical durable outputs of this plan (``<kind>:<out>``, plus the scorer of a score; hot-only weights /
        scorer envs and the pipeline's own plots left out), checked against other running pipelines by
        ``kvt.store.writer.claim``."""
        return sorted({f"{k.kind}:{n.spec.out}" + (f":{n.spec.extent['scorer']}" if k.kind == "score" else "")
                       for k, n in self.steps.items() if k.kind not in ("weights", "scorer_env", "plot")})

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
            pri[k] = COST.get((k.kind, self.steps[k].phase), 1.0) + max((pri[c] for c in ch[k]), default=0.0)
        return pri

    def order(self, keys: Iterable[StepKey]) -> list[StepKey]:
        """``keys`` in scheduling order: steps of no eval first, then eval / native / score steps by phase (every
        screen before any full pass), by the eval's place in the pipeline's eval list (its suite order: screen8 =
        DevEval, RULER, MRCR, ..., ZebraLogic last; user 2026-10-24) and mapped arms before natives; then critical
        path, kind tier, key."""
        pri = self.priorities()
        rank = {e: i for i, e in enumerate(self.eval_order)}

        def key(k: StepKey) -> tuple[object, ...]:
            n = self.steps[k]
            e = n.spec.args.get("eval")
            # mapped arms before the natives of the same eval (user 2026-10-24: the map contrast first; natives are
            # the reference bars)
            first = (0, -1, 0) if e is None else (int(n.phase == "full"), rank.get(e, len(rank)),
                                                  int(k.kind == "native"))
            return (*first, -pri[k], TIER.get((k.kind, n.phase), 9), str(k))

        return sorted(keys, key=key)

    def errors(self) -> list[PlanIssue]:
        return [i for i in self.issues if i.level == "error"]

    def to_json(self) -> dict[str, object]:
        """The plan as JSON: the frozen ``runs/<p>/plan.json`` (SCHEMAS.md section 12)."""
        return {"format": PLAN_FORMAT, "pipeline": self.pipeline, "devices": self.devices,
                "layouts": list(self.layouts),
                "steps": [{"key": str(k), "kind": k.kind, "phase": n.phase, "label": n.label, "out": n.spec.out,
                           "digest": n.digest, "extent": plain(n.spec.extent), "args": plain(n.spec.args),
                           "deps": [str(d) for d in n.deps], "gpus": n.res.gpus, "tokens": dict(n.res.tokens),
                           **({"tp": n.res.tp} if n.res.tp > 1 else {}),
                           **({"source_tp": True} if n.res.source_tp else {})}
                          for k, n in self.steps.items()]}

    def sha(self) -> str:
        return h16(self.to_json()["steps"])


def plan_diff(frozen: Mapping[str, object], dag: Dag) -> list[str]:
    """Lines ``+ key`` (new), ``- key`` (gone), ``~ key`` (same id, other digest) of ``dag`` vs a frozen plan."""
    old = {s["key"]: s["digest"] for s in frozen.get("steps", [])}   # type: ignore[union-attr]
    new = {str(k): n.digest for k, n in dag.steps.items()}
    return ([f"+ {k}" for k in new if k not in old] + [f"- {k}" for k in old if k not in new]
            + [f"~ {k}" for k in new if k in old and old[k] != new[k]])


# ------------------------------------------------------------------------------------------------- builder
@dataclass
class _Req:
    kind: StepKind
    name: str
    out: str
    phase: Phase | None
    n: int | None
    extent: dict[str, object]
    args: dict[str, object]
    res: Resources
    deps: set[str] = field(default_factory=set)


def _gpu_res(lay: Layout) -> Resources:
    """A GPU step on ``lay``: its GPUs (and, ``lay.tp`` > 1, its tensor-parallel rank processes)."""
    return _gpus_res(lay.gpus, lay.tp, lay.tp > 1 and lay.source_tp)


def _gpus_res(gpus: int, tp: int, source_tp: bool) -> Resources:
    return Resources(gpus=gpus, cpu_threads=8 * gpus, host_ram_gb=float(32 * gpus), tp=tp, source_tp=source_tp)


def _hf_config(spec: ModelSpec):  # noqa: ANN202 - a transformers PretrainedConfig
    from kvt.models.registry import hf_config

    return hf_config(spec)


def _cpu_res(threads: int, ram: float, tokens: Mapping[str, int] | None = None) -> Resources:
    return Resources(gpus=0, cpu_threads=threads, host_ram_gb=ram, tokens=dict(tokens or {}))


def _api_res(backend: BackendId) -> Resources:
    return _cpu_res(2, 4.0, {f"openrouter:{backend.endpoint.name}": 1})   # type: ignore[union-attr]


def _local_arm(model: ModelSpec, backend: BackendId) -> dict[str, object]:
    return {"kind": "native", "model": model.identity(), "backend": backend.identity()}


class _Builder:
    def __init__(self, ctx: PlanContext, frozen: Mapping[str, object] | None = None) -> None:
        self.ctx = ctx
        # kvt step / kvt status (:func:`nodes`): the frozen plan's steps, when planned for these GPUs (eval_size)
        same = frozen is not None and frozen.get("devices") == str(ctx.devices())
        self.frozen: dict[str, Mapping[str, object]] = \
            {s["key"]: s for s in frozen["steps"]} if same else {}   # type: ignore[index,union-attr,misc]
        self.frozen_layouts: tuple[str, ...] = tuple(frozen["layouts"]) if same else ()   # type: ignore[index,arg-type]
        self.rules = ctx.rules
        self.reqs: dict[str, _Req] = {}
        self.issues: list[PlanIssue] = []
        self.terminal: dict[tuple[str, Phase], list[str]] = defaultdict(list)
        self.screen = ctx.pipeline.screen_n or ctx.rules.runner.screen_n
        self.full_n = ctx.rules.runner.full_n
        self.full = (ctx.pipeline.pass_ or ctx.rules.runner.pass_) == "full"
        self.layouts: dict[str, str] = {}

    def gpus_for(self, source: ModelSpec | None, receiver: ModelSpec, tokens: int, train: Work,
                 pair: PairConfig | None = None, *, tensor_parallel: bool = True, fixed: float = 0.0,
                 widest: bool = False) -> Layout:
        """The layout of a step holding ``source`` (None: ``receiver`` alone), ``fixed`` map bytes and ``receiver`` at
        ``tokens`` (``placement.tp_layout`` under the pipeline's ``tensor_parallel``, overridden by ``pair``'s;
        ``tensor_parallel`` False = ``"off"``: the controls; ``widest``: a big receiver's widest TP degree); each
        layout is listed once by ``--plan``, a misfit is an error (a 1-GPU layout stands in)."""
        degree = self._degree(pair, tensor_parallel)
        kind = "capture" if train == "capture" else "train" if train else "infer"
        what = (f"{source.name} -> " if source else "") + f"{receiver.name} {kind} @ {tokens}"
        if degree != "off":   # the default: today's --plan lines
            what += f" tensor_parallel {degree}"
        try:
            lay = self._layout(source, receiver, tokens, train, degree, fixed, widest)
        except (LayoutError, OSError, ValueError) as e:
            self.issue("error", what, str(e))
            return Layout(1, (0,) if source else (), (0,), 1.0, "unplaced")
        self.layouts.setdefault(what, f"{what}: {lay}")
        return lay

    def _degree(self, pair: PairConfig | None, tensor_parallel: bool) -> Degree:
        speed = self.ctx.pipeline.speed if pair is None else self.ctx.pipeline.speed.over(pair.speed)
        return speed.tensor_parallel if tensor_parallel else "off"

    def _layout(self, source: ModelSpec | None, receiver: ModelSpec, tokens: int, train: Work, degree: Degree,
                fixed: float, widest: bool = False) -> Layout:
        return tp_layout(source, receiver, self.ctx.devices(), tokens, train=train, degree=degree, fixed=fixed,
                         hf_config=lambda spec: self.ctx.cached(("hf_config", spec.name), lambda: _hf_config(spec)),
                         widest=widest)

    def pair_gpus(self, pair: PairConfig, method: MethodConfig | None, *, train: bool,
                  tensor_parallel: bool = True, step: Literal["stats", "fit"] | None = None,
                  stats: bool = True) -> Layout:
        """The layout of a pair step: ``step`` stats / fit of ``method`` (sized by ``placement.step_need``, as the
        step body loads it; ``stats`` = its stage-1 statistics come from a stats node; a big receiver takes the widest
        TP degree, so a lone fit uses the idle GPUs) or a control (``method`` None: :func:`stage_tokens`)."""
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        tokens: int
        work: Work
        if method is not None and step is not None:
            tokens, work = step_need(self.rules, method, src, tgt, step=step, stats=stats)
        else:
            tokens, work = stage_tokens(self.rules, method), train
        return self.gpus_for(src, tgt, tokens, work, pair, tensor_parallel=tensor_parallel, widest=step is not None)

    def model_gpus(self, model: ModelSpec, pair: PairConfig | None = None, *, tensor_parallel: bool = True,
                   tokens: int | None = None) -> Layout:
        """The layout of a one-model inference step (natives, answers, traces, control evals) of ``pair`` at ``tokens``
        (None: :func:`stage_tokens`, the answers / traces prompts + continuations)."""
        return self.gpus_for(None, model, stage_tokens(self.rules) if tokens is None else tokens, False, pair,
                             tensor_parallel=tensor_parallel)

    def eval_size(self, kind: StepKind, segs: list[str], spec: EvalSpec, arm: object, n: int, pair: PairConfig, *,
                  tensor_parallel: bool = True) -> tuple[int, Resources]:
        """(tokens, resources) of the eval node ``<kind>-<segs>``: with a frozen plan (``kvt step`` / ``kvt status``)
        its screen node's ``tokens`` arg and GPUs as ``kvt run`` sized them (args and resources are not in the digest,
        the configs behind them are: ``Planned.node`` refuses an edit since), so a step process does not load every
        eval's items, tokenizers and D29 walks for nodes it never runs (the body walks its own items); else
        :meth:`eval_tokens`."""
        s = self.frozen.get(str(StepKey(kind, "/".join([*segs, "screen"]))))
        if s is not None and "tokens" in s["args"]:   # type: ignore[operator]
            return int(s["args"]["tokens"]), _gpus_res(int(s["gpus"]), int(s.get("tp", 1)),   # type: ignore[index,call-overload]
                                                       bool(s.get("source_tp", False)))
        tokens, lay = self.eval_tokens(spec, arm, n, pair, tensor_parallel=tensor_parallel)
        return tokens, _gpu_res(lay)

    def eval_tokens(self, spec: EvalSpec, arm: object, n: int, pair: PairConfig, *,
                    tensor_parallel: bool = True) -> tuple[int, Layout]:
        """(tokens, layout) of an eval node (``kvt.evals.lengths``): the longest ``need`` (prompt + largest decode, in
        the decoding model's tokenizer and chat format) among the pair's ``n`` items (D29,
        ``kvt.pipeline.steps.pair_items_of``) within the arm's window, so a step is sized for what it runs, never for
        a fixed length. When that does not fit this pod, the largest length
        that does (items above it stay pending, a warning names how many); when the item lengths cannot be computed
        here (no data pin / tokenizer: CPU planning), :func:`stage_tokens` with a warning. The step reads the tokens
        from its args and runs only items within them (``EvalBody.wanted``)."""
        from kvt.evals.benches import bench
        from kvt.evals.lengths import LazyLengths, arm_window
        from kvt.pipeline.steps import eval_items_of, pair_items_of

        src = self.model(arm.source) if arm.source else None          # type: ignore[attr-defined]
        dec = self.model(arm.model)                                   # type: ignore[attr-defined]
        models = {m.name: m for m in (src, dec) if m is not None}
        window = arm_window(arm, models, self.rules)                  # type: ignore[arg-type]
        where = f"{pair.name}:{spec.id}:{arm.label}"                  # type: ignore[attr-defined]
        try:
            keep = set(pair_items_of(self.ctx, spec, pair.name, n)[0])
            items = [it for it in eval_items_of(self.ctx, spec, "eval") if it.id in keep]
            lens = self.ctx.cached(("lengths", spec.id, dec.name, arm.kind), lambda: LazyLengths(  # type: ignore[attr-defined]
                spec, eval_items_of(self.ctx, spec, "eval"), dec, self.ctx.tokenizer(dec.name),
                bench_version=bench(spec.bench).version, qonly=arm.kind == "qonly"))   # type: ignore[attr-defined]
            needs = [lens[it.id].need for it in items if lens[it.id].need <= window]
            want = max(needs, default=1)
        except (FileNotFoundError, OSError, ValueError, KeyError) as e:
            needs, want = [], min(window, stage_tokens(self.rules))
            self.issue("warning", where, f"item lengths unknown here ({type(e).__name__}): sized for {want} tokens "
                       "(the step runs only items within that)")
        fixed = map_gpu_bytes(pair, arm)
        tokens = self._fit_tokens(src, dec, want, pair, tensor_parallel=tensor_parallel, fixed=fixed)
        if tokens < want:
            over = sum(1 for x in needs if x > tokens)
            self.issue("warning", where, f"{over} item(s) need more than {tokens} tokens, the most this pod holds "
                       f"(window {window}): pending here, run on a bigger pod")
        return tokens, self.gpus_for(src, dec, tokens, False, pair, tensor_parallel=tensor_parallel, fixed=fixed)

    def _fit_tokens(self, src: ModelSpec | None, dec: ModelSpec, want: int, pair: PairConfig, *,
                    tensor_parallel: bool, fixed: float = 0.0) -> int:
        """``want``, or the largest token count below it whose inference layout fits this pod (bisection)."""
        degree = self._degree(pair, tensor_parallel)

        def fits(t: int) -> bool:
            try:
                self._layout(src, dec, t, False, degree, fixed)
                return True
            except (LayoutError, OSError, ValueError):
                return False

        if fits(want):
            return want
        lo, hi = 0, want
        while hi - lo > max(256, want // 256):
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if fits(mid) else (lo, mid)
        return max(lo, 1)

    def issue(self, level: Literal["error", "warning"], where: str, msg: str) -> None:
        i = PlanIssue(level, where, msg)
        if i not in self.issues:
            self.issues.append(i)

    def add(self, kind: StepKind, segs: Iterable[str], phase: Phase | None, *, out: str, args: Mapping[str, object],
            res: Resources, n: int | None = None, extent: Mapping[str, object] | None = None,
            deps: Iterable[str] = (), loads: Iterable[str] = ()) -> str:
        """Add (or merge into) the node ``<kind>-<segs joined by />``; returns its key string. ``loads`` = the models
        it loads locally (each adds a ``weights`` dependency)."""
        name = "/".join(segs)
        key = str(StepKey(kind, name))
        step_id(kind, *segs)                                  # validates the segments
        r = self.reqs.get(key)
        if r is None:
            r = self.reqs[key] = _Req(kind, name, out, phase, n, dict(extent or {}), dict(args), res)
        else:
            if n is not None:
                r.n = max(r.n or 0, n)
            if "pairs" in args:           # a node shared by pairs (a native): the union of their D29 item sets
                r.args["pairs"] = sorted({*r.args.get("pairs", ()), *args["pairs"]})   # type: ignore[misc]
            if "tokens" in args:          # sized for the longest item of any of them
                r.args["tokens"] = max(int(r.args.get("tokens", 0)), int(args["tokens"]))   # type: ignore[call-overload]
        r.deps.update(deps)
        for m in loads:
            r.deps.add(self.add("weights", (m,), None, out=h16(self.ctx.models[m].identity()), args={"model": m},
                                res=_cpu_res(2, 4.0, {"io_heavy": 1})))
        return key

    def model(self, name: str) -> ModelSpec:
        return self.ctx.models[name]

    def served(self, spec: EvalSpec, model: ModelSpec, where: str) -> None:
        """A local generation of ``spec`` on ``model`` (traces, eval-rows targets) gets its thinking mode."""
        from kvt.models.thinking import ThinkingUnsupported, resolve_thinking

        try:
            resolve_thinking(spec.thinking, model, BackendId(kind="hf"), None)
        except (ThinkingUnsupported, ValueError) as e:
            self.issue("error", where, str(e))

    # -- artifacts ----------------------------------------------------------------------------------------------------
    def traces(self, pair: PairConfig, eval_id: str, n_train: int, n_val: int | None, where: str) -> list[str]:
        """Traces nodes (task_train n_train [+ task_val n_val]) of ``eval_id`` on the receiver (validated by
        ``kvt.config.validate``: mode, bench, budget, n)."""
        spec = self.ctx.evals.evals.get(eval_id)
        if spec is None or spec.mode != "traces":
            return []
        recv = self.model(pair.receiver)
        self.served(spec, recv, where)
        arm = _local_arm(recv, BackendId(kind="hf"))
        return [self.add("traces", (recv.name, eval_id, items), "full", n=n,
                         out=self.result_out(spec, items, arm, recv),
                         args={"eval": eval_id, "model": recv.name, "items": items, "pair": pair.name},
                         res=_gpu_res(self.model_gpus(recv, pair)), loads=(recv.name,))
                for items, n in (("task_train", n_train), ("task_val", n_val)) if n is not None]

    def result_out(self, spec: EvalSpec, items: str, arm: Mapping[str, object], decoder: ModelSpec) -> str:
        """The logical result key; ``decoder`` = the generating model (its ``ModelSpec.sampling``)."""
        return h16({"format": "kvt-plan-result-v2", "eval": spec.id, "bench": spec.bench, "items": items,
                    "protocol": spec.protocol(), "arm": dict(arm),
                    "globals": self.rules.part(*result_globals(spec), sampling=decoder.sampling)})

    def fit_out(self, pair: PairConfig, entry: MapEntry) -> str:
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        return h16({"format": "kvt-plan-fit-v2", "method": plain(entry.method), "source": src.identity(),
                    "receiver": tgt.identity(), "train": [src.train_identity(), tgt.train_identity()],
                    "globals": self.rules.part(*run_globals(entry.method))})

    def control_out(self, pair: PairConfig, control: ControlConfig) -> str:
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        return h16({"format": "kvt-plan-control-v2", "control": plain(control), "model": src.identity(),
                    "train": src.train_identity(), "receiver": tgt.identity(),
                    "globals": self.rules.part("stage2", "traces", "sft")})

    def fit(self, pair: PairConfig, name: str) -> str:
        """The fit node of map ``name`` with its stats / answers / traces deps."""
        entry, where = pair.maps[name], f"{pair.name}:map:{name}"
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        m, deps, loads = entry.method, [], (src.name, tgt.name)
        s1 = self.capabilities(m, src, tgt, where)
        if s1 is not None and s1.stats == "moments":
            deps.append(self.stats(pair, self.moments_map(pair, name, s1.target_cov), s1.target_cov))
            self.check_moments_device(pair, m, src, tgt, where)
        s2 = m.stage2
        if isinstance(s2, KLDistillConfig) and isinstance(s2.data, SelfStudyData) and s2.cont.source == "stored":
            deps.append(self.answers(pair, s2.data, where))
        if s2 is not None and isinstance(s2.data, TraceData):
            deps += self.traces(pair, s2.data.traces_eval, s2.data.n_train, s2.data.n_heldout, where)
        return self.add("fit", (pair.name, name), None, out=self.fit_out(pair, entry),
                        args={"pair": pair.name, "map": name},
                        res=_gpu_res(self.pair_gpus(pair, m, train=True, step="fit",
                                                    stats=s1 is not None and s1.stats == "moments")),
                        deps=deps, loads=loads)

    def stats(self, pair: PairConfig, name: str, target_cov: bool) -> str:
        """The stats node map ``name`` reads its stage-1 moments from: one node per moments CONTENT (the fit's
        ``stats_key``, :func:`kvt.fit._fit_inputs`, is a function of the docs, the feature groups and target_cov), so
        every map sharing those moments shares the node (nu variants, stage-2-only variants) and no two maps capture
        the same moments concurrently. A map with ``stage1.token_features`` reads DIFFERENT moments (its groups gain the
        token block, ``kvt.maps.tokfeat.with_tokens``): ``token_features`` joins the node's identity, so it gets its own
        node shared by the maps with the same docs and kind, and never pulls in the plain moments of its docs (which it
        does not read). Without the knob the identity is the one every existing plan has (no new field)."""
        m, src, tgt = pair.maps[name].method, self.model(pair.source), self.model(pair.receiver)
        fields: dict[str, object] = {"format": "kvt-plan-stats-v2", "source": src.identity(),
                                     "receiver": tgt.identity(), "docs": plain(m.stage1.docs),
                                     "target_cov": target_cov, "globals": self.rules.part("docs")}
        tokens = str(getattr(m.stage1, "token_features", "none"))   # = kvt.fit.token_features (no heavy import here)
        if tokens != "none":
            fields["token_features"] = tokens
        band = str(getattr(m.stage1, "band", "relative"))   # = kvt.fit.band: other feature groups, other moments
        if band != "relative":
            fields["band"] = band
        out = h16(fields)
        return self.add("stats", (pair.name, out[:8]), None, out=out, args={"pair": pair.name, "map": name},
                        res=_gpu_res(self.pair_gpus(pair, m, train=True, step="stats")),
                        loads=(src.name, tgt.name))

    def moments_map(self, pair: PairConfig, name: str, target_cov: bool) -> str:
        """The map whose stats node map ``name`` reads: itself, or for a plain recipe (no ``token_features``) the first
        token-feature recipe of the pair with the same stage-1 docs and target covariances (kinds in
        ``kvt.maps.tokfeat.KINDS`` order, as the fit looks for their files, then by name), whose moments hold the plain
        ones as a sub-block (``kvt.fit.moments_files``): the plain stats pass is then never planned."""
        from kvt.maps.tokfeat import KINDS
        from kvt.methods.base import stage1_plugin

        def tokens(m: MethodConfig) -> str:
            return str(getattr(m.stage1, "token_features", "none"))

        m = pair.maps[name].method
        if tokens(m) != "none":
            return name
        order = list(KINDS)
        found = [k for k in pair.maps if tokens(pair.maps[k].method) in order]
        for other in sorted(found, key=lambda k: (order.index(tokens(pair.maps[k].method)), k)):
            o = pair.maps[other].method
            # band: = kvt.fit.band ("relative" for stage-1 kinds without the field: the fit's groups are then the
            # relative-band ones, the sub-block of a relative token map's moments)
            if o.stage1.docs != m.stage1.docs or (getattr(o.stage1, "band", "relative")
                                                  != getattr(m.stage1, "band", "relative")):
                continue
            try:
                p = stage1_plugin(o.stage1.kind)
            except ConfigError:   # reported by that map's own capabilities check
                continue
            if p.stats == "moments" and p.target_cov == target_cov:
                return other
        return name

    def check_moments_device(self, pair: PairConfig, method: MethodConfig, src: ModelSpec, tgt: ModelSpec,
                             where: str) -> None:
        """A stats step is sized for the capture alone (``placement.step_need``): its fp64 moment sums are NOT in that
        size. With ``speed.moments_device`` "cpu" they live on the host (TP: sharded over the ranks' hosts), which is
        what the size assumes. Otherwise ("auto": the 0.8-of-free-memory rule, which does not reserve the capture's
        own peak; or an explicit CUDA device) the sums may sit on the GPU next to the capture: a warning once the
        capture is longer than ``evals.context_cap`` (where the capture, not the training working set, sizes the
        step), naming the estimated sums (:func:`placement.moment_sums_bytes`)."""
        from kvt.models.placement import moment_sums_bytes

        speed = self.ctx.pipeline.speed.over(pair.speed)
        l1 = method.stage1.docs.context_len
        if speed.moments_device == "cpu" or l1 <= self.rules.evals.context_cap:
            return
        self.issue("warning", where, f"stats at {l1} tokens are sized for the capture only; its fp64 moment sums "
                   f"(~{moment_sums_bytes(src, tgt) / 1e9:.1f} GB, reldepth layout) are not counted and moments_device "
                   f"{speed.moments_device!r} may put them on the GPU beside the capture: set speed.moments_device = "
                   "\"cpu\"")

    def answers(self, pair: PairConfig, data: SelfStudyData, where: str) -> str:
        recv = self.model(pair.receiver)
        backend = self.ctx.backend(pair.backends.answers)
        api = backend.kind == "openrouter"
        out = h16({"format": "kvt-plan-answers-v2", "receiver": recv.identity(), "prompts": data.prompts,
                   "cap": data.answers_cap, "thinking_rule": recv.thinking, "backend": backend.identity(),
                   "globals": self.rules.part("sampling", "reask", sampling=recv.sampling)})
        tokens = answers_tokens(self.rules, data)
        return self.add("answers", (recv.name, data.prompts, f"cap{data.answers_cap}", backend.spec_str()), None,
                        out=out, n=data.n_heldout + data.n_train,
                        args={"pair": pair.name, "receiver": recv.name, "prompts": data.prompts,
                              "cap": data.answers_cap, "backend": backend.spec_str(),
                              **({"tokens": tokens} if tokens != stage_tokens(self.rules) else {})},
                        res=_api_res(backend) if api else _gpu_res(self.model_gpus(recv, pair, tokens=tokens)),
                        loads=() if api else (recv.name,))

    def capabilities(self, m: MethodConfig, src: ModelSpec, tgt: ModelSpec, where: str) -> type[Stage1] | None:
        """The stage-1 plugin of ``m`` (None when unknown) after the adapters' capability check."""
        from kvt.methods.base import check_capabilities, stage1_plugin
        from kvt.models.base import CapabilityError
        from kvt.models.registry import adapter_class

        try:
            check_capabilities(m, adapter_class(src.adapter), adapter_class(tgt.adapter))
            return stage1_plugin(m.stage1.kind)
        except (CapabilityError, NotImplementedError, ConfigError, KeyError) as e:
            self.issue("error", where, f"capabilities: {e}")
            return None

    def control(self, pair: PairConfig, name: str) -> str:
        c, where = pair.controls[name].control, f"{pair.name}:control:{name}"
        if isinstance(c, LoraKLControl):
            deps = self.traces(pair, c.data.traces_eval, c.data.n_train, c.data.n_heldout, where)
        else:
            deps = self.sft_targets(pair, c, where)
        return self.add("control", (pair.name, name), None, out=self.control_out(pair, c),
                        args={"pair": pair.name, "control": name},
                        res=_gpu_res(self.pair_gpus(pair, None, train=True, tensor_parallel=False)), deps=deps,
                        loads=(pair.source, pair.receiver))

    def sft_targets(self, pair: PairConfig, c: SftControl, where: str) -> list[str]:
        """The generated targets of an SFT control (validated by ``kvt.config.validate``): traces or native
        eval rows of the receiver on the task-train items; gold targets need none."""
        if c.target == "gold" or c.target_eval is None:
            return []
        if c.target == "traces":
            return self.traces(pair, c.target_eval, c.n_train, None, where)
        spec = self.ctx.evals.evals.get(c.target_eval)
        if spec is None or spec.mode != "generate":
            return []
        recv = self.model(pair.receiver)
        self.served(spec, recv, where)
        hf = BackendId(kind="hf")
        return [self.add("native", (recv.name, "hf", "native", spec.id, "task_train", "full"), "full", n=c.n_train,
                         out=self.result_out(spec, "task_train", _local_arm(recv, hf), recv),
                         args={"eval": spec.id, "model": recv.name, "arm": "native", "backend": "hf",
                               "items": "task_train", "pair": pair.name}, res=_gpu_res(self.model_gpus(recv, pair)),
                         loads=(recv.name,))]

    # -- jobs ---------------------------------------------------------------------------------------------------------
    def job(self, job_index: int) -> None:
        job = self.ctx.pipeline.jobs[job_index]
        where = f"jobs[{job_index}]:{job.pair}"
        pair = self.ctx.pairs.get(job.pair)
        if pair is None:
            return                                            # reported by check_pipeline
        fits = {m: self.fit(pair, m) for m in job.maps if m in pair.maps}
        ctrls = {c: self.control(pair, c) for c in job.controls if c in pair.controls}
        try:
            ids = job.eval_ids(self.ctx.evals)
        except ConfigError:
            return                                            # reported by check_pipeline
        for eval_id in ids:
            spec = self.ctx.evals.evals[eval_id]
            self.eval_arms(pair, job, spec, job.n_for(spec, self.full_n), fits, ctrls, where)

    def eval_arms(self, pair: PairConfig, job: JobConfig, spec: EvalSpec, n: int, fits: Mapping[str, str],
                  ctrls: Mapping[str, str], where: str) -> None:
        from kvt.evals.arms import ArtifactRef, resolve_arms

        where = f"{where}:{spec.id}"
        planned = ArtifactRef(key="planned", digest="planned")
        try:
            arms = resolve_arms(pair, job, spec, maps={m: planned for m in pair.maps},
                                controls={c: planned for c in pair.controls}, endpoints=self.ctx.endpoints,
                                evals=self.ctx.evals)
        except (ValueError, KeyError, ConfigError) as e:
            self.issue("error", where, f"arms: {e}")
            return
        screen_n = min(self.screen, n)          # D29: the first screen_n of the pair's n answered items
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        for arm in arms:
            deps: list[str] = []
            if arm.kind in ("native", "qonly"):
                kind: StepKind = "native"
                dec = self.model(arm.model)
                segs = [dec.name, arm.backend.spec_str(), arm.kind, spec.id, "eval"]
                out = self.result_out(spec, "eval", {"kind": arm.kind, "model": dec.identity(),
                                                     "backend": arm.backend.identity()}, dec)
                args = {"eval": spec.id, "model": dec.name, "arm": arm.kind, "backend": arm.backend.spec_str(),
                        "items": "eval", "pair": pair.name, "pairs": [pair.name]}
                api = arm.backend.kind == "openrouter"
                if api:
                    res, loads = _api_res(arm.backend), ()
                else:
                    args["tokens"], res = self.eval_size(kind, segs, spec, arm, n, pair)
                    loads = (dec.name,)
            else:
                kind = "eval"
                name = arm.entry
                segs = [pair.name, arm.label, spec.id]
                args = {"eval": spec.id, "pair": pair.name, "arm": arm.label, "items": "eval"}
                if arm.kind == "mapped":
                    out = self.result_out(spec, "eval", {"kind": "mapped", "map": self.fit_out(pair, pair.maps[name]),
                                                         "map_dtype": spec.map_dtype, "native_head": True}, tgt)
                    args["tokens"], res = self.eval_size(kind, segs, spec, arm, n, pair)
                    loads = (src.name, tgt.name)
                    deps = [fits[name]]
                else:
                    out = self.result_out(spec, "eval", {"kind": "control",
                                                         "ckpt": self.control_out(pair, pair.controls[name].control)},
                                          src)
                    args["tokens"], res = self.eval_size(kind, segs, spec, arm, n, pair, tensor_parallel=False)
                    loads = (src.name,)
                    deps = [ctrls[name]]   # controls (fit and eval: LoRA on whole weights) are not tensor parallel
            screen = self.add(kind, (*segs, "screen"), "screen", n=screen_n, out=out, args=args, res=res,
                              deps=deps, loads=loads)
            scored = self.score(pair, spec, kind, segs, out, args, "screen", screen, screen_n, [])
            prev, deps = ([scored] if scored != screen else []), [screen]
            if self.full:
                ev_full = self.add(kind, (*segs, "full"), "full", n=n, out=out, args=args, res=res,
                                   deps=[*deps, *prev], loads=loads)
                self.score(pair, spec, kind, segs, out, args, "full", ev_full, n, prev)

    def score(self, pair: PairConfig, spec: EvalSpec, kind: str, segs: list[str], out: str,
              eval_args: Mapping[str, object], phase: Phase, ev: str, n: int, prev: list[str]) -> str:
        """The score node of one phase's eval node ``ev`` (after ``prev``: the screen score), or ``ev`` itself for an
        eval scored in its run; either is that phase's terminal node for the plots."""
        last = ev
        if spec.scorer is not None:
            from kvt.scoring.base import SCORERS, score_file_name

            info = SCORERS[spec.scorer]
            tokens = {} if info.endpoint is None else {f"openrouter:{info.endpoint}": 1}
            env = [self.add("scorer_env", (info.name,), None, out=score_file_name(info.name),
                            extent={"scorer": info.name}, args={"scorer": info.name}, res=_cpu_res(4, 8.0))] \
                if info.harness else []
            res = _cpu_res(8, 16.0, tokens) if info.harness else _cpu_res(2, 4.0, tokens)
            last = self.add("score", (info.name, kind, *segs, phase), phase, n=n, out=out,
                            args={**eval_args, "scorer": info.name}, res=res, extent={"scorer": info.name},
                            deps=[ev, *prev, *env])
        self.terminal[(pair.name, phase)].append(last)
        return last

    def fingerprints(self, pair: PairConfig) -> dict[str, str] | None:
        """Tokenizer fingerprints of source and receiver for ``check_pair`` (#20): None when both pin the same
        tokenizer (nothing to compare) or a pinned tokenizer is not cached (a warning; ``kvt weights`` fetches it)."""
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        if (src.tokenizer_id, src.tokenizer_revision) == (tgt.tokenizer_id, tgt.tokenizer_revision):
            return None
        try:
            return {m.name: self.ctx.cached(("fingerprint", m.name), lambda m=m: tokenizer_fingerprint(m))
                    for m in (src, tgt)}
        except Exception as e:  # noqa: BLE001 - not cached (or no hot root): reported, never fatal at plan time
            self.issue("warning", pair.name, f"tokenizer sharing unchecked ({type(e).__name__}); kvt weights "
                       "fetches the pinned tokenizers")
            return None

    def data_tokenizers(self, pair: PairConfig, check: Callable[..., list[str]]) -> list[str]:
        """``check_data_tokenizers`` of ``pair`` over its jobs' evals (decision 4): the problems; a pinned tokenizer
        that is not cached leaves the check undone (a warning; the runtime checks in ``kvt.data.sources`` /
        ``kvt.fit`` still refuse a mismatched pin)."""
        ids: list[str] = []
        for j in self.ctx.pipeline.jobs:
            if j.pair == pair.name:
                try:
                    ids += j.eval_ids(self.ctx.evals)
                except ConfigError:
                    pass                                                  # check_job reports it
        try:
            return check(pair, eval_ids=ids, models=self.ctx.models, prompts=self.ctx.prompts, evals=self.ctx.evals,
                         rules=self.rules, fingerprint=lambda m: self.ctx.cached(("fingerprint", m.name),
                                                                                 lambda: tokenizer_fingerprint(m)),
                         root=configs_root(self.ctx.path))
        except ConfigError as e:
            return [str(e)]
        except Exception as e:  # noqa: BLE001 - a tokenizer not cached (or no hot root): reported, never fatal here
            self.issue("warning", pair.name, f"data tokenizers unchecked ({type(e).__name__}: {e}); kvt weights "
                       "fetches the pinned tokenizers")
            return []

    # -- plots and finish ---------------------------------------------------------------------------------------------
    def plots(self) -> None:
        for cfg in self.ctx.pipeline.plots:
            phases: list[Phase] = ["screen", "full"] if self.full else ["screen"]
            out = h16({"format": "kvt-plot-v1", "plot": plain(cfg), "stats": plain(self.rules.plot)})
            for phase in phases:
                deps = [d for p in cfg.pairs for d in self.terminal.get((p, phase), [])]
                # the identity of what it is drawn over: each terminal step and its output key (a re-keyed eval, e.g.
                # a new bench version, redraws the plot; kvt.pipeline.steps.PlotBody.done)
                inputs = h16(sorted([d, self.reqs[d].out] for d in deps))
                self.add("plot", (cfg.name, phase), phase, out=out, extent={"plot": cfg.name, "phase": phase},
                         args={"plot": cfg.name, "inputs": inputs}, res=_cpu_res(2, 4.0), deps=deps)

    def n_shards(self, r: _Req) -> int:
        if r.kind not in ("eval", "native", "traces") or r.phase != "full" or r.res.gpus == 0 or r.n is None:
            return 1
        return max(1, min(self.ctx.devices().count // r.res.gpus, r.n // self.screen))

    def finish(self) -> Dag:
        """Shard the local full n-kind nodes, fill each node's extent and build the :class:`Dag`."""
        expand: dict[str, list[str]] = {}
        reqs: dict[str, _Req] = {}
        for key, r in self.reqs.items():
            s = self.n_shards(r)
            shards = [replace(r, name=f"{r.name}/shard{i}of{s}", args={**r.args, "shard": [i, s]}) for i in range(s)] \
                if s > 1 else [r]
            expand[key] = [str(StepKey(r.kind, x.name)) for x in shards]
            for x, k in zip(shards, expand[key], strict=True):
                reqs[k] = x
        steps: dict[StepKey, Node] = {}
        g = self.ctx.devices().count
        for key, r in reqs.items():
            ext = {**r.extent, **_extent(r)}
            if r.kind in _N_KINDS or r.kind == "score":
                r.args["rows" if r.kind == "answers" else "n"] = r.n
            label = _label(r)
            if r.res.gpus > g == 0:
                self.issue("error", "gpus", "no CUDA devices on this host and gpus = \"auto\": plan on the pod, or "
                           "for another pod with kvt run --plan --gpus <n>x<GB>")
            elif r.res.gpus > g:
                self.issue("error", label, f"needs {r.res.gpus} GPUs, the pipeline has {g}")
            k = StepKey.parse(key)
            deps = sorted({StepKey.parse(d) for dep in r.deps for d in expand[dep]} - {k})
            steps[k] = Node(key=k, deps=tuple(deps), phase=r.phase, res=r.res, label=label, ctx=self.ctx,
                            spec=StepSpec(kind=r.kind, phase=r.phase, out=r.out, extent=FrozenMap(ext),
                                          args=FrozenMap(r.args)))
        return Dag(steps=steps, issues=list(self.issues), pipeline=self.ctx.pipeline.name,
                   devices=str(self.ctx.devices()), layouts=self.frozen_layouts or tuple(self.layouts.values()),
                   eval_order=tuple(dict.fromkeys(str(r.args["eval"]) for r in reqs.values() if "eval" in r.args)))


def _extent(r: _Req) -> dict[str, object]:
    if r.kind == "answers":
        return {"rows": r.n}
    if r.kind in _N_KINDS:
        return {"n": r.n, "phase": r.phase, "shard": r.args.get("shard")}
    if r.kind == "score":
        return {"n": r.n}
    return {}


def _label(r: _Req) -> str:
    a = r.args
    shard = f" shard {a['shard'][0]}/{a['shard'][1]}" if a.get("shard") else ""   # type: ignore[index]
    if r.kind in ("eval", "native"):
        who = f"{a['arm']}:{a['model']}@{a['backend']}" if r.kind == "native" else a["arm"]
        extra = "" if a.get("items") == "eval" else f" {a['items']}"
        return f"{r.kind} {who} {a['eval']}{extra} {r.phase} n={r.n}{shard}"
    if r.kind == "traces":
        return f"traces {a['model']} {a['eval']} {a['items']} n={r.n}{shard}"
    if r.kind == "score":
        return f"score {a['scorer']} {a['arm']} {a['eval']} {r.phase} n={r.n}"
    if r.kind == "answers":
        return f"answers {a['receiver']} {a['prompts']} cap={a['cap']} rows={r.n} {a['backend']}"
    return f"{r.kind} {r.name.replace('/', ' ')}"


def _problems(e: ConfigError) -> list[str]:
    """The listed problems of a ``kvt.config.validate`` error (one per line ``  - ...``)."""
    lines = [x[4:] for x in str(e).splitlines() if x.startswith("  - ")]
    return lines or [str(e)]


# ------------------------------------------------------------------------------------------------- entry points
TOKFP_FORMAT = "kvt-tokfp-v1"
TOKFP_CODE = ("kvt.models.registry",)
"""The module that computes a tokenizer fingerprint (the hot memo keys its source)."""


def tokenizer_fingerprint(spec: ModelSpec) -> str:
    """``registry.tokenizer_fingerprint`` of the locally cached pinned tokenizer of ``spec``. A commit-pinned
    revision (40 hex) never changes, so its fingerprint is kept in ``_hot/tokcache/fingerprint-<key>.json`` (key = id,
    revision and the fingerprint code): ``kvt run`` then loads no tokenizer for its checks (about 2.7 s each)."""
    import json
    import re

    from kvt import paths
    from kvt.fit import _code_digest
    from kvt.models import registry
    from kvt.store import atomic

    path = None
    if re.fullmatch(r"[0-9a-f]{40}", spec.tokenizer_revision or ""):
        key = h16({"format": TOKFP_FORMAT, "id": spec.tokenizer_id, "revision": spec.tokenizer_revision,
                   "code": _code_digest(*TOKFP_CODE)})
        try:
            path = paths.tokcache_dir() / f"fingerprint-{key}.json"
        except paths.RootNotSet:
            path = None
        if path is not None and path.exists():
            return str(json.loads(path.read_text())["fingerprint"])
    fp = registry.tokenizer_fingerprint(registry.load_tokenizer(spec, local_files_only=True))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json_atomic(path, {"format": TOKFP_FORMAT, "tokenizer": spec.tokenizer_id,
                                        "revision": spec.tokenizer_revision, "fingerprint": fp})
    return fp


def plan(ctx: PlanContext) -> Dag:
    """Build the DAG and run every plan check (``dag.issues``; :meth:`Dag.errors` stop ``kvt run``)."""
    from kvt.config.validate import check_data_tokenizers, check_pair, check_pipeline

    b = _Builder(ctx)
    problems = []
    try:
        check_pipeline(ctx.pipeline, pairs=ctx.pairs, models=ctx.models, evals=ctx.evals, endpoints=ctx.endpoints,
                       prompts=ctx.prompts, rules=ctx.rules)
    except ConfigError as e:
        problems += [("pipeline", m) for m in _problems(e)]
    for name in dict.fromkeys(j.pair for j in ctx.pipeline.jobs):
        if name not in ctx.pairs:
            continue
        p = ctx.pairs[name]
        try:
            check_pair(p, models=ctx.models, endpoints=ctx.endpoints, fingerprints=b.fingerprints(p))
        except ConfigError as e:
            problems += [(name, m) for m in _problems(e)]
        problems += [(name, m) for m in b.data_tokenizers(p, check_data_tokenizers)]
    for where, msg in problems:
        b.issue("error", where, msg)
    return _build(b)


def nodes(ctx: PlanContext, frozen: Mapping[str, object] | None = None) -> Dag:
    """The DAG without :func:`plan`'s cross-file config checks, for ``kvt step`` and ``kvt status``: ``kvt run``
    checked the same configs and the frozen plan's digests refuse an edit since; the checks load and fingerprint every
    pinned tokenizer (seconds per model, in every step process). With the ``frozen`` plan (``runs/<p>/plan.json``,
    planned for these GPUs) the eval nodes' sizes and the layout lines are the frozen ones (:meth:`_Builder.eval_size`:
    no per-eval item / tokenizer / D29 loads for nodes this process never runs)."""
    return _build(_Builder(ctx, frozen))


def _build(b: _Builder) -> Dag:
    for i in range(len(b.ctx.pipeline.jobs)):
        b.job(i)
    b.plots()
    return b.finish()


def plan_lines(dag: Dag, *, done: Mapping[StepKey, str] | None = None) -> list[str]:
    """Human plan listing: one line per step (dependency order) with GPUs, deps and done state, then the step count
    per (kind, phase, GPUs), the paid OpenRouter steps (answers / natives on an ``openrouter:`` backend, judge scores)
    with their rows, and the issues."""
    lines = [f"pipeline {dag.pipeline}: {len(dag.steps)} steps on {dag.devices}", "layouts (kvt.models.placement):"]
    lines += [f"  {x}" for x in dag.layouts]
    for k in dag.topo():
        n = dag.steps[k]
        state = "" if done is None else f" [{done.get(k, '?')}]"
        lines.append(f"  {k}  {n.label}  gpus={n.res.gpus}{state}"
                     + (f"  after {', '.join(str(d) for d in n.deps)}" if n.deps else ""))
    kinds = Counter((k.kind, n.phase or "-", n.res.gpus) for k, n in dag.steps.items())
    lines.append("steps per kind:")
    lines += [f"  {kind:10s} {phase:6s} gpus={g}  x{c}" for (kind, phase, g), c in sorted(kinds.items())]
    paid = [n for n in dag.steps.values() if any(t.startswith("openrouter:") for t in n.res.tokens)]
    rows = sum(int(n.spec.extent.get("n") or n.spec.extent.get("rows") or 0) for n in paid)   # type: ignore[call-overload]
    lines.append(f"paid OpenRouter steps: {len(paid)} ({rows} rows)")
    lines += [f"  {n.label}" for n in paid]
    lines += [str(i) for i in dag.issues]
    return lines
