"""The pipeline DAG: built on CPU from a ``PipelineConfig`` and the configs it names; ``kvt run --plan`` checks it.

Nodes: weights, scorer_env, answers / traces / stats -> fit(map) or control(c) -> eval(arm, e, screen) -> eval(full);
native(model, e, phase); score after its eval; plot(phase) after every terminal step; export(arm, e, phase) before a
vLLM-decoded eval that decodes exported prefixes. A full eval depends on its screen and the screen score;
``pass = "screen"`` stops there. Local full eval / native / traces nodes are split into shards.
Step ids are logical (``StepKey(kind, name)``, fixed by configs alone; one node per id); ``out`` / ``digest`` record
what a node computes, so :func:`plan_diff` shows edits. Bodies come from ``kvt.pipeline.steps.STEP_KINDS``. Plan
errors (``kvt.config.validate``, capabilities, GPU fit) stop ``kvt run``."""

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
    MapEntry,
    MethodConfig,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
    PromptSetConfig,
    SelfStudyData,
    TraceData,
    VllmServer,
)
from kvt.models.placement import (
    GB,
    Degree,
    Gpus,
    Layout,
    LayoutError,
    TwoPhase,
    Work,
    answers_tokens,
    map_gpu_bytes,
    pair_step_layout,
    stage_tokens,
    step_need,
    tp_layout,
)
from kvt.pipeline.base import Phase, Resources, StepContext, StepKey, StepKind
from kvt.pipeline.steps import STEP_KINDS, StepBody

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
    ("score", "full"): 0.2, ("plot", "screen"): 0.02, ("plot", "full"): 0.02, ("export", "screen"): 0.3,
    ("export", "full"): 1.5, ("capture", None): 1.0,
}
"""Rough relative cost per (kind, phase), only for critical-path ordering (no timings are measured)."""
TIER: dict[tuple[str, str | None], int] = {
    ("weights", None): 0, ("scorer_env", None): 0, ("answers", None): 0, ("traces", "full"): 0, ("stats", None): 0,
    ("fit", None): 0, ("control", None): 0, ("native", "screen"): 1, ("eval", "screen"): 2, ("score", "screen"): 3,
    ("native", "full"): 4, ("eval", "full"): 4, ("score", "full"): 5, ("plot", "screen"): 6, ("plot", "full"): 6,
    ("export", "screen"): 1, ("export", "full"): 1, ("capture", None): 0,
}
_N_KINDS = frozenset({"eval", "native", "traces", "answers", "export"})
"""Kinds merged by id with the largest n (answers: rows)."""
UNKNOWN_LENGTHS = "item lengths unknown here"
"""Prefix of the plan warning of an eval node sized without its item lengths."""


# -- context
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
    gpus: Gpus | None = None   # None = Gpus.detect(pipeline.gpus) on first use
    servers: dict[str, VllmServer] | None = None   # None = the repo's configs/vllm.toml
    memo: dict[object, object] = field(default_factory=dict, init=False, repr=False, compare=False)

    def devices(self) -> Gpus:
        """The GPUs this plan places steps on: ``gpus`` when given, else this host's visible devices."""
        if self.gpus is None:
            self.gpus = Gpus.detect(self.pipeline.gpus if self.pipeline is not None else "auto")
        return self.gpus

    def backend(self, spec: str) -> BackendId:
        return BackendId.parse(spec, self.endpoints, self.servers)

    def cached(self, key: object, make: Callable[[], T]) -> T:
        """``make()`` once per context and ``key`` (for what configs and immutable data pins decide)."""
        if key not in self.memo:
            self.memo[key] = make()
        return self.memo[key]   # type: ignore[return-value]

    def tokenizer(self, model: str) -> PreTrainedTokenizerBase:
        """The pinned tokenizer of ``model`` (loaded once)."""
        from kvt.models.registry import load_tokenizer

        return self.cached(("tokenizer", model), lambda: load_tokenizer(self.models[model]))

    def prompt_set(self, name: str) -> PromptSet:
        """The pinned prompt set ``name`` (read and assembled once)."""
        from kvt.data.prompts import prompt_set_of

        return self.cached(("prompts", name), lambda: prompt_set_of(self.prompts[name]))


def configs_root(path: Path | None) -> Path | None:
    """The directory holding a pipeline file's ``pipelines/`` dir; None = the repo's ``configs/``."""
    p = None if path is None else Path(path).resolve()
    return p.parent.parent if p is not None and p.parent.name == "pipelines" else None


def load_context(path: Path, *, root: Path | None = None, gpus: Gpus | None = None) -> PlanContext:
    """Load a pipeline TOML and every config its DAG needs; ``gpus`` plans for these GPUs instead of this host's."""
    root = configs_root(path) if root is None else root
    pipe = load.load_pipeline(Path(path))
    pairs = load.load_pipeline_pairs(pipe, root=root)
    return PlanContext(pipeline=pipe, path=Path(path).resolve(), pairs=pairs, models=load.load_models(root=root),
                       evals=load.load_evals(root=root), endpoints=load.load_endpoints(root=root),
                       prompts=load.load_prompt_sets(root=root), rules=load.load_globals(root=root), gpus=gpus,
                       servers=load.load_vllm_servers(root=root))


# -- nodes
@dataclass(frozen=True)
class StepSpec:
    """What a node is, as plain data: kind, phase, logical output key, step-key extent and body arguments."""

    kind: StepKind
    phase: Phase | None
    out: str
    extent: Mapping[str, object]
    args: Mapping[str, object]


@dataclass(eq=False)
class Node:
    """One DAG node; implements ``kvt.pipeline.base.Step`` by delegating to its body."""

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
        """``<kind>/<name>``: the log directory."""
        return step_id(self.key.kind, *self.key.name.split("/"))

    @property
    def digest(self) -> str:
        return step_key(self.key.kind, self.spec.out, self.spec.extent)

    def resources(self) -> Resources:
        return self.res

    def body(self) -> StepBody:
        if self._body is None:
            if self.ctx is None:
                raise RuntimeError(f"{self.key}: node has no PlanContext")
            self._body = STEP_KINDS[self.key.kind].body(self, self.ctx)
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
    eval_order: tuple[str, ...] = ()                   # eval ids in the pipeline's eval order, for scheduling
    rank: dict[StepKey, int] = field(default_factory=dict)   # several pipelines: index of the first that has the step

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
        """The logical durable outputs of this plan (``<kind>:<out>``), checked against other pipelines' claims."""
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
        """``keys`` in scheduling order: earlier pipeline first (``kvt up a b``), then non-eval steps, evals by phase
        (screen before full), pipeline eval order, mapped arms before natives; then critical path, kind tier, key."""
        pri = self.priorities()
        rank = {e: i for i, e in enumerate(self.eval_order)}

        def key(k: StepKey) -> tuple[object, ...]:
            n = self.steps[k]
            e = n.spec.args.get("eval")
            # mapped arms before the natives of the same eval
            first = (0, -1, 0) if e is None else (int(n.phase == "full"), rank.get(e, len(rank)),
                                                  int(k.kind == "native"))
            return (self.rank.get(k, 0), *first, -pri[k], TIER.get((k.kind, n.phase), 9), str(k))

        return sorted(keys, key=key)

    def errors(self) -> list[PlanIssue]:
        return [i for i in self.issues if i.level == "error"]

    def unsized(self) -> bool:
        """Whether an eval node was sized without its item lengths."""
        return any(i.msg.startswith(UNKNOWN_LENGTHS) for i in self.issues)

    def to_json(self) -> dict[str, object]:
        """The plan as JSON: the frozen ``runs/<p>/plan.json``."""
        return {"format": PLAN_FORMAT, "pipeline": self.pipeline, "devices": self.devices,
                "layouts": list(self.layouts),
                "steps": [{"key": str(k), "kind": k.kind, "phase": n.phase, "label": n.label, "out": n.spec.out,
                           "digest": n.digest, "extent": plain(n.spec.extent), "args": plain(n.spec.args),
                           "deps": [str(d) for d in n.deps], "gpus": n.res.gpus, "tokens": dict(n.res.tokens),
                           **({"tp": n.res.tp} if n.res.tp > 1 else {}),
                           **({"source_tp": True} if n.res.source_tp else {}),
                           **({"two_phase": True} if n.res.two_phase else {})}
                          for k, n in self.steps.items()]}

    def sha(self) -> str:
        return h16(self.to_json()["steps"])


def plan_diff(frozen: Mapping[str, object], dag: Dag) -> list[str]:
    """Lines ``+ key`` (new), ``- key`` (gone), ``~ key`` (same id, other digest) of ``dag`` vs a frozen plan; export
    steps (pod-local prefix files, a serving choice) are left out."""
    old = {s["key"]: s["digest"] for s in frozen.get("steps", [])   # type: ignore[union-attr]
           if not str(s["key"]).startswith("export-")}
    new = {str(k): n.digest for k, n in dag.steps.items() if k.kind != "export"}
    return ([f"+ {k}" for k in new if k not in old] + [f"- {k}" for k in old if k not in new]
            + [f"~ {k}" for k in new if k in old and old[k] != new[k]])


# -- builder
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
    """A GPU step's resources on ``lay`` (with its TP rank processes when ``lay.tp`` > 1; ``layouts`` when moldable)."""
    layouts = tuple(_gpu_res(a) for a in (*lay.alts, replace(lay, alts=()))) if lay.alts else ()
    return _gpus_res(lay.gpus, lay.tp, lay.tp > 1 and lay.source_tp, layouts, lay.two_phase)


def _gpus_res(gpus: int, tp: int, source_tp: bool, layouts: tuple[Resources, ...] = (),
             two_phase: bool = False) -> Resources:
    return Resources(gpus=gpus, cpu_threads=8 * gpus, host_ram_gb=float(32 * gpus), tp=tp, source_tp=source_tp,
                     two_phase=two_phase,
                     layouts=layouts)


def _hf_config(spec: ModelSpec):  # noqa: ANN202 - a transformers PretrainedConfig
    from kvt.models.registry import hf_config

    return hf_config(spec)


def _served_res(lay: Layout | None) -> Resources:
    """A vLLM-decoded eval node's resources: its layout beside the server, or (None: exported prefixes) no GPU."""
    return _cpu_res(2, 4.0) if lay is None else _gpu_res(lay)


def _cpu_res(threads: int, ram: float, tokens: Mapping[str, int] | None = None) -> Resources:
    return Resources(gpus=0, cpu_threads=threads, host_ram_gb=ram, tokens=dict(tokens or {}))


def _api_res(backend: BackendId) -> Resources:
    return _cpu_res(2, 4.0, {f"openrouter:{backend.endpoint.name}": 1})   # type: ignore[union-attr]


def _local_arm(model: ModelSpec, backend: BackendId) -> dict[str, object]:
    return {"kind": "native", "model": model.identity(), "backend": backend.identity()}


class _Builder:
    def __init__(self, ctx: PlanContext, frozen: Mapping[str, object] | None = None) -> None:
        self.ctx = ctx
        # kvt step / kvt status: the frozen plan's steps, when planned for these GPUs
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
                 widest: bool = False, two_phase: TwoPhase = False) -> Layout:
        """The layout of a step holding ``source``, ``fixed`` map bytes and ``receiver`` at ``tokens`` (``two_phase``:
        :func:`~kvt.models.placement.pair_step_layout`); a misfit is a plan error (a 1-GPU layout stands in)."""
        degree = self._degree(pair, tensor_parallel)
        if isinstance(degree, int) and not widest:   # an int pins the fit degree; other steps stay auto
            degree = "auto"
        kind = "capture" if train == "capture" else "train" if train else "infer"
        what = (f"{source.name} -> " if source else "") + f"{receiver.name} {kind} @ {tokens}"
        if degree != "off":   # default: the --plan lines
            what += f" tensor_parallel {degree}"
        try:
            if source is not None and two_phase is not False:
                lay = pair_step_layout(source, receiver, self.ctx.devices(), tokens, train=train, degree=degree,
                                       fixed=fixed, hf_config=self._hf_config, widest=widest, two_phase=two_phase)
            else:
                lay = self._layout(source, receiver, tokens, train, degree, fixed, widest)
        except (LayoutError, OSError, ValueError) as e:
            self.issue("error", what, str(e))
            return Layout(1, (0,) if source else (), (0,), 1.0, "unplaced")
        self.layouts.setdefault(what, f"{what}: {lay}")
        if lay.two_phase:
            self.issue("warning", what, f"two-phase: the step runs its models one at a time, slots via pod-local "
                       f"scratch ({lay.note})")
        return lay

    def _hf_config(self, spec: ModelSpec):  # noqa: ANN202 - a transformers PretrainedConfig
        return self.ctx.cached(("hf_config", spec.name), lambda: _hf_config(spec))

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
        """The layout of a pair stats / fit step of ``method``, or of a control (``method`` None)."""
        src, tgt = self.model(pair.source), self.model(pair.receiver)
        tokens: int
        work: Work
        if method is not None and step is not None:
            tokens, work = step_need(self.rules, method, src, tgt, step=step, stats=stats)
        else:
            tokens, work = stage_tokens(self.rules, method), train
        two = "auto" if step is None else self.ctx.pipeline.speed.over(pair.speed).two_phase
        if method is not None and step is not None and _train_rows(method) == "vllm":
            if two is False:
                self.issue("error", pair.name, "train_rows 'vllm' replaces the two-phase steps' model phases; "
                           "speed.two_phase is false")
            two = True
        return self.gpus_for(src, tgt, tokens, work, pair, tensor_parallel=tensor_parallel, widest=step == "fit",
                             two_phase=two if step is not None else False)

    def model_gpus(self, model: ModelSpec, pair: PairConfig | None = None, *, tensor_parallel: bool = True,
                   tokens: int | None = None) -> Layout:
        """The layout of a one-model inference step of ``pair`` at ``tokens`` (None: :func:`stage_tokens`)."""
        return self.gpus_for(None, model, stage_tokens(self.rules) if tokens is None else tokens, False, pair,
                             tensor_parallel=tensor_parallel)

    def eval_size(self, kind: StepKind, segs: list[str], spec: EvalSpec, arm: object, n: int, pair: PairConfig, *,
                  tensor_parallel: bool = True) -> tuple[int, Resources]:
        """(tokens, resources) of an eval node: from the frozen plan when there is one (no item loads), else
        :meth:`eval_tokens`."""
        s = self.frozen.get(str(StepKey(kind, "/".join([*segs, "screen"]))))
        if s is not None and "tokens" in s["args"]:   # type: ignore[operator]
            tokens = int(s["args"]["tokens"])   # type: ignore[index,call-overload]
            if arm.backend.kind == "vllm":   # type: ignore[attr-defined]
                return tokens, _served_res(self.served_layout(arm, pair, tokens))
            return tokens, _gpus_res(int(s["gpus"]), int(s.get("tp", 1)),   # type: ignore[index,call-overload]
                                     bool(s.get("source_tp", False)))
        tokens, lay = self.eval_tokens(spec, arm, n, pair, tensor_parallel=tensor_parallel)
        return tokens, _served_res(lay)

    def eval_tokens(self, spec: EvalSpec, arm: object, n: int, pair: PairConfig, *,
                    tensor_parallel: bool = True) -> tuple[int, Layout | None]:
        """(tokens, layout) of an eval node: the longest item ``need`` within the arm's window, capped to what fits
        this pod; :func:`stage_tokens` when item lengths cannot be computed here. None: a vLLM-decoded arm whose
        source does not fit beside its server (exported)."""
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
            self.issue("warning", where, f"{UNKNOWN_LENGTHS} ({type(e).__name__}): sized for {want} tokens "
                       "(kvt run re-plans after its restore; the step resizes to its items or fails, never skips)")
        fixed = map_gpu_bytes(pair, arm)
        if getattr(arm, "source_backend", None) is not None:   # the source prefills on its server: no weights here
            src = None
        if arm.backend.kind == "vllm":   # type: ignore[attr-defined]
            return want, self.served_layout(arm, pair, want)
        tokens = self._fit_tokens(src, dec, want, pair, tensor_parallel=tensor_parallel, fixed=fixed)
        if tokens < want:
            over = sum(1 for x in needs if x > tokens)
            self.issue("warning", where, f"{over} item(s) need more than {tokens} tokens, the most this pod holds "
                       f"(window {window}): the step runs the rest, then fails; run it on a bigger pod")
        return tokens, self.gpus_for(src, dec, tokens, False, pair, tensor_parallel=tensor_parallel, fixed=fixed)

    def served_layout(self, arm: object, pair: PairConfig, tokens: int) -> Layout | None:
        """The layout of an eval node whose arm decodes on a vLLM server: the HF source + map as a layer split (no
        tensor parallel) in the memory the server leaves on each GPU, or one device for the rows + map when the source
        prefills on a server too. None: the source does not fit beside the server (its prefixes are exported)."""
        if arm.source_backend is not None or not arm.source:   # type: ignore[attr-defined]
            return Layout(1, (), (0,), 1.0, "rows + map")
        src, srv, pod = self.model(arm.source), arm.backend.server, self.ctx.devices()   # type: ignore[attr-defined]
        if pod.mem is not None and (len(srv.devices) > pod.count or self.model(srv.model).weight_gb * 1e9 >
                                    srv.gpu_memory_utilization * pod.mem * len(srv.devices)):
            self.issue("error", f"server {srv.name}", f"{srv.model} on {len(srv.devices)} GPUs does not fit this pod "
                       f"({pod})")
            return Layout(1, (), (0,), 1.0, "unplaced")
        beside = pod if pod.mem is None else Gpus(pod.count, int(pod.mem * (1 - srv.gpu_memory_utilization)
                                                                - srv.headroom_gb * GB))
        what = f"{src.name} beside {srv.name} infer @ {tokens}"
        try:
            lay = tp_layout(None, src, beside, tokens, train=False, degree="off", fixed=map_gpu_bytes(pair, arm),
                            hf_config=lambda spec: self.ctx.cached(("hf_config", spec.name), lambda: _hf_config(spec)))
        except (LayoutError, OSError, ValueError) as e:
            if arm.kind != "mapped":   # type: ignore[attr-defined]
                self.issue("error", what, str(e))
                return Layout(1, (), (0,), 1.0, "unplaced")
            self.layouts.setdefault(what, f"{what}: does not fit ({e}): EXPORTED (the source alone builds the mapped "
                                    f"prefixes with {srv.name} down, then the eval decodes them with it up)")
            return None
        self.layouts.setdefault(what, f"{what}: {lay}")
        return lay

    def export_layout(self, arm: object, pair: PairConfig, tokens: int) -> Layout:
        """The layout of an export node: the HF source + map alone at the widest tensor-parallel degree it splits
        into (the receiver's server is down), or one device for the rows + map of a ``source_backend`` server."""
        if arm.source_backend is not None:   # type: ignore[attr-defined]
            return Layout(1, (), (0,), 1.0, "rows + map")
        lay = self.gpus_for(None, self.model(arm.source), tokens, False, pair,   # type: ignore[attr-defined]
                            fixed=map_gpu_bytes(pair, arm), widest=True)
        return replace(lay, alts=())

    def exports(self, arm: object, pair: PairConfig, job: JobConfig, tokens: int) -> bool:
        """Whether a mapped arm decoding on vLLM decodes from exported prefixes: ``prefixes = "exported"`` on its job
        (else its pair's ``backends``), or its HF source does not fit beside the server."""
        if arm.kind != "mapped" or arm.backend.kind != "vllm":   # type: ignore[attr-defined]
            return False
        if (job.prefixes or pair.backends.prefixes) == "exported":
            return True
        return arm.source_backend is None and self.served_layout(arm, pair, tokens) is None   # type: ignore[attr-defined]

    def export(self, arm: object, pair: PairConfig, segs: list[str], out: str, args: Mapping[str, object],
               deps: list[str], screen_n: int, n: int) -> dict[str, list[str]]:
        """The export node of each phase of an exported eval (``args`` of its eval node): the source alone with the
        receiver's server down, after the map; both phases' exports run in the same server stop."""
        srv = arm.backend.server   # type: ignore[attr-defined]
        tokens = int(args["tokens"])   # type: ignore[call-overload]
        res = _gpu_res(self.export_layout(arm, pair, tokens))
        eargs = {**{k: v for k, v in args.items() if k != "prefixes"}, "server_down": srv.name}
        loads = (str(arm.source), str(arm.model))   # type: ignore[attr-defined]
        phases: list[tuple[Phase, int]] = [("screen", screen_n)] + ([("full", n)] if self.full else [])
        return {ph: [self.add("export", (*segs, ph), ph, n=k, out=out, args=eargs, res=res, deps=deps, loads=loads)]
                for ph, k in phases}

    def _fit_tokens(self, src: ModelSpec | None, dec: ModelSpec, want: int, pair: PairConfig, *,
                    tensor_parallel: bool, fixed: float = 0.0) -> int:
        """``want``, or the largest token count below it whose inference layout fits this pod."""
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
        """Add (or merge into) the node ``<kind>-<segs>``; returns its key string. ``loads`` = models it loads
        locally (each adds a ``weights`` dep)."""
        name = "/".join(segs)
        key = str(StepKey(kind, name))
        step_id(kind, *segs)                                  # validates the segments
        r = self.reqs.get(key)
        if r is None:
            r = self.reqs[key] = _Req(kind, name, out, phase, n, dict(extent or {}), dict(args), res)
        else:
            if n is not None:
                r.n = max(r.n or 0, n)
            if "pairs" in args:           # a node shared by pairs (a native): the union of their item sets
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
        """A local generation of ``spec`` on ``model`` gets its thinking mode."""
        from kvt.models.thinking import ThinkingUnsupported, resolve_thinking

        try:
            resolve_thinking(spec.thinking, model, BackendId(kind="hf"), None)
        except (ThinkingUnsupported, ValueError) as e:
            self.issue("error", where, str(e))

    # -- artifacts
    def traces(self, pair: PairConfig, eval_id: str, n_train: int, n_val: int | None, where: str) -> list[str]:
        """Traces nodes (task_train [+ task_val]) of ``eval_id`` on the receiver."""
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
        """The logical result key; ``decoder`` = the generating model."""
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
        args: dict[str, object] = {"pair": pair.name, "map": name}
        if _train_rows(m) == "vllm":
            servers = self.capture_servers(pair, where)
            if servers:
                data = [d for d in deps if not d.startswith("stats-")]    # answers / traces: stage-2 data is final
                teacher = self.capture(pair, name, "teacher", servers, data)
                deps += [teacher, self.capture(pair, name, "prefixes", servers, [teacher])]
                args["servers_down"] = sorted({s.name for s in servers.values()})
        elif _teacher_rows(m) == "vllm":   # after the stats (the server starts once they are done), down for the fit
            servers = self.capture_servers(pair, where, roles=("receiver",))
            if servers:
                deps.append(self.capture(pair, name, "teacher", servers, list(deps)))
                args["servers_down"] = [servers["receiver"].name]
        return self.add("fit", (pair.name, name), None, out=self.fit_out(pair, entry), args=args,
                        res=_gpu_res(self.pair_gpus(pair, m, train=True, step="fit",
                                                    stats=s1 is not None and s1.stats == "moments")),
                        deps=deps, loads=loads)

    def capture_servers(self, pair: PairConfig, where: str,
                        roles: tuple[str, ...] = ("receiver", "source")) -> dict[str, VllmServer]:
        """The servers of a map's capture steps (:func:`kvt.fit.capture_servers`); {} after a plan error."""
        from kvt.fit import capture_servers

        try:
            return capture_servers(self.ctx, pair, where, roles)
        except (ValueError, ConfigError) as e:
            self.issue("error", where, str(e))
            return {}

    def capture(self, pair: PairConfig, name: str, role: str, servers: Mapping[str, VllmServer],
                deps: list[str], seg: str | None = None) -> str:
        """The capture node of ``role`` for map ``name``: a CPU client of the role's vLLM server (up; the runner
        switches it), rows into pod-local scratch / the teacher memo; ``disk`` = its estimated bytes."""
        from kvt.fit import CAPTURE_ROLES, capture_disk

        m = pair.maps[name].method
        srv = servers[CAPTURE_ROLES[role]]
        try:
            disk: int | None = capture_disk(self.ctx, pair, m, role)
        except Exception as e:  # noqa: BLE001 - configs this host cannot read: the plan says so
            disk = None
            self.issue("warning", f"{pair.name}:map:{name}", f"capture {role}: disk unestimated ({type(e).__name__})")
        model = pair.receiver if CAPTURE_ROLES[role] == "receiver" else pair.source
        return self.add("capture", (pair.name, seg or name, role), None,
                        out=h16({"format": "kvt-plan-capture-v1", "map": self.fit_out(pair, pair.maps[name]),
                                 "role": role}),
                        args={"pair": pair.name, "map": name, "role": role, "server_up": srv.name, "disk": disk},
                        res=_cpu_res(4, 16.0), deps=deps, loads=(model,))

    def stats(self, pair: PairConfig, name: str, target_cov: bool) -> str:
        """The stats node map ``name`` reads: one node per moments content (docs, feature groups, target_cov,
        ``token_features``), shared by every map reading those moments."""
        m, src, tgt = pair.maps[name].method, self.model(pair.source), self.model(pair.receiver)
        out = stats_out(src, tgt, m, target_cov, self.rules)
        args: dict[str, object] = {"pair": pair.name, "map": name}
        servers = self.capture_servers(pair, f"{pair.name}:map:{name}") if _train_rows(m) == "vllm" else {}
        if servers:   # the moments of stored rows: no model, one device for the sums, the servers down
            tgts = self.capture(pair, name, "targets", servers, [], seg=out[:8])
            deps = [tgts, self.capture(pair, name, "sources", servers, [tgts], seg=out[:8])]
            args["servers_down"] = sorted({s.name for s in servers.values()})
            return self.add("stats", (pair.name, out[:8]), None, out=out, args=args, res=_gpus_res(1, 1, False),
                            deps=deps)
        return self.add("stats", (pair.name, out[:8]), None, out=out, args=args,
                        res=_gpu_res(self.pair_gpus(pair, m, train=True, step="stats")),
                        loads=(src.name, tgt.name))

    def moments_map(self, pair: PairConfig, name: str, target_cov: bool) -> str:
        """The map whose stats node ``name`` reads: itself, or for a plain recipe the first token-feature recipe
        with the same docs and targets (its moments hold the plain ones)."""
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
            # = kvt.fit.band ("relative" for stage-1 kinds without the field)
            if o.stage1.docs != m.stage1.docs or (getattr(o.stage1, "band", "relative")
                                                  != getattr(m.stage1, "band", "relative")) \
                    or _train_rows(o) != _train_rows(m):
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
        """Warn when a stats step's fp64 moment sums may sit on GPU (``moments_device`` not "cpu") beyond
        ``evals.context_cap``: the step is sized for the capture alone."""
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
        deps = self.traces(pair, c.data.traces_eval, c.data.n_train, c.data.n_heldout, where)
        return self.add("control", (pair.name, name), None, out=self.control_out(pair, c),
                        args={"pair": pair.name, "control": name},
                        res=_gpu_res(self.pair_gpus(pair, None, train=True, tensor_parallel=False)), deps=deps,
                        loads=(pair.source, pair.receiver))

    # -- jobs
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
                                evals=self.ctx.evals, servers=self.ctx.servers)
        except (ValueError, KeyError, ConfigError) as e:
            self.issue("error", where, f"arms: {e}")
            return
        screen_n = min(self.screen, n)          # the first screen_n of the pair's n answered items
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
                elif arm.backend.kind == "vllm":   # the server holds the model
                    res, loads = _cpu_res(2, 4.0), ()
                else:
                    args["tokens"], res = self.eval_size(kind, segs, spec, arm, n, pair)
                    loads = (dec.name,)
            else:
                kind = "eval"
                name = arm.entry
                segs = [pair.name, arm.label, spec.id]
                args = {"eval": spec.id, "pair": pair.name, "arm": arm.label, "items": "eval"}
                if arm.backend.kind != "hf":   # a serving choice: same step key and result as hf
                    args["backend"] = arm.backend.spec_str()
                if arm.source_backend is not None:   # likewise
                    args["source_backend"] = arm.source_backend.spec_str()
                if arm.kind == "mapped":
                    out = self.result_out(spec, "eval", {"kind": "mapped", "map": self.fit_out(pair, pair.maps[name]),
                                                         "map_dtype": spec.map_dtype, "native_head": True}, tgt)
                    args["tokens"], res = self.eval_size(kind, segs, spec, arm, n, pair)
                    loads = (src.name, tgt.name)
                    deps = [fits[name]]
                    if self.exports(arm, pair, job, int(args["tokens"])):   # type: ignore[call-overload]
                        args["prefixes"] = "exported"   # a serving choice: same step key and result
                        res, loads = _cpu_res(2, 4.0), (tgt.name,)
                    elif (job.prefixes or pair.backends.prefixes) == "exported":
                        self.issue("error", where, f"{arm.label}: prefixes \"exported\" needs a vLLM-decoded mapped "
                                   f"arm (mapped = \"vllm:<server>\"), not {arm.backend.spec_str()}")
                else:
                    out = self.result_out(spec, "eval", {"kind": "control",
                                                         "ckpt": self.control_out(pair, pair.controls[name].control)},
                                          src)
                    args["tokens"], res = self.eval_size(kind, segs, spec, arm, n, pair, tensor_parallel=False)
                    loads = (src.name,)
                    deps = [ctrls[name]]   # controls (fit and eval: LoRA on whole weights) are not tensor parallel
            exp = self.export(arm, pair, segs, out, args, deps, screen_n, n) if "prefixes" in args else {}
            screen = self.add(kind, (*segs, "screen"), "screen", n=screen_n, out=out, args=args, res=res,
                              deps=[*deps, *exp.get("screen", ())], loads=loads)
            scored = self.score(pair, spec, kind, segs, out, args, "screen", screen, screen_n, [])
            prev, deps = ([scored] if scored != screen else []), [screen]
            if self.full:
                ev_full = self.add(kind, (*segs, "full"), "full", n=n, out=out, args=args, res=res,
                                   deps=[*deps, *prev, *exp.get("full", ())], loads=loads)
                self.score(pair, spec, kind, segs, out, args, "full", ev_full, n, prev)

    def score(self, pair: PairConfig, spec: EvalSpec, kind: str, segs: list[str], out: str,
              eval_args: Mapping[str, object], phase: Phase, ev: str, n: int, prev: list[str]) -> str:
        """The score node of one phase's eval node ``ev`` (after ``prev``), or ``ev`` itself when scored in its
        run; either is that phase's terminal node."""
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
        """Source and receiver tokenizer fingerprints for ``check_pair``; None when same pin or not cached."""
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
        """``check_data_tokenizers`` problems of ``pair`` over its jobs' evals (skipped with a warning if uncached)."""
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

    # -- plots and finish
    def plots(self) -> None:
        for cfg in self.ctx.pipeline.plots:
            phases: list[Phase] = ["screen", "full"] if self.full else ["screen"]
            out = h16({"format": "kvt-plot-v1", "plot": plain(cfg), "stats": plain(self.rules.plot)})
            for phase in phases:
                deps = [d for p in cfg.pairs for d in self.terminal.get((p, phase), [])]
                # identity of what it is drawn over: each terminal step and its output key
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
        up = f" [{str(a['backend']).removeprefix('vllm:')} up]" if a.get("prefixes") == "exported" else ""
        return f"{r.kind} {who} {a['eval']}{extra} {r.phase} n={r.n}{shard}{up}"
    if r.kind == "export":
        src = f" [{str(a['source_backend']).removeprefix('vllm:')} up]" if a.get("source_backend") else ""
        return f"export {a['arm']} {a['eval']} {r.phase} n={r.n} [{a['server_down']} DOWN]{src}"
    if r.kind == "capture":
        disk = "disk ?" if a.get("disk") is None else f"disk ~{int(a['disk']) / 1e9:.1f} GB"   # type: ignore[call-overload]
        return f"capture {a['role']} {a['pair']}:{a['map']} [{a['server_up']} up] {disk}"
    if r.kind == "traces":
        return f"traces {a['model']} {a['eval']} {a['items']} n={r.n}{shard}"
    if r.kind == "score":
        return f"score {a['scorer']} {a['arm']} {a['eval']} {r.phase} n={r.n}"
    if r.kind == "answers":
        return f"answers {a['receiver']} {a['prompts']} cap={a['cap']} rows={r.n} {a['backend']}"
    down = "".join(f" [{s} DOWN]" for s in a.get("servers_down") or ())   # type: ignore[attr-defined]
    return f"{r.kind} {r.name.replace('/', ' ')}{down}"


def stats_out(src: ModelSpec, tgt: ModelSpec, m: MethodConfig, target_cov: bool, rules: GlobalsConfig) -> str:
    """The stats node's output id (its step name ends in the first 8 hex): what stage-1 moments are a function of."""
    fields: dict[str, object] = {"format": "kvt-plan-stats-v2", "source": src.identity(), "receiver": tgt.identity(),
                                 "docs": plain(m.stage1.docs), "target_cov": target_cov, "globals": rules.part("docs")}
    tokens = str(getattr(m.stage1, "token_features", "none"))   # = kvt.fit.token_features (no heavy import here)
    if tokens != "none":
        fields["token_features"] = tokens
    band = str(getattr(m.stage1, "band", "relative"))   # = kvt.fit.band: other feature groups, other moments
    if band != "relative":
        fields["band"] = band
    if _train_rows(m) != "hf":
        fields["train_rows"] = _train_rows(m)
    return h16(fields)


def _train_rows(m: MethodConfig) -> str:
    """``MethodConfig.train_rows`` (= ``kvt.fit.train_rows``, no heavy import here)."""
    return str(getattr(m, "train_rows", "hf"))


def _teacher_rows(m: MethodConfig) -> str:
    """Where stage 2's teacher comes from (= ``kvt.fit.teacher_rows``, no heavy import here)."""
    return "vllm" if _train_rows(m) == "vllm" or getattr(m.stage2, "teacher", "hf") == "vllm" else "hf"


def _problems(e: ConfigError) -> list[str]:
    """The listed problems of a ``kvt.config.validate`` error."""
    lines = [x[4:] for x in str(e).splitlines() if x.startswith("  - ")]
    return lines or [str(e)]


# -- entry points
TOKFP_FORMAT = "kvt-tokfp-v1"
TOKFP_CODE = ("kvt.models.registry",)
"""The module that computes a tokenizer fingerprint (the hot memo keys its source)."""


def tokenizer_fingerprint(spec: ModelSpec) -> str:
    """``registry.tokenizer_fingerprint`` of ``spec``'s cached pinned tokenizer; cached on hot for
    commit-pinned revisions."""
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
    """Build the DAG and run every plan check (:meth:`Dag.errors` stop ``kvt run``)."""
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
    """The DAG without :func:`plan`'s config checks, for ``kvt step`` / ``kvt status``; with ``frozen``, eval sizes
    and layouts come from that plan."""
    return _build(_Builder(ctx, frozen))


def _build(b: _Builder) -> Dag:
    for i in range(len(b.ctx.pipeline.jobs)):
        b.job(i)
    b.plots()
    return b.finish()


def backend_notes(dag: Dag) -> dict[StepKey, list[tuple[str, str | None]]]:
    """Per generate-eval step: ``(role who: backend, note)`` per backend it uses; the note says when the step runs
    hf although ``"fastest"`` would pick a vLLM server (``kvt.config.load.fastest_backend``)."""
    from kvt.config.load import fastest_backend

    out: dict[StepKey, list[tuple[str, str | None]]] = {}
    servers: dict[int, Mapping[str, VllmServer]] = {}
    for k, n in dag.steps.items():
        a, ctx = n.spec.args, n.ctx
        if k.kind not in ("eval", "native") or ctx is None:
            continue
        spec = ctx.evals.evals.get(str(a.get("eval")))
        if spec is None or spec.mode != "generate":
            continue
        if k.kind == "native":
            roles = [("native", str(a.get("model")), str(a.get("model")), str(a.get("backend", "hf")))]
        elif str(a.get("arm", "")).startswith("map:") and a.get("pair") in ctx.pairs:
            pair = ctx.pairs[str(a["pair"])]
            roles = [("mapped", pair.receiver, pair.name, str(a.get("backend", "hf"))),
                     ("source", pair.source, pair.name, str(a.get("source_backend", "hf")))]
        else:
            continue
        for role, model, who, backend in roles:
            note = None
            if backend == "hf" and model in ctx.models:
                try:
                    srv = servers.setdefault(id(ctx), load.load_vllm_servers() if ctx.servers is None else ctx.servers)
                    best, why = fastest_backend(role, ctx.models[model], srv)   # type: ignore[arg-type]
                except ConfigError as e:
                    best, why = "a vLLM server", str(e)
                if best != "hf":
                    note = f"{role} {who} on hf although {why} (backend \"{best}\" or \"fastest\")"
            out.setdefault(k, []).append((f"{role} {who}: {backend}", note))
    return out


def plan_lines(dag: Dag, *, done: Mapping[StepKey, str] | None = None) -> list[str]:
    """Human plan listing: one line per step, then step counts per (kind, phase, GPUs), paid OpenRouter steps and
    the issues."""
    lines = [f"pipeline {dag.pipeline}: {len(dag.steps)} steps on {dag.devices}", "layouts (kvt.models.placement):"]
    lines += [f"  {x}" for x in dag.layouts]
    for k in dag.topo():
        n = dag.steps[k]
        state = "" if done is None else f" [{done.get(k, '?')}]"
        gpus = "|".join(str(a.gpus) for a in n.res.layouts) or n.res.gpus   # a moldable fit: every launch width
        lines.append(f"  {k}  {n.label}  gpus={gpus}{state}"
                     + (f"  after {', '.join(str(d) for d in n.deps)}" if n.deps else ""))
    kinds = Counter((k.kind, n.phase or "-", n.res.gpus) for k, n in dag.steps.items())
    lines.append("steps per kind:")
    lines += [f"  {kind:10s} {phase:6s} gpus={g}  x{c}" for (kind, phase, g), c in sorted(kinds.items())]
    paid = [n for n in dag.steps.values() if any(t.startswith("openrouter:") for t in n.res.tokens)]
    rows = sum(int(n.spec.extent.get("n") or n.spec.extent.get("rows") or 0) for n in paid)   # type: ignore[call-overload]
    from kvt.config.load import load_evals

    evals = load_evals().evals
    strata = sum(1 for n in paid if (e := evals.get(str(n.spec.args.get("eval")))) is not None and e.strata)
    lines.append(f"paid OpenRouter steps: {len(paid)} ({rows} rows"
                 + (f"; n is per bucket in {strata} stratified steps)" if strata else ")"))
    lines += [f"  {n.label}" for n in paid]
    notes = backend_notes(dag)
    used = Counter(u for v in notes.values() for u, _ in v)
    slower = Counter(x for v in notes.values() for _, x in v if x is not None)
    lines.append("generate-eval backends:")
    lines += [f"  {u}  x{c}" for u, c in sorted(used.items())]
    lines += [f"  SLOWER: {x}  x{c}" for x, c in sorted(slower.items())]
    lines += [str(i) for i in dag.issues]
    return lines
