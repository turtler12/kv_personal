"""Cross-file config checks: the rules ``kvt run --plan`` enforces before any step runs, so a pair or pipeline that
cannot run as written fails at plan time with every problem listed, never mid-run. One config's own rules live in
its ``_check`` (``kvt/config/schema.py``); here are the rules that need several files: pair x models x endpoints, and
pipeline job x pair x models x evals x endpoints x prompt sets.

``check_pair`` / ``check_pipeline`` collect every problem and raise ONE :class:`ConfigError` listing them
(``check_job`` returns a job's problems). :func:`validate_all` loads the whole ``configs/`` tree and checks every
recipe, pair and pipeline (the tests and ``kvt list`` run it). Docs: ``docs/CONFIGS.md`` (what each kind references).

Rules (DECISIONS item in brackets). A pair (``check_pair``):

* **Effort**: an endpoint standing for a model with a ``chat_options.effort`` sends the same effort.
* **Tokenizers** (#20): when fingerprints are given (``kvt run --plan`` computes them from the pinned tokenizer files,
  ``kvt.models.registry``), source and receiver must share one.

A job on its pair (``check_job``):

* **Evals** (#8, #25): every name is an eval id or a suite; ``n`` keys are job evals; extra ``natives`` name known
  models without a pair backend, on a non-legacy endpoint of that model.
* **Arms** (#25): ``native`` / ``qonly`` name ``source`` / ``receiver`` or an extra model with a native backend (the
  pair's or the job's); ``map`` / ``control`` patterns match at least one of the job's maps / controls.
* **Eval scopes** (#21 / #30): an explicit list is a subset of the job's evals (``own_task`` = the job's evals of the
  recipe's bench with its traces / prompts eval's thinking flag; it may select none: trained, not evaluated).
* **References**: every trace consumer names a ``traces`` eval of its bench whose generation budget holds its
  training ``trace_tokens`` (+ ``globals.traces.think_margin`` when thinking; DECISIONS #41) and whose ``n`` covers
  its train items; every SFT control's ``prompts_eval`` / ``target_eval`` exist with the right mode, bench and task
  splits; every self-study recipe names an existing prompt set.
* **Thinking** (#23), through the ONE resolver ``kvt.models.thinking``: every job generation eval's mode is served
  (``resolve_thinking``) by the receiver locally (mapped arms), by each native model on its backend and by the source
  locally when a control runs (the job picks the thinking modes, ``think``, and may pin one per dataset: a
  never-thinking receiver runs ``think = ["off"]``, e.g. ``zebralogic@off`` = its visible-CoT protocol); every stage-2 recipe / control's ``supervise`` passes ``check_supervise`` against the
  receiver and the backend its data comes from (the answers backend for stored self-study turns, local otherwise).
* **Lengths** (#32): every stage-1 ``context_len``, stage-2 ``context_len`` and the eval context cap
  (``globals.evals.context_cap``) is at most ``min(source, receiver).context_max``.

A pipeline (``check_pipeline``, #4, ext A1 #15): jobs name known pairs and pass ``check_job``; layouts and native
model GPUs fit ``gpus``; every plotted pair is in a job (a plot draws its jobs' evals and arms) and a ladder plot's
map is a map of each pair; a job that would call OpenRouter (an OpenRouter answers backend for a stored-answer recipe,
an OpenRouter native, a judge-scored eval) needs ``allow_paid``. **Globals**: ``items.filter_tokenizer`` names a
model.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Mapping
from pathlib import Path

from kvt.config.schema import (
    BackendId,
    ConfigError,
    EvalRegistry,
    EvalSpec,
    GlobalsConfig,
    JobConfig,
    LoraKLControl,
    MapEntry,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
    PromptSetConfig,
    SelfStudyData,
    SftControl,
    TraceData,
)


def _raise(what: str, problems: list[str]) -> None:
    if problems:
        raise ConfigError(f"{what}: {len(problems)} problem(s):\n  - " + "\n  - ".join(problems))


def _thinking_of(spec: EvalSpec) -> bool | None:
    """The thinking mode an eval needs from a model (None = choice evals: no generation)."""
    return None if spec.mode == "choice" else spec.thinking


def own_task_evals(task: str, thinking: bool | None, selection: Iterable[str], evals: EvalRegistry) -> tuple[str, ...]:
    """The ``own_task`` scope: the selected evals of bench ``task`` whose thinking flag is ``thinking`` (None = any)."""
    return tuple(i for i in selection if evals.evals[i].bench == task
                 and (thinking is None or evals.evals[i].thinking == thinking))


def _entry_thinking(entry: object, evals: EvalRegistry) -> bool | None:
    """The thinking flag of a task-specific entry's training data (its traces / prompts eval), None when unknown."""
    if isinstance(entry, MapEntry):
        st2 = entry.method.stage2
        if st2 is not None and isinstance(st2.data, TraceData) and st2.data.traces_eval in evals.evals:
            return evals.evals[st2.data.traces_eval].thinking
        task = entry.method.task()
        traces = [e for e in evals.evals.values() if e.mode == "traces" and e.bench == task]
        return traces[0].thinking if len(traces) == 1 else None
    control = entry.control   # type: ignore[attr-defined]
    if isinstance(control, LoraKLControl):
        ev = evals.evals.get(control.data.traces_eval)
    else:
        ev = evals.evals.get(control.prompts_eval)
    return None if ev is None else ev.thinking


def scope_evals(entry: object, selection: tuple[str, ...], evals: EvalRegistry) -> tuple[str, ...]:
    """The evals a map / control entry's arm runs on (``MapEntry.evals`` / ``ControlEntry.evals`` rule)."""
    scope = entry.evals   # type: ignore[attr-defined]
    if scope == "selection":
        return selection
    if scope == "own_task":
        task = entry.method.task() if isinstance(entry, MapEntry) else entry.control.task   # type: ignore[attr-defined]
        return own_task_evals(task, _entry_thinking(entry, evals), selection, evals)
    return tuple(i for i in selection if i in scope)


def _check_trace_consumer(where: str, d: TraceData, evals: EvalRegistry, margin: int, out: list[str]) -> None:
    ev = evals.evals.get(d.traces_eval)
    if ev is None:
        out.append(f"{where}: unknown traces eval {d.traces_eval!r}")
        return
    if ev.mode != "traces" or ev.bench != d.task:
        out.append(f"{where}: {d.traces_eval} must be a traces eval of {d.task!r}")
    m = margin if ev.thinking else 0
    if ev.budget_first is None or d.trace_tokens + m > ev.budget_first:
        out.append(f"{where}: trace_tokens {d.trace_tokens} (+{m}) > {d.traces_eval}.budget_first {ev.budget_first}")
    if d.n_train > ev.n:
        out.append(f"{where}: n_train {d.n_train} > {d.traces_eval}.n {ev.n}")


def _check_sft(where: str, c: SftControl, evals: EvalRegistry, out: list[str]) -> None:
    pe = evals.evals.get(c.prompts_eval)
    if pe is None or pe.bench != c.task or not pe.task_splits or pe.mode != "generate":
        out.append(f"{where}: prompts_eval {c.prompts_eval!r} must be a generate eval of {c.task!r} with task splits")
    if c.target_eval is not None:
        te = evals.evals.get(c.target_eval)
        want = "traces" if c.target == "traces" else "generate"
        if te is None or te.bench != c.task or te.mode != want or not te.task_splits:
            out.append(f"{where}: target_eval {c.target_eval!r} must be a {want} eval of {c.task!r} with task splits")
        elif pe is not None and te.thinking != pe.thinking:
            out.append(f"{where}: target_eval and prompts_eval thinking flags differ")


def _endpoint_of(spec: str, endpoints: Mapping[str, OpenRouterEndpoint]) -> OpenRouterEndpoint | None:
    return BackendId.parse(spec, endpoints).endpoint


def _thinking_problem(fn: object, *args: object) -> str | None:
    """``fn(*args)`` of ``kvt.models.thinking``; its refusal message, or None when served."""
    from kvt.models.thinking import ThinkingUnsupported

    try:
        fn(*args)   # type: ignore[operator]
    except (ThinkingUnsupported, ValueError) as e:
        return str(e)
    return None


def check_pair(pair: PairConfig, *, models: Mapping[str, ModelSpec], endpoints: Mapping[str, OpenRouterEndpoint],
               fingerprints: Mapping[str, str] | None = None) -> None:
    """The model-level rules of one pair (module docstring); raises one ConfigError listing every problem."""
    out = [f"no model {m!r}" for m in (pair.source, pair.receiver, *pair.backends.natives) if m not in models]
    for ep_spec in (pair.backends.answers, *pair.backends.natives.values()):
        ep = _endpoint_of(ep_spec, endpoints)
        if ep is not None and ep.model in models:
            eff = models[ep.model].chat_options.get("effort")
            if eff is not None and ep.effort != eff:
                out.append(f"endpoint {ep.name}: effort {ep.effort!r} != {ep.model} chat_options.effort {eff!r}")
    if fingerprints is not None:
        a, b = fingerprints.get(pair.source), fingerprints.get(pair.receiver)
        if a is None or b is None:
            out.append("tokenizer fingerprints missing for the source or the receiver")
        elif a != b:
            out.append(f"source and receiver tokenizers differ (fingerprints {a} != {b}; #20)")
    _raise(f"pair {pair.name}", out)


def job_natives(pair: PairConfig, job: JobConfig) -> dict[str, str]:
    """Model -> native backend of a job: the pair's ``backends.natives`` and the job's extra ``natives``."""
    return {**pair.backends.natives, **job.natives}


def check_job(pair: PairConfig, job: JobConfig, *, models: Mapping[str, ModelSpec], evals: EvalRegistry,
              endpoints: Mapping[str, OpenRouterEndpoint], prompts: Mapping[str, PromptSetConfig],
              rules: GlobalsConfig) -> list[str]:
    """Every cross-file rule of one job on its pair (module docstring): the problems found."""
    if pair.source not in models or pair.receiver not in models:
        return []                                                         # check_pair reports it
    out: list[str] = []
    src, rcv = models[pair.source], models[pair.receiver]
    try:
        ids = job.eval_ids(evals)
    except ConfigError as e:
        out.append(f"evals: {e}")
        ids = ()
    sets = {evals.evals[i].dataset for i in ids}
    out += [f"n: {i!r} is not one of the job's evals or datasets" for i in job.n if ids and i not in ids
            and i not in sets]
    natives = job_natives(pair, job)
    for m, spec in job.natives.items():
        if m in (pair.source, pair.receiver, *pair.backends.natives) or m not in models:
            out.append(f"natives: {m!r} must be a known model without a pair backend")
            continue
        try:
            ep = _endpoint_of(spec, endpoints)
        except ConfigError as e:
            out.append(f"natives.{m}: {e}")
            continue
        if ep is not None and (ep.legacy or ep.model != m):
            out.append(f"natives.{m}: {spec!r} must name a non-legacy endpoint standing for {m}")
    maps = {m: pair.maps[m] for m in job.maps if m in pair.maps}
    controls = {c: pair.controls[c] for c in job.controls if c in pair.controls}
    out += [f"unknown map {m!r}" for m in job.maps if m not in maps]
    out += [f"unknown control {c!r}" for c in job.controls if c not in controls]

    # arms
    for arm in job.arms:
        kind, _, what = arm.partition(":")
        if kind in ("native", "qonly"):
            if what not in ("source", "receiver") and what not in natives:
                out.append(f"arm {arm!r}: an extra model needs a backend in the job's natives")
        elif kind == "map" and not fnmatch.filter(maps, what):
            out.append(f"arm {arm!r}: no map of the job matches")
        elif kind == "control" and not fnmatch.filter(controls, what):
            out.append(f"arm {arm!r}: no control of the job matches")

    # entries: scopes, references, thinking, lengths
    from kvt.models.thinking import check_supervise, resolve_thinking

    window = min(src.context_max, rcv.context_max)
    local = BackendId(kind="hf")
    answers_backend = BackendId.parse(pair.backends.answers, endpoints)
    entries: list[tuple[str, object]] = [*(("maps." + k, v) for k, v in maps.items()),
                                         *(("controls." + k, v) for k, v in controls.items())]
    for where, entry in entries:   # an own_task entry may select none of the job's evals: trained, not evaluated
        scope = entry.evals   # type: ignore[attr-defined]
        if isinstance(scope, tuple):
            out += [f"{where}.evals: {i!r} is not one of the job's evals" for i in scope if i not in ids]
    for name, me in maps.items():
        where, m = f"maps.{name}", me.method
        if m.stage1.docs.context_len > window:
            out.append(f"{where}: stage-1 context_len {m.stage1.docs.context_len} > context_max {window}")
        st2 = m.stage2
        if st2 is None:
            continue
        d, cont = st2.data, st2.cont
        if d.context_len > window:
            out.append(f"{where}: stage-2 context_len {d.context_len} > context_max {window}")
        if isinstance(d, TraceData):
            _check_trace_consumer(where, d, evals, rules.traces.think_margin, out)
        if isinstance(d, SelfStudyData) and d.prompts not in prompts:
            out.append(f"{where}: unknown prompt set {d.prompts!r}")
        if d.kind != "corpus":
            backend = answers_backend if isinstance(d, SelfStudyData) and cont.source == "stored" else local
            msg = _thinking_problem(check_supervise, cont.supervise, rcv, backend, None)
            if msg:
                out.append(f"{where}: {msg} (#23)")
    for name, ce in controls.items():
        where, c = f"controls.{name}", ce.control
        if isinstance(c, LoraKLControl):
            _check_trace_consumer(where, c.data, evals, rules.traces.think_margin, out)
            if c.data.context_len > window:
                out.append(f"{where}: context_len {c.data.context_len} > context_max {window}")
            msg = _thinking_problem(check_supervise, c.cont.supervise, rcv, local, None)
        else:
            _check_sft(where, c, evals, out)
            msg = _thinking_problem(check_supervise, c.supervise, rcv, local, None)
        if msg:
            out.append(f"{where}: {msg} (#23)")

    # evals x models / backends
    if ids and rules.evals.context_cap > window:
        out.append(f"globals evals.context_cap {rules.evals.context_cap} > context_max {window}")
    runs = [(pair.receiver, local)]                                       # mapped arms decode locally
    runs += [(m, BackendId.parse(b, endpoints)) for m, b in natives.items() if m in models]
    if controls:
        runs.append((pair.source, local))                                 # controls: the source generates
    for i in ids:
        need = _thinking_of(evals.evals[i])
        for mname, backend in runs if need is not None else ():
            msg = _thinking_problem(resolve_thinking, need, models[mname], backend, None)
            if msg:
                out.append(f"eval {i}: {msg}; name the variant {mname} serves in the job's evals (#23)")
    return out


def check_pipeline(pipe: PipelineConfig, *, pairs: Mapping[str, PairConfig], models: Mapping[str, ModelSpec],
                   evals: EvalRegistry, endpoints: Mapping[str, OpenRouterEndpoint],
                   prompts: Mapping[str, PromptSetConfig], rules: GlobalsConfig) -> None:
    """Every cross-file rule of one pipeline and its jobs (module docstring); raises one ConfigError listing every
    problem."""
    from kvt.scoring.base import SCORERS

    out: list[str] = []
    try:
        if pipe.evals:                                 # the pipeline's evals (a job may override them)
            evals.select(pipe.evals, pipe.think or ("off", "on"))
    except ConfigError as e:
        out.append(f"evals: {e}")
    for n, job in enumerate(pipe.jobs):
        where = f"jobs[{n}] ({job.pair})"
        pair = pairs.get(job.pair)
        if pair is None:
            out.append(f"{where}: unknown pair")
            continue
        out += [f"{where}: {p}" for p in check_job(pair, job, models=models, evals=evals, endpoints=endpoints,
                                                    prompts=prompts, rules=rules)]
        for phase, lay in (("fit", pair.layout.fit), ("eval", pair.layout.eval)):
            if lay.gpus > pipe.gpus:
                out.append(f"{where}: layout.{phase} needs {lay.gpus} GPUs > pipeline gpus {pipe.gpus}")
        natives = job_natives(pair, job)
        for m, b in natives.items():
            if b == "hf" and m in models and models[m].gpus > pipe.gpus:
                out.append(f"{where}: native {m} needs {models[m].gpus} GPUs > pipeline gpus {pipe.gpus}")
        if not pipe.allow_paid:
            paid = []
            stored = any(isinstance(getattr(pair.maps[m].method.stage2, "data", None), SelfStudyData)
                         and pair.maps[m].method.stage2.cont.source == "stored"   # type: ignore[union-attr]
                         for m in job.maps if m in pair.maps)
            if stored and pair.backends.answers != "hf":
                paid.append("answers")
            paid += [f"native:{m}" for m, b in natives.items() if b != "hf"]
            try:
                ids = job.eval_ids(evals)
            except ConfigError:
                ids = ()                                                  # reported by check_job
            for e in ids:
                sc = evals.evals[e].scorer
                if sc is not None and sc in SCORERS and SCORERS[sc].endpoint is not None:
                    paid.append(f"scorer {sc} ({e})")
            if paid:
                out.append(f"{where}: paid OpenRouter calls without allow_paid: {sorted(set(paid))}")
    jobs = {j.pair for j in pipe.jobs}
    for plot in pipe.plots:
        for p in plot.pairs:
            if p not in pairs:
                out.append(f"plot {plot.name}: unknown pair {p!r}")
            elif p not in jobs:
                out.append(f"plot {plot.name}: pair {p} is in no job (a plot draws its jobs' evals and arms)")
    _raise(f"pipeline {pipe.name}", out)


def validate_all(*, root: Path | None = None, fingerprints: Mapping[str, str] | None = None) -> None:
    """Load every config of ``configs/`` (or ``root``) and run every check; raises on the first broken file."""
    from kvt.config import load as L

    models = L.load_models(root=root)
    rules = L.load_globals(root=root)
    if rules.items.filter_tokenizer not in models:
        raise ConfigError(f"globals items.filter_tokenizer {rules.items.filter_tokenizer!r} names no model")
    endpoints = L.load_endpoints(root=root)
    evals = L.load_evals(root=root)
    prompts = L.load_prompt_sets(root=root)
    L.load_recipes(root=root)
    d = L.config_root() if root is None else Path(root)
    for p in sorted((d / "pairs").glob("*.toml")):
        if not p.stem.startswith("_"):
            check_pair(L.load_pair(p.stem, root=root), models=models, endpoints=endpoints, fingerprints=fingerprints)
    for p in sorted((d / "pipelines").glob("*.toml")):
        pipe = L.load_pipeline(p)
        check_pipeline(pipe, pairs=L.load_pipeline_pairs(pipe, root=root), models=models, evals=evals,
                       endpoints=endpoints, prompts=prompts, rules=rules)
