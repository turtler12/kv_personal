"""Cross-file config checks: the rules ``kvt run --plan`` enforces before any step runs, so a pair or pipeline that
cannot run as written fails at plan time with every problem listed, never mid-run. One config's own rules live in
its ``_check`` (``kvt/config/schema.py``); here are the rules that need several files: pair x models x evals x
endpoints x prompt sets, and pipeline x pairs.

``check_pair`` / ``check_pipeline`` collect every problem and raise ONE :class:`ConfigError` listing them.
:func:`validate_all` loads the whole ``configs/`` tree and checks every pair and pipeline (the tests and ``kvt list``
run it). Docs: ``docs/CONFIGS.md`` (what each kind references).

Rules (DECISIONS item in brackets):

* **Selection** (#8, #25): the suite exists; ``add`` / ``drop`` / ``substitute`` / ``n`` name known evals; ``drop``
  removes something; ``substitute`` and ``n`` keys are in the resolved selection; no duplicates.
* **Arms** (#25): ``native`` / ``qonly`` name ``source`` / ``receiver`` or an extra model with a native backend;
  ``map`` / ``control`` patterns match at least one entry.
* **Eval scopes** (#21 / #30): an explicit list is a subset of the selection; ``own_task`` resolves to at least one
  selected eval (the recipe's bench and its traces / prompts eval's thinking flag).
* **References**: every trace consumer names a ``traces`` eval of its bench whose generation budget holds its
  training ``trace_tokens`` (+ ``globals.traces.think_margin`` when thinking; DECISIONS #41) and whose ``n`` covers
  its train items; every SFT control's
  ``prompts_eval`` / ``target_eval`` exist with the right mode, bench and task splits; every self-study recipe names
  an existing prompt set.
* **Thinking** (#23), through the ONE resolver ``kvt.models.thinking``: every selected generation eval's mode is
  served (``resolve_thinking``) by the receiver locally (mapped arms), by each native model on its backend and by the
  source locally when a control runs; every stage-2 recipe / control's ``supervise`` passes ``check_supervise``
  against the receiver and the backend its data comes from (the answers backend for stored self-study turns, local
  otherwise); an endpoint standing for a model with a ``chat_options.effort`` sends the same effort.
* **Lengths** (#32): every stage-1 ``context_len``, stage-2 ``context_len`` and the eval context cap
  (``globals.evals.context_cap``) is at most ``min(source, receiver).context_max``.
* **Tokenizers** (#20): when fingerprints are given (``kvt run --plan`` computes them from the pinned tokenizer files,
  ``kvt.models.registry``), source and receiver must share one.
* **Pipelines** (#4, ext A1 #15): jobs name the pair's maps / controls and a subset of its selection; layouts and
  native model GPUs fit ``gpus``; plots name existing pairs / receivers / maps; a job that would call OpenRouter (an
  OpenRouter answers backend for a stored-answer recipe, an OpenRouter native, a judge-scored eval) needs
  ``allow_paid``.
* **Globals**: ``items.filter_tokenizer`` names a model.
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
    LadderPlot,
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


def check_pair(pair: PairConfig, *, models: Mapping[str, ModelSpec], evals: EvalRegistry,
               endpoints: Mapping[str, OpenRouterEndpoint], prompts: Mapping[str, PromptSetConfig],
               rules: GlobalsConfig, fingerprints: Mapping[str, str] | None = None) -> None:
    """Every cross-file rule of one pair (module docstring); raises one ConfigError listing every problem."""
    out: list[str] = []
    for m in (pair.source, pair.receiver, *pair.backends.natives):
        if m not in models:
            out.append(f"no model {m!r}")
    if out:
        _raise(f"pair {pair.name}", out)
    src, rcv = models[pair.source], models[pair.receiver]
    sel = pair.evals

    # selection
    known = set(evals.evals)
    for f, ids in (("add", sel.add), ("drop", sel.drop), ("substitute keys", tuple(sel.substitute)),
                   ("substitute values", tuple(sel.substitute.values())), ("n keys", tuple(sel.n))):
        bad = [i for i in ids if i not in known]
        if bad:
            out.append(f"evals.{f}: unknown evals {bad}")
    if sel.suite not in evals.suites:
        out.append(f"evals.suite: unknown suite {sel.suite!r}")
        _raise(f"pair {pair.name}", out)
    base = (*evals.suites[sel.suite], *sel.add)
    out += [f"evals.drop: {i!r} is not in the suite or add" for i in sel.drop if i not in base]
    out += [f"evals.substitute: {i!r} is not selected" for i in sel.substitute if i not in base or i in sel.drop]
    ids = sel.resolve(evals.suites) if not out else ()
    if len(set(ids)) != len(ids):
        out.append(f"evals: the resolved selection has duplicates {sorted(i for i in ids if ids.count(i) > 1)}")
    out += [f"evals.n: {i!r} is not in the resolved selection" for i in sel.n if ids and i not in ids]

    # arms
    for arm in pair.arms:
        kind, _, what = arm.partition(":")
        if kind in ("native", "qonly"):
            if what not in ("source", "receiver") and what not in pair.backends.natives:
                out.append(f"arm {arm!r}: an extra model needs a native backend")
        elif kind == "map" and not fnmatch.filter(pair.maps, what):
            out.append(f"arm {arm!r}: no map matches")
        elif kind == "control" and not fnmatch.filter(pair.controls, what):
            out.append(f"arm {arm!r}: no control matches")

    # entries: scopes, references, thinking, lengths
    from kvt.models.thinking import check_supervise, resolve_thinking

    window = min(src.context_max, rcv.context_max)
    local = BackendId(kind="hf")
    answers_backend = BackendId.parse(pair.backends.answers, endpoints)
    entries: list[tuple[str, object]] = [*(("maps." + k, v) for k, v in pair.maps.items()),
                                         *(("controls." + k, v) for k, v in pair.controls.items())]
    for where, entry in entries:
        scope = entry.evals   # type: ignore[attr-defined]
        if isinstance(scope, tuple):
            out += [f"{where}.evals: {i!r} is not in the selection" for i in scope if i not in ids]
        elif scope == "own_task" and ids and not scope_evals(entry, ids, evals):
            out.append(f"{where}.evals: own_task selects no eval of the selection")
    for name, me in pair.maps.items():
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
    for name, ce in pair.controls.items():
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
    for i in ids:
        spec = evals.evals[i]
        need = _thinking_of(spec)
        if need is None:
            continue
        runs = [(pair.receiver, local)]                                       # mapped arms decode locally
        runs += [(m, BackendId.parse(b, endpoints)) for m, b in pair.backends.natives.items()]
        if pair.controls:
            runs.append((pair.source, local))                                 # controls: the source generates
        for mname, backend in runs:
            msg = _thinking_problem(resolve_thinking, need, models[mname], backend, None)
            if msg:
                out.append(f"eval {i}: {msg}; substitute or drop it (#23)")
    for ep_spec in (pair.backends.answers, *pair.backends.natives.values()):
        ep = _endpoint_of(ep_spec, endpoints)
        if ep is not None and ep.model in models:
            eff = models[ep.model].chat_options.get("effort")
            if eff is not None and ep.effort != eff:
                out.append(f"endpoint {ep.name}: effort {ep.effort!r} != {ep.model} chat_options.effort {eff!r}")

    # tokenizers
    if fingerprints is not None:
        a, b = fingerprints.get(pair.source), fingerprints.get(pair.receiver)
        if a is None or b is None:
            out.append("tokenizer fingerprints missing for the source or the receiver")
        elif a != b:
            out.append(f"source and receiver tokenizers differ (fingerprints {a} != {b}; #20)")
    _raise(f"pair {pair.name}", out)


def check_pipeline(pipe: PipelineConfig, *, pairs: Mapping[str, PairConfig], models: Mapping[str, ModelSpec],
                   evals: EvalRegistry, endpoints: Mapping[str, OpenRouterEndpoint]) -> None:
    """Every cross-file rule of one pipeline (module docstring); raises one ConfigError listing every problem."""
    from kvt.scoring.base import SCORERS

    out: list[str] = []
    for n, job in enumerate(pipe.jobs):
        where = f"jobs[{n}] ({job.pair})"
        pair = pairs.get(job.pair)
        if pair is None:
            out.append(f"{where}: unknown pair")
            continue
        out += [f"{where}: unknown map {m!r}" for m in job.maps if m not in pair.maps]
        out += [f"{where}: unknown control {c!r}" for c in job.controls if c not in pair.controls]
        ids = pair.evals.resolve(evals.suites)
        out += [f"{where}: eval {e!r} is not in the pair's selection" for e in job.evals if e not in ids]
        for phase, lay in (("fit", pair.layout.fit), ("eval", pair.layout.eval)):
            if lay.gpus > pipe.gpus:
                out.append(f"{where}: layout.{phase} needs {lay.gpus} GPUs > pipeline gpus {pipe.gpus}")
        for m in pair.backends.natives:
            if pair.backends.natives[m] == "hf" and m in models and models[m].gpus > pipe.gpus:
                out.append(f"{where}: native {m} needs {models[m].gpus} GPUs > pipeline gpus {pipe.gpus}")
        if not pipe.allow_paid:
            paid = []
            stored = any(isinstance(getattr(pair.maps[m].method.stage2, "data", None), SelfStudyData)
                         and pair.maps[m].method.stage2.cont.source == "stored"   # type: ignore[union-attr]
                         for m in job.maps if m in pair.maps)
            if stored and pair.backends.answers != "hf":
                paid.append("answers")
            paid += [f"native:{m}" for m, b in pair.backends.natives.items() if b != "hf"]
            for e in job.evals or ids:
                sc = evals.evals[e].scorer
                if sc is not None and sc in SCORERS and SCORERS[sc].endpoint is not None:
                    paid.append(f"scorer {sc} ({e})")
            if paid:
                out.append(f"{where}: paid OpenRouter calls without allow_paid: {sorted(set(paid))}")
    for plot in pipe.plots:
        if not isinstance(plot, LadderPlot):
            if plot.pair not in pairs:
                out.append(f"plot {plot.name}: unknown pair {plot.pair!r}")
            continue
        for r in plot.receivers:
            p = pairs.get(f"{plot.source}__{r}")
            if p is None:
                out.append(f"plot {plot.name}: unknown pair {plot.source}__{r}")
            elif plot.map not in p.maps:
                out.append(f"plot {plot.name}: pair {p.name} has no map {plot.map!r}")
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
    d = L.config_root() if root is None else Path(root)
    pairs = {p.stem: L.load_pair(p.stem, root=root) for p in sorted((d / "pairs").glob("*.toml"))
             if not p.stem.startswith("_")}
    for pair in pairs.values():
        check_pair(pair, models=models, evals=evals, endpoints=endpoints, prompts=prompts, rules=rules,
                   fingerprints=fingerprints)
    for p in sorted((d / "pipelines").glob("*.toml")):
        check_pipeline(L.load_pipeline(p), pairs=pairs, models=models, evals=evals, endpoints=endpoints)
