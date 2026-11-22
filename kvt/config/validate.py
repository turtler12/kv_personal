"""Cross-file config checks ``kvt run --plan`` enforces before any step runs, so a broken pair or pipeline fails at
plan time with every problem listed, never mid-run.

``check_pair`` / ``check_pipeline`` raise ONE :class:`ConfigError` listing all problems (``check_job`` returns them);
:func:`validate_all` checks the whole ``configs/`` tree. Single-config rules live in ``kvt/config/schema.py``.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from kvt.config.schema import (
    BackendId,
    ConfigError,
    CorpusData,
    EvalRegistry,
    EvalSpec,
    GlobalsConfig,
    JobConfig,
    MapEntry,
    MixedData,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
    PromptSetConfig,
    SelfStudyData,
    TraceData,
)

if TYPE_CHECKING:
    from kvt.models.chat import ChatFormat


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
    ev = evals.evals.get(entry.control.data.traces_eval)   # type: ignore[attr-defined]
    return None if ev is None else ev.thinking


def scope_evals(entry: object, selection: tuple[str, ...], evals: EvalRegistry) -> tuple[str, ...]:
    """The evals a map / control entry's arm runs on."""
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
    """The model-level rules of one pair; raises one ConfigError listing every problem."""
    out = [f"no model {m!r}" for m in (pair.source, pair.receiver, *pair.backends.natives) if m not in models]
    for ep_spec in (pair.backends.answers, *pair.backends.natives.values()):
        ep = _endpoint_of(ep_spec, endpoints)
        if ep is not None and ep.model in models:
            opts = models[ep.model].chat_options  # the rendered head (GLM-5 "effort", Qwen3.8 "reasoning_effort")
            for key in ("effort", "reasoning_effort"):
                eff = opts.get(key)
                if eff is not None and ep.effort != eff:
                    out.append(f"endpoint {ep.name}: effort {ep.effort!r} != {ep.model} chat_options.{key} {eff!r}")
    if fingerprints is not None:
        a, b = fingerprints.get(pair.source), fingerprints.get(pair.receiver)
        if a is None or b is None:
            out.append("tokenizer fingerprints missing for the source or the receiver")
        elif a != b:
            out.append(f"source and receiver tokenizers differ (fingerprints {a} != {b}; #20)")
    _raise(f"pair {pair.name}", out)


def job_natives(pair: PairConfig, job: JobConfig) -> dict[str, str]:
    """Model -> native backend of a job: the pair's ``backends.natives``, extended or overridden by the job's
    ``natives``."""
    return {**pair.backends.natives, **job.natives}


def pipeline_natives(pair: PairConfig, jobs: Iterable[JobConfig]) -> dict[str, str]:
    """Model -> native backend of ``pair`` over a pipeline's ``jobs`` (they agree, :func:`check_pipeline`)."""
    return {**pair.backends.natives, **{m: b for j in jobs if j.pair == pair.name for m, b in j.natives.items()}}


def check_job(pair: PairConfig, job: JobConfig, *, models: Mapping[str, ModelSpec], evals: EvalRegistry,
              endpoints: Mapping[str, OpenRouterEndpoint], prompts: Mapping[str, PromptSetConfig],
              rules: GlobalsConfig) -> list[str]:
    """Every cross-file rule of one job on its pair: the problems found."""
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
        if m not in models:
            out.append(f"natives: {m!r} must be a known model")
            continue
        try:
            b = BackendId.parse(spec, endpoints)
        except ConfigError as e:
            out.append(f"natives.{m}: {e}")
            del natives[m]
            continue
        served = b.endpoint.model if b.endpoint is not None else b.server.model if b.server is not None else m
        if served != m:
            out.append(f"natives.{m}: {spec!r} must name an endpoint / server standing for {m}")
    if job.mapped is not None:
        try:
            b = BackendId.parse(job.mapped, endpoints)
            if b.kind == "openrouter" or (b.server is not None and b.server.model != pair.receiver):
                out.append(f"mapped: {job.mapped!r} must be hf or a vLLM server of {pair.receiver}")
        except ConfigError as e:
            out.append(f"mapped: {e}")
    if job.source_backend is not None:
        try:
            b = BackendId.parse(job.source_backend, endpoints)
            if b.kind == "openrouter" or (b.server is not None and b.server.model != pair.source):
                out.append(f"source_backend: {job.source_backend!r} must be hf or a vLLM server of {pair.source}")
        except ConfigError as e:
            out.append(f"source_backend: {e}")
    maps = {m: pair.maps[m] for m in job.maps if m in pair.maps}
    controls = {c: pair.controls[c] for c in job.controls if c in pair.controls}
    out += [f"unknown map {m!r}" for m in job.maps if m not in maps]
    out += [f"unknown control {c!r}" for c in job.controls if c not in controls]

    for arm in job.arms:
        kind, _, what = arm.partition(":")
        if kind in ("native", "qonly"):
            if what not in ("source", "receiver") and what not in natives:
                out.append(f"arm {arm!r}: an extra model needs a backend in the job's natives")
        elif kind == "map" and not fnmatch.filter(maps, what):
            out.append(f"arm {arm!r}: no map of the job matches")
        elif kind == "control" and not fnmatch.filter(controls, what):
            out.append(f"arm {arm!r}: no control of the job matches")

    from kvt.models.thinking import check_supervise, resolve_thinking

    window = min(src.context_max, rcv.context_max)
    local = BackendId(kind="hf")
    answers_backend = BackendId.parse(pair.backends.answers, endpoints)
    entries: list[tuple[str, object]] = [*(("maps." + k, v) for k, v in maps.items()),
                                         *(("controls." + k, v) for k, v in controls.items())]
    for where, entry in entries:  # an own_task entry may select no evals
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
        context_len = d.generic.context_len if isinstance(d, MixedData) else d.context_len
        if context_len > window:
            out.append(f"{where}: stage-2 context_len {context_len} > context_max {window}")
        if isinstance(d, TraceData):
            _check_trace_consumer(where, d, evals, rules.traces.think_margin, out)
        if isinstance(d, MixedData):
            for trace in d.traces:
                _check_trace_consumer(f"{where}.traces[{trace.task}]", trace, evals,
                                      rules.traces.think_margin, out)
        generic = d.generic if isinstance(d, MixedData) else d if isinstance(d, SelfStudyData) else None
        if generic is not None and generic.prompts not in prompts:
            out.append(f"{where}: unknown prompt set {generic.prompts!r}")
        if generic is not None and generic.mapped != "context_only":
            out.append(f"{where}: stage2.data.mapped {generic.mapped!r} trains a mapped chat head, but every mapped eval "
                       "serves the receiver's native head: use 'context_only' (other values load only for archived "
                       "recipes)")
        if d.kind != "corpus":
            backend = answers_backend if generic is not None and cont.source == "stored" else local
            msg = _thinking_problem(check_supervise, cont.supervise, rcv, backend, None)
            if msg:
                out.append(f"{where}: {msg} (#23)")
    for name, ce in controls.items():
        where, c = f"controls.{name}", ce.control
        _check_trace_consumer(where, c.data, evals, rules.traces.think_margin, out)
        if c.data.context_len > window:
            out.append(f"{where}: context_len {c.data.context_len} > context_max {window}")
        msg = _thinking_problem(check_supervise, c.cont.supervise, rcv, local, None)
        if msg:
            out.append(f"{where}: {msg} (#23)")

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
    """Every cross-file rule of one pipeline and its jobs; raises one ConfigError listing every problem."""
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
        natives, merged = job_natives(pair, job), pipeline_natives(pair, pipe.jobs)
        out += [f"{where}: natives.{m} {b!r} differs from {merged[m]!r} of another job of the pair (one native backend "
                f"per model and pair)" for m, b in natives.items() if b != merged[m]]
        if not pipe.allow_paid:
            paid = []
            stored = any(isinstance(getattr(pair.maps[m].method.stage2, "data", None), SelfStudyData | MixedData)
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


# ------------------------------------------------------------------------------------------------- data tokenizers
TOKENIZER_PIN = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")
"""A ``"<hf id>@<40-hex revision>"`` count-tokenizer entry of a prompt set's provenance."""


def pool_builds(root: Path | None = None) -> dict[str, str]:
    """Pool pin -> the model whose tokenizer counted it (every ``configs/pools/*.toml [builds]`` entry)."""
    from kvt.config.load import config_root, read_toml

    d = (config_root() if root is None else Path(root)) / "pools"
    out: dict[str, str] = {}
    for p in sorted(d.glob("*.toml")):
        for pin, v in read_toml(p).get("builds", {}).items():   # type: ignore[union-attr]
            model = v.get("model") if isinstance(v, Mapping) else v
            if not isinstance(model, str) or pin in out:
                raise ConfigError(f"{p}: [builds] {pin!r} must name one model, once across configs/pools")
            out[pin] = model
    return out


def pool_chat_formats(root: Path | None = None) -> dict[str, tuple[str, str]]:
    """Pool pin -> how its chat docs are rendered: ``("none", "")``, ``("model", <build model>)`` or
    ``("format", <format>)`` (``""`` = not recorded)."""
    from kvt.config.load import config_root, read_toml

    d = (config_root() if root is None else Path(root)) / "pools"
    stored = data_tokenizers(root).get("chat_units", {})
    out: dict[str, tuple[str, str]] = {}
    for p in sorted(d.glob("*.toml")):
        rule = read_toml(p)
        for pin, v in rule.get("builds", {}).items():   # type: ignore[union-attr]
            model = v.get("model") if isinstance(v, Mapping) else v
            units = v.get("units", rule.get("units")) if isinstance(v, Mapping) else rule.get("units")
            if "chat" not in rule.get("families", ()):          # type: ignore[operator]
                out[pin] = ("none", "")
            elif rule.get("chat_render") == "receiver":
                out[pin] = ("model", str(model))
            else:
                out[pin] = ("format", str(stored.get(units, "")) if isinstance(stored, Mapping) else "")
    return out


def same_chat_units(a: ChatFormat, b: ChatFormat) -> bool:
    """Whether chat formats ``a`` and ``b`` render a stage-1 chat unit to the same text."""
    from kvt.models.chat import Message, unit_text

    probe = (Message("user", "Q"), Message("assistant", "A", reasoning="R"))
    return unit_text(a, probe) == unit_text(b, probe)


def same_chat_conversations(a: ChatFormat, b: ChatFormat) -> bool:
    """Whether chat formats ``a`` and ``b`` render a whole multi-turn conversation to the same text."""
    from kvt.models.chat import Message, unit_text

    probe = (Message("user", "Q1"), Message("assistant", "A1"), Message("user", "Q2"), Message("assistant", "A2"))
    return unit_text(a, probe) == unit_text(b, probe)


def pool_chat_options(root: Path | None = None) -> dict[str, dict[str, str]]:
    """Pool pin -> the chat options its chats were rendered with (``[builds]`` ``chat_options``, else ``{}``)."""
    from kvt.config.load import config_root, read_toml

    d = (config_root() if root is None else Path(root)) / "pools"
    return {pin: {str(k): str(x) for k, x in (v.get("chat_options", {}) if isinstance(v, Mapping) else {}).items()}
            for p in sorted(d.glob("*.toml")) for pin, v in read_toml(p).get("builds", {}).items()}  # type: ignore[union-attr]


def pool_multichat(root: Path | None = None) -> set[str]:
    """The pool pins whose rule has the ``multichat`` family."""
    from kvt.config.load import config_root, read_toml

    d = (config_root() if root is None else Path(root)) / "pools"
    return {pin for p in sorted(d.glob("*.toml")) for rule in [read_toml(p)]
            if "multichat" in rule.get("families", ()) for pin in rule.get("builds", {})}  # type: ignore[union-attr,operator]


def data_tokenizers(root: Path | None = None) -> dict[str, object]:
    """``configs/data_tokenizers.toml``: ``taskdata`` model and ``benches.<bench>`` = data pin -> generating model."""
    from kvt.config.load import config_root, read_toml

    p = (config_root() if root is None else Path(root)) / "data_tokenizers.toml"
    return read_toml(p) if p.is_file() else {}


def check_data_tokenizers(pair: PairConfig, *, eval_ids: Iterable[str], models: Mapping[str, ModelSpec],
                          prompts: Mapping[str, PromptSetConfig], evals: EvalRegistry, rules: GlobalsConfig,
                          fingerprint: Callable[[ModelSpec], str], root: Path | None = None) -> list[str]:
    """Problems where a data source a pair reads was not counted with the RECEIVER's tokenizer.

    Tokenizers compare by ``(tokenizer_id, revision)``, else by fingerprint; an uncached pinned tokenizer raises
    (the caller reports it as unchecked)."""
    from kvt.config.load import load_models, unfilled_slots

    every = {**load_models(root=root), **models}
    rcv = every[pair.receiver]
    builds, dt, chats = pool_builds(root), data_tokenizers(root), pool_chat_formats(root)
    multi, chat_opts = pool_multichat(root), pool_chat_options(root)
    recorded = dt.get("fingerprints", {})
    out: list[str] = []

    def fp_of(spec: ModelSpec) -> str:
        """The recorded fingerprint of ``spec``, else ``fingerprint(spec)``."""
        got = recorded.get(spec.name) if isinstance(recorded, Mapping) else None
        return str(got) if got else fingerprint(spec)

    def same(spec: ModelSpec) -> bool:
        if (spec.tokenizer_id, spec.tokenizer_revision) == (rcv.tokenizer_id, rcv.tokenizer_revision):
            return True
        return fp_of(spec) == fp_of(rcv)

    def counted_by(model: str, what: str) -> None:
        if model not in every:
            out.append(f"{what}: counted with {model!r}, which is no configured model")
        elif not same(every[model]):
            out.append(f"{what} was counted with {model}'s tokenizer, not the receiver {rcv.name}'s (decision 4: "
                       "build the pair's own pin and name it in the pair's [data] / the recipe)")

    def taskdata(pin: str, what: str) -> None:
        table = dt.get("taskdata", "")
        model = table.get(pin, "") if isinstance(table, Mapping) else table
        if not model:
            out.append(f"{what}: task pin {pin!r} has no generating model in configs/data_tokenizers.toml")
        else:
            counted_by(str(model), what)

    def pool(name: str, what: str) -> None:
        if name not in builds:
            out.append(f"{what}: pool pin {name!r} is built by no configs/pools/*.toml [builds] rule")
            return
        counted_by(builds[name], f"{what}: pool {name}")
        from kvt.models.chat import chat_format, for_spec

        how, who = chats[name]
        if how == "none":
            return
        if how == "model" and who in every:
            opts = chat_opts.get(name, {})
            if opts != dict(rcv.chat_options):
                out.append(f"{what}: pool {name} rendered its chats with chat_options {opts} (configs/pools [builds]), "
                           f"not the receiver {rcv.name}'s {dict(rcv.chat_options)}: build a new pin with the "
                           "receiver's options and name it in the pair's [data]")
                return
            fmt, label = chat_format(every[who].chat, opts), f"{who}'s chat format"
        elif how == "format" and who:
            fmt, label = chat_format(who, {}), f"the {who} chat format (its units pin's)"
        else:
            out.append(f"{what}: pool {name} records no chat format for its chat units")
            return
        if not same_chat_units(fmt, for_spec(rcv)):
            out.append(f"{what}: pool {name} renders its chat docs in {label}, not the receiver {rcv.name}'s (decision "
                       "6: chats in the receiver's own template; use its generic-mix-v2 build)")
        if name in multi and not same_chat_conversations(fmt, for_spec(rcv)):
            out.append(f"{what}: pool {name} renders its multichat docs in {label}, not the receiver {rcv.name}'s "
                       "multi-turn layout (decision 6: chats in the receiver's own template; use its own build)")

    def prompt_set(name: str, what: str) -> None:
        ps = prompts.get(name)
        if ps is None:
            return                                                          # check_job reports the unknown set
        ct = ps.provenance.count_tokenizer
        pins = [v for k, v in ct.items() if k != "fingerprint" and TOKENIZER_PIN.match(v)]
        if not pins and "fingerprint" not in ct:
            out.append(f"{what}: prompt set {name} records no count tokenizer")
        other = []
        for pin in dict.fromkeys(pins):
            tid, rev = pin.split("@")
            spec = next((m for m in every.values() if (m.tokenizer_id, m.tokenizer_revision) == (tid, rev)), None)
            if spec is None:
                out.append(f"{what}: prompt set {name} was counted with {pin}, the tokenizer of no configured model")
            elif not same(spec):
                other.append(f"{spec.name} ({pin})")
        if other:
            out.append(f"{what}: prompt set {name} was counted with {', '.join(other)}, not the receiver {rcv.name}'s "
                       "tokenizer (decision 4: build the pair's own set, name it in [data])")
        if "fingerprint" in ct and ct["fingerprint"] != fp_of(rcv):
            out.append(f"{what}: prompt set {name} records tokenizer fingerprint {ct['fingerprint']}, the receiver "
                       f"{rcv.name}'s is {fp_of(rcv)}")

    for name, entry in pair.maps.items():
        what, m = f"map {name}", entry.method
        out += [f"{what}: unfilled pair data slot {s} (the pair TOML needs [data])" for s in unfilled_slots(m)]
        docs = getattr(m.stage1, "docs", None)
        if docs is not None and docs.name not in ("{pool}",):
            if docs.source == "pool":
                pool(docs.name, f"{what} stage 1")
            elif docs.source == "task":
                taskdata(docs.name, f"{what} stage 1: task data {docs.name}")
        data = getattr(m.stage2, "data", None)
        if isinstance(data, SelfStudyData) and data.prompts != "{prompts}":
            prompt_set(data.prompts, f"{what} stage 2")
        elif isinstance(data, TraceData):
            taskdata(m.stage1.docs.name, f"{what} stage 2: task {data.task} traces")
        elif isinstance(data, MixedData):
            if data.generic.prompts != "{prompts}":
                prompt_set(data.generic.prompts, f"{what} stage 2 generic")
            for trace in data.traces:
                assert trace.task_pin is not None
                taskdata(trace.task_pin, f"{what} stage 2: task {trace.task} traces")
        elif isinstance(data, CorpusData) and data.source == "pool":
            pool(data.name, f"{what} stage 2 corpus")
    for name, entry in pair.controls.items():
        data = entry.control.data
        taskdata(data.task, f"control {name}: task {getattr(entry.control, 'task', '?')}")
    gen = dt.get("benches", {})
    for e in dict.fromkeys(eval_ids):
        spec = evals.evals.get(e)
        if spec is None or not isinstance(gen, Mapping) or spec.bench not in gen:
            continue
        pin = rules.bench(spec.bench).get("pin")
        model = gen[spec.bench].get(pin) if isinstance(gen[spec.bench], Mapping) else None
        if model is None:
            out.append(f"eval {e}: bench {spec.bench} pin {pin!r} has no generating model in configs/data_tokenizers.toml")
        else:
            counted_by(str(model), f"eval {e}: {spec.bench} set {pin}")
    return list(dict.fromkeys(out))


def validate_all(*, root: Path | None = None, fingerprints: Mapping[str, str] | None = None) -> None:
    """Load every config of ``configs/`` (or ``root``) and run every check; raises on the first broken file."""
    from kvt.config import load as L

    models = L.load_models(root=root)
    rules = L.load_globals(root=root)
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
