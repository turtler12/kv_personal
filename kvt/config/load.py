"""TOML -> frozen config dataclasses (``kvt.config.schema``).

Mechanics shared by every config kind:

* **extends.** A top-level ``extends = "<stem>"`` (or a list of stems, merged in order) names other TOMLs in the same
  directory. The chain is merged base first, child wins. Tables merge recursively, except that a child table whose
  ``kind`` differs from the base table's ``kind`` (both set) replaces it. Arrays and scalars replace. Cycles are
  refused.
* **Task templates** (SPEC section 2). A method or control preset whose values contain ``{column}`` placeholders is a
  task template: it is filled from one row of ``methods/_tasks.toml`` (the per-bench table: ``{task}`` = the row key,
  plus its columns), merged with the template's own optional ``[tasks.<key>]`` row (per-template columns; when the
  table exists it lists the tasks the template supports). A value that is exactly ``"{column}"`` takes the column's
  value (any type); other strings are ``str.format``-ed. A pair names a template with ``tasks = [...]`` (below).
* **Globals.** ``globals.toml`` (:class:`GlobalsConfig`) is loaded once per root (:func:`load_globals`).
* **Dotted overrides** (:func:`apply_overrides`): ``{"stage1.docs.context_len": 31488}`` sets one leaf. A table value
  merges into the table already there, under the same ``kind`` rule. Every intermediate segment must already exist as
  a table; an unknown leaf is caught by :func:`build`.
* **None.** TOML has no null. A field annotated ``X | None`` is set to None by writing the string ``"none"`` (JSON
  ``null`` is accepted too). Optional fields are never filled in when omitted. So ``"none"`` is never a valid name:
  :func:`check_name` refuses it for models, pairs, presets, pipelines, endpoints, evals, suites, maps, controls and
  plots (DECISIONS #11).
* **Strict building** (:func:`build`): unknown keys and missing required fields raise :class:`ConfigError` with the
  dotted path. Unions of config classes (stage 1, stage 2, data, controls) dispatch on their ``kind`` key. The
  dataclasses then coerce (lists -> tuples, tables -> FrozenMap, int -> float) and validate themselves.
* **Canonical JSON** is :func:`kvt.config.keys.canonical_json`; :func:`to_dict` is the same plain form, which round
  trips through :func:`build`.

Files under :func:`config_root` (``configs/``). A stem starting with ``_`` is an ``extends`` base only and is never
loaded on its own.

* ``models/<name>.toml``: the :class:`ModelSpec` fields. ``name`` defaults to the stem (if given it must equal it).
  ``sampling.think`` / ``sampling.nothink`` (the card's profiles) write out every :class:`Sampling` field.
  ``adapter`` must name an entry of ``kvt.models.registry.ADAPTERS`` (its class validates ``adapter_options`` with
  ``ModelAdapter.check_options``); ``chat`` must name a format in
  ``kvt.models.chat.FORMATS``, which supports a thinking toggle when ``thinking = "toggle"`` and has reasoning
  markers unless ``thinking = "never"``.
* ``openrouter.toml``: one table per endpoint, ``["<name>"]``, holding the :class:`OpenRouterEndpoint` fields except
  ``name`` (``legacy`` is optional, default false).
* ``prompts/<name>.toml``: the :class:`PromptSetConfig` fields; ``name`` defaults to the stem.
* ``methods/<preset>.toml``: the :class:`MethodConfig` fields (``seed``, ``[stage1]`` and ``[stage2]``, each with
  its ``kind``). Write ``stage2 = "none"`` for a stage-1-only method. ``methods/_tasks.toml``: the per-bench table of
  the task templates (``<preset>-task.toml``).
* ``controls/<preset>.toml``: one control task template (dispatched on ``kind``; ``_*.toml`` = shared bases).
* ``evals/*.toml``: one table per eval, ``[<eval id>]``, holding the :class:`EvalSpec` fields except ``id``; its
  prompt templates are the sub-table ``[<eval id>.prompt]``, merged field by field over ``[defaults.prompt]``. An
  optional ``[defaults]`` table fills fields the entries leave out (tables merge recursively), and may come from an
  ``extends`` base (``_*.toml``, holding only ``defaults``). An optional ``[suites]`` table maps names to eval-id arrays. Eval ids and
  suite names must be unique across files. Every ``scorer`` must name a ``kvt.scoring.base.SCORERS`` entry (or
  ``"none"``).
* ``pairs/<source>__<receiver>.toml``: the :class:`PairConfig` fields. ``name`` defaults to the stem. Each
  ``[maps.<name>]`` gives ``preset``, ``evals`` (``"selection"`` | ``"own_task"`` | a list), an optional ``override``
  table (default empty), an optional ``legacy_run_key`` (default none; read-only migrated maps, :class:`MapEntry`) and,
  for a task template, ``tasks = [<row keys>]``: one entry per task, named by the entry key with ``{task}`` replaced
  (several tasks need ``{task}`` in the key). ``method`` is derived and may not be written: preset (filled), then the
  pair's ``map_override``, then its ``stage1_context_len`` remap, then the entry's ``override``. Each
  ``[controls.<name>]`` gives ``preset`` (``configs/controls``), ``tasks``, ``evals`` and an optional ``override``;
  ``control`` is derived. Checks here: the source, receiver and every native model have
  model files; every backend string parses (``"hf"`` | ``"openrouter:<endpoint>"``); an OpenRouter backend names a
  non-legacy endpoint standing for that model (answers: the receiver); each ``legacy`` set names known endpoints of its
  model and a model with a native backend. Cross-file rules (evals, arms, lengths, thinking, tokenizers) are
  ``kvt.config.validate.check_pair``.
* ``pipelines/<name>.toml`` (or any path given to :func:`load_pipeline`): the :class:`PipelineConfig` fields, with
  ``[[jobs]]`` and ``[[plots]]`` arrays of tables. ``name`` defaults to the stem; ``[speed]`` is optional.
"""

from __future__ import annotations

import copy
import functools
import tomllib
import types
import typing
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Literal, TypeVar

from kvt import paths
from kvt.config.keys import plain
from kvt.config.schema import (
    BackendId,
    ConfigError,
    ControlConfig,
    ControlEntry,
    EvalRegistry,
    EvalSpec,
    FrozenMap,
    GlobalsConfig,
    LoraKLControl,
    MapEntry,
    MethodConfig,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
    PromptSetConfig,
    Sampling,
    SftControl,
)

T = TypeVar("T")
NONE = "none"   # the TOML spelling of None for ``X | None`` fields


# ------------------------------------------------------------------------------------------------- files
def config_root() -> Path:
    """The repo's ``configs/`` directory."""
    return paths.configs_dir()


def check_name(name: object, what: str) -> str:
    """A config name: a non-empty string without path separators, not starting with ``.`` / ``_``, never ``"none"``
    (the TOML spelling of None, DECISIONS #11)."""
    if not isinstance(name, str) or not name or any(c in name for c in "/\\\0") or name.startswith((".", "_")) \
            or name == NONE:
        raise ConfigError(f"bad {what} name {name!r}")
    return name


def merge_tables(base: Mapping[str, object], child: Mapping[str, object]) -> dict[str, object]:
    """``child`` over ``base``: tables merge recursively unless both set a ``kind`` and they differ (then the child
    replaces)."""
    out = {k: copy.deepcopy(v) for k, v in base.items()}
    for k, v in child.items():
        b = out.get(k)
        kinds = (v.get("kind"), b.get("kind")) if isinstance(v, Mapping) and isinstance(b, Mapping) else None
        if kinds is not None and (None in kinds or kinds[0] == kinds[1]):
            out[k] = merge_tables(b, v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path, chain: tuple[Path, ...]) -> dict[str, object]:
    key = path.resolve()
    if key in chain:
        raise ConfigError(f"extends cycle: {' -> '.join(str(p) for p in (*chain, key))}")
    if not path.is_file():
        raise ConfigError(f"no config file {path}")
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    ext = data.pop("extends", None)
    if ext is None:
        return data
    base: dict[str, object] = {}
    for stem in [ext] if isinstance(ext, str) else ext:
        if not isinstance(stem, str) or not stem or any(c in stem for c in "/\\\0") or stem.startswith("."):
            raise ConfigError(f"{path}: extends must name file stems in the same directory, got {ext!r}")
        base = merge_tables(base, _read(path.with_name(f"{stem}.toml"), (*chain, key)))
    return merge_tables(base, data)


def read_toml(path: Path) -> dict[str, object]:
    """One TOML file with its ``extends`` chain merged (child wins, tables merged recursively)."""
    return _read(Path(path), ())


def apply_overrides(data: Mapping[str, object], overrides: Mapping[str, object]) -> dict[str, object]:
    """``{"stage1.docs.context_len": 31488}`` style dotted overrides; unknown intermediate paths raise."""
    out = merge_tables({}, data)
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        if not all(parts):
            raise ConfigError(f"override {dotted!r}: empty path segment")
        node: dict[str, object] = out
        for i, seg in enumerate(parts[:-1]):
            nxt = node.get(seg)
            if not isinstance(nxt, dict):
                where = ".".join(parts[: i + 1])
                raise ConfigError(f"override {dotted!r}: {where!r} is not a table in the config")
            node = nxt
        node.update(merge_tables(node, {parts[-1]: _thaw(value)}))
    return out


def _thaw(v: object) -> object:
    """Plain mutable copy (override values may arrive as FrozenMap / tuples)."""
    if isinstance(v, Mapping):
        return {k: _thaw(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_thaw(x) for x in v]
    return v


def _freeze(v: object) -> object:
    """Deep immutable copy (recorded override values)."""
    if isinstance(v, Mapping):
        return FrozenMap({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, list | tuple):
        return tuple(_freeze(x) for x in v)
    return v


# ------------------------------------------------------------------------------------------------- build
def _args(tp: object) -> tuple[object, ...]:
    if typing.get_origin(tp) in (typing.Union, types.UnionType):
        return typing.get_args(tp)
    return (tp,)


def _dataclass_arms(tp: object) -> list[type]:
    return [a for a in _args(tp) if isinstance(a, type) and is_dataclass(a)]


def _accepts_none_string(args: tuple[object, ...]) -> bool:
    return any(typing.get_origin(a) is Literal and NONE in typing.get_args(a) for a in args)


def _kind_of(cls: type) -> object:
    for f in fields(cls):
        if f.name == "kind":
            return f.default
    return MISSING


def _pick(arms: list[type], data: Mapping[str, object], where: str) -> type:
    if len(arms) == 1:
        return arms[0]
    kinds = {_kind_of(c): c for c in arms}
    kind = data.get("kind")
    if kind not in kinds:
        known = sorted(str(k) for k in kinds)
        raise ConfigError(f"{where}: needs kind = one of {known}, got {kind!r}")
    return kinds[kind]


def _value(v: object, tp: object, where: str) -> object:
    args = _args(tp)
    optional = type(None) in args
    if v is None or (optional and v == NONE and not _accepts_none_string(args)):
        if not optional:
            raise ConfigError(f"{where}: may not be none")
        return None
    arms = _dataclass_arms(tp)
    if arms:
        if any(isinstance(v, a) for a in arms):
            return v
        if isinstance(v, Mapping):
            return _build(_pick(arms, v, where), v, where)
        raise ConfigError(f"{where}: expected a table, got {v!r}")
    origin, targs = typing.get_origin(tp), typing.get_args(tp)
    if origin is Mapping and isinstance(v, Mapping) and _dataclass_arms(targs[1]):
        return {k: _value(x, targs[1], f"{where}.{k}") for k, x in v.items()}
    if origin is tuple and isinstance(v, list | tuple) and len(targs) == 2 and targs[1] is Ellipsis \
            and _dataclass_arms(targs[0]):
        return tuple(_value(x, targs[0], f"{where}[{i}]") for i, x in enumerate(v))
    return v


def _build(cls: type[T], data: Mapping[str, object], where: str) -> T:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where or cls.__name__}: expected a table, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in fields(cls)]  # type: ignore[arg-type]
    label = where or cls.__name__
    unknown = sorted(set(data) - set(names))
    if unknown:
        raise ConfigError(f"{label}: unknown key(s) {unknown} for {cls.__name__} (allowed: {sorted(names)})")
    missing = [f.name for f in fields(cls)  # type: ignore[arg-type]
               if f.name not in data and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise ConfigError(f"{label}: missing required key(s) {missing} for {cls.__name__}")
    kwargs = {k: _value(v, hints[k], f"{where}.{k}" if where else k) for k, v in data.items()}
    try:
        return cls(**kwargs)
    except ConfigError as e:
        if not where:
            raise
        raise ConfigError(f"{where}: {e}") from None


def build(cls: type[T], data: Mapping[str, object]) -> T:
    """Construct ``cls`` (recursively, unions dispatched on ``kind``); unknown or missing keys raise ConfigError."""
    return _build(cls, data, "")


def to_dict(obj: object) -> dict[str, object]:
    """Plain JSON-able dict of a config dataclass (tuples -> lists, FrozenMap -> dict); round-trips through build."""
    d = plain(obj)
    if not isinstance(d, dict):
        raise TypeError(f"to_dict needs a dataclass or mapping, got {type(obj).__name__}")
    return d


def _inject(data: dict[str, object], key: str, value: str, where: str) -> dict[str, object]:
    if key in data and data[key] != value:
        raise ConfigError(f"{where}: {key} = {data[key]!r} must equal {value!r}")
    return {**data, key: value}


def _dir(root: Path | None, sub: str) -> Path:
    return (config_root() if root is None else Path(root)) / sub


# ------------------------------------------------------------------------------------------------- models
def check_chat(spec: ModelSpec) -> None:
    """``spec.chat`` names a format of ``kvt/models/chat.py`` that can serve ``spec.thinking``: a toggle model needs a
    format with a thinking toggle, and every model that thinks needs the format's reasoning markers."""
    from kvt.models.chat import FORMATS

    if spec.chat not in FORMATS:
        raise ConfigError(f"model {spec.name}: unknown chat format {spec.chat!r} (known: {sorted(FORMATS)})")
    fmt = FORMATS[spec.chat]
    if spec.thinking == "toggle" and not fmt.supports_thinking:
        raise ConfigError(f"model {spec.name}: thinking 'toggle' but chat format {spec.chat!r} has no toggle")
    if spec.thinking != "never" and not fmt.think_open:
        raise ConfigError(f"model {spec.name}: thinking {spec.thinking!r} but chat format {spec.chat!r} has no "
                          f"reasoning markers")


def check_adapter(spec: ModelSpec) -> None:
    """``spec.adapter`` names an entry of ``kvt.models.registry.ADAPTERS``; non-empty ``adapter_options`` are validated
    by the adapter class (``ModelAdapter.check_options``; imported only then, so plain configs load without model code)."""
    from kvt.models import registry

    if spec.adapter not in registry.ADAPTERS:
        raise ConfigError(f"model {spec.name}: unknown adapter {spec.adapter!r} (known: {sorted(registry.ADAPTERS)})")
    if not spec.adapter_options:
        return
    try:
        registry.adapter_class(spec.adapter).check_options(dict(spec.adapter_options))
    except (TypeError, ValueError) as e:
        raise ConfigError(f"model {spec.name}: adapter_options: {e}") from None


def load_model(name: str, *, root: Path | None = None) -> ModelSpec:
    """``configs/models/<name>.toml``."""
    path = _dir(root, "models") / f"{check_name(name, 'model')}.toml"
    data = _inject(read_toml(path), "name", name, str(path))
    spec = _build(ModelSpec, data, "")
    every = {f.name for f in fields(Sampling)}   # a card profile is written out in full, no-op values included
    for mode, table in dict(data["sampling"]).items():   # type: ignore[call-overload]
        if every - set(table):
            raise ConfigError(f"{path}: sampling.{mode} must write every field (missing {sorted(every - set(table))})")
    check_adapter(spec)
    check_chat(spec)
    return spec


def load_models(*, root: Path | None = None) -> dict[str, ModelSpec]:
    """Every model file (``_*.toml`` bases skipped), by name."""
    d = _dir(root, "models")
    return {p.stem: load_model(p.stem, root=root) for p in sorted(d.glob("*.toml")) if not p.stem.startswith("_")}


def load_endpoints(*, root: Path | None = None) -> dict[str, OpenRouterEndpoint]:
    """``configs/openrouter.toml``: one table per named endpoint."""
    path = (config_root() if root is None else Path(root)) / "openrouter.toml"
    out: dict[str, OpenRouterEndpoint] = {}
    for name, body in read_toml(path).items():
        check_name(name, "endpoint")
        if not isinstance(body, Mapping):
            raise ConfigError(f"{path}: top-level {name!r} must be an endpoint table")
        out[name] = _build(OpenRouterEndpoint, _inject(dict(body), "name", name, f"{path}:{name}"), name)
    return out


# ------------------------------------------------------------------------------------------------- prompt sets
def load_prompts(name: str, *, root: Path | None = None) -> PromptSetConfig:
    """``configs/prompts/<name>.toml``."""
    path = _dir(root, "prompts") / f"{check_name(name, 'prompt set')}.toml"
    try:
        return _build(PromptSetConfig, _inject(read_toml(path), "name", name, str(path)), "")
    except ConfigError as e:
        raise ConfigError(f"prompt set {name!r}: {e}") from None


def load_prompt_sets(*, root: Path | None = None) -> dict[str, PromptSetConfig]:
    """Every prompt-set file (``_*.toml`` bases skipped), by name."""
    d = _dir(root, "prompts")
    return {p.stem: load_prompts(p.stem, root=root) for p in sorted(d.glob("*.toml")) if not p.stem.startswith("_")}


# ------------------------------------------------------------------------------------------------- globals
@functools.cache
def _globals_at(root: Path) -> GlobalsConfig:
    path = root / "globals.toml"
    try:
        return build(GlobalsConfig, read_toml(path))
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def load_globals(*, root: Path | None = None) -> GlobalsConfig:
    """``configs/globals.toml``, loaded once per config root."""
    return _globals_at((config_root() if root is None else Path(root)).resolve())


# ------------------------------------------------------------------------------------------------- task templates
def task_table(*, root: Path | None = None) -> dict[str, dict[str, object]]:
    """``methods/_tasks.toml``: row key (``bamboo``) -> its columns (the per-bench table of every task template)."""
    rows = read_toml(_dir(root, "methods") / "_tasks.toml")
    if not all(isinstance(r, Mapping) for r in rows.values()):
        raise ConfigError("methods/_tasks.toml: one table per task")
    return rows  # type: ignore[return-value]


def _is_template(v: object) -> bool:
    if isinstance(v, str):
        return "{" in v
    if isinstance(v, Mapping):
        return any(_is_template(x) for x in v.values())
    if isinstance(v, list):
        return any(_is_template(x) for x in v)
    return False


def _fill(v: object, row: Mapping[str, object], where: str) -> object:
    if isinstance(v, Mapping):
        return {k: _fill(x, row, f"{where}.{k}") for k, x in v.items()}
    if isinstance(v, list):
        return [_fill(x, row, where) for x in v]
    if not isinstance(v, str) or "{" not in v:
        return v
    if v.startswith("{") and v.endswith("}") and v[1:-1] in row:
        return row[v[1:-1]]
    try:
        return v.format(**row)
    except (KeyError, IndexError, ValueError) as e:
        raise ConfigError(f"{where}: cannot fill {v!r} from the task row ({e})") from None


def _instantiate(data: dict[str, object], task: str | None, where: str, root: Path | None) -> dict[str, object]:
    """A preset's data, a task template filled from task row ``task`` (module docstring)."""
    local = data.pop("tasks", None)
    if task is None:
        if local is not None or _is_template(data):
            raise ConfigError(f"{where} is a task template: the pair entry must name its tasks")
        return data
    if local is None and not _is_template(data):
        raise ConfigError(f"{where} is not a task template; tasks = [...] needs one")
    if local is not None and (not isinstance(local, Mapping) or task not in local):
        raise ConfigError(f"{where}: no [tasks.{task}] row (template tasks: {sorted(local or {})})")
    table = task_table(root=root)
    if task not in table:
        raise ConfigError(f"{where}: unknown task {task!r} (methods/_tasks.toml: {sorted(table)})")
    row = {"task": task, **table[task], **(local[task] if local is not None else {})}  # type: ignore[index]
    return _fill(data, row, where)  # type: ignore[return-value]


def preset_instances(kind: Literal["methods", "controls"], *, root: Path | None = None) -> list[tuple[str, str | None]]:
    """``(preset, task)`` for every preset of ``configs/<kind>`` (``_*`` bases skipped): a plain preset once with task
    None, a task template once per task it supports (its ``[tasks]`` rows, else every row of ``_tasks.toml``)."""
    out: list[tuple[str, str | None]] = []
    for p in sorted(_dir(root, kind).glob("*.toml")):
        if p.stem.startswith("_"):
            continue
        data = read_toml(p)
        local = data.pop("tasks", None)
        out += [(p.stem, t) for t in (local or task_table(root=root))] if _is_template(data) else [(p.stem, None)]
    return out


# ------------------------------------------------------------------------------------------------- methods
def _method_data(preset: str, task: str | None, root: Path | None) -> dict[str, object]:
    path = _dir(root, "methods") / f"{check_name(preset, 'method preset')}.toml"
    return _instantiate(read_toml(path), task, f"method preset {preset!r}", root)


def _build_method(preset: str, data: Mapping[str, object]) -> MethodConfig:
    try:
        return build(MethodConfig, data)
    except ConfigError as e:
        raise ConfigError(f"method preset {preset!r}: {e}") from None


def load_method(preset: str, override: Mapping[str, object] | None = None, *, task: str | None = None,
                root: Path | None = None) -> MethodConfig:
    """``configs/methods/<preset>.toml`` (a task template filled with row ``task``) with dotted ``override``."""
    return _build_method(preset, apply_overrides(_method_data(preset, task, root), override or {}))


# ------------------------------------------------------------------------------------------------- controls
def load_control(preset: str, override: Mapping[str, object] | None = None, *, task: str | None = None,
                 root: Path | None = None) -> ControlConfig:
    """``configs/controls/<preset>.toml`` (one control task template, dispatched on ``kind``) filled with row ``task``,
    with dotted ``override``."""
    path = _dir(root, "controls") / f"{check_name(preset, 'control preset')}.toml"
    where = f"control preset {preset!r}"
    data = apply_overrides(_instantiate(read_toml(path), task, where, root), override or {})
    try:
        return _value(data, LoraKLControl | SftControl, where)  # type: ignore[return-value]
    except ConfigError as e:
        raise ConfigError(f"{where}: {e}") from None


# ------------------------------------------------------------------------------------------------- evals
def load_evals(*, root: Path | None = None) -> EvalRegistry:
    """Every ``configs/evals/*.toml`` merged into one registry (see the module docstring for the file format)."""
    d = _dir(root, "evals")
    evals: dict[str, EvalSpec] = {}
    suites: dict[str, object] = {}
    for p in sorted(d.glob("*.toml")):
        if p.stem.startswith("_"):
            base = read_toml(p)
            if set(base) - {"defaults"}:
                raise ConfigError(f"{p}: an extends base may hold only [defaults], found {sorted(set(base))}")
            continue
        data = read_toml(p)
        defaults = data.pop("defaults", {})
        file_suites = data.pop("suites", {})
        if not isinstance(defaults, Mapping) or not isinstance(file_suites, Mapping):
            raise ConfigError(f"{p}: [defaults] and [suites] must be tables")
        for name, ids in file_suites.items():
            check_name(name, "suite")
            if name in suites:
                raise ConfigError(f"{p}: suite {name!r} is defined twice")
            suites[name] = ids
        for eval_id, body in data.items():
            if not isinstance(body, Mapping):
                raise ConfigError(f"{p}: top-level {eval_id!r} must be an eval table")
            if eval_id in evals:
                raise ConfigError(f"{p}: eval {eval_id!r} is defined twice")
            check_name(eval_id, "eval")
            entry = _inject(merge_tables(defaults, body), "id", eval_id, f"{p}:{eval_id}")
            evals[eval_id] = _build(EvalSpec, entry, eval_id)
            check_scorer(evals[eval_id])
    return build(EvalRegistry, {"evals": evals, "suites": suites})


def check_scorer(spec: EvalSpec) -> None:
    """``spec.scorer`` is None or a scorer of ``kvt.scoring.base.SCORERS``."""
    from kvt.scoring.base import SCORERS

    if spec.scorer is not None and spec.scorer not in SCORERS:
        raise ConfigError(f"eval {spec.id}: unknown scorer {spec.scorer!r} (known: {sorted(SCORERS)})")


# ------------------------------------------------------------------------------------------------- pairs
_ENTRY_KEYS = frozenset({"preset", "override", "evals", "tasks"})


def _entries(kind: str, name: str, body: object, extra: frozenset[str]) -> list[tuple[str, str | None, dict]]:
    """A pair's ``[maps.<name>]`` / ``[controls.<name>]`` table expanded over its ``tasks``: (name, task, body)."""
    where, what = f"{kind}.{name}", kind[:-1]
    if not isinstance(body, Mapping):
        raise ConfigError(f"{where}: must be a table")
    derived = "method" if kind == "maps" else "control"
    if derived in body:
        raise ConfigError(f"{where}: {derived} is derived from preset + override; do not write it")
    unknown = sorted(set(body) - _ENTRY_KEYS - extra)
    if unknown or "preset" not in body or "evals" not in body:
        raise ConfigError(f"{where}: needs preset and evals (+ optional override, tasks"
                          f"{''.join(', ' + e for e in sorted(extra))}); unknown key(s) {unknown}")
    if not isinstance(body.get("override", {}), Mapping) or not isinstance(body["preset"], str):
        raise ConfigError(f"{where}: preset must be a string and override a table")
    tasks = body.get("tasks")
    if tasks is None:
        return [(check_name(name, what), None, dict(body))]
    if not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks):
        raise ConfigError(f"{where}: tasks must be a non-empty list without duplicates")
    if len(tasks) > 1 and "{task}" not in name:
        raise ConfigError(f"{where}: an entry with several tasks names them with '{{task}}' in its key")
    return [(check_name(name.replace("{task}", t), what), t, dict(body)) for t in tasks]


def _scope(body: Mapping[str, object]) -> object:
    evals = body["evals"]
    return tuple(evals) if isinstance(evals, list) else evals


def resolve_map_method(preset: str, override: Mapping[str, object], *, map_override: Mapping[str, object],
                       stage1_context_len: Mapping[str, int], task: str | None = None,
                       root: Path | None = None) -> MethodConfig:
    """A pair map's method: preset (filled with ``task``) -> ``map_override`` -> ``stage1_context_len`` remap ->
    ``override``."""
    data = apply_overrides(_method_data(preset, task, root), map_override)
    docs = data.get("stage1", {}).get("docs") if isinstance(data.get("stage1"), dict) else None
    if isinstance(docs, dict) and str(docs.get("context_len")) in stage1_context_len:
        docs["context_len"] = stage1_context_len[str(docs["context_len"])]
    return _build_method(preset, apply_overrides(data, override))


def _maps(data: Mapping[str, object], root: Path | None) -> dict[str, MapEntry]:
    out: dict[str, MapEntry] = {}
    for key, body in _mapping(data, "maps").items():
        for name, task, b in _entries("maps", key, body, frozenset({"legacy_run_key"})):
            legacy = b.get("legacy_run_key", NONE)
            override = b.get("override", {})
            method = resolve_map_method(b["preset"], override, map_override=_mapping(data, "map_override"),
                                        stage1_context_len=_mapping(data, "stage1_context_len"), task=task, root=root)
            try:
                out[name] = MapEntry(preset=b["preset"], task=task, override=_freeze(override),  # type: ignore[arg-type]
                                     method=method, legacy_run_key=None if legacy in (NONE, None) else legacy,
                                     evals=_scope(b))  # type: ignore[arg-type]
            except ConfigError as e:
                raise ConfigError(f"maps.{name}: {e}") from None
    return out


def _controls(data: Mapping[str, object], root: Path | None) -> dict[str, ControlEntry]:
    out: dict[str, ControlEntry] = {}
    for key, body in _mapping(data, "controls").items():
        for name, task, b in _entries("controls", key, body, frozenset()):
            if task is None:
                raise ConfigError(f"controls.{key}: controls are task templates; name the tasks")
            override = b.get("override", {})
            control = load_control(b["preset"], override, task=task, root=root)
            try:
                out[name] = ControlEntry(preset=b["preset"], task=task, override=_freeze(override),  # type: ignore[arg-type]
                                         control=control, evals=_scope(b))  # type: ignore[arg-type]
            except ConfigError as e:
                raise ConfigError(f"controls.{name}: {e}") from None
    return out


def _mapping(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    v = data.get(key, {})
    if not isinstance(v, Mapping):
        raise ConfigError(f"{key} must be a table")
    return v  # type: ignore[return-value]


def load_pair(name: str, *, root: Path | None = None) -> PairConfig:
    """``configs/pairs/<name>.toml`` with every map's method resolved; models and backends checked."""
    path = _dir(root, "pairs") / f"{check_name(name, 'pair')}.toml"
    data = _inject(read_toml(path), "name", name, str(path))
    try:
        data["maps"] = _maps(data, root)
        data["controls"] = _controls(data, root)
    except ConfigError as e:
        raise ConfigError(f"pair {name!r}: {e}") from None
    try:
        pair = build(PairConfig, data)
    except ConfigError as e:
        raise ConfigError(f"pair {name!r}: {e}") from None
    for model in (pair.source, pair.receiver, *pair.backends.natives):
        if not (_dir(root, "models") / f"{model}.toml").is_file():
            raise ConfigError(f"pair {name!r}: no model file for {model!r}")
    _check_backends(pair, root)
    return pair


def _check_backends(pair: PairConfig, root: Path | None) -> None:
    """Every backend parses and names a non-legacy endpoint of its own model; legacy sets name known endpoints."""
    b = pair.backends
    wants = {"answers": (b.answers, pair.receiver), **{f"native:{m}": (s, m) for m, s in b.natives.items()}}
    need_eps = any(s != "hf" for s, _ in wants.values()) or bool(b.legacy)
    endpoints = load_endpoints(root=root) if need_eps else {}
    for art, (spec, model) in wants.items():
        ep = BackendId.parse(spec, endpoints).endpoint
        if ep is None:
            continue
        if ep.legacy:
            raise ConfigError(f"pair {pair.name!r}: {art} backend {spec!r} names a legacy (read-only) endpoint")
        if ep.model != model:
            raise ConfigError(f"pair {pair.name!r}: {art} backend {spec!r} stands for {ep.model!r}, not {model!r}")
    for art, names in b.legacy.items():
        if art not in wants:
            raise ConfigError(f"pair {pair.name!r}: legacy {art!r} is not an artifact of this pair "
                              f"(answers or native:<model with a native backend>)")
        for n in names:
            if n not in endpoints:
                raise ConfigError(f"pair {pair.name!r}: legacy {art}: unknown endpoint {n!r}")
            if endpoints[n].model != wants[art][1]:
                raise ConfigError(f"pair {pair.name!r}: legacy {art}: endpoint {n!r} stands for "
                                  f"{endpoints[n].model!r}, not {wants[art][1]!r}")


# ------------------------------------------------------------------------------------------------- pipelines
def load_pipeline(path: Path) -> PipelineConfig:
    """A pipeline TOML (``configs/pipelines/<name>.toml`` or e.g. ``tests/e2e/tiny.toml``)."""
    path = Path(path)
    data = _inject(read_toml(path), "name", check_name(path.stem, "pipeline"), str(path))
    try:
        pipe = build(PipelineConfig, data)
    except ConfigError as e:
        raise ConfigError(f"pipeline {path}: {e}") from None
    for plot in pipe.plots:
        check_name(plot.name, "plot")
    return pipe
