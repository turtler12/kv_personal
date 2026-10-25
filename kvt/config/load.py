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
  value (any type); other strings are ``str.format``-ed. A recipe names a template with ``tasks = [...]`` (below).
* **Pair data slots** (:data:`PAIR_SLOTS`; lily-merge 2026-10-23). A preset value that is exactly ``"{pool}"`` or
  ``"{prompts}"`` is NOT a task column: it is the pair's own pin, filled from the pair's ``[data]`` table when a pair
  resolves the recipe (:func:`load_pair`). Without a pair (``load_method``, ``load_recipes``) it stays unfilled, and
  using an unfilled slot raises (``kvt.config.validate.check_data_tokenizers``, ``kvt.fit``).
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
  ``adapter`` must name an entry of ``kvt.models.ADAPTERS`` (its class validates ``adapter_options`` with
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
* ``evals/*.toml``: one table per DATASET, ``[<dataset>]``: ``modes`` (its thinking modes, ``["off"]`` /
  ``["on"]`` / ``["off", "on"]``), ``input`` / ``output`` (``"short"`` | ``"long"``; on the dataset's own table,
  never in ``[defaults]``) and the :class:`EvalSpec` fields shared by its modes (prompt templates
  in ``[<dataset>.prompt]``); ``[<dataset>.off]`` / ``[<dataset>.on]`` hold the fields of that mode (they win over the
  shared ones; ``prompt`` merges field by field), ``[<dataset>.traces]`` its optional trace protocol (with its fixed
  ``think``). The file's optional ``[defaults]`` (shared) and ``[defaults.off]`` / ``[defaults.on]`` /
  ``[defaults.traces]`` sit below the dataset's own tables, and may come from an ``extends`` base (``_*.toml``,
  holding only ``defaults``). Each mode resolves to the eval ``<dataset>@<mode>``, the traces to ``<dataset>@traces``
  (``id``, ``dataset``, ``think`` are derived, never written). An optional ``[suites]`` table maps names to arrays of
  datasets and pinned evals. Dataset and suite names must be unique across files. Every ``scorer`` must name a
  ``kvt.scoring.base.SCORERS`` entry (or ``"none"``).
* ``recipes.toml`` (+ ``recipes_legacy.toml``, finished experiments' recipes): the named map / control recipes every
  pair shares (a pipeline job picks them by name). Each
  ``[maps.<name>]`` gives ``preset``, ``evals`` (``"selection"`` | ``"own_task"`` | a list) and an optional
  ``override`` table (default empty) and, for a task template, ``tasks = [<row keys>]``: one entry per task, named by
  the entry key with ``{task}`` replaced (several tasks need ``{task}`` in the key). Each ``[controls.<name>]`` gives
  ``preset`` (``configs/controls``), ``tasks``, ``evals`` and an optional ``override``. ``method`` / ``control`` are
  derived and may not be written.
* ``pairs/<source>__<receiver>.toml``: the :class:`PairConfig` fields that depend on the two models (no ``maps``,
  ``controls``, ``evals`` or ``arms``: pipeline choices) and a REQUIRED ``[data]`` table (``pool``, ``prompts``: the
  pair's own pins, :class:`~kvt.config.schema.PairData`). ``name`` defaults to the stem. :func:`load_pair` resolves the
  recipes a caller names for this pair: preset (filled, pair data slots too), then the pair's ``map_override``, then
  the entry's ``override``. Checks here: the source, receiver and every native model have model files; every backend string
  parses (``"hf"`` | ``"openrouter:<endpoint>"``); an OpenRouter backend names a non-legacy endpoint standing for that
  model (answers: the receiver). Cross-file rules are ``kvt.config.validate``.
* ``pipelines/<name>.toml`` (or any path given to :func:`load_pipeline`): the :class:`PipelineConfig` fields, with
  ``[[jobs]]`` (:class:`JobConfig`: pair, maps, controls, evals, arms, ...) and ``[[plots]]`` arrays of tables.
  ``name`` defaults to the stem; ``[speed]`` is optional; finished pipelines live in ``pipelines/archive/``
  (:func:`pipeline_path`). :func:`load_pipeline_pairs` loads its pairs.
"""

from __future__ import annotations

import copy
import functools
import tomllib
import types
import typing
from collections.abc import Iterable, Mapping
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
PAIR_SLOTS: dict[str, str] = {"{pool}": "pool", "{prompts}": "prompts"}
"""Preset placeholder -> the :class:`~kvt.config.schema.PairData` field that fills it (module doc)."""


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
    """``spec.adapter`` names an entry of ``kvt.models.ADAPTERS``; non-empty ``adapter_options`` are validated
    by the adapter class (``ModelAdapter.check_options``; imported only then, so plain configs load without model code)."""
    from kvt.models import ADAPTERS

    if spec.adapter not in ADAPTERS:
        raise ConfigError(f"model {spec.name}: unknown adapter {spec.adapter!r} (known: {sorted(ADAPTERS)})")
    if not spec.adapter_options:
        return
    from kvt.models import registry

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
    data = read_toml(path)
    try:
        if isinstance(data.get("runner"), dict):
            data = {**data, "runner": _pass_key(data["runner"])}   # type: ignore[arg-type]
        return build(GlobalsConfig, data)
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
        return "{" in v and v not in PAIR_SLOTS
    if isinstance(v, Mapping):
        return any(_is_template(x) for x in v.values())
    if isinstance(v, list):
        return any(_is_template(x) for x in v)
    return False


def _fill_pair(v: object, data: Mapping[str, str]) -> object:
    """``v`` with every pair data slot (:data:`PAIR_SLOTS`) replaced by the pair's pin."""
    if isinstance(v, Mapping):
        return {k: _fill_pair(x, data) for k, x in v.items()}
    if isinstance(v, list):
        return [_fill_pair(x, data) for x in v]
    return data[PAIR_SLOTS[v]] if isinstance(v, str) and v in PAIR_SLOTS else v


def unfilled_slots(m: MethodConfig) -> list[str]:
    """The pair data slots a resolved method still holds (a pair-less load), as ``"<field>={slot}"``."""
    out = []
    docs = getattr(m.stage1, "docs", None)
    if docs is not None and docs.name in PAIR_SLOTS:
        out.append(f"stage1.docs.name={docs.name}")
    data = getattr(m.stage2, "data", None)
    for f in ("prompts", "name"):
        v = getattr(data, f, None)
        if isinstance(v, str) and v in PAIR_SLOTS:
            out.append(f"stage2.data.{f}={v}")
    return out


def _fill(v: object, row: Mapping[str, object], where: str) -> object:
    if isinstance(v, Mapping):
        return {k: _fill(x, row, f"{where}.{k}") for k, x in v.items()}
    if isinstance(v, list):
        return [_fill(x, row, where) for x in v]
    if not isinstance(v, str) or "{" not in v or v in PAIR_SLOTS:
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
def _method_data(preset: str, task: str | None, root: Path | None,
                 data: Mapping[str, str] | None = None) -> dict[str, object]:
    """A preset's data (a task template filled with row ``task``), its pair data slots filled from ``data`` (a pair's
    ``[data]``; None = left unfilled)."""
    path = _dir(root, "methods") / f"{check_name(preset, 'method preset')}.toml"
    out = _instantiate(read_toml(path), task, f"method preset {preset!r}", root)
    return out if data is None else _fill_pair(out, data)  # type: ignore[return-value]


def _build_method(preset: str, data: Mapping[str, object]) -> MethodConfig:
    try:
        return build(MethodConfig, data)
    except ConfigError as e:
        raise ConfigError(f"method preset {preset!r}: {e}") from None


def load_method(preset: str, override: Mapping[str, object] | None = None, *, task: str | None = None,
                root: Path | None = None, data: Mapping[str, str] | None = None) -> MethodConfig:
    """``configs/methods/<preset>.toml`` (a task template filled with row ``task``; pair data slots filled from
    ``data``, else left unfilled) with dotted ``override``."""
    return _build_method(preset, apply_overrides(_method_data(preset, task, root, data), override or {}))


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
_MODES = ("off", "on")
_DATASET_ONLY = ("modes", "input", "output")
"""Dataset-level keys: its thinking modes and its two length tags (only on the dataset's own table)."""


def _dataset_evals(name: str, body: Mapping[str, object], defaults: Mapping[str, object], where: str
                   ) -> tuple[tuple[str, ...], dict[str, dict[str, object]]]:
    """(modes, eval id -> resolved entry) of one dataset table: shared fields = file ``[defaults]`` overlaid by the
    dataset's; each mode (and ``traces``) = the shared fields overlaid by ``[defaults.<mode>]``, then by the dataset's
    ``[<dataset>.<mode>]`` (tables merge recursively: ``prompt`` field by field)."""
    if bad := sorted(set(_DATASET_ONLY) - set(body)):
        raise ConfigError(f"{where}: {bad} must be set on the dataset's own table")
    if bad := sorted(set(_DATASET_ONLY) & set(defaults)):
        raise ConfigError(f"{where}: {bad} are per dataset, never in [defaults]")
    shared = merge_tables({k: v for k, v in defaults.items() if k not in (*_MODES, "traces")},
                          {k: v for k, v in body.items() if k not in (*_MODES, "traces")})
    modes = shared.pop("modes", None)
    if not (isinstance(modes, list) and modes and set(modes) <= set(_MODES) and len(set(modes)) == len(modes)):
        raise ConfigError(f"{where}: modes = a non-empty list of {list(_MODES)}, got {modes!r}")
    for m in _MODES:
        if m in body and m not in modes:
            raise ConfigError(f"{where}: [{name}.{m}] for a mode not in modes {modes}")
    out: dict[str, dict[str, object]] = {}
    for m in (*modes, "traces"):
        if m == "traces" and m not in body:
            continue
        part = merge_tables(defaults.get(m, {}), body.get(m, {}))   # type: ignore[arg-type]
        if bad := sorted(set(part) & {*_DATASET_ONLY, "dataset", "id"}):
            raise ConfigError(f"{where}: {bad} are dataset-level, not in [{name}.{m}]")
        entry = merge_tables(shared, part)
        think = entry.pop("think", None) if m == "traces" else m
        if m != "traces" and "think" in part:
            raise ConfigError(f"{where}: [{name}.{m}] sets think (the mode is the table)")
        eval_id = f"{name}@{m}"
        out[eval_id] = {**entry, "id": eval_id, "dataset": name, "think": think}
    return tuple(modes), out


def load_evals(*, root: Path | None = None) -> EvalRegistry:
    """Every ``configs/evals/*.toml`` merged into one registry (see the module docstring for the file format)."""
    d = _dir(root, "evals")
    evals: dict[str, EvalSpec] = {}
    datasets: dict[str, tuple[str, ...]] = {}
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
        for name, body in data.items():
            if not isinstance(body, Mapping):
                raise ConfigError(f"{p}: top-level {name!r} must be a dataset table")
            if name in datasets:
                raise ConfigError(f"{p}: dataset {name!r} is defined twice")
            check_name(name, "dataset")
            if "@" in name:
                raise ConfigError(f"{p}: dataset name {name!r} may not contain '@'")
            datasets[name], entries = _dataset_evals(name, body, defaults, f"{p}:{name}")
            for eval_id, entry in entries.items():
                evals[eval_id] = _build(EvalSpec, entry, eval_id)
                check_scorer(evals[eval_id])
    return build(EvalRegistry, {"evals": evals, "datasets": datasets, "suites": suites})


def check_scorer(spec: EvalSpec) -> None:
    """``spec.scorer`` is None or a scorer of ``kvt.scoring.base.SCORERS``."""
    from kvt.scoring.base import SCORERS

    if spec.scorer is not None and spec.scorer not in SCORERS:
        raise ConfigError(f"eval {spec.id}: unknown scorer {spec.scorer!r} (known: {sorted(SCORERS)})")


# ------------------------------------------------------------------------------------------------- recipes and pairs
_ENTRY_KEYS = frozenset({"preset", "override", "evals", "tasks"})
_JOB_FIELDS = ("maps", "controls", "evals", "arms")
"""Pipeline choices a pair file may not hold (SPEC section 2: a pair is what depends on its two models)."""


def _entries(kind: str, name: str, body: object) -> list[tuple[str, str | None, dict]]:
    """A ``[maps.<name>]`` / ``[controls.<name>]`` recipe expanded over its ``tasks``: (name, task, body)."""
    where, what = f"{kind}.{name}", kind[:-1]
    if not isinstance(body, Mapping):
        raise ConfigError(f"{where}: must be a table")
    derived = "method" if kind == "maps" else "control"
    if derived in body:
        raise ConfigError(f"{where}: {derived} is derived from preset + override; do not write it")
    unknown = sorted(set(body) - _ENTRY_KEYS)
    if unknown or "preset" not in body or "evals" not in body:
        raise ConfigError(f"{where}: needs preset and evals (+ optional override, tasks); unknown key(s) {unknown}")
    if not isinstance(body.get("override", {}), Mapping) or not isinstance(body["preset"], str):
        raise ConfigError(f"{where}: preset must be a string and override a table")
    tasks = body.get("tasks")
    if tasks is None:
        if kind == "controls":
            raise ConfigError(f"{where}: controls are task templates; name the tasks")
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
                       task: str | None = None, root: Path | None = None,
                       data: Mapping[str, str] | None = None) -> MethodConfig:
    """A map's method for one pair: preset (filled with ``task`` and the pair's ``data`` slots) -> the pair's
    ``map_override`` -> ``override``."""
    return _build_method(preset, apply_overrides(apply_overrides(_method_data(preset, task, root, data),
                                                                 map_override), override))


def recipe_table(*, root: Path | None = None) -> dict[str, dict[str, tuple[str | None, dict]]]:
    """``configs/recipes.toml`` + ``recipes_legacy.toml`` expanded over tasks: ``"maps"`` / ``"controls"`` -> name ->
    (task, body)."""
    out: dict[str, dict[str, tuple[str | None, dict]]] = {"maps": {}, "controls": {}}
    for path in (_dir(root, "recipes.toml"), _dir(root, "recipes_legacy.toml")):
        data = read_toml(path) if path.is_file() else {}
        if set(data) - {"maps", "controls"}:
            raise ConfigError(f"{path}: only [maps.<name>] and [controls.<name>] tables, found {sorted(data)}")
        for kind in ("maps", "controls"):
            for key, body in _mapping(data, kind).items():
                for name, task, b in _entries(kind, key, body):
                    if name in out[kind]:
                        raise ConfigError(f"{path}: {kind}.{name} is defined twice")
                    out[kind][name] = (task, b)
    return out


def _map_entry(name: str, task: str | None, b: Mapping[str, object], map_override: Mapping[str, object],
               root: Path | None, data: Mapping[str, str] | None = None) -> MapEntry:
    override = b.get("override", {})
    try:
        method = resolve_map_method(b["preset"], override, map_override=map_override, task=task,  # type: ignore[arg-type]
                                    root=root, data=data)
        return MapEntry(preset=b["preset"], task=task, override=_freeze(override), method=method,  # type: ignore[arg-type]
                        evals=_scope(b))  # type: ignore[arg-type]
    except ConfigError as e:
        raise ConfigError(f"maps.{name}: {e}") from None


def _control_entry(name: str, task: str, b: Mapping[str, object], root: Path | None) -> ControlEntry:
    override = b.get("override", {})
    try:
        control = load_control(b["preset"], override, task=task, root=root)  # type: ignore[arg-type]
        return ControlEntry(preset=b["preset"], task=task, override=_freeze(override),  # type: ignore[arg-type]
                            control=control, evals=_scope(b))  # type: ignore[arg-type]
    except ConfigError as e:
        raise ConfigError(f"controls.{name}: {e}") from None


def load_recipes(*, root: Path | None = None) -> tuple[dict[str, MapEntry], dict[str, ControlEntry]]:
    """Every recipe of ``configs/recipes.toml`` resolved with no pair rule (``validate_all`` checks each resolves)."""
    t = recipe_table(root=root)
    return ({n: _map_entry(n, task, b, {}, root) for n, (task, b) in t["maps"].items()},
            {n: _control_entry(n, task, b, root) for n, (task, b) in t["controls"].items()})  # type: ignore[arg-type]


def _mapping(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    v = data.get(key, {})
    if not isinstance(v, Mapping):
        raise ConfigError(f"{key} must be a table")
    return v  # type: ignore[return-value]


def _pair_data(data: Mapping[str, object]) -> dict[str, str]:
    """The pair TOML's REQUIRED ``[data]`` table (``pool``, ``prompts``: :class:`~kvt.config.schema.PairData`)."""
    pd = data.get("data")
    if not isinstance(pd, Mapping) or set(pd) != {"pool", "prompts"} or not all(isinstance(v, str) for v in pd.values()):
        raise ConfigError("[data] must give exactly pool = <pool pin> and prompts = <prompt set>, the pair's own pins "
                          "(nothing defaults to another model's tokenizer; docs/MIGRATION.md)")
    for v in pd.values():
        check_name(v, "data pin")
    return dict(pd)  # type: ignore[arg-type]


def load_pair(name: str, *, maps: Iterable[str] = (), controls: Iterable[str] = (),
              root: Path | None = None) -> PairConfig:
    """``configs/pairs/<name>.toml`` with the recipes ``maps`` / ``controls`` (``configs/recipes.toml``) resolved for
    it (:class:`PairConfig`); models and backends checked."""
    path = _dir(root, "pairs") / f"{check_name(name, 'pair')}.toml"
    data = _inject(read_toml(path), "name", name, str(path))
    written = [f for f in _JOB_FIELDS if f in data]
    if written:
        raise ConfigError(f"pair {name!r}: {written} are pipeline choices (jobs.maps / controls / evals / arms; "
                          "recipes in configs/recipes.toml), not pair fields")
    maps, controls = tuple(dict.fromkeys(maps)), tuple(dict.fromkeys(controls))
    try:
        table = recipe_table(root=root) if maps or controls else {"maps": {}, "controls": {}}
        for kind, want in (("maps", maps), ("controls", controls)):
            unknown = [w for w in want if w not in table[kind]]
            if unknown:
                raise ConfigError(f"unknown {kind[:-1]} recipe(s) {unknown} (configs/recipes.toml)")
        mo = _mapping(data, "map_override")
        pd = _pair_data(data)
        data["backends"] = _auto_backends(data, root)
        data["maps"] = {m: _map_entry(m, *table["maps"][m], mo, root, pd) for m in maps}
        data["controls"] = {c: _control_entry(c, *table["controls"][c], root) for c in controls}  # type: ignore[arg-type]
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


def _auto_backends(data: Mapping[str, object], root: Path | None) -> dict[str, object]:
    """The pair TOML's ``[backends]`` with every ``"auto"`` resolved (:class:`~kvt.config.schema.BackendsConfig`):
    ``"openrouter:<ModelSpec.openrouter>"`` when the model card names its pinned endpoint, else ``"hf"`` (a model
    without a file stays ``"auto"``: the missing file is reported)."""
    b = dict(_mapping(data, "backends"))

    def res(spec: object, model: object) -> object:
        if spec != "auto" or not isinstance(model, str) or not (_dir(root, "models") / f"{model}.toml").is_file():
            return spec
        ep = load_model(model, root=root).openrouter
        return "hf" if ep is None else f"openrouter:{ep}"

    if "answers" in b:
        b["answers"] = res(b["answers"], data.get("receiver"))
    if isinstance(b.get("natives"), Mapping):
        b["natives"] = {m: res(s, m) for m, s in b["natives"].items()}   # type: ignore[union-attr]
    return b


def _check_backends(pair: PairConfig, root: Path | None) -> None:
    """Every backend parses and names a non-legacy endpoint of its own model."""
    b = pair.backends
    wants = {"answers": (b.answers, pair.receiver), **{f"native:{m}": (s, m) for m, s in b.natives.items()}}
    endpoints = load_endpoints(root=root) if any(s != "hf" for s, _ in wants.values()) else {}
    for art, (spec, model) in wants.items():
        ep = BackendId.parse(spec, endpoints).endpoint
        if ep is None:
            continue
        if ep.legacy:
            raise ConfigError(f"pair {pair.name!r}: {art} backend {spec!r} names a legacy (read-only) endpoint")
        if ep.model != model:
            raise ConfigError(f"pair {pair.name!r}: {art} backend {spec!r} stands for {ep.model!r}, not {model!r}")


# ------------------------------------------------------------------------------------------------- pipelines
def _pass_key(data: dict[str, object]) -> dict[str, object]:
    """TOML ``pass`` (a Python keyword) -> the ``pass_`` field."""
    if "pass" in data:
        if "pass_" in data:
            raise ConfigError("both pass and pass_ given")
        data = {**{k: v for k, v in data.items() if k != "pass"}, "pass_": data["pass"]}
    return data


def pipeline_path(name: str, *, root: Path | None = None) -> Path:
    """``pipelines/<name>.toml``, else the finished one in ``pipelines/archive/``."""
    d = _dir(root, "pipelines")
    for p in (d / f"{check_name(name, 'pipeline')}.toml", d / "archive" / f"{name}.toml"):
        if p.is_file():
            return p
    raise ConfigError(f"no pipeline {name!r} in {d} or {d / 'archive'}")


def _job_defaults(job: Mapping[str, object]) -> dict[str, object]:
    """Default arms: both natives, every map / control of the job and the receiver's q-only line."""
    arms = ["native:source", *(["map:*"] if job.get("maps") else []), *(["control:*"] if job.get("controls") else []),
            "native:receiver", "qonly:receiver"]
    return {"arms": arms, **job}


def load_pipeline(path: Path) -> PipelineConfig:
    """A pipeline TOML (``configs/pipelines/<name>.toml`` or e.g. ``tests/e2e/tiny.toml``); a job without ``evals`` /
    ``think`` gets the pipeline's, retries come from globals ``[runner]``, no ``[[plots]]`` = one plot per pair."""
    path = Path(path)
    data = _pass_key(_inject(read_toml(path), "name", check_name(path.stem, "pipeline"), str(path)))
    if "retries" not in data or "retry_backoff_s" not in data:
        runner = load_globals(root=path.parent.parent if path.parent.name == "pipelines" else None).runner
        data = {"retries": runner.retries, "retry_backoff_s": list(runner.retry_backoff_s), **data}
    jobs = data.get("jobs")
    if isinstance(jobs, list):                      # a job without its own evals / think runs the pipeline's
        jobs = data["jobs"] = [_job_defaults(j) if isinstance(j, Mapping) else j for j in jobs]
        for what in ("evals", "think"):
            default = data.get(what, [])
            for i, job in enumerate(jobs):
                if isinstance(job, Mapping) and what not in job:
                    if not default:
                        raise ConfigError(f"pipeline {path}: jobs[{i}] ({job.get('pair')}) has no {what}: set the "
                                          f"job's {what} or the pipeline's {what}")
                    jobs[i] = {**job, what: default}
        if "plots" not in data:
            pairs = dict.fromkeys(j.get("pair") for j in jobs if isinstance(j, Mapping))
            data["plots"] = [{"name": p, "pairs": [p], "arms": ["natives", "generic", "qonly"]} for p in pairs]
    try:
        pipe = build(PipelineConfig, data)
    except ConfigError as e:
        raise ConfigError(f"pipeline {path}: {e}") from None
    for plot in pipe.plots:
        check_name(plot.name, "plot")
    return pipe


def load_pipeline_pairs(pipe: PipelineConfig, *, root: Path | None = None) -> dict[str, PairConfig]:
    """The pairs of ``pipe``'s jobs and plots that have a config file, each with the recipes its jobs name
    resolved."""
    want: dict[str, tuple[dict[str, None], dict[str, None]]] = {}
    for j in pipe.jobs:
        m, c = want.setdefault(j.pair, ({}, {}))
        m.update(dict.fromkeys(j.maps))
        c.update(dict.fromkeys(j.controls))
    for plot in pipe.plots:
        for p in plot.pairs:
            want.setdefault(p, ({}, {}))
    have = _dir(root, "pairs")
    return {n: load_pair(n, maps=m, controls=c, root=root) for n, (m, c) in want.items()
            if (have / f"{n}.toml").is_file()}
