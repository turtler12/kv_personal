"""TOML -> frozen config dataclasses (``kvt.config.schema``).

Mechanics shared by every config kind:

* **extends.** A top-level ``extends = "<stem>"`` names another TOML in the same directory. The chain is merged base
  first, child wins. Tables merge recursively, except that a child table whose ``kind`` differs from the base table's
  ``kind`` replaces it. Arrays and scalars replace. Cycles are refused.
* **Dotted overrides** (:func:`apply_overrides`): ``{"stage1.docs.context_len": 31488}`` sets one leaf. A table value
  merges into the table already there, under the same ``kind`` rule. Every intermediate segment must already exist as
  a table; an unknown leaf is caught by :func:`build`.
* **None.** TOML has no null. A field annotated ``X | None`` is set to None by writing the string ``"none"`` (JSON
  ``null`` is accepted too). Optional fields are never filled in when omitted.
* **Strict building** (:func:`build`): unknown keys and missing required fields raise :class:`ConfigError` with the
  dotted path. Unions of config classes (stage 1, stage 2, data, controls) dispatch on their ``kind`` key. The
  dataclasses then coerce (lists -> tuples, tables -> FrozenMap, int -> float) and validate themselves.
* **Canonical JSON** is :func:`kvt.config.keys.canonical_json`; :func:`to_dict` is the same plain form, which round
  trips through :func:`build`.

Files under :func:`config_root` (``configs/``). A stem starting with ``_`` is an ``extends`` base only and is never
loaded on its own.

* ``models/<name>.toml``: the :class:`ModelSpec` fields. ``name`` defaults to the stem (if given it must equal it).
  ``chat`` must name a format in ``kvt.models.chat.FORMATS``.
* ``openrouter.toml``: one table per endpoint, ``["<name>"]``, holding the :class:`OpenRouterEndpoint` fields except
  ``name``.
* ``methods/<preset>.toml``: the :class:`MethodConfig` fields (``seed``, ``[stage1]`` and ``[stage2]``, each with
  its ``kind``). Write ``stage2 = "none"`` for a stage-1-only method.
* ``evals/*.toml``: one table per eval, ``[<eval id>]``, holding the :class:`EvalSpec` fields except ``id``. An
  optional ``[defaults]`` table fills fields the entries leave out, and may come from an ``extends`` base
  (``_*.toml``, holding only ``defaults``). An optional ``[suites]`` table maps names to eval-id arrays. Eval ids and
  suite names must be unique across files.
* ``pairs/<source>__<receiver>.toml``: the :class:`PairConfig` fields. ``name`` defaults to the stem. Each
  ``[maps.<name>]`` gives ``preset`` and an optional ``override`` table (default empty). ``method`` is derived from
  them and may not be written. ``[controls.<name>]`` tables are full control configs dispatched on ``kind``.
  ``[speed]`` is optional (all ``"auto"``). The source and receiver must have model files, and every backend string
  must parse (``"hf"`` | ``"openrouter:<endpoint>"``).
* ``pipelines/<name>.toml`` (or any path given to :func:`load_pipeline`): the :class:`PipelineConfig` fields, with
  ``[[jobs]]`` and ``[[plots]]`` arrays of tables. ``name`` defaults to the stem; ``[speed]`` is optional.

There is no ``{task}`` templating. Per-bench task presets are written out in full (critic #3), so no value is ever
derived.
"""

from __future__ import annotations

import copy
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
    EvalRegistry,
    EvalSpec,
    FrozenMap,
    MapEntry,
    MethodConfig,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    PipelineConfig,
)

T = TypeVar("T")
NONE = "none"   # the TOML spelling of None for ``X | None`` fields


# ------------------------------------------------------------------------------------------------- files
def config_root() -> Path:
    """The repo's ``configs/`` directory."""
    return paths.configs_dir()


def _stem(name: str, what: str) -> str:
    if not name or any(c in name for c in "/\\\0") or name.startswith((".", "_")):
        raise ConfigError(f"bad {what} name {name!r}")
    return name


def merge_tables(base: Mapping[str, object], child: Mapping[str, object]) -> dict[str, object]:
    """``child`` over ``base``: tables merge recursively unless their ``kind`` differs (then the child replaces)."""
    out = {k: copy.deepcopy(v) for k, v in base.items()}
    for k, v in child.items():
        b = out.get(k)
        if isinstance(v, Mapping) and isinstance(b, Mapping) and v.get("kind", b.get("kind")) == b.get("kind"):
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
    if not isinstance(ext, str) or not ext or any(c in ext for c in "/\\\0") or ext.startswith("."):
        raise ConfigError(f"{path}: extends must name a file stem in the same directory, got {ext!r}")
    base = _read(path.with_name(f"{ext}.toml"), (*chain, key))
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
    """``spec.chat`` names a format of ``kvt/models/chat.py``."""
    from kvt.models.chat import FORMATS

    if spec.chat not in FORMATS:
        raise ConfigError(f"model {spec.name}: unknown chat format {spec.chat!r} (known: {sorted(FORMATS)})")


def load_model(name: str, *, root: Path | None = None) -> ModelSpec:
    """``configs/models/<name>.toml``."""
    path = _dir(root, "models") / f"{_stem(name, 'model')}.toml"
    spec = _build(ModelSpec, _inject(read_toml(path), "name", name, str(path)), "")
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
        if not isinstance(body, Mapping):
            raise ConfigError(f"{path}: top-level {name!r} must be an endpoint table")
        out[name] = _build(OpenRouterEndpoint, _inject(dict(body), "name", name, f"{path}:{name}"), name)
    return out


# ------------------------------------------------------------------------------------------------- methods
def load_method(preset: str, override: Mapping[str, object] | None = None, *, root: Path | None = None) -> MethodConfig:
    """``configs/methods/<preset>.toml`` with dotted ``override`` applied."""
    path = _dir(root, "methods") / f"{_stem(preset, 'method preset')}.toml"
    data = apply_overrides(read_toml(path), override or {})
    try:
        return build(MethodConfig, data)
    except ConfigError as e:
        raise ConfigError(f"method preset {preset!r}: {e}") from None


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
            if name in suites:
                raise ConfigError(f"{p}: suite {name!r} is defined twice")
            suites[name] = ids
        for eval_id, body in data.items():
            if not isinstance(body, Mapping):
                raise ConfigError(f"{p}: top-level {eval_id!r} must be an eval table")
            if eval_id in evals:
                raise ConfigError(f"{p}: eval {eval_id!r} is defined twice")
            entry = _inject(merge_tables(defaults, body), "id", eval_id, f"{p}:{eval_id}")
            evals[eval_id] = _build(EvalSpec, entry, eval_id)
    return build(EvalRegistry, {"evals": evals, "suites": suites})


# ------------------------------------------------------------------------------------------------- pairs
def _map_entry(name: str, body: object, root: Path | None) -> MapEntry:
    where = f"maps.{name}"
    if not isinstance(body, Mapping):
        raise ConfigError(f"{where}: must be a table")
    if "method" in body:
        raise ConfigError(f"{where}: method is derived from preset + override; do not write it")
    unknown = sorted(set(body) - {"preset", "override"})
    if unknown or "preset" not in body:
        raise ConfigError(f"{where}: needs preset (+ optional override); unknown key(s) {unknown}")
    override = body.get("override", {})
    if not isinstance(override, Mapping) or not isinstance(body["preset"], str):
        raise ConfigError(f"{where}: preset must be a string and override a table")
    method = load_method(body["preset"], override, root=root)
    return MapEntry(preset=body["preset"], override=_freeze(override), method=method)  # type: ignore[arg-type]


def load_pair(name: str, *, root: Path | None = None) -> PairConfig:
    """``configs/pairs/<name>.toml`` with every map's method resolved; models and backends checked."""
    path = _dir(root, "pairs") / f"{_stem(name, 'pair')}.toml"
    data = _inject(read_toml(path), "name", name, str(path))
    data.setdefault("speed", {})
    maps = data.get("maps", {})
    if not isinstance(maps, Mapping):
        raise ConfigError(f"{path}: [maps] must be a table")
    data["maps"] = {k: _map_entry(k, v, root) for k, v in maps.items()}
    try:
        pair = build(PairConfig, data)
    except ConfigError as e:
        raise ConfigError(f"pair {name!r}: {e}") from None
    for model in (pair.source, pair.receiver, *pair.backends.natives):
        if not (_dir(root, "models") / f"{model}.toml").is_file():
            raise ConfigError(f"pair {name!r}: no model file for {model!r}")
    specs = (pair.backends.answers, *pair.backends.natives.values())
    endpoints = load_endpoints(root=root) if any(s != "hf" for s in specs) else {}
    for s in specs:
        BackendId.parse(s, endpoints)
    return pair


# ------------------------------------------------------------------------------------------------- pipelines
def load_pipeline(path: Path) -> PipelineConfig:
    """A pipeline TOML (``configs/pipelines/<name>.toml`` or e.g. ``tests/e2e/tiny.toml``)."""
    path = Path(path)
    data = _inject(read_toml(path), "name", path.stem, str(path))
    data.setdefault("speed", {})
    try:
        return build(PipelineConfig, data)
    except ConfigError as e:
        raise ConfigError(f"pipeline {path}: {e}") from None
