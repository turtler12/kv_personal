"""TOML -> frozen config dataclasses (``kvt.config.schema``) for the files under ``configs/``.

``extends`` chains merge base first (tables recursively unless both ``kind`` differ; arrays/scalars replace); ``"none"``
spells None; ``{column}`` presets are task templates filled from ``methods/_tasks.toml``, ``"{pool}"``/``"{prompts}"``
from the pair's ``[data]``; :func:`build` rejects unknown/missing keys. ``_*.toml`` stems are extends-only bases.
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
    VllmServer,
)

T = TypeVar("T")
NONE = "none"  # the TOML spelling of None for ``X | None`` fields
PAIR_SLOTS: dict[str, str] = {"{pool}": "pool", "{prompts}": "prompts"}
"""Preset placeholder -> the :class:`~kvt.config.schema.PairData` field that fills it (module doc)."""


# --- files ---
def config_root() -> Path:
    """The repo's ``configs/`` directory."""
    return paths.configs_dir()


def check_name(name: object, what: str) -> str:
    """A config name: non-empty, no path separators, not starting with ``.`` / ``_``, never ``"none"``."""
    if not isinstance(name, str) or not name or any(c in name for c in "/\\\0") or name.startswith((".", "_")) \
            or name == NONE:
        raise ConfigError(f"bad {what} name {name!r}")
    return name


def merge_tables(base: Mapping[str, object], child: Mapping[str, object]) -> dict[str, object]:
    """``child`` over ``base``: tables merge recursively unless both set a different ``kind`` (then child replaces)."""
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


# --- build ---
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


# --- models ---
def check_chat(spec: ModelSpec) -> None:
    """``spec.chat`` names a chat format that supports ``spec.thinking`` (toggle and reasoning markers as needed)."""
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
    """``spec.adapter`` names a ``kvt.models.ADAPTERS`` entry; ``adapter_options`` are checked by the adapter class."""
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
    every = {f.name for f in fields(Sampling)}  # a card profile is written out in full, no-op values included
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


def load_vllm_servers(*, root: Path | None = None) -> dict[str, VllmServer]:
    """``configs/vllm.toml``: one table per named vLLM server (none when the file is absent)."""
    path = (config_root() if root is None else Path(root)) / "vllm.toml"
    out: dict[str, VllmServer] = {}
    for name, body in (read_toml(path) if path.is_file() else {}).items():
        check_name(name, "vLLM server")
        if not isinstance(body, Mapping):
            raise ConfigError(f"{path}: top-level {name!r} must be a server table")
        out[name] = _build(VllmServer, _inject(dict(body), "name", name, f"{path}:{name}"), name)
    return out


# --- prompt sets ---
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


# --- globals ---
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


# --- task templates ---
def task_table(*, root: Path | None = None) -> dict[str, dict[str, object]]:
    """``methods/_tasks.toml``: row key -> its columns (the per-bench table of every task template)."""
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
    """A preset's data, a task template filled from task row ``task``."""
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
    """``(preset, task)`` for every preset of ``configs/<kind>``: plain presets once, task templates once per supported
    task.
    """
    out: list[tuple[str, str | None]] = []
    for p in sorted(_dir(root, kind).glob("*.toml")):
        if p.stem.startswith("_"):
            continue
        data = read_toml(p)
        local = data.pop("tasks", None)
        out += [(p.stem, t) for t in (local or task_table(root=root))] if _is_template(data) else [(p.stem, None)]
    return out


# --- methods ---
def _method_data(preset: str, task: str | None, root: Path | None,
                 data: Mapping[str, str] | None = None) -> dict[str, object]:
    """A preset's data filled with row ``task`` and the pair ``data`` slots (None = left unfilled)."""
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
    """``configs/methods/<preset>.toml`` filled with row ``task`` and pair ``data``, with dotted ``override``."""
    return _build_method(preset, apply_overrides(_method_data(preset, task, root, data), override or {}))


# --- controls ---
def load_control(preset: str, override: Mapping[str, object] | None = None, *, task: str | None = None,
                 root: Path | None = None) -> ControlConfig:
    """``configs/controls/<preset>.toml`` filled with row ``task``, with dotted ``override``."""
    path = _dir(root, "controls") / f"{check_name(preset, 'control preset')}.toml"
    where = f"control preset {preset!r}"
    data = apply_overrides(_instantiate(read_toml(path), task, where, root), override or {})
    try:
        return _value(data, LoraKLControl, where)  # type: ignore[return-value]
    except ConfigError as e:
        raise ConfigError(f"{where}: {e}") from None


# --- evals ---
_MODES = ("off", "on")
_DATASET_ONLY = ("modes", "input", "output")
"""Dataset-level keys: its thinking modes and its two length tags (only on the dataset's own table)."""


def _dataset_evals(name: str, body: Mapping[str, object], defaults: Mapping[str, object], where: str
                   ) -> tuple[tuple[str, ...], dict[str, dict[str, object]]]:
    """(modes, eval id -> entry) of one dataset: ``[defaults]`` < dataset < ``[defaults.<mode>]`` <
    ``[<dataset>.<mode>]``.
    """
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
    """Every ``configs/evals/*.toml`` merged into one registry (``<dataset>@<mode>`` ids, plus ``[suites]``)."""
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


# --- recipes and pairs ---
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
    if unknown or "preset" not in body:
        raise ConfigError(f"{where}: needs preset (+ optional override, tasks, evals); unknown key(s) {unknown}")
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
    """The entry's ``evals``; default ``"own_task"`` for a task recipe (``tasks``), else ``"selection"``."""
    evals = body.get("evals", "own_task" if "tasks" in body else "selection")
    return tuple(evals) if isinstance(evals, list) else evals


def resolve_map_method(preset: str, override: Mapping[str, object], *, map_override: Mapping[str, object],
                       task: str | None = None, root: Path | None = None,
                       data: Mapping[str, str] | None = None) -> MethodConfig:
    """A map's method for one pair: preset (task + pair data) -> the pair's ``map_override`` -> ``override``."""
    return _build_method(preset, apply_overrides(apply_overrides(_method_data(preset, task, root, data),
                                                                 map_override), override))


def recipe_table(*, root: Path | None = None) -> dict[str, dict[str, tuple[str | None, dict]]]:
    """``recipes.toml`` expanded over tasks: ``"maps"`` / ``"controls"`` -> name -> (task, body)."""
    out: dict[str, dict[str, tuple[str | None, dict]]] = {"maps": {}, "controls": {}}
    path = _dir(root, "recipes.toml")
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
    """Every recipe of ``configs/recipes.toml`` resolved with no pair."""
    t = recipe_table(root=root)
    return ({n: _map_entry(n, task, b, {}, root) for n, (task, b) in t["maps"].items()},
            {n: _control_entry(n, task, b, root) for n, (task, b) in t["controls"].items()})  # type: ignore[arg-type]


def _mapping(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    v = data.get(key, {})
    if not isinstance(v, Mapping):
        raise ConfigError(f"{key} must be a table")
    return v  # type: ignore[return-value]


def _pair_data(data: Mapping[str, object]) -> dict[str, str]:
    """The pair TOML's required ``[data]`` table (:class:`~kvt.config.schema.PairData`)."""
    pd = data.get("data")
    if not isinstance(pd, Mapping) or set(pd) != {"pool", "prompts"} or not all(isinstance(v, str) for v in pd.values()):
        raise ConfigError("[data] must give exactly pool = <pool pin> and prompts = <prompt set>, the pair's own pins "
                          "(nothing defaults to another model's tokenizer)")
    for v in pd.values():
        check_name(v, "data pin")
    return dict(pd)  # type: ignore[arg-type]


def load_pair(name: str, *, maps: Iterable[str] = (), controls: Iterable[str] = (),
              root: Path | None = None) -> PairConfig:
    """``configs/pairs/<name>.toml`` with the named recipes resolved for it; models and backends checked."""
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
    """The pair's ``[backends]`` with ``"auto"`` -> ``"openrouter:<ModelSpec.openrouter>"`` if pinned, else ``"hf"``,
    and ``"fastest"`` resolved (:func:`fastest_backend`)."""
    b = dict(_mapping(data, "backends"))

    def res(spec: object, model: object, role: FastestRole) -> object:
        if spec not in ("auto", "fastest") or not isinstance(model, str) \
                or not (_dir(root, "models") / f"{model}.toml").is_file():
            return spec
        if spec == "fastest":
            return _fastest(role, model, root, f"pair {data.get('name')!r}")
        ep = load_model(model, root=root).openrouter
        return "hf" if ep is None else f"openrouter:{ep}"

    if "answers" in b:
        b["answers"] = res(b["answers"], data.get("receiver"), "answers")
    if isinstance(b.get("natives"), Mapping):
        b["natives"] = {m: res(s, m, "native") for m, s in b["natives"].items()}   # type: ignore[union-attr]
    for role, model in (("mapped", data.get("receiver")), ("source", data.get("source"))):
        if role in b:
            b[role] = res(b[role], model, role)   # type: ignore[arg-type]
    return b


FastestRole = Literal["mapped", "source", "native", "answers"]


def fastest_backend(role: FastestRole, model: ModelSpec, servers: Mapping[str, VllmServer]) -> tuple[str, str]:
    """``(backend, why)`` of ``"fastest"`` for ``role`` of ``model``, from configs alone: the one fitting vLLM server
    (docs/RUN.md), else ``"hf"``; several fitting servers raise."""
    if role == "answers":
        raise ConfigError("answers take hf or openrouter only; \"fastest\" is for mapped / source / natives")
    mine = sorted(n for n, sv in servers.items() if sv.model == model.name)
    if not mine:
        return "hf", f"no vLLM server of {model.name} in configs/vllm.toml"
    if role != "native":
        from kvt_vllm import arch

        try:
            plugin = arch.for_kind(model.adapter)
        except KeyError:
            return "hf", f"no kvt_vllm.arch plugin writes adapter kind {model.adapter!r}"
        if role == "source":
            if not getattr(plugin, "captured", ()):
                return "hf", f"kvt_vllm plugin {plugin.name} captures no source rows"
            if not getattr(plugin, "replicated", False):   # a replicated cache captures at any TP degree
                mine = [n for n in mine if servers[n].tp == 1]
            if not mine:
                return "hf", f"no TP 1 vLLM server of {model.name} (source capture needs TP 1)"
    if len(mine) > 1:
        raise ConfigError(f"\"fastest\" {role} backend of {model.name} is ambiguous: vLLM servers {mine}; name one")
    return f"vllm:{mine[0]}", f"vLLM server {mine[0]} serves {model.name}"


def _fastest(role: FastestRole, model: str, root: Path | None, owner: str) -> str:
    try:
        return fastest_backend(role, load_model(model, root=root), load_vllm_servers(root=root))[0]
    except ConfigError as e:
        raise ConfigError(f"{owner}: {e}") from None


def _fastest_job(job: Mapping[str, object], root: Path | None) -> Mapping[str, object]:
    """A pipeline job with its ``"fastest"`` backends resolved against its pair's source / receiver."""
    fast = {k for k in ("mapped", "source_backend") if job.get(k) == "fastest"}
    natives = job.get("natives")
    if not fast and not (isinstance(natives, Mapping) and "fastest" in natives.values()):
        return job
    pair = job.get("pair")
    path = _dir(root, "pairs") / f"{check_name(str(pair), 'pair')}.toml"
    if not path.is_file():
        return job   # check_pipeline reports the missing pair
    p = read_toml(path)
    out = dict(job)
    owner = f"job {pair!r}"
    for k in fast:
        role, model = ("mapped", p.get("receiver")) if k == "mapped" else ("source", p.get("source"))
        out[k] = _fastest(role, str(model), root, owner)   # type: ignore[arg-type]
    if isinstance(natives, Mapping):
        out["natives"] = {m: _fastest("native", m, root, owner) if v == "fastest" else v for m, v in natives.items()}
    return out


def _check_backends(pair: PairConfig, root: Path | None) -> None:
    """Every backend parses and names an endpoint / server of its own model; mapped arms and answer sets never go to
    OpenRouter / vLLM respectively."""
    b = pair.backends
    wants = {"answers": (b.answers, pair.receiver), "mapped": (b.mapped, pair.receiver),
             "source": (b.source, pair.source),
             **{f"native:{m}": (s, m) for m, s in b.natives.items()}}
    check_backend_specs(pair.name, wants, root=root)


def check_backend_specs(owner: str, wants: Mapping[str, tuple[str, str]], *, root: Path | None = None) -> None:
    """``wants`` = artifact -> (backend spec, model it must serve); ``answers`` take hf / openrouter, ``mapped`` hf /
    vllm."""
    endpoints = load_endpoints(root=root) if any(s.startswith("openrouter:") for s, _ in wants.values()) else {}
    servers = load_vllm_servers(root=root) if any(s.startswith("vllm:") for s, _ in wants.values()) else {}
    for art, (spec, model) in wants.items():
        backend = BackendId.parse(spec, endpoints, servers)
        refused = {"answers": "vllm", "mapped": "openrouter", "source": "openrouter"}.get(art)
        if backend.kind == refused:
            raise ConfigError(f"{owner!r}: {art} backend {spec!r}: {refused} cannot serve {art}")
        served = backend.endpoint.model if backend.endpoint is not None else \
            backend.server.model if backend.server is not None else model
        if served != model:
            raise ConfigError(f"{owner!r}: {art} backend {spec!r} stands for {served!r}, not {model!r}")


# --- pipelines ---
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
    """A pipeline TOML; jobs inherit the pipeline's ``evals`` / ``think``, no ``[[plots]]`` = one plot per pair."""
    path = Path(path)
    data = _pass_key(_inject(read_toml(path), "name", check_name(path.stem, "pipeline"), str(path)))
    if "retries" not in data or "retry_backoff_s" not in data:
        runner = load_globals(root=path.parent.parent if path.parent.name == "pipelines" else None).runner
        data = {"retries": runner.retries, "retry_backoff_s": list(runner.retry_backoff_s), **data}
    jobs = data.get("jobs")
    if isinstance(jobs, list):
        root = path.parent.parent if path.parent.name == "pipelines" else None
        jobs = data["jobs"] = [_fastest_job(_job_defaults(j), root) if isinstance(j, Mapping) else j for j in jobs]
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
    """The pairs of ``pipe``'s jobs and plots that have a config file, with their recipes resolved."""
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
