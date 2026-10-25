"""Every plug-in registry agrees with the schema and the presets (ext A2 #11; REFACTOR "registries instead of
closed switches").

* Each tagged union in ``kvt/config/schema.py`` (``X | Y`` of config classes with a ``kind`` Literal) has exactly one
  registry whose keys are the union's kinds, or is listed in ``NO_REGISTRY`` with the reason.
* String fields validated against a registry (``ModelSpec.adapter``/``chat``, ``DocSetConfig.source``,
  ``EvalSpec.bench``/``scorer``, step kinds) match it both ways.
* Every method, control, adapter, chat format, bench and scorer is used by at least one config (no dead plug-ins);
  every method preset passes ``check_capabilities`` on GQA and is refused only with ``CapabilityError``
  on MLA; no method or control field is a ``FORBIDDEN_FIELDS`` name.

A registry an R2 agent has not landed yet is an xfail naming its owner. When a registry with the right keys exists
somewhere else, the test fails and says where, so ``EXPECTED`` is corrected instead of xfailing forever.
"""

from __future__ import annotations

import dataclasses
import importlib
import pkgutil
import types
import typing
from collections.abc import Iterable, Mapping
from functools import cache

import pytest

import kvt
from kvt.config import load, schema

# union alias in schema.py -> (registry "module:ATTR", owner)
EXPECTED: dict[str, tuple[str, str]] = {
    "Stage1Config": ("kvt.methods.base:STAGE1", "R2-stage1"),
    "Stage2Config": ("kvt.methods.base:STAGE2", "R2-stage2"),
    "AdapterConfig": ("kvt.maps.adapters:ADAPTERS", "R2-stage2 (ext A2 #9)"),
    "LossTermConfig": ("kvt.train.loss_terms:LOSS_TERMS", "R2-stage2 (ext A2 #8)"),
    "StopConfig": ("kvt.train.stopping:STOPPERS", "R2-stage2 (ext A2 #10)"),
}
NO_REGISTRY: dict[str, str] = {
    "ControlConfig": "the one control kind (lora_kl) run by kvt/controls/finetune.py (no control registry)",
    "DataConfig": "stage-2 data kinds dispatched by isinstance in kvt/fit.py (_build_stage2_data)",
}
STEP_KINDS = ("kvt.pipeline.steps:STEP_KINDS", "R2-pipeline (ext A1 #20)")
DOC_SOURCES = ("kvt.data.sources:DOC_SOURCES", "R2-data (ext A2 #16)")


# ------------------------------------------------------------------------------------------------- helpers
def _kinds(arms: Iterable[type]) -> set[str]:
    out = set()
    for cls in arms:
        lit = typing.get_type_hints(cls)["kind"]
        out.update(typing.get_args(lit))
    return out


def schema_unions() -> dict[str, set[str]]:
    """Tagged unions of schema.py (a one-arm alias is the class under another name): alias name -> kinds."""
    out = {}
    for name, value in vars(schema).items():
        if isinstance(value, types.UnionType):
            arms = typing.get_args(value)
        elif isinstance(value, type) and value.__name__ != name:
            arms = (value,)
        else:
            continue
        if arms and all(dataclasses.is_dataclass(a) and "kind" in {f.name for f in dataclasses.fields(a)}
                        for a in arms):
            out[name] = _kinds(arms)
    return out


def _resolve(loc: str) -> Mapping[str, object] | None:
    module, _, attr = loc.partition(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name is not None and module.startswith(e.name):
            return None
        raise
    return getattr(mod, attr, None)


@cache
def _all_registries() -> tuple[tuple[str, frozenset[str]], ...]:
    """("module:ATTR", keys) of every module-level str-keyed dict in kvt (to point at a misplaced registry). Modules
    that fail to import are skipped here (tests/test_imports.py reports them)."""
    out = []
    for m in pkgutil.walk_packages(kvt.__path__, "kvt."):
        if m.name == "kvt.__main__":
            continue
        try:
            mod = importlib.import_module(m.name)
        except Exception:   # noqa: BLE001 - import health is another test's job
            continue
        for attr, v in vars(mod).items():
            if isinstance(v, dict) and v and all(isinstance(k, str) for k in v):
                out.append((f"{m.name}:{attr}", frozenset(v)))
    return tuple(out)


def _registry(loc: str, owner: str, want: set[str] | None = None, ignore: tuple[str, ...] = ()) -> Mapping[str, object]:
    """The registry at ``loc``; xfail while it does not exist, fail when ``want``-keyed dict sits elsewhere (other
    than the ``ignore`` locations, i.e. the table it is compared with)."""
    reg = _resolve(loc)
    if reg is not None:
        return reg
    if want:
        elsewhere = sorted(name for name, keys in _all_registries() if keys == want and name not in (loc, *ignore))
        if elsewhere:
            pytest.fail(f"registry expected at {loc} has keys {sorted(want)} at {elsewhere}: fix EXPECTED in "
                        f"{__file__}", pytrace=False)
    pytest.xfail(f"awaiting {owner}: no registry at {loc} yet")


def _eq(what: str, registry: Iterable[str], other: Iterable[str], other_name: str) -> None:
    r, o = set(registry), set(other)
    if r != o:
        pytest.fail(f"{what}: registry-only {sorted(r - o)}, {other_name}-only {sorted(o - r)}", pytrace=False)


@cache
def method_presets() -> dict[str, schema.MethodConfig]:
    """Every method preset instance (task templates once per task), keyed ``preset`` or ``preset@task``."""
    return {f"{p}@{t}" if t else p: load.load_method(p, task=t) for p, t in load.preset_instances("methods")}


@cache
def control_presets() -> dict[str, object]:
    return {f"{p}@{t}" if t else p: load.load_control(p, task=t) for p, t in load.preset_instances("controls")}


@cache
def evals() -> schema.EvalRegistry:
    return load.load_evals()


# ------------------------------------------------------------------------------------------------- unions
def test_every_union_is_accounted_for() -> None:
    _eq("schema tagged unions", set(EXPECTED) | set(NO_REGISTRY), schema_unions(), "schema.py")


@pytest.mark.parametrize("union", sorted(EXPECTED))
def test_union_registry_bijection(union: str) -> None:
    kinds = schema_unions()[union]
    if union in ("Stage1Config", "Stage2Config"):
        from kvt.methods.base import load_plugins

        load_plugins()
    loc, owner = EXPECTED[union]
    _eq(f"{union} vs {loc}", _registry(loc, owner, kinds), kinds, "schema")


def test_method_kinds_have_presets() -> None:
    used = {m.stage1.kind for m in method_presets().values()} | {
        m.stage2.kind for m in method_presets().values() if m.stage2 is not None}
    _eq("method kinds vs configs/methods", schema_unions()["Stage1Config"] | schema_unions()["Stage2Config"], used,
        "presets")


def test_control_kinds_have_presets() -> None:
    _eq("control kinds vs configs/controls", schema_unions()["ControlConfig"],
        {c.kind for c in control_presets().values()}, "presets")   # type: ignore[attr-defined]


def test_method_plugins_declare_requirements() -> None:
    from kvt.methods.base import STAGE1, STAGE2, load_plugins
    from kvt.models.base import Capability

    load_plugins()
    bad = [k for k, cls in {**STAGE1, **STAGE2}.items() if not isinstance(getattr(cls, "requires", None), Capability)]
    assert not bad, f"plug-ins without a Capability `requires`: {bad}"


def test_method_presets_capabilities() -> None:
    """Every preset runs on GQA -> GQA; on MLA -> MLA it either runs or is refused with CapabilityError."""
    from kvt.methods.base import check_capabilities
    from kvt.models.base import CapabilityError
    from kvt.models.registry import adapter_class

    gqa, mla = adapter_class("gqa"), adapter_class("mla_dsa")
    for m in method_presets().values():
        check_capabilities(m, gqa, gqa)
        try:
            check_capabilities(m, mla, mla)
        except CapabilityError:
            pass


def _fields(tp: object, seen: set[type]) -> Iterable[tuple[str, str]]:
    for arg in typing.get_args(tp):
        yield from _fields(arg, seen)
    if isinstance(tp, type) and dataclasses.is_dataclass(tp) and tp not in seen:
        seen.add(tp)
        hints = typing.get_type_hints(tp)
        for f in dataclasses.fields(tp):
            yield tp.__name__, f.name
            yield from _fields(hints[f.name], seen)


def test_no_forbidden_field_names_in_methods_and_controls() -> None:
    from kvt.config.keys import FORBIDDEN_FIELDS

    seen: set[type] = set()
    bad = [f"{c}.{f}" for root in (schema.MethodConfig, schema.ControlConfig) for c, f in _fields(root, seen)
           if f in FORBIDDEN_FIELDS]
    assert len(seen) > 10, "the field walk found too few config classes"
    assert not bad, f"hashed config fields named like unhashed run facts (keys.FORBIDDEN_FIELDS): {bad}"


# ------------------------------------------------------------------------------------------------- string registries
def test_model_adapters() -> None:
    from kvt.models.registry import ADAPTERS, adapter_class

    _eq("registry.ADAPTERS vs configs/models adapter", ADAPTERS, {m.adapter for m in load.load_models().values()},
        "models")
    for kind in ADAPTERS:
        assert adapter_class(kind).kind == kind


def test_chat_formats() -> None:
    from kvt.models.chat import FORMATS

    _eq("chat.FORMATS vs configs/models chat", FORMATS, {m.chat for m in load.load_models().values()}, "models")


def test_doc_sources() -> None:
    lit = typing.get_type_hints(schema.DocSetConfig)["source"]
    declared = set(typing.get_args(lit)) if typing.get_origin(lit) is typing.Literal else None
    used = {m.stage1.docs.source for m in method_presets().values()}
    reg = _registry(*DOC_SOURCES, want=declared)
    if declared is not None:
        _eq("DocSetConfig.source Literal vs DOC_SOURCES", reg, declared, "schema")
    assert used <= set(reg), f"presets use unregistered doc sources {sorted(used - set(reg))}"


def test_benches() -> None:
    from kvt.evals import benches

    names = set(benches.names())
    _eq("evals.benches registry vs configs/evals bench", names, {e.bench for e in evals().evals.values()}, "evals")
    tasks = {m.task() for m in method_presets().values()} - {None}
    tasks |= {c.task for c in control_presets().values()}   # type: ignore[attr-defined]
    assert tasks <= names, f"task presets / controls name unknown benches {sorted(tasks - names)}"


def test_scorers() -> None:
    from kvt.scoring.base import SCORERS, scorer_fn
    from kvt.scoring.harness import HARNESSES

    _eq("scoring.base.SCORERS vs configs/evals scorer", SCORERS,
        {e.scorer for e in evals().evals.values() if e.scorer is not None}, "evals")
    for name in SCORERS:
        scorer_fn(name)   # imports the module; raises unless it registers exactly this scorer and version
    _eq("scoring.harness.HARNESSES vs SCORERS[harness=True]", HARNESSES,
        {n for n, s in SCORERS.items() if s.harness}, "SCORERS")


def test_step_kinds() -> None:
    from kvt.config.keys import STEP_EXTENTS

    reg = _registry(*STEP_KINDS, want=set(STEP_EXTENTS), ignore=("kvt.config.keys:STEP_EXTENTS",))
    _eq("pipeline.steps.STEP_KINDS vs keys.STEP_EXTENTS", reg, STEP_EXTENTS, "keys")
