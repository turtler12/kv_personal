"""The shipped ``configs/`` tree: every TOML loads through ``kvt.config.load``, the cross-file references resolve, and
every legacy run config (``scratchpads/cleanup/legacy_rc/*.json``) has its run-defining field values reproduced by the
preset (or pair map entry) that replaces it, through the explicit old-field -> new-field table below (critic #3)."""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Callable, Mapping

import pytest

from kvt import paths
from kvt.config.load import (
    load_endpoints,
    load_evals,
    load_method,
    load_model,
    load_pair,
    load_pipeline,
    read_toml,
)
from kvt.config.schema import EvalSelection, MethodConfig, TraceData

CONFIGS = paths.configs_dir()
LEGACY_RC = paths.repo_root() / "scratchpads" / "cleanup" / "legacy_rc"


def _stems(sub: str) -> list[str]:
    return sorted(p.stem for p in (CONFIGS / sub).glob("*.toml") if not p.stem.startswith("_"))


def _get(obj: object, dotted: str) -> object:
    for part in dotted.split("."):
        obj = obj[part] if isinstance(obj, Mapping) else getattr(obj, part)
    return obj


def resolve_evals(sel: EvalSelection, suites: Mapping[str, tuple[str, ...]]) -> list[str]:
    """``EvalSelection`` docstring rule: suite + add - drop, then substitute."""
    ids = [i for i in (*suites[sel.suite], *sel.add) if i not in sel.drop]
    return [sel.substitute.get(i, i) for i in ids]


# ------------------------------------------------------------------------------------------------- loading
@pytest.mark.parametrize("preset", _stems("methods"))
def test_method_preset_loads(preset: str) -> None:
    assert isinstance(load_method(preset), MethodConfig)


def test_endpoints() -> None:
    eps = load_endpoints()
    assert sorted(eps) == ["glm4.7-flash-venice-fp8", "glm5.3-zai-fp8", "legacy-glm5.3-sail-research-fp8",
                           "qmsum-judge-gemini-2.5-flash"]
    pin = eps["glm5.3-zai-fp8"]
    assert (pin.model, pin.slug, pin.provider, pin.quantization, dict(pin.reasoning)) == (
        "glm5.3", "z-ai/glm-5.3", "z-ai", "fp8", {"effort": "high"})
    # old or_native LIMITED_ENDPOINTS: z-ai/fp8 is new-account limited (LIMITED_RPM 18); the others are not
    assert [eps[n].rpm for n in sorted(eps)] == [600, 18, 600, 600]
    models = set(_stems("models"))
    assert {e.model for n, e in eps.items() if not n.startswith("qmsum-judge")} <= models


def test_eval_registry() -> None:
    reg = load_evals()
    assert {k: len(v) for k, v in reg.suites.items()} == {"full18": 18, "ladder": 20, "think_only": 10,
                                                           "mistral13": 13, "off12": 12}
    assert set(reg.suites["ladder"]) == set(reg.suites["full18"]) | {"deveval_think", "bcb_think"}
    for e in reg.evals.values():
        assert e.filter_tokenizer == "qwen3-1.7b" and e.context_cap == 32768 and e.seed == 0
        assert e.screen_n == min(100, e.n) or e.mode == "traces"
        assert e.thinking or e.mode != "generate" or e.sampling is None or e.sampling.temperature in (0.6, 0.7)
    assert all(not reg.evals[i].thinking for i in reg.suites["off12"])
    assert all(reg.evals[i].thinking for i in reg.suites["think_only"])


def test_trace_evals_match_task_presets() -> None:
    """Each trace stage 2 names a traces eval of the same bench, generated at the old budget rule
    (task_stage2.py:48,96: thinking on = trace_tokens + 64; thinking off = the bench budget = trace_tokens)."""
    reg = load_evals()
    for preset in _stems("methods"):
        data = getattr(load_method(preset).stage2, "data", None)
        if not isinstance(data, TraceData):
            continue
        ev = reg.evals[data.traces_eval]
        assert ev.mode == "traces" and ev.bench == data.task, preset
        assert ev.budget_first == data.trace_tokens + (64 if ev.thinking else 0), preset
        assert ev.n >= data.n_train, preset


@pytest.mark.parametrize("name", _stems("pairs"))
def test_pair_loads_and_resolves(name: str) -> None:
    pair = load_pair(name)
    reg = load_evals()
    ids = resolve_evals(pair.evals, reg.suites)
    assert len(ids) == len(set(ids)) and all(i in reg.evals for i in ids)
    assert set(pair.evals.n) <= set(ids)
    for arm in pair.evals.arms:
        kind, _, what = arm.partition(":")
        if kind == "map":
            assert fnmatch.filter(pair.maps, what), arm
        elif kind in ("native", "qonly") and what not in ("source", "receiver"):
            assert what in pair.backends.natives and what in pair.plot.models, arm
    for model in (pair.source, pair.receiver):
        spec = load_model(model)
        if spec.thinking != "toggle":   # a model without a toggle only runs evals matching its one mode
            assert all(reg.evals[i].thinking == (spec.thinking == "always") for i in ids if reg.evals[i].mode != "choice")


def test_mistral_selection_is_mistral13() -> None:
    reg = load_evals()
    sel = load_pair("ministral-3b__mistral-128b").evals
    assert resolve_evals(sel, reg.suites) == list(reg.suites["mistral13"])
    ns = {i: sel.n.get(i, sel.n_all) for i in reg.suites["mistral13"]}
    assert ns["math500"] == ns["bcb"] == 200 and (ns["deveval"], ns["qmsum"]) == (500, 274)


@pytest.mark.parametrize("name", _stems("pipelines"))
def test_pipeline_loads(name: str) -> None:
    pipe = load_pipeline(CONFIGS / "pipelines" / f"{name}.toml")
    pairs = set(_stems("pairs"))
    for job in pipe.jobs:
        assert job.pair in pairs
        maps = read_toml(CONFIGS / "pairs" / f"{job.pair}.toml")["maps"]
        assert set(job.maps) <= set(maps), job
    for plot in pipe.plots:
        assert plot.pair is None or plot.pair in pairs
        assert all(f"{plot.source}__{r}" in pairs for r in plot.receivers)


# ------------------------------------------------------------------------------------------------- legacy rcs
def _pair_map(pair: str, map_name: str) -> MethodConfig:
    """A pair's map entry resolved WITHOUT the model files (preset + override straight from the pair TOML)."""
    body = read_toml(CONFIGS / "pairs" / f"{pair}.toml")["maps"][map_name]
    return load_method(body["preset"], body.get("override", {}))


# legacy rc file stem -> (replacement method, extra expected new fields that no rc field states)
NO_INTERCEPT = {"stage1.intercept": {"*": "none"}}
GLM_INTERCEPT = {"stage1.intercept": {"*": "none", "index": "auto"}}   # old hard-coded glm5_map.py:978-989 rule
REPLACEMENT: dict[str, tuple[Callable[[], MethodConfig], dict[str, object]]] = {
    "1017_receiver_sup1k": (lambda: load_method("kvlingo"), NO_INTERCEPT),
    "1018_glm5_sup1k": (lambda: _pair_map("glm4.7-flash__glm5.3", "sup1k"), GLM_INTERCEPT),
    "1018_glm5_sup1k_nu16": (lambda: _pair_map("glm4.7-flash__glm5.3", "sup1k_nu16"), GLM_INTERCEPT),
    "1018_mistral_sup1k_L31500": (lambda: _pair_map("ministral-3b__mistral-128b", "sup1k"), NO_INTERCEPT),
    "1018_mistral_sup1k_nu16_bos_L31500": (lambda: _pair_map("ministral-3b__mistral-128b", "sup1k_nu16"),
                                           NO_INTERCEPT),
    # nu 16 WITHOUT base.bos: once BOS is a model property its method fields equal the nu16_bos entry's
    "1018_mistral_sup1k_nu16_L31500": (lambda: _pair_map("ministral-3b__mistral-128b", "sup1k_nu16"), NO_INTERCEPT),
    # stage-1-only base fit of the Mistral run (no pair entry: kvlingo with stage 2 switched off)
    "1018_mistral_base_nu8_L31500": (lambda: load_method("kvlingo", {"stage1.docs.context_len": 31500,
                                                                     "stage2": "none"}), NO_INTERCEPT),
}
for _p in sorted(LEGACY_RC.glob("1013_task_*.json")):
    _bench, _method = _p.stem.removeprefix("1013_task_").rsplit("_", 1)
    REPLACEMENT[_p.stem] = ((lambda m=_method, b=_bench: load_method(f"{m}-task-{b}")),
                            NO_INTERCEPT if _method == "kvlingo" else {})

# Legacy task corpus name -> kept bench id (the eval-set loader that owns the task splits).
TASK_BENCH = {"zebralogic": "zebralogic", "quality": "quality_d50q10", "contractnli": "contractnli_d50q10",
              "bamboo": "bamboo_paperqa_16k", "longhealth": "longhealth_test", "longbench2": "longbench2_28k",
              "deveval": "deveval", "qmsum": "qmsum", "math500": "math500", "bcb": "bcb"}

# Old kvt/runconfig.py dataclass defaults: a field at its default is ABSENT from the serialised rc (_HASH_IF_SET,
# _base_dict). BaseFit.token_cap (:60); RunConfig.seed (:350); DistillStage / CalibStage _HASH_IF_SET fields (:116-128,
# :178-212); DistillConfig fields that never reached a RunConfig (distill.py:60,179,180).
LEGACY_DEFAULTS: dict[str, object] = {
    "base.token_cap": 0, "seed": None,
    "learned.lr_schedule": "cosine", "learned.stopping": "fixed_best", "learned.es_patience": 3,
    "learned.es_min_delta": 0.0, "learned.data": "corpus", "learned.trace_tokens": 0,
    "learned.continuation_source": "next", "learned.continuation_mode": "fixed", "learned.adapter": "linear",
    "learned.doc_overlap": "exclude", "learned.prefix_mix": [], "learned.pair_shuffle": "none",
    "learned.trace_target": "model", "learned.trace_loss": "kl", "learned.teacher": "",
    "learned.chat_layout": "prompt", "learned.min_response": 0,
    "learned.es_eval_every": 80, "learned.es_continuation": 128, "learned.item_views": 0,
    "learned.warmup_frac": 0.0,
    "DistillConfig.heldout_source": "same", "DistillConfig.divergence": "forward",
    "DistillConfig.distill_alpha": None,
}


def _corpus(v: str) -> tuple[str, str]:
    """Old ``BaseFit.corpus`` -> (DocSetConfig.source, .name): the generic-mix domain pool is the pinned v1 pool."""
    kind, _, name = v.partition(":")
    assert kind in ("domain", "task"), v
    return ("pool", f"{name}-v1") if kind == "domain" else ("task", TASK_BENCH[name])


def _same(v: object) -> object:
    return tuple(v) if isinstance(v, list) else v


# (legacy rc field, new MethodConfig field(s), legacy value -> expected new value). Grouped by where it applies.
Row = tuple[str, str, Callable[[object], object]]
BASE: list[Row] = [
    ("base.corpus", "stage1.docs.source,stage1.docs.name", _corpus),
    ("base.n_train", "stage1.docs.n_train", _same),
    ("base.n_select", "stage1.docs.n_select", _same),
    ("base.context_len", "stage1.docs.context_len", _same),
    ("base.stride", "stage1.docs.stride", _same),
    ("base.scan_limit", "stage1.docs.scan_limit", _same),
    ("base.token_cap", "stage1.docs.token_cap", _same),
    ("seed", "seed", lambda v: 0 if v is None else v),   # legacy unseeded (ridge) -> seed 0 (closed form)
]
METHOD: dict[str, list[Row]] = {
    "ridge_distill": [
        ("method", "stage1.kind", lambda v: "reldepth_ridge"),
        ("kv_nu", "stage1.nu", _same),
        ("kv_center_ridge", "stage1.center", _same),
        ("ridge_lambda", "stage1.lam", _same),
    ],
    "ridge": [
        ("method", "stage1.kind", lambda v: "topk_ridge"),
        ("ridge_lambda", "stage1.lam", _same),
        ("k_candidates", "stage1.k_candidates", _same),
    ],
    "heterofold": [("method", "stage1.kind", lambda v: "recolor")],
}
DISTILL: list[Row] = [
    ("learned_kind", "stage2.kind", lambda v: {"DistillStage": "kl_distill"}[v]),
    ("learned.data", "stage2.data.kind", lambda v: {"reasoning:generic-selfstudy": "selfstudy", "traces": "traces"}[v]),
    ("learned.n_train", "stage2.data.n_train", _same),
    ("learned.n_heldout", "stage2.data.n_heldout", _same),
    ("learned.context_len", "stage2.data.context_len", _same),
    ("learned.steps", "stage2.optim.steps", _same),
    ("learned.eff_batch", "stage2.optim.eff_batch", _same),
    ("learned.lr", "stage2.optim.lr", _same),
    ("learned.lr_schedule", "stage2.optim.schedule", _same),
    ("learned.warmup_frac", "stage2.optim.warmup_frac", _same),
    ("learned.weight_decay", "stage2.optim.weight_decay", _same),
    ("learned.grad_clip", "stage2.optim.grad_clip", _same),
    ("learned.adapter", "stage2.adapter.kind", lambda v: {"linear": "lowrank"}[v]),
    ("learned.rank", "stage2.adapter.rank", _same),
    ("learned.init_std", "stage2.adapter.init_std", _same),
    ("learned.train_means", "stage2.adapter.train_means", _same),
    ("DistillConfig.distill_alpha", "stage2.adapter.alpha", _same),
    ("learned.continuation", "stage2.cont.length", _same),
    # policy = the receiver's stored answers; traces ("next" default) = the stored traces
    ("learned.continuation_source", "stage2.cont.source", lambda v: {"policy": "stored", "next": "stored"}[v]),
    # traces: the old "fixed" first-T-tokens KL == natural turn capped at length == trace_tokens
    ("learned.continuation_mode", "stage2.cont.mode", lambda v: "natural"),
    ("DistillConfig.heldout_source", "stage2.cont.heldout_source", _same),
    ("learned.loss_kl", "stage2.loss.kl", _same),
    ("DistillConfig.divergence", "stage2.loss.divergence", _same),
    ("learned.teacher_topk", "stage2.loss.teacher_topk", _same),
    ("learned.loss_attn_out", "stage2.loss.attn_out", _same),
    ("learned.loss_attn_map", "stage2.loss.attn_map", _same),
    ("learned.loss_hidden", "stage2.loss.hidden", _same),
    ("learned.loss_every", "stage2.loss.layer_every", _same),
    ("learned.stopping", "stage2.stop.rule", _same),
    ("learned.eval_every", "stage2.stop.eval_every", _same),
    ("learned.es_patience", "stage2.stop.patience", _same),
    ("learned.es_min_delta", "stage2.stop.min_delta", _same),
]
CALIB: list[Row] = [
    ("learned_kind", "stage2.kind", lambda v: {"CalibStage": "attn_calib"}[v]),
    ("learned.data", "stage2.data.kind", _same),
    ("learned.n_train", "stage2.data.n_train", _same),
    ("learned.n_heldout", "stage2.data.n_heldout", _same),
    ("learned.context_len", "stage2.data.context_len", _same),
    *[(f"learned.{f}", f"stage2.{f}", _same) for f in (
        "epochs", "rank", "tail_window", "lr", "weight_decay", "grad_clip", "init_std", "warmup_frac",
        "key_kl_weight", "key_out_weight", "value_eps", "item_views", "es_continuation")],
    ("learned.stopping", "stage2.stop.rule", _same),
    ("learned.es_eval_every", "stage2.stop.eval_every", _same),
    ("learned.es_patience", "stage2.stop.patience", _same),
    ("learned.es_min_delta", "stage2.stop.min_delta", _same),
]
TRACES: list[Row] = [("learned.trace_tokens", "stage2.data.trace_tokens", _same)]

# Dropped legacy fields: the rc must hold the inert value, so dropping them changes nothing (PLAN, schema docstring).
DROPPED_INERT: dict[str, object] = {
    "base.draw_len": 0, "base.extra_pool": "", "base.reseed": 0, "base.chat_wrap": False, "base.dedupe": False,
    "learned.draw_len": 0, "learned.max_train_docs": None, "learned.prefix_mix": [], "learned.pair_shuffle": "none",
    "learned.trace_target": "model", "learned.trace_loss": "kl", "learned.teacher": "",
    "learned.chat_layout": "prompt", "learned.min_response": 0, "legacy_v1_doc_order": False,
}
# Dropped because the replacing stage never reads them (value recorded, any value accepted).
DROPPED_UNREAD = {"ridge_distill": ("k_candidates", "learned.doc_overlap"),
                  "heterofold": ("ridge_lambda", "k_candidates", "kv_nu", "kv_center_ridge", "learned.doc_overlap"),
                  "ridge": ("kv_nu", "kv_center_ridge")}
# Provenance / derived keys of the old registry (never run-defining in the new keys).
PROVENANCE = {"slug", "calib_key", "run_hash", "store_tag", "legacy_id", "base_samples", "learned_corpus"}


def _legacy(rc: Mapping[str, object], dotted: str) -> object:
    """``rc[dotted]``, or the old dataclass default when the serialised rc omits the field."""
    node: object = rc
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            if dotted not in LEGACY_DEFAULTS:
                pytest.fail(f"legacy field {dotted} is missing and has no recorded default")
            return LEGACY_DEFAULTS[dotted]
        node = node[part]
    return node


def _rows(rc: Mapping[str, object]) -> list[Row]:
    rows = BASE + METHOD[rc["method"]]
    learned = rc.get("learned")
    if learned:
        rows += DISTILL if rc["learned_kind"] == "DistillStage" else CALIB
        if _legacy(rc, "learned.data") == "traces":
            rows += TRACES
    return rows


@pytest.mark.parametrize("stem", sorted(REPLACEMENT))
def test_legacy_rc_reproduced(stem: str) -> None:
    rc = json.loads((LEGACY_RC / f"{stem}.json").read_text())
    build, extra = REPLACEMENT[stem]
    method = build()
    covered = set(PROVENANCE)
    for old, new, conv in _rows(rc):
        want = conv(_legacy(rc, old))
        got = tuple(_get(method, n) for n in new.split(",")) if "," in new else _get(method, new)
        assert got == want, f"{stem}: {old} -> {new}: {got!r} != {want!r}"
        covered.add(old)
    for old, inert in DROPPED_INERT.items():
        top, _, leaf = old.partition(".")
        present = top in rc if not leaf else isinstance(rc.get(top), dict) and leaf in rc[top]
        if present:
            assert _legacy(rc, old) == inert, f"{stem}: dropped {old} = {_legacy(rc, old)!r} is not inert"
        covered.add(old)
    covered.update(DROPPED_UNREAD[rc["method"]])
    for new, want in extra.items():
        assert _get(method, new) == want, f"{stem}: {new}"
    # stage 2 present iff the rc has a learned stage; trace data reads the stage-1 task bench
    assert (method.stage2 is None) == (rc["learned"] is None)
    covered.add("learned_kind")      # mapped by DISTILL / CALIB, or None together with learned (closed form)
    if method.stage2 is not None:
        if isinstance(method.stage2.data, TraceData):
            assert method.stage2.data.task == method.stage1.docs.name
            assert method.stage2.data.traces_eval == f"{stem.split('_')[2]}_traces"
        if rc["learned_kind"] == "DistillStage":
            assert method.stage2.adapter.hidden == 0 and method.stage2.adapter.activation == "none"
    assert method.stage1.docs.families == {}
    # BOS left the method: base.bos = true is now the models' seq_prefix (raw sequences only)
    if _legacy(rc, "base").get("bos"):
        for model in ("ministral-3b", "mistral-128b"):
            assert load_model(model).seq_prefix == ("<s>",)
        covered.add("base.bos")
    # every run-defining legacy field is either mapped, dropped-inert, dropped-unread or provenance
    leaves = {k for k in rc if not isinstance(rc[k], dict)} | {
        f"{top}.{k}" for top in ("base", "learned") if isinstance(rc.get(top), dict) for k in rc[top]}
    leaves.discard("learned")
    uncovered = {f for f in leaves if f not in covered and f.split(".")[0] not in covered}
    assert not uncovered, f"{stem}: legacy fields with no new home: {sorted(uncovered)}"


def test_every_legacy_rc_has_a_replacement() -> None:
    assert sorted(p.stem for p in LEGACY_RC.glob("*.json")) == sorted(REPLACEMENT)


def test_task_presets_one_per_legacy_task_rc() -> None:
    """critic #3: one explicit task preset per bench and method, each from its own 1013 rc (no extends)."""
    task = sorted(p for p in _stems("methods") if "-task-" in p)
    assert task == sorted(f"{m}-task-{b}" for b, m in (
        p.stem.removeprefix("1013_task_").rsplit("_", 1) for p in LEGACY_RC.glob("1013_task_*.json")))
    for preset in task:
        assert "extends" not in (CONFIGS / "methods" / f"{preset}.toml").read_text().split("\n[")[0]
