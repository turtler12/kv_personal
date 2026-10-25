"""The shipped ``configs/`` tree: every TOML loads through ``kvt.config.load``, the cross-file references resolve
(``kvt.config.validate`` holds the rules; these tests pin what the shipped files say), pairs hold only what depends on
their models (SPEC section 2), and every legacy run config (``scratchpads/cleanup/legacy_rc/*.json``) has its
run-defining field values reproduced by the preset / recipe that replaces it, through the explicit old-field ->
new-field table below (critic #3)."""

from __future__ import annotations

from dataclasses import replace

import dataclasses
import hashlib
import json
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import (
    load_control,
    load_endpoints,
    load_evals,
    load_globals,
    load_method,
    load_model,
    load_pair,
    load_pipeline,
    load_pipeline_pairs,
    load_prompts,
    load_recipes,
    pipeline_path,
    preset_instances,
    resolve_map_method,
    task_table,
)
from kvt.config.schema import (
    AttnCalibConfig,
    KLDistillConfig,
    LoraKLControl,
    MethodConfig,
    SelfStudyData,
    SftControl,
    TraceData,
)

CONFIGS = paths.configs_dir()
LEGACY_RC = paths.repo_root() / "scratchpads" / "cleanup" / "legacy_rc"
PAIR_KEYS = {"source", "receiver", "backends", "map_override", "speed", "data"}
"""Everything a pair file may hold: what depends on its two models (user rule 2026-10-21)."""


def _stems(sub: str) -> list[str]:
    return sorted(p.stem for p in (CONFIGS / sub).glob("*.toml") if not p.stem.startswith("_"))


def _get(obj: object, dotted: str) -> object:
    for part in dotted.split("."):
        obj = obj[part] if isinstance(obj, Mapping) else getattr(obj, part)
    return obj


def _pipeline(name: str):  # noqa: ANN202 - a PipelineConfig
    return load_pipeline(pipeline_path(name))


def _methods() -> list[tuple[str, str | None, MethodConfig]]:
    return [(p, t, load_method(p, task=t)) for p, t in preset_instances("methods")]


# ------------------------------------------------------------------------------------------------- loading
@pytest.mark.parametrize(("preset", "task"), preset_instances("methods"))
def test_method_preset_loads(preset: str, task: str | None) -> None:
    m = load_method(preset, task=task)
    assert isinstance(m, MethodConfig) and (task is None) == (m.task() is None)


def test_endpoints() -> None:
    eps = load_endpoints()
    assert sorted(eps) == ["gemma4-31b-crusoe-bf16", "glm4.7-flash-venice-fp8", "glm5.3-zai-fp8",
                           "qmsum-judge-gemini-2.5-flash", "qwen3.8-27b-deepinfra-bf16"]
    pin = eps["glm5.3-zai-fp8"]
    assert (pin.model, pin.slug, pin.provider, pin.quantization, dict(pin.reasoning), pin.effort) == (
        "glm5.3", "z-ai/glm-5.3", "z-ai", "fp8", {}, "high")
    # DECISIONS #23: both GLMs think always; the reasoning text comes back (the judge excludes it); Gemma 4 and
    # Qwen3.8 toggle
    assert all(e.thinking_modes == ("on",) for n, e in eps.items() if not n.startswith(("gemma4", "qwen3.8")))
    gemma = eps["gemma4-31b-crusoe-bf16"]
    assert (gemma.model, gemma.slug, gemma.provider, gemma.quantization, gemma.thinking_modes) == (
        "gemma-4-31b", "google/gemma-4-31b-it", "crusoe", "bf16", ("on", "off"))
    assert [n for n, e in eps.items() if e.reasoning_returned != "full"] == ["qmsum-judge-gemini-2.5-flash"]
    reask = load_globals().reask      # shared by every endpoint (old or_native)
    assert reask.empty_accept_from == 3 and (reask.cut_extra, reask.cut_rounds) == (64, 3)
    # old or_native LIMITED_ENDPOINTS: z-ai/fp8 is new-account limited (LIMITED_RPM 18); the others are not
    assert [eps[n].rpm for n in sorted(eps)] == [600, 600, 18, 600, 600]
    models = set(_stems("models"))
    assert {e.model for e in eps.values() if e.model is not None} <= models
    judge = eps["qmsum-judge-gemini-2.5-flash"]
    assert judge.model is None and dict(judge.reasoning) == {"max_tokens": 1024, "exclude": True}   # typed, as sent
    assert not any(e.legacy for e in eps.values())                   # no read-only endpoint is declared
    from kvt.scoring.base import SCORERS
    assert all(sc.endpoint is None or (sc.endpoint in eps and eps[sc.endpoint].model is None)
               for sc in SCORERS.values())


def test_eval_registry() -> None:
    reg = load_evals()
    assert {k: len(v) for k, v in reg.suites.items()} == {"full18": 18, "ladder": 20, "core13": 13, "screen6": 6,
                                                           "screen8": 8, "screen9": 9, "think_only": 10, "mistral13": 13, "off12": 12,
                                                           "longchat": 2}
    assert set(reg.suites["screen8"]) == {*reg.suites["screen6"], "ruler", "mrcr"}        # run order: test_eval_order
    assert set(reg.suites["ladder"]) == set(reg.suites["full18"]) | {"deveval@on", "bcb@on"}
    off = ("off",)
    # the Qwen ladder suite (user, 2026-10-21): mistral13 with ZebraLogic pinned on; with think off only it thinks
    core13, mistral13 = reg.select(("core13",), off), reg.select(("mistral13",), off)
    assert list(core13) == [e if e != "zebralogic@off" else "zebralogic@on" for e in mistral13]
    assert [i for i in core13 if reg.evals[i].thinking] == ["zebralogic@on"]
    assert set(reg.select(("screen6",), off)) <= set(core13)
    # + ruler_fp32 (datamix f9053df5: the fp32-map diagnostic twin) and ruler_mistral (RULER in the Mistral tokenizer)
    # + locomo (2026-10-24: LoCoMo, the long-conversation eval next to MRCR; suite longchat)
    longctx = ("ruler", "ruler_fp32", "ruler_mistral", "mrcr", "locomo")
    # + ruler_vt (rulervt: RULER variable tracking only, thinking off AND on; no task pool)
    assert len(reg.datasets) == 19 and {d for d, m in reg.datasets.items() if m == ("off",)} == {"hellaswag", "piqa",
                                                                                               "arc", *longctx}
    assert reg.datasets["ruler_vt"] == ("off", "on")
    # dataset x think: every (dataset, mode) is one eval, its trace protocol one more
    assert set(reg.evals) == {f"{d}@{m}" for d, ms in reg.datasets.items() for m in ms} | {   # no task pool: short QA,
        f"{d}@traces" for d in reg.datasets
        if d not in ("hellaswag", "piqa", "arc", *longctx, "ruler_vt", *RETIRED_TASKS)}   # RETIRED_TASKS
    assert all(e.dataset in reg.datasets and e.output == reg.evals[f"{e.dataset}@{reg.datasets[e.dataset][0]}"].output
               for e in reg.evals.values())                                       # output is per dataset
    g = load_globals()
    assert g.evals.context_cap == 32768 and g.runner.screen_n == 100
    # lily-merge 2026-10-23 (decision 5): eval item sets are tokenizer-free; no ItemRules field names a tokenizer
    assert not [f for f in vars(g.items) if "tok" in f]
    assert g.runner.pass_ == "screen"
    for e in reg.evals.values():
        assert e.seed == 0 and (e.sampling is None) == (e.mode == "choice")
        # the profile is the thinking flag's, except Mistral's visible-CoT ZebraLogic (thinking off, think profile)
        assert e.sampling in (None, "think" if e.thinking or e.id == "zebralogic@off" else "nothink"), e.id
    assert all(not reg.evals[i].thinking for i in reg.select(("off12",), off))
    assert all(reg.evals[i].thinking for i in reg.select(("think_only",), off))     # pinned on


def test_trace_evals_match_task_presets() -> None:
    """Each trace stage 2 names a traces eval of the same bench, generated at the old budget rule
    (task_stage2.py:48,96: thinking on = trace_tokens + 64; thinking off = the bench budget = trace_tokens)."""
    reg = load_evals()
    for preset, _, m in _methods():
        data = getattr(m.stage2, "data", None)
        if not isinstance(data, TraceData):
            continue
        ev = reg.evals[data.traces_eval]
        assert ev.mode == "traces" and ev.bench == data.task, preset
        assert ev.budget_first == data.trace_tokens + (64 if ev.thinking else 0), preset
        assert ev.n >= data.n_train, preset


@pytest.mark.parametrize(("preset", "task"), preset_instances("controls"))
def test_control_preset_loads(preset: str, task: str | None) -> None:
    assert task is not None and isinstance(load_control(preset, task=task), LoraKLControl | SftControl)


@pytest.mark.parametrize("name", _stems("pairs"))
def test_pair_holds_only_model_dependent_fields(name: str) -> None:
    """User rule 2026-10-21: a pair file holds only what depends on its models (no evals, maps, controls, arms)."""
    assert set(tomllib.loads((CONFIGS / "pairs" / f"{name}.toml").read_text())) <= PAIR_KEYS, name
    pair = load_pair(name)
    assert not pair.maps and not pair.controls                     # recipes are resolved only when a job names them


def test_ladder_pairs_differ_only_in_the_receiver() -> None:
    """The four Qwen3-1.7B ladder pairs, and their ladder jobs, are identical apart from the receiver."""
    rs = ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b")
    bodies = [tomllib.loads((CONFIGS / "pairs" / f"qwen3-1.7b__{r}.toml").read_text().replace(r, "R")) for r in rs]
    assert all(b == bodies[0] for b in bodies)
    jobs = _pipeline("ladder-qwen1.7b").jobs
    assert [j.pair for j in jobs] == [f"qwen3-1.7b__{r}" for r in rs]
    assert all(dataclasses.replace(j, pair="P") == dataclasses.replace(jobs[0], pair="P") for j in jobs)


def test_recipes_load() -> None:
    """Every recipe resolves; task-specific recipes run on their own bench, generic ones on the whole job selection
    (DECISIONS #21 / #30)."""
    maps, controls = load_recipes()
    for name, m in maps.items():
        assert m.evals == ("own_task" if m.method.task() else "selection"), name
    assert all(c.evals == "own_task" for c in controls.values())


def test_gemma4_job_is_canonical() -> None:
    """The Gemma 4 pipeline (merge 2026-10-23): screen8 at n = 100 (thinking off except zebralogic@on), the canonical
    map's native-head arm with the standard arms, one plot, answers and the 31B's natives on the pinned OpenRouter bf16
    endpoint ("auto", D40; choice evals local, D41), the source local, the pair's v3 pins (D43)."""
    reg = load_evals()
    pipe = _pipeline("gemma4")
    (job,) = pipe.jobs
    assert job.pair == "gemma-4-e2b__gemma-4-31b" and job.think == ("off",)
    assert list(job.eval_ids(reg)) == list(reg.select(("screen9",), ("off",)))
    assert pipe.pass_ == "screen" and pipe.screen_n in (None, 100)   # None = globals [runner] screen_n (100)
    assert job.maps == ("sup1k_nu15_tok",)   # D42
    assert job.arms in (("native:source", "map:sup1k_nu15_tok", "native:receiver", "qonly:receiver"),
                        ("native:source", "map:*", "native:receiver", "qonly:receiver"))
    assert [p.name for p in pipe.plots] == ["gemma-4-e2b_gemma-4-31b"]
    for pair in ("gemma-4-e2b__gemma-4-31b", "gemma-4-e4b__gemma-4-31b"):
        d = load_pair(pair).data
        assert d is not None and (d.pool, d.prompts) == ("generic-mix-v4-gemma4", "generic-selfstudy-v4-gemma4")   # D43
    b = load_pair("gemma-4-e2b__gemma-4-31b").backends
    assert b.answers == "openrouter:gemma4-31b-crusoe-bf16"
    assert dict(b.natives) == {"gemma-4-e2b": "hf", "gemma-4-31b": "openrouter:gemma4-31b-crusoe-bf16"}
    src, rcv = load_model("gemma-4-e2b"), load_model("gemma-4-31b")
    assert (src.chat, rcv.chat) == ("gemma4_e2b", "gemma4") and src.thinking == rcv.thinking == "toggle"
    assert src.seq_prefix == rcv.seq_prefix == ("<bos>",)


def test_mistral_job_is_screen6_thinking_off() -> None:
    """The Mistral run (user, 2026-10-21): the ladder's screen6 at n = 100, ZebraLogic as the never-thinking
    receiver's visible-CoT protocol (zebralogic@off); + RULER and MRCR since fair-evals (screen8, 2026-10-22)."""
    reg = load_evals()
    pipe = _pipeline("mistral")
    (job,) = pipe.jobs
    ids = list(job.eval_ids(reg))
    screen8 = [i.replace("zebralogic@on", "zebralogic@off") for i in reg.select(("screen8",), ("off",))]
    assert job.think == ("off",) and ids == screen8 and not any(reg.evals[i].thinking for i in ids)
    assert (pipe.pass_, pipe.screen_n) == ("screen", 100)


@pytest.mark.parametrize("name", _stems("pipelines"))
def test_pipeline_loads(name: str) -> None:
    pipe = _pipeline(name)
    pairs = load_pipeline_pairs(pipe)
    reg = load_evals()
    for job in pipe.jobs:
        assert job.pair in pairs and job.eval_ids(reg)
        assert set(job.maps) <= set(pairs[job.pair].maps) and set(job.controls) <= set(pairs[job.pair].controls)
    for plot in pipe.plots:
        assert set(plot.pairs) <= set(pairs)


# ------------------------------------------------------------------------------------------------- legacy rcs
def _on_pair(pair: str, override: Mapping[str, object]) -> MethodConfig:
    """``kvlingo`` + ``override`` under the pair's model rules (its map_override), as a recipe resolves for it."""
    p = load_pair(pair)
    assert p.data is not None
    return resolve_map_method("kvlingo", override, map_override=p.map_override,
                              data={"pool": p.data.pool, "prompts": p.data.prompts})


# legacy rc file stem -> (replacement method, extra expected new fields that no rc field states)
NO_INTERCEPT = {"stage1.intercept": {"*": "none"}}
GLM_INTERCEPT = {"stage1.intercept": {"*": "none", "index": "auto"}}   # old hard-coded glm5_map.py:978-989 rule
# The 1018 Mistral / GLM recipes read the Qwen-cut pool at 31500 / 31488 tokens: no shipped recipe since the
# per-tokenizer pools (2026-10-21); the clean code still expresses them as kvlingo + these overrides on the pair.
# The no-<s> Mistral ones differ in base.bos only, a model property now (DECISIONS #7).
QWEN_CUT = {"stage1.docs.name": "generic-mix-v1"}
QWEN3_DATA = {"pool": "generic-mix-v1", "prompts": "generic-selfstudy-v1"}   # the Qwen3 pairs' [data] (1017 rcs)
REPLACEMENT: dict[str, tuple[Callable[[], MethodConfig], dict[str, object]]] = {
    "1017_receiver_sup1k": (lambda: load_method("kvlingo", data=QWEN3_DATA), NO_INTERCEPT),
    "1018_glm5_sup1k": (lambda: _on_pair("glm4.7-flash__glm5.3", {**QWEN_CUT, "stage1.docs.context_len": 31488}),
                        GLM_INTERCEPT),
    "1018_glm5_sup1k_nu16": (lambda: _on_pair("glm4.7-flash__glm5.3", {**QWEN_CUT, "stage1.docs.context_len": 31488,
                                                                       "stage1.nu": 16}), GLM_INTERCEPT),
    "1018_mistral_sup1k_L31500": (lambda: _on_pair("ministral-3b__mistral-128b",
                                                   {**QWEN_CUT, "stage1.docs.context_len": 31500}), NO_INTERCEPT),
    "1018_mistral_sup1k_nu16_bos_L31500": (lambda: _on_pair("ministral-3b__mistral-128b", {
        **QWEN_CUT, "stage1.docs.context_len": 31500, "stage1.nu": 16}), NO_INTERCEPT),
    "1018_mistral_sup1k_nu16_L31500": (lambda: _on_pair("ministral-3b__mistral-128b", {
        **QWEN_CUT, "stage1.docs.context_len": 31500, "stage1.nu": 16}), NO_INTERCEPT),
    # stage-1-only base fit of the Mistral run (no pair entry: kvlingo with stage 2 switched off)
    "1018_mistral_base_nu8_L31500": (lambda: load_method("kvlingo", {"stage1.docs.context_len": 31500,
                                                                     "stage2": "none"}, data=QWEN3_DATA),
                                     NO_INTERCEPT),
}
# fair-evals: ZebraLogic and LongBench v2 have no task pool (their old pools are eval items now: every grid size / every
# question); their 1013 task rcs stay in legacy_rc as history, with no template to reproduce them.
RETIRED_TASKS = ("zebralogic", "longbench2")
for _p in sorted(LEGACY_RC.glob("1013_task_*.json")):
    _bench, _method = _p.stem.removeprefix("1013_task_").rsplit("_", 1)
    if _bench in RETIRED_TASKS:
        continue
    REPLACEMENT[_p.stem] = ((lambda m=_method, b=_bench: load_method(f"{m}-task", task=b)),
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
# Old hard-coded AdamW constants (distill.py:1661), now globals [stage2].
BETAS, EPS = (0.9, 0.999), 1e-8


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
    ("DistillConfig.heldout_source", "stage2.heldout.source", _same),
    ("learned.loss_kl", "stage2.loss.terms.kl.weight", _same),
    ("DistillConfig.divergence", "stage2.loss.terms.kl.divergence", _same),
    ("learned.teacher_topk", "stage2.loss.terms.kl.teacher_topk", _same),
    ("learned.stopping", "stage2.stop.kind", _same),
    ("learned.eval_every", "stage2.heldout.every", _same),
    ("learned.es_patience", "stage2.stop.patience", _same),
    ("learned.es_min_delta", "stage2.stop.min_delta", _same),
]
# Per-layer loss terms: 0.0 in every legacy rc = the term is ABSENT (off) in the new map of terms (DECISIONS #18).
LOSS_OFF = ("learned.loss_attn_out", "learned.loss_attn_map", "learned.loss_hidden")
CALIB: list[Row] = [
    ("learned_kind", "stage2.kind", lambda v: {"CalibStage": "attn_calib"}[v]),
    ("learned.data", "stage2.data.kind", _same),
    ("learned.n_train", "stage2.data.n_train", _same),
    ("learned.n_heldout", "stage2.data.n_heldout", _same),
    ("learned.context_len", "stage2.data.context_len", _same),
    *[(f"learned.{f}", f"stage2.{f}", _same) for f in (
        "epochs", "rank", "lr", "weight_decay", "grad_clip", "init_std",
        "key_kl_weight", "key_out_weight", "value_eps", "item_views")],
    ("learned.es_continuation", "stage2.cont.length", _same),
    ("learned.stopping", "stage2.stop.kind", _same),
    ("learned.es_eval_every", "stage2.snapshot_every", _same),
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
DROPPED_UNREAD = {"ridge_distill": ("k_candidates", "learned.doc_overlap", "learned.loss_every"),
                  "heterofold": ("ridge_lambda", "k_candidates", "kv_nu", "kv_center_ridge", "learned.doc_overlap",
                                 "learned.tail_window"),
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
    # warmup written out with the old rounding; old AdamW constants; per-layer loss terms off (absent)
    if method.stage2 is not None:
        frac = _legacy(rc, "learned.warmup_frac")
        if isinstance(method.stage2, KLDistillConfig):
            o = method.stage2.optim
            g = load_globals().stage2
            assert o.warmup_steps == max(1, int(frac * o.steps)) and (g.betas, g.eps) == (BETAS, EPS), stem
            for old in LOSS_OFF:
                assert _legacy(rc, old) == 0.0, (stem, old)
                covered.add(old)
            assert set(method.stage2.loss.terms) == {"kl"} and method.stage2.loss.reduce == "example_mean"
        else:
            st2 = method.stage2
            budget = st2.item_views if isinstance(st2.data, TraceData) else st2.data.n_train * st2.epochs
            assert st2.warmup_steps == (max(1, int(frac * budget)) if frac > 0 else 0), stem
            assert st2.select_metric == ("e2e_kl" if st2.stop.kind == "early_stop" else "layer_attn")
        covered.add("learned.warmup_frac")
        cont = method.stage2.cont
        # DECISIONS #15 / #40: the legacy whole-turn mask everywhere (never-thinking receivers included)
        assert (cont.supervise, cont.window, cont.supervise_question) == ("both", "turn_prefix", False), stem
    # stage 2 present iff the rc has a learned stage; trace data reads the stage-1 task bench
    assert (method.stage2 is None) == (rc["learned"] is None)
    covered.add("learned_kind")      # mapped by DISTILL / CALIB, or None together with learned (closed form)
    if method.stage2 is not None:
        if isinstance(method.stage2.data, TraceData):
            assert method.stage2.data.task == method.stage1.docs.name
            assert method.stage2.data.traces_eval == f"{stem.split('_')[2]}@traces"
        if rc["learned_kind"] == "DistillStage":
            assert method.stage2.adapter.kind == "lowrank"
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
    retired = {p.stem for p in LEGACY_RC.glob("1013_task_*.json") if p.stem.removeprefix("1013_task_").rsplit("_", 1)[0]
               in RETIRED_TASKS}
    assert sorted(p.stem for p in LEGACY_RC.glob("*.json") if p.stem not in retired) == sorted(REPLACEMENT)


def test_task_templates_cover_the_legacy_task_rcs() -> None:
    """SPEC section 2: one template per method + the per-bench table; every 1013 task rc is one (template, row)."""
    templates = {p for p, t in preset_instances("methods") if t is not None}
    assert templates == {"kvlingo-task", "ridge-task", "heterofold-task"}
    rows = task_table()
    for p in LEGACY_RC.glob("1013_task_*.json"):
        bench, method = p.stem.removeprefix("1013_task_").rsplit("_", 1)
        assert f"{method}-task" in templates and (bench in rows) != (bench in RETIRED_TASKS), p.stem


# ------------------------------------------------------------------------------------------------- DECISIONS 1-9
def test_job_evals_are_what_ran() -> None:
    """DECISIONS #8: each pipeline job's evals = what was actually run (the variants a model serves named there)."""
    reg = load_evals()
    core13 = list(reg.select(("core13",), ("off",)))

    def ids(pipe: str) -> dict[str, list[str]]:
        return {j.pair: list(j.eval_ids(reg)) for j in _pipeline(pipe).jobs}

    # the ladder runs screen6 as committed, then core13 (user, 2026-10-21); the 8B task study adds the long-QA
    # thinking-on evals its task maps / controls are evaluated on (own_task)
    screen6 = list(reg.select(("screen6",), ("off",)))
    screen8 = list(reg.select(("screen8",), ("off",)))         # screen6 + RULER + MRCR (fair-evals, user 2026-10-22)
    assert set(map(tuple, ids("ladder-qwen1.7b").values())) == {tuple(screen8)}       # only zebralogic thinks
    assert set(screen6) < set(core13)
    assert ids("qwen8b-task") == {"qwen3-1.7b__qwen3-8b": core13 + [
        "quality@on", "contractnli@on", "bamboo@on", "longhealth@on", "longbench2@on"]}
    assert ids("mistral") == {"ministral-3b__mistral-128b": [i.replace("zebralogic@on", "zebralogic@off")
                                                             for i in screen8]}
    glm = ids("glm")["glm4.7-flash__glm5.3"]
    assert glm == list(reg.select(("think_only",), ("on",))) and len(glm) == 10
    assert set(glm) == {f"{d}@on" for d, m in reg.datasets.items()                         # every thinking-on eval
                        if "on" in m and d != "ruler_vt"}            # but the rulervt multi-hop diagnostic (Qwen only)


def test_answer_caps() -> None:
    """DECISIONS #5: the canonical cap is 1024, for every receiver (user, 2026-10-21: no cap-4096 8B exception)."""
    def cap(pair: str) -> int:
        return load_pair(pair, maps=("sup1k",)).maps["sup1k"].method.stage2.data.answers_cap   # type: ignore[union-attr]

    assert load_method("kvlingo").stage2.data.answers_cap == 1024     # type: ignore[union-attr]
    for pair in _stems("pairs"):
        assert cap(pair) == 1024, pair


def test_model_rules_of_the_non_qwen_pairs() -> None:
    """The model-specific map rules: each tokenizer its own stage-1 pool (2026-10-21) and GLM's index intercept."""
    def docs(pair: str, recipe: str = "sup1k") -> tuple[str, int]:
        d = load_pair(pair, maps=(recipe,)).maps[recipe].method.stage1.docs
        return d.name, d.context_len

    assert docs("ministral-3b__mistral-128b", "sup1k_nu16") == ("generic-mix-v4-mistral-128b", 32768)   # D43
    assert docs("glm4.7-flash__glm5.3") == ("generic-mix-v4-glm5.3", 32768)
    assert docs("qwen3-1.7b__qwen3-8b") == ("generic-mix-v4-qwen3", 32768)
    assert docs("gemma-4-e2b__gemma-4-31b", "sup1k_nu15_p128") == ("generic-mix-v4-gemma4", 32768)
    glm = load_pair("glm4.7-flash__glm5.3", maps=("sup1k",)).maps["sup1k"].method.stage1
    assert dict(glm.intercept) == {"*": "none", "index": "auto"}   # type: ignore[union-attr]


# old 1015 FT checkpoints of the plot of record (tools/ft1015/plot_cfgs_1015.json): control -> checkpoint epoch
FT_EPOCHS = {"ft_distill_deveval": 3, "ft_distill_qmsum": 3, "ft_distill_math500": 3, "ft_distill_bcb": 2,
             "ft_distill_quality": 3, "ft_distill_contractnli": 2, "ft_distill_longhealth": 3, "ft_distill_bamboo": 3,
             "ft_gold_deveval": 2, "ft_gold_qmsum": 3, "ft_gold_math500": 1, "ft_gold_bcb": 3}
LORA_BENCHES = ("quality", "contractnli", "longhealth", "bamboo", "qmsum", "deveval")   # minus RETIRED_TASKS


def test_controls_of_the_plot_of_record() -> None:
    """DECISIONS #2: A+LoRA (r3 / r32, the KVLingo task map's data / optim / stop) and A+FT (distill-8B, gold) on
    the 1.7B -> 8B pair (configs/recipes.toml; the qwen8b-task job runs the LoRA ones); every eval a control names
    exists with the right protocol."""
    reg = load_evals().evals
    entries = {k: c for k, c in load_recipes()[1].items() if not k.endswith("_smoke")}
    ctrls = {k: e.control for k, e in entries.items()}
    for k, e in entries.items():                                                     # DECISIONS #26: presets x tasks
        assert k.endswith(f"_{e.task}") and k.replace("_task", "").removesuffix(f"_{e.task}") == e.preset.replace("-", "_")
    lora = {f"lora_r{r}_task_{b}" for r in (3, 32) for b in LORA_BENCHES}
    assert set(ctrls) == lora | set(FT_EPOCHS)
    for r in (3, 32):
        for b in LORA_BENCHES:
            c, task = ctrls[f"lora_r{r}_task_{b}"], load_method("kvlingo-task", task=b)
            assert isinstance(c, LoraKLControl) and isinstance(task.stage2, KLDistillConfig)
            assert (c.data, c.cont, c.optim, c.heldout, c.stop, c.seed) == (
                task.stage2.data, task.stage2.cont, task.stage2.optim, task.stage2.heldout, task.stage2.stop, task.seed)
            assert c.rank == r and c.alpha == r and c.init_std == task.stage2.adapter.init_std
    for name, ep in FT_EPOCHS.items():
        c = ctrls[name]
        assert isinstance(c, SftControl) and c.checkpoint_epoch == ep and c.epochs == 3 and c.mode == "full"
        assert c.lr == (5e-6 if c.kd else 1e-5) and c.kd == name.startswith("ft_distill") == c.finished_only
        assert c.eff_batch in (8, 16) and c.weight_decay == 0.01 and c.warmup_frac == 0.05
        pe = reg[c.prompts_eval]
        assert pe.bench == c.task and pe.task_splits and pe.mode == "generate", name
        if c.target_eval is not None:
            te = reg[c.target_eval]
            assert te.bench == c.task and te.thinking == pe.thinking, name
            assert te.mode == ("traces" if c.target == "traces" else "generate") and te.task_splits, name
    assert set(_pipeline("qwen8b-task").jobs[0].controls) == lora


def test_trace_consumers_fit_their_traces() -> None:
    """Every TraceData consumer (map recipes, controls) reads a traces eval of its bench whose first-pass budget holds
    its trace_tokens (thinking on: + the 64-token margin) and whose n covers its train items (the --plan check)."""
    reg = load_evals().evals
    maps, controls = load_recipes()
    datas = [(n, getattr(m.method.stage2, "data", None)) for n, m in maps.items()]
    datas += [(n, c.control.data) for n, c in controls.items() if isinstance(c.control, LoraKLControl)]
    for name, d in datas:
        if isinstance(d, TraceData):
            ev = reg[d.traces_eval]
            assert ev.mode == "traces" and ev.bench == d.task, (name, d)
            assert d.trace_tokens + (64 if ev.thinking else 0) <= ev.budget_first and d.n_train <= ev.n, (name, d)


def test_method_smoke_pair_and_smoke_pipeline() -> None:
    """DECISIONS #9 (0.6B -> 1.7B method smokes) and #4 (the smoke pipeline has no paid steps, 2 evals per job)."""
    pipe = _pipeline("smoke")
    pairs = load_pipeline_pairs(pipe)
    smoke = pairs["qwen3-0.6b__qwen3-1.7b"]
    kinds = {(m.method.stage1.kind, getattr(m.method.stage2, "kind", None)) for m in smoke.maps.values()}
    assert kinds == {("reldepth_ridge", "kl_distill"), ("topk_ridge", None), ("recolor", "attn_calib"),
                     ("rwridge", None)}
    # sft_smoke is out of the pipeline until kvt/data has an SFT example builder (steps.control_ref raises at plan time)
    assert {c.control.kind for c in smoke.controls.values()} == {"lora_kl"}
    assert not pipe.allow_paid and pipe.screen_n == 10
    reg = load_evals()
    from kvt.scoring.base import SCORERS
    for job in pipe.jobs:
        ids = job.eval_ids(reg)
        assert len(ids) == 2, job
        assert all(reg.evals[e].scorer is None or SCORERS[reg.evals[e].scorer].endpoint is None for e in ids)
        b = pairs[job.pair].backends
        assert b.answers == "hf" and set(b.natives.values()) == {"hf"}, job.pair   # nothing paid


# ------------------------------------------------------------------------------------------------- R1 refactor
REAL_WINDOW = {"qwen3-0.6b": 32768, "qwen3-1.7b": 32768, "qwen3-4b": 32768, "qwen3-8b": 32768, "qwen3-14b": 32768,
               "qwen3-32b": 32768, "ministral-3b": 262144, "mistral-128b": 262144, "glm4.7-flash": 202752,
               "glm5.3": 1048576, "qwen3.5-0.8b": 262144,
               "qwen3.5-2b": 262144, "qwen3.5-4b": 262144, "qwen3.5-9b": 262144, "qwen3.5-27b": 262144,
               "qwen3.8-27b": 262144, "gemma-4-e2b": 131072, "gemma-4-31b": 262144, "gemma-4-e4b": 131072}


def test_context_max_is_the_real_window() -> None:
    """DECISIONS #32: the model's real window (Qwen3 32768: its config's 40960 is 32k output + 8k headroom)."""
    assert {m: load_model(m).context_max for m in _stems("models")} == REAL_WINDOW
    assert all(load_model(m).adapter_options == {} for m in _stems("models"))


OLD_SELFSTUDY = Path.home() / "kvt_data_ref" / "kvt" / "reasoning_corpus" / "generic-selfstudy-v1.jsonl"
OLD_GENERIC_DATA = Path.home() / "kvt_ref" / "kvt" / "generic_data.py"


def test_prompt_set_templates_are_the_old_ones() -> None:
    """DECISIONS #16: the generic-selfstudy-v1 templates / thinking flags are the old TEMPLATES / THINKING verbatim,
    and the assignment rule picks every legacy row's template (all 1,380 rows, when the reference data is present)."""
    ps = load_prompts("generic-selfstudy-v1")
    assert list(ps.families) == ["code", "dialogue", "web", "puzzle", "chat"]
    assert {f: ps.families[f].thinking for f in ps.families} == {"code": False, "dialogue": False, "web": False,
                                                                  "puzzle": True, "chat": True}
    assert ps.provenance.context_cap == 7500 and ps.provenance.max_prompt == 8192
    assert ps.provenance.count_tokenizer["cut"].startswith("Qwen/Qwen3-8B@")
    if not OLD_GENERIC_DATA.is_file():
        pytest.skip("~/kvt_ref not present")
    src = OLD_GENERIC_DATA.read_text()
    ns: dict[str, object] = {}
    exec("from typing import *\n" + src[src.index("TEMPLATES: dict"):src.index("\n\n\ndef raw_dir")], ns)
    assert {f: tuple((t.name, t.text) for t in fam.templates) for f, fam in ps.families.items()} == ns["TEMPLATES"]
    if not OLD_SELFSTUDY.is_file():
        pytest.skip("~/kvt_data_ref not present")
    a = ps.assign
    for line in OLD_SELFSTUDY.read_text().splitlines():
        row = json.loads(line)
        fam = ps.families[row["family"]]
        idx = int(hashlib.sha256("\0".join((a.salt, a.tag, row["id"])).encode()).hexdigest(), 16) % len(fam.templates)
        assert fam.templates[idx].name == row["template"] and fam.thinking == row["thinking"], row["id"]
        ins = fam.templates[idx].text
        if ins and "{" not in ins:
            assert row["prefix"].endswith("\n\n" + ins), row["id"]                      # the assembly rule


def test_stage2_presets_share_the_selfstudy_examples() -> None:
    """DECISIONS #37: generic HeteroFold trains on exactly the KVLingo self-study examples and answers, in the pre-D27
    layout (attn_calib maps whole prefixes: no native chat head; KVLingo follows D27, ``mapped = "context_only"``)."""
    kv, hf = load_method("kvlingo").stage2, load_method("heterofold").stage2
    assert isinstance(kv, KLDistillConfig) and isinstance(hf, AttnCalibConfig)
    assert isinstance(hf.data, SelfStudyData) and kv.data.mapped == "context_only"
    assert hf.data == replace(kv.data, mapped="context+instruction") and hf.cont == kv.cont
    assert hf.queries == "native" and hf.tail_window is None


def test_trace_filters_and_selection_paths() -> None:
    """hidden_constants J2-J4 / H10 written out: the old trace filters and the per-data-kind held-out path."""
    t = load_globals().traces
    assert (t.drop_looped, t.drop_empty, t.keep_out_of_budget, t.strip_stop, t.think_margin) == (
        True, True, True, "thinking_off", 64)
    for preset, _, m in _methods():
        st2 = m.stage2
        if isinstance(st2, KLDistillConfig):
            assert st2.heldout.path == ("eval_dtype" if isinstance(st2.data, TraceData) else "train_fp32"), preset
