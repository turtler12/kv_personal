"""The shipped ``configs/`` tree: every TOML loads through ``kvt.config.load``, the cross-file references resolve
(``kvt.config.validate`` holds the rules; these tests pin what the shipped files say), pairs hold only what depends on
their models (SPEC section 2). Key stability of every recipe is pinned by ``test_golden_keys.py``."""

from __future__ import annotations

from dataclasses import replace

import dataclasses
import hashlib
import json
import tomllib
from collections.abc import Mapping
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


RETIRED_TASKS = ("zebralogic", "longbench2")   # no task pool: their items are eval items now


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
