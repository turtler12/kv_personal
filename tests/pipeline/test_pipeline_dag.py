"""DAG build and ``kvt run --plan`` checks on the repo configs (CPU, no data, no weights)."""

from __future__ import annotations

import functools
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.config.load import (
    load_endpoints,
    load_evals,
    load_globals,
    load_method,
    load_models,
    load_pair,
    load_pipeline,
    load_prompt_sets,
)
from kvt.config.schema import EvalRegistry, FrozenMap, MapEntry
from kvt.pipeline.base import StepKey
from kvt.pipeline.dag import Dag, PlanContext, load_context, plan, plan_diff, plan_lines
from kvt.pipeline.runner import restrict

HEADER = """gpus = {gpus}
retries = 3
retry_backoff_s = [60, 300, 900]
allow_paid = {paid}
screen_n = "none"
"""
GLM = "glm4.7-flash__glm5.3"
Q8 = "qwen3-1.7b__qwen3-8b"


@functools.cache
def _base() -> tuple[dict, EvalRegistry, dict, dict, object]:
    return load_models(), load_evals(), load_endpoints(), load_prompt_sets(), load_globals()


@functools.cache
def _pair(name: str):  # noqa: ANN202
    return load_pair(name)


def job(pair: str, maps: list[str] = (), controls: list[str] = (), evals: list[str] = (),  # type: ignore[assignment]
        screen_only: bool = False) -> str:
    q = lambda xs: "[" + ", ".join(f'"{x}"' for x in xs) + "]"  # noqa: E731
    return (f'[[jobs]]\npair = "{pair}"\nmaps = {q(maps)}\ncontrols = {q(controls)}\nevals = {q(evals)}\n'
            f'stop_after_screen = {str(screen_only).lower()}\n')


def ctx_for(tmp_path: Path, body: str, *, gpus: int = 8, paid: bool = True, **pairs: object) -> PlanContext:
    path = tmp_path / "p.toml"
    plots = "" if "[[plots]]" in body else "plots = []\n"
    path.write_text(HEADER.format(gpus=gpus, paid=str(paid).lower()) + plots + body)
    pipe = load_pipeline(path)
    models, evals, endpoints, prompts, rules = _base()
    ps = {j.pair: _pair(j.pair) for j in pipe.jobs}
    ps.update(pairs)  # type: ignore[arg-type]
    return PlanContext(pipeline=pipe, path=path, pairs=ps, models=models, evals=evals, endpoints=endpoints,
                       prompts=prompts, rules=rules)  # type: ignore[arg-type]


def by_kind(dag: Dag) -> Counter:
    return Counter(k.kind for k in dag.steps)


def nodes(dag: Dag, kind: str, **args: object) -> list:
    return [n for n in dag.steps.values() if n.key.kind == kind and all(n.spec.args.get(a) == v
                                                                        for a, v in args.items())]


def errors(dag: Dag) -> str:
    return "\n".join(str(i) for i in dag.errors())


@pytest.mark.parametrize("name", ["smoke", "example"])
def test_repo_pipelines_plan_cleanly_and_stably(name: str) -> None:
    path = Path(__file__).resolve().parents[2] / "configs" / "pipelines" / f"{name}.toml"
    a, b = plan(load_context(path)), plan(load_context(path))
    assert not a.errors(), errors(a)
    assert list(a.steps) == list(b.steps) and a.sha() == b.sha()
    assert plan_lines(a)[0].startswith(f"pipeline {name}: ")
    for n in a.steps.values():                                   # every full step waits for its own screen
        if n.key.kind in ("eval", "native") and n.phase == "full" and n.spec.args.get("items") == "eval":
            assert any(a.steps[d].phase == "screen" and d.kind == n.key.kind for d in n.deps)


def test_natives_shared_across_pairs_collapse() -> None:
    path = Path(__file__).resolve().parents[2] / "configs" / "pipelines" / "example.toml"
    dag = plan(load_context(path))
    src = nodes(dag, "native", model="qwen3-1.7b", eval="quality_off", arm="native")
    ids = {n.key.name.split("/shard")[0] for n in src}                       # 4 ladder jobs, one screen + one full
    assert len(ids) == 2 and {n.phase for n in src} == {"screen", "full"}
    assert by_kind(dag)["answers"] == 5                                       # one answer set per receiver


def test_stats_shared_by_nu_variants(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k", "sup1k_nu16"], evals=["zebralogic"])))
    assert not dag.errors(), errors(dag)
    stats, fits = nodes(dag, "stats"), nodes(dag, "fit")
    assert len(stats) == 1 and len(fits) == 2
    assert all(stats[0].key in f.deps for f in fits)
    answers = nodes(dag, "answers")
    assert len(answers) == 1 and all(answers[0].key in f.deps for f in fits)
    assert answers[0].res.gpus == 0 and "openrouter:glm5.3-zai-fp8" in answers[0].res.tokens
    assert {n.phase for n in nodes(dag, "eval", arm="map:sup1k")} == {"screen", "full"}
    assert not nodes(dag, "eval", arm="map:sup1k_nu16")              # fitted, but not an arm of this pair


def test_task_arms_only_on_their_own_bench(tmp_path: Path) -> None:
    body = job(Q8, ["sup1k", "task_quality"], ["lora_r3_task_quality"], ["quality_off", "quality_think"])
    dag = plan(ctx_for(tmp_path, body))
    assert not dag.errors(), errors(dag)
    task = nodes(dag, "eval", arm="map:task_quality")
    ctrl = nodes(dag, "eval", arm="control:lora_r3_task_quality")
    assert {n.spec.args["eval"] for n in task} == {"quality_think"} == {n.spec.args["eval"] for n in ctrl}
    assert {n.spec.args["eval"] for n in nodes(dag, "eval", arm="map:sup1k")} == {"quality_off", "quality_think"}
    traces = nodes(dag, "traces")
    assert sorted({(n.spec.args["items"], n.spec.args["n"]) for n in traces}) == [("task_train", 1280),
                                                                                  ("task_val", 99)]
    assert len(traces) == 1 + 8                                          # 1280 train items in 8 shards on 8 GPUs
    fit = next(n for n in nodes(dag, "fit") if n.spec.args["map"] == "task_quality")
    ctl = nodes(dag, "control")[0]
    assert {t.key for t in traces} <= set(fit.deps) and {t.key for t in traces} <= set(ctl.deps)
    # natives / qonly arms are not restricted; arms naming maps outside the job vanish
    assert not nodes(dag, "eval", arm="map:task_bcb")


def test_scores_plots_and_phase_order(tmp_path: Path) -> None:
    body = job(Q8, ["sup1k"], evals=["deveval", "hellaswag"]) + \
        '[[plots]]\nname = "q8"\nkind = "pair"\npair = "' + Q8 + '"\n'
    dag = plan(ctx_for(tmp_path, body))
    assert not dag.errors(), errors(dag)
    assert len(nodes(dag, "scorer_env")) == 1
    s_full = next(n for n in nodes(dag, "score", arm="map:sup1k") if n.phase == "full")
    s_screen = next(n for n in nodes(dag, "score", arm="map:sup1k") if n.phase == "screen")
    e_full = [n for n in nodes(dag, "eval", arm="map:sup1k", eval="deveval") if n.phase == "full"]
    shards = sorted(tuple(n.spec.extent["shard"]) for n in e_full)
    assert len(shards) > 1 and shards == [(i, len(shards)) for i in range(len(shards))]
    assert s_screen.key in s_full.deps and {n.key for n in e_full} <= set(s_full.deps)
    assert all(s_screen.key in n.deps for n in e_full)                       # screen, score, then full
    assert not nodes(dag, "score", eval="hellaswag")                       # choice evals are scored in run
    plot_screen = next(n for n in nodes(dag, "plot") if n.phase == "screen")
    assert s_screen.key in plot_screen.deps
    hs = next(n for n in nodes(dag, "eval", arm="map:sup1k", eval="hellaswag") if n.phase == "screen")
    assert hs.key in plot_screen.deps
    order = dag.order(dag.ready(frozenset()))
    assert order[0].kind in ("weights", "answers", "stats")               # critical path first


def test_paid_calls_need_allow_paid(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["zebralogic", "qmsum_think"]), paid=False))
    text = errors(dag)
    assert "paid OpenRouter calls without allow_paid" in text and "'answers'" in text
    assert "'native:glm5.3'" in text and "qmsum_judge" in text
    assert not any(k.kind == "parity" for k in dag.steps)        # the paid parity report is by hand, never planned


def test_thinking_and_choice_backends_refused(tmp_path: Path) -> None:
    glm = _pair(GLM)
    bad = replace(glm, evals=replace(glm.evals, add=("deveval", "hellaswag")))
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"]), **{GLM: bad}))
    text = errors(dag)
    assert "thinking off requested, but glm5.3 is thinking='always'" in text
    assert "choice evals run locally" in text


def test_job_evals_must_be_in_the_selection(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["quality_off"])))
    assert "not in the pair's selection" in errors(dag)


def test_mla_attn_calib_refused_at_plan(tmp_path: Path) -> None:
    glm = _pair(GLM)
    hf = MapEntry(preset="heterofold", task=None, override=FrozenMap(), method=load_method("heterofold"),
                  legacy_run_key=None, evals="selection")
    pair = replace(glm, maps=FrozenMap({**glm.maps, "hf": hf}))
    dag = plan(ctx_for(tmp_path, job(GLM, ["hf"], evals=["zebralogic"]), **{GLM: pair}))
    assert "ATTENTION_OUTPUT" in errors(dag)


def test_trace_budget_must_fit(tmp_path: Path) -> None:
    evals = _base()[1]
    tr = evals.evals["zebralogic_traces"]
    small = EvalRegistry(evals=FrozenMap({**evals.evals, "zebralogic_traces": replace(tr, budget_first=1000)}),
                         suites=evals.suites)
    ctx = ctx_for(tmp_path, job("qwen3-0.6b__qwen3-1.7b", [], ["lora_smoke"], ["zebralogic"]))
    dag = plan(replace(ctx, evals=small))
    assert "trace_tokens 1024 (+64) > zebralogic_traces.budget_first 1000" in errors(dag)
    ok = plan(ctx)
    assert not ok.errors(), errors(ok)


def test_legacy_natives_and_legacy_map(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["zebralogic"])))
    assert not nodes(dag, "native", model="glm5.3")                    # migrated legacy rows: plotted, never run
    assert any("read-only legacy rows" in i.msg for i in dag.issues)
    mis = "ministral-3b__mistral-128b"
    m = _pair(mis)
    m = replace(m, arms=(*m.arms, "map:legacy_sup1k"))
    dag = plan(ctx_for(tmp_path, job(mis, ["legacy_sup1k"], evals=["quality_off"]), **{mis: m}))
    assert not dag.errors(), errors(dag)
    assert not nodes(dag, "fit")
    mapped = nodes(dag, "eval", arm="map:legacy_sup1k")
    assert mapped and all(n.phase == "full" or {d.kind for d in n.deps} == {"weights"} for n in mapped)
    assert any("read-only legacy map rc-f6d4a0544319" in i.msg for i in dag.issues)


def test_gpus_must_fit_the_pod(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["zebralogic"]), gpus=4))
    assert "layout.fit needs 8 GPUs > pipeline gpus 4" in errors(dag)


def test_restrict_to_scorer_envs(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval", "bcb"])))
    sub = restrict(dag, ["scorer_env"])
    assert by_kind(sub) == Counter({"scorer_env": 2})


def test_logical_ids_weights_and_screen_only(tmp_path: Path) -> None:
    body = job(Q8, ["sup1k"], evals=["deveval"], screen_only=True) + '[[plots]]\nname = "q8"\nkind = "pair"\npair = "' \
        + Q8 + '"\n'
    dag = plan(ctx_for(tmp_path, body))
    assert not dag.errors(), errors(dag)
    fit = dag.steps[StepKey("fit", f"{Q8}/sup1k")]
    assert dag.steps[StepKey("eval", f"{Q8}/map:sup1k/deveval/screen")].deps[0] == fit.key
    assert {StepKey("weights", "qwen3-1.7b"), StepKey("weights", "qwen3-8b")} <= set(fit.deps)
    assert all(not n.deps for n in nodes(dag, "weights"))
    assert {n.phase for k in ("eval", "native", "score", "plot") for n in nodes(dag, k)} == {"screen"}
    assert fit.step_id == f"fit/{Q8}/sup1k"


def test_plan_diff_lists_added_removed_and_changed_nodes(tmp_path: Path) -> None:
    a = plan(ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval"])))
    b = plan(ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval", "bcb"])))
    assert plan_diff(a.to_json(), a) == []
    diff = plan_diff(a.to_json(), b)
    assert diff and all(x.startswith("+ ") for x in diff) and any("/bcb/" in x for x in diff)
    evals = _base()[1]
    spec = evals.evals["deveval"]
    edited = EvalRegistry(evals=FrozenMap({**evals.evals, "deveval": replace(spec, seed=spec.seed + 1)}),
                          suites=evals.suites)
    ctx = ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval"]))
    changed = plan_diff(a.to_json(), plan(replace(ctx, evals=edited)))
    assert changed and all(x.startswith("~ ") and "deveval" in x for x in changed)
