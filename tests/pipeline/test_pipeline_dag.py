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
from kvt.models.placement import Gpus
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
POD = Gpus.parse("8x141")      # the repo pipelines (gpus = "auto") planned for an 8 x H200 pod
Q8 = "qwen3-1.7b__qwen3-8b"


@functools.cache
def _base() -> tuple[dict, EvalRegistry, dict, dict, object]:
    return load_models(), load_evals(), load_endpoints(), load_prompt_sets(), load_globals()


@functools.cache
def _pair(name: str, maps: tuple[str, ...] = (), controls: tuple[str, ...] = ()):  # noqa: ANN202
    return load_pair(name, maps=maps, controls=controls)


def job(pair: str, maps: list[str] = (), controls: list[str] = (), evals: list[str] = (),  # type: ignore[assignment]
        arms: list[str] | None = None, think: list[str] = ("off",)) -> str:  # type: ignore[assignment]
    """A ``[[jobs]]`` table; ``arms`` default: both natives + every map and control of the job."""
    q = lambda xs: "[" + ", ".join(f'"{x}"' for x in xs) + "]"  # noqa: E731
    if arms is None:
        arms = ["native:source", *(["map:*"] if maps else []), *(["control:*"] if controls else []), "native:receiver"]
    return (f'[[jobs]]\npair = "{pair}"\nmaps = {q(maps)}\ncontrols = {q(controls)}\nevals = {q(evals)}\n'
            f'think = {q(think)}\narms = {q(arms)}\n')


def ctx_for(tmp_path: Path, body: str, *, gpus: int = 8, paid: bool = True, pass_: str | None = None,
            **pairs: object) -> PlanContext:
    """The plan context of ``body`` on ``gpus`` x 141 GB (``pass_``: the pipeline's pass); ``pairs`` replace loaded
    pairs (with their own maps)."""
    path = tmp_path / "p.toml"
    plots = "" if "[[plots]]" in body else "plots = []\n"
    plots += "" if pass_ is None else f'pass = "{pass_}"\n'
    path.write_text(HEADER.format(gpus=gpus, paid=str(paid).lower()) + plots + body)
    pipe = load_pipeline(path)
    models, evals, endpoints, prompts, rules = _base()
    ps = {j.pair: _pair(j.pair, j.maps, j.controls) for j in pipe.jobs if j.pair not in pairs}
    ps.update(pairs)  # type: ignore[arg-type]
    return PlanContext(pipeline=pipe, path=path, pairs=ps, models=models, evals=evals, endpoints=endpoints,
                       prompts=prompts, rules=rules, gpus=Gpus.parse(f"{gpus}x141"))  # type: ignore[arg-type]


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
    a, b = plan(load_context(path, gpus=POD)), plan(load_context(path, gpus=POD))
    assert not a.errors(), errors(a)
    assert list(a.steps) == list(b.steps) and a.sha() == b.sha()
    assert plan_lines(a)[0].startswith(f"pipeline {name}: ")
    for n in a.steps.values():                                   # every full step waits for its own screen
        if n.key.kind in ("eval", "native") and n.phase == "full" and n.spec.args.get("items") == "eval":
            assert any(a.steps[d].phase == "screen" and d.kind == n.key.kind for d in n.deps)


def test_natives_shared_across_pairs_collapse() -> None:
    path = Path(__file__).resolve().parents[2] / "configs" / "pipelines" / "example.toml"
    dag = plan(load_context(path, gpus=POD))
    src = nodes(dag, "native", model="qwen3-1.7b", eval="quality@off", arm="native")
    ids = {n.key.name.split("/shard")[0] for n in src}                       # 4 ladder jobs, one screen + one full
    assert len(ids) == 2 and {n.phase for n in src} == {"screen", "full"}
    assert by_kind(dag)["answers"] == 5                                       # one answer set per receiver


def test_stats_shared_by_nu_variants(tmp_path: Path) -> None:
    arms = ["native:source", "map:sup1k", "native:receiver"]
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k", "sup1k_nu16"], evals=["zebralogic@on"], arms=arms)))
    assert not dag.errors(), errors(dag)
    stats, fits = nodes(dag, "stats"), nodes(dag, "fit")
    assert len(stats) == 1 and len(fits) == 2
    assert all(stats[0].key in f.deps for f in fits)
    answers = nodes(dag, "answers")
    assert len(answers) == 1 and all(answers[0].key in f.deps for f in fits)
    assert answers[0].res.gpus == 0 and "openrouter:glm5.3-zai-fp8" in answers[0].res.tokens
    assert {n.phase for n in nodes(dag, "eval", arm="map:sup1k")} == {"screen", "full"}
    assert not nodes(dag, "eval", arm="map:sup1k_nu16")              # fitted, but not an arm of this job


def test_task_arms_only_on_their_own_bench(tmp_path: Path) -> None:
    body = job(Q8, ["sup1k", "task_quality"], ["lora_r3_task_quality"], ["quality@off", "quality@on"])
    dag = plan(ctx_for(tmp_path, body))
    assert not dag.errors(), errors(dag)
    task = nodes(dag, "eval", arm="map:task_quality")
    ctrl = nodes(dag, "eval", arm="control:lora_r3_task_quality")
    assert {n.spec.args["eval"] for n in task} == {"quality@on"} == {n.spec.args["eval"] for n in ctrl}
    assert {n.spec.args["eval"] for n in nodes(dag, "eval", arm="map:sup1k")} == {"quality@off", "quality@on"}
    traces = nodes(dag, "traces")
    assert sorted({(n.spec.args["items"], n.spec.args["n"]) for n in traces}) == [("task_train", 1280),
                                                                                  ("task_val", 99)]
    assert len(traces) == 1 + 8                                          # 1280 train items in 8 shards on 8 GPUs
    fit = next(n for n in nodes(dag, "fit") if n.spec.args["map"] == "task_quality")
    ctl = nodes(dag, "control")[0]
    assert {t.key for t in traces} <= set(fit.deps) and {t.key for t in traces} <= set(ctl.deps)
    # a glob matches only the job's maps
    assert not nodes(dag, "eval", arm="map:task_bcb")


def test_scores_plots_and_phase_order(tmp_path: Path) -> None:
    body = job(Q8, ["sup1k"], evals=["deveval", "hellaswag"]) + \
        '[[plots]]\nname = "q8"\npairs = ["' + Q8 + '"]\n'
    dag = plan(ctx_for(tmp_path, body))
    assert not dag.errors(), errors(dag)
    assert len(nodes(dag, "scorer_env")) == 1
    s_full = next(n for n in nodes(dag, "score", arm="map:sup1k") if n.phase == "full")
    s_screen = next(n for n in nodes(dag, "score", arm="map:sup1k") if n.phase == "screen")
    e_full = [n for n in nodes(dag, "eval", arm="map:sup1k", eval="deveval@off") if n.phase == "full"]
    shards = sorted(tuple(n.spec.extent["shard"]) for n in e_full)
    assert len(shards) > 1 and shards == [(i, len(shards)) for i in range(len(shards))]
    assert s_screen.key in s_full.deps and {n.key for n in e_full} <= set(s_full.deps)
    assert all(s_screen.key in n.deps for n in e_full)                       # screen, score, then full
    assert not nodes(dag, "score", eval="hellaswag@off")                     # choice evals are scored in run
    plot_screen = next(n for n in nodes(dag, "plot") if n.phase == "screen")
    assert s_screen.key in plot_screen.deps
    hs = next(n for n in nodes(dag, "eval", arm="map:sup1k", eval="hellaswag@off") if n.phase == "screen")
    assert hs.key in plot_screen.deps
    order = dag.order(dag.ready(frozenset()))
    assert order[0].kind in ("weights", "answers", "stats")               # critical path first


def test_paid_calls_need_allow_paid(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["zebralogic@on", "qmsum@on"]), paid=False))
    text = errors(dag)
    assert "paid OpenRouter calls without allow_paid" in text and "'answers'" in text
    assert "'native:glm5.3'" in text and "qmsum_judge" in text
    assert not any(k.kind == "parity" for k in dag.steps)        # the paid parity report is by hand, never planned


def test_thinking_refused_and_choice_natives_local(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["think_only", "deveval", "hellaswag"])))
    text = errors(dag)
    assert "thinking off requested, but glm5.3 is thinking='always'" in text
    assert "choice evals run locally" not in text
    hs = nodes(dag, "native", eval="hellaswag@off")      # OpenRouter natives: a choice eval scores them locally
    assert hs and all(n.spec.args["backend"] == "hf" and n.res.gpus >= 1 for n in hs)


def test_receiver_natives_on_openrouter_plan() -> None:
    """D40 / D41 on the repo pipelines (4 x H200): qwen3.5-4b-q38-tok plans the 27B's generate-eval natives as paid
    OpenRouter steps (0 GPUs, the endpoint's rate token) and its choice-eval natives (option NLL) locally; the source
    natives are local; qwen3-32b-tok stays entirely local (user 2026-10-24: no bf16 Qwen3-32B on OpenRouter)."""
    root = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
    dag = plan(load_context(root / "qwen3.5-4b-q38-tok.toml", gpus=Gpus.parse("4x141")))
    assert not dag.errors(), errors(dag)
    evals = _base()[1].evals
    ep = "openrouter:qwen3.8-27b-deepinfra-bf16"
    recv = nodes(dag, "native", model="qwen3.8-27b")
    gen = [n for n in recv if evals[n.spec.args["eval"]].mode == "generate"]
    choice = [n for n in recv if evals[n.spec.args["eval"]].mode == "choice"]
    assert {n.spec.args["eval"] for n in gen} == {"deveval@off", "ruler@off", "mrcr@off", "locomo@off", "math500@off",
                                                  "zebralogic@on"}
    assert {n.spec.args["eval"] for n in choice} == {"arc@off", "quality@off", "longbench2@off"}
    assert all(n.spec.args["backend"] == ep and n.res.gpus == 0 and n.res.tokens == {ep: 1} for n in gen)
    assert all(n.spec.args["backend"] == "hf" and n.res.gpus >= 1 for n in choice)
    assert all(n.spec.args["backend"] == "hf" for n in nodes(dag, "native", model="qwen3.5-4b"))
    lines = plan_lines(dag)
    paid = next(x for x in lines if x.startswith("paid OpenRouter steps:"))
    assert paid.startswith(f"paid OpenRouter steps: {len(gen)} ")
    assert not nodes(dag, "answers") or all(n.spec.args["backend"] == "hf" for n in nodes(dag, "answers"))
    q32 = plan(load_context(root / "qwen3-32b-tok.toml", gpus=Gpus.parse("4x141")))
    assert not q32.errors(), errors(q32)
    assert {n.spec.args["backend"] for n in nodes(q32, "native")} == {"hf"}
    assert not any(t.startswith("openrouter:") for n in q32.steps.values() for t in n.res.tokens)


def test_job_evals_must_be_known(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["think_only", "ghost"])))
    assert "unknown evals / datasets / suites ['ghost']" in errors(dag)


def test_mla_attn_calib_refused_at_plan(tmp_path: Path) -> None:
    glm = _pair(GLM)
    hf = MapEntry(preset="heterofold", task=None, override=FrozenMap(), method=load_method("heterofold"),
                  evals="selection")
    pair = replace(glm, maps=FrozenMap({**glm.maps, "hf": hf}))
    dag = plan(ctx_for(tmp_path, job(GLM, ["hf"], evals=["zebralogic@on"]), **{GLM: pair}))
    assert "ATTENTION_OUTPUT" in errors(dag)


def test_trace_budget_must_fit(tmp_path: Path) -> None:
    evals = _base()[1]
    tr = evals.evals["quality@traces"]
    small = EvalRegistry(evals=FrozenMap({**evals.evals, "quality@traces": replace(tr, budget_first=1000)}),
                         datasets=evals.datasets,
                         suites=evals.suites)
    ctx = ctx_for(tmp_path, job("qwen3-0.6b__qwen3-1.7b", [], ["lora_smoke"], ["quality@on"]))
    dag = plan(replace(ctx, evals=small))
    assert "trace_tokens 1024 (+64) > quality@traces.budget_first 1000" in errors(dag)
    ok = plan(ctx)
    assert not ok.errors(), errors(ok)


def test_openrouter_natives_are_planned(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["zebralogic@on"])))
    assert not dag.errors(), errors(dag)
    recv = nodes(dag, "native", model="glm5.3")
    assert recv and all(n.res.gpus == 0 and "openrouter:glm5.3-zai-fp8" in n.res.tokens for n in recv)


def test_gpus_must_fit_the_pod(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(GLM, ["sup1k"], evals=["zebralogic@on"]), gpus=4))
    assert "glm4.7-flash -> glm5.3 needs 8 GPUs of 141.0 GB" in errors(dag) and "the pod has 4" in errors(dag)


def test_restrict_to_scorer_envs(tmp_path: Path) -> None:
    dag = plan(ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval", "bcb"])))
    sub = restrict(dag, ["scorer_env"])
    assert by_kind(sub) == Counter({"scorer_env": 2})


def test_logical_ids_weights_and_screen_only(tmp_path: Path) -> None:
    body = job(Q8, ["sup1k"], evals=["deveval"]) + '[[plots]]\nname = "q8"\npairs = ["' + Q8 + '"]\n'
    dag = plan(ctx_for(tmp_path, body, pass_="screen"))
    assert not dag.errors(), errors(dag)
    fit = dag.steps[StepKey("fit", f"{Q8}/sup1k")]
    assert dag.steps[StepKey("eval", f"{Q8}/map:sup1k/deveval@off/screen")].deps[0] == fit.key
    assert {StepKey("weights", "qwen3-1.7b"), StepKey("weights", "qwen3-8b")} <= set(fit.deps)
    assert all(not n.deps for n in nodes(dag, "weights"))
    assert {n.phase for k in ("eval", "native", "score", "plot") for n in nodes(dag, k)} == {"screen"}
    assert fit.step_id == f"fit/{Q8}/sup1k"


def test_plan_diff_lists_added_removed_and_changed_nodes(tmp_path: Path) -> None:
    a = plan(ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval"])))
    b = plan(ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval", "bcb"])))
    assert plan_diff(a.to_json(), a) == []
    diff = plan_diff(a.to_json(), b)
    assert diff and all(x.startswith("+ ") for x in diff) and any("/bcb@off/" in x for x in diff)
    evals = _base()[1]
    spec = evals.evals["deveval@off"]
    edited = EvalRegistry(evals=FrozenMap({**evals.evals, "deveval@off": replace(spec, seed=spec.seed + 1)}),
                          datasets=evals.datasets,
                          suites=evals.suites)
    ctx = ctx_for(tmp_path, job(Q8, ["sup1k"], evals=["deveval"]))
    changed = plan_diff(a.to_json(), plan(replace(ctx, evals=edited)))
    assert changed and all(x.startswith("~ ") and "deveval" in x for x in changed)


def test_gemma4_pipeline_plans() -> None:
    """configs/pipelines/gemma4.toml on the 4 x H200: the canonical map's arm on screen8, one fit."""
    path = Path(__file__).resolve().parents[2] / "configs" / "pipelines" / "gemma4.toml"
    dag = plan(load_context(path, gpus=Gpus.parse("4x141")))
    assert not dag.errors(), errors(dag)
    assert nodes(dag, "eval", arm="map:sup1k_nu15_p128_tok", eval="deveval@off")   # D42
    assert len(nodes(dag, "fit")) == 1


def test_plot_is_redrawn_when_an_input_is_rekeyed() -> None:
    """PlotBody.done compares plan_deps = its deps + args ``inputs`` (h16 of each terminal step and its output key):
    the same step names over a re-keyed input (e.g. a new bench version) no longer match, so the plot redraws."""
    from types import SimpleNamespace

    from kvt.pipeline.steps import PlotBody

    def deps_hash(inputs: str) -> str:
        body = object.__new__(PlotBody)
        body.node = SimpleNamespace(deps=("score-a/x", "score-b/y"), spec=SimpleNamespace(args={"inputs": inputs}))
        return body._plan_deps()

    assert deps_hash("aaaa") == deps_hash("aaaa") and deps_hash("aaaa") != deps_hash("bbbb")
