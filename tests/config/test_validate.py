"""kvt.config.validate: the shipped tree passes every cross-file check, and each check refuses one broken variant
(ext A1 #15; one broken case per rule, built by replacing one field of a shipped config)."""

from __future__ import annotations

import dataclasses
import re

import pytest

from kvt import paths
from kvt.config import load as L
from kvt.config import schema as s
from kvt.config.validate import check_job, check_pair, check_pipeline, scope_evals, validate_all

R = dataclasses.replace


@pytest.fixture(scope="module")
def tree() -> dict[str, object]:
    return {"models": L.load_models(), "evals": L.load_evals(), "endpoints": L.load_endpoints(),
            "prompts": L.load_prompt_sets(), "rules": L.load_globals()}


def _job(pipeline: str, pair: str, **pair_recipes: tuple[str, ...]) -> tuple[s.PairConfig, s.JobConfig]:
    """A shipped job and its pair (with the job's recipes, plus ``pair_recipes``)."""
    job = next(j for j in L.load_pipeline(paths.configs_dir() / "pipelines" / f"{pipeline}.toml").jobs if j.pair == pair)
    maps, controls = (*job.maps, *pair_recipes.get("maps", ())), (*job.controls, *pair_recipes.get("controls", ()))
    return L.load_pair(pair, maps=maps, controls=controls), job


def _problems(pair: s.PairConfig, job: s.JobConfig, tree: dict[str, object]) -> list[str]:
    return check_job(pair, job, **tree)   # type: ignore[arg-type]


def _fails(pair: s.PairConfig, job: s.JobConfig, tree: dict[str, object], match: str) -> None:
    probs = _problems(pair, job, tree)
    assert any(re.search(match, p) for p in probs), probs


def test_shipped_tree_is_valid() -> None:
    validate_all()


def test_shipped_jobs_pass(tree: dict[str, object]) -> None:
    for pipeline, pair in (("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b"), ("qwen8b-task", "qwen3-1.7b__qwen3-8b"),
                           ("glm", "glm4.7-flash__glm5.3"), ("mistral", "ministral-3b__mistral-128b"),
                           ("gemma4", "gemma-4-e2b__gemma-4-31b"),
                           ("gemma4-nativehead", "gemma-4-e2b__gemma-4-31b")):
        assert _problems(*_job(pipeline, pair), tree) == [], pipeline


def test_eval_rules(tree: dict[str, object]) -> None:
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    _fails(pair, R(job, evals=(*job.evals, "ghost")), tree, "unknown evals / datasets / suites")
    _fails(pair, R(job, n={"qmsum@on": 10}), tree, "'qmsum@on' is not one of the job's evals or datasets")
    assert _problems(pair, R(job, n={"quality": 10, "arc@off": 5}), tree) == []          # a dataset or an eval id
    _fails(pair, R(job, natives={"qwen3-4b": "hf"}), tree, "without a pair backend")


def test_arm_rules(tree: dict[str, object]) -> None:
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    _fails(pair, R(job, arms=(*job.arms, "map:task_*")), tree, "no map of the job matches")
    _fails(pair, R(job, arms=(*job.arms, "control:*")), tree, "no control of the job matches")
    _fails(pair, R(job, arms=(*job.arms, "native:qwen3-8b")), tree, "needs a backend in the job's natives")
    assert _problems(pair, R(job, arms=(*job.arms, "native:qwen3-8b"), natives={"qwen3-8b": "hf"}), tree) == []


def test_scopes_and_own_task(tree: dict[str, object]) -> None:
    pair, job = _job("qwen8b-task", "qwen3-1.7b__qwen3-8b", maps=("ridge_task_quality",),
                     controls=("ft_distill_quality",))
    evals = tree["evals"]
    ids = job.eval_ids(evals)   # type: ignore[arg-type]
    assert scope_evals(pair.maps["task_quality"], ids, evals) == ("quality@on",)       # bench + thinking flag
    assert scope_evals(pair.maps["task_deveval"], ids, evals) == ("deveval@off",)
    assert scope_evals(pair.maps["ridge_task_quality"], ids, evals) == ("quality@on",)   # its traces eval's flag
    assert scope_evals(pair.controls["ft_distill_quality"], ids, evals) == ("quality@on",)
    assert scope_evals(pair.maps["sup1k"], ids, evals) == ids
    bad = R(pair.maps["sup1k"], evals=("qmsum@on",))
    _fails(R(pair, maps={**pair.maps, "sup1k": bad}), job, tree, "is not one of the job's evals")


def test_trace_and_sft_references(tree: dict[str, object]) -> None:
    pair, job = _job("qwen8b-task", "qwen3-1.7b__qwen3-8b", controls=("ft_distill_quality",))
    job = R(job, controls=(*job.controls, "ft_distill_quality"))
    entry = pair.maps["task_quality"]
    st2 = entry.method.stage2
    over = R(st2.data, n_train=5000)
    m = R(entry.method, stage2=R(st2, data=over))
    _fails(R(pair, maps={**pair.maps, "task_quality": R(entry, method=m)}), job, tree, "n_train 5000 > quality@traces.n")
    long_ = R(st2.data, trace_tokens=2048)
    m = R(entry.method, stage2=R(st2, data=long_, cont=R(st2.cont, length=2048)))
    _fails(R(pair, maps={**pair.maps, "task_quality": R(entry, method=m)}), job, tree, "budget_first")
    ce = pair.controls["ft_distill_quality"]
    bad = R(ce, control=R(ce.control, target_eval="quality@off"))
    _fails(R(pair, controls={**pair.controls, "ft_distill_quality": bad}), job, tree, "must be a generate eval")


def test_thinking_rules(tree: dict[str, object]) -> None:
    glm, gjob = _job("glm", "glm4.7-flash__glm5.3")
    _fails(glm, R(gjob, evals=(*gjob.evals, "quality@off", "deveval@off")), tree, "thinking off requested")  # always on
    _fails(glm, R(gjob, think=("off",), evals=("deveval",)), tree, "thinking off requested")
    mistral, mjob = _job("mistral", "ministral-3b__mistral-128b")
    _fails(mistral, R(mjob, evals=(*mjob.evals, "quality@on")), tree, "thinking on requested")  # never thinks
    _fails(mistral, R(mjob, think=("off", "on")), tree, "thinking on requested")
    # an answers endpoint that hides the reasoning cannot carry supervise = "think"
    eps = dict(tree["endpoints"])   # type: ignore[call-overload]
    eps["glm5.3-zai-fp8"] = R(eps["glm5.3-zai-fp8"], reasoning_returned="none")
    entry = glm.maps["sup1k"]
    st2 = entry.method.stage2
    think = R(entry.method, stage2=R(st2, cont=R(st2.cont, supervise="think", window="span")))
    _fails(R(glm, maps={**glm.maps, "sup1k": R(entry, method=think)}), gjob, {**tree, "endpoints": eps},
           "full reasoning")


def test_length_and_effort_rules(tree: dict[str, object]) -> None:
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    entry = pair.maps["sup1k"]
    docs = R(entry.method.stage1.docs, context_len=40000)
    m = R(entry.method, stage1=R(entry.method.stage1, docs=docs))
    _fails(R(pair, maps={**pair.maps, "sup1k": R(entry, method=m)}), job, tree, "context_max 32768")
    rules = tree["rules"]
    small = R(rules, evals=R(rules.evals, context_cap=40000))   # type: ignore[attr-defined]
    _fails(pair, job, {**tree, "rules": small}, "evals.context_cap 40000")
    glm = L.load_pair("glm4.7-flash__glm5.3")
    eps = dict(tree["endpoints"])   # type: ignore[call-overload]
    eps["glm5.3-zai-fp8"] = R(eps["glm5.3-zai-fp8"], effort="low")
    with pytest.raises(s.ConfigError, match="chat_options.effort"):
        check_pair(glm, models=tree["models"], endpoints=eps)   # type: ignore[arg-type]


def test_tokenizer_fingerprints(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-4b")
    kw = {"models": tree["models"], "endpoints": tree["endpoints"]}
    check_pair(pair, fingerprints={"qwen3-1.7b": "a" * 16, "qwen3-4b": "a" * 16}, **kw)   # type: ignore[arg-type]
    with pytest.raises(s.ConfigError, match="tokenizers differ"):
        check_pair(pair, fingerprints={"qwen3-1.7b": "a" * 16, "qwen3-4b": "b" * 16}, **kw)   # type: ignore[arg-type]


def test_pipeline_rules(tree: dict[str, object]) -> None:
    full = L.load_pipeline(paths.configs_dir() / "pipelines" / "example.toml")
    pairs = L.load_pipeline_pairs(full)
    pipe = R(full, jobs=full.jobs[:2], plots=full.plots[:1])
    kw = {"pairs": pairs, **tree}
    check_pipeline(pipe, **kw)   # type: ignore[arg-type]
    orphan = s.PlotConfig(name="orphan", pairs=("qwen3-1.7b__qwen3-8b",))
    for bad, match in ((R(pipe, allow_paid=False), "without allow_paid"),
                       (R(pipe, jobs=(R(pipe.jobs[1], maps=("ghost",)),)), "unknown map"),
                       (R(pipe, jobs=(R(pipe.jobs[1], evals=("ghost",)),)), "unknown evals / datasets / suites"),
                       (R(pipe, plots=(*pipe.plots, orphan)), "is in no job")):
        with pytest.raises(s.ConfigError, match=match):
            check_pipeline(bad, **kw)   # type: ignore[arg-type]


def test_native_head_arm_validates(tree: dict[str, object]) -> None:
    """``map:<name or glob>+nativehead`` matches the job's maps by the name / glob before the variant."""
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    maps = [a for a in job.arms if a.startswith("map:")]
    assert maps
    assert _problems(pair, R(job, arms=(*job.arms, maps[0] + "+nativehead")), tree) == []
    _fails(pair, R(job, arms=(*job.arms, "map:task_*+nativehead")), tree, "no map of the job matches")
    _fails(pair, R(job, arms=(*job.arms, maps[0] + "+other")), tree, "map variants are")
