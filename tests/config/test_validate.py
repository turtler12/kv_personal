"""kvt.config.validate: the shipped tree passes every cross-file check, and each check refuses one broken variant
(ext A1 #15; one broken case per rule, built by replacing one field of a shipped config)."""

from __future__ import annotations

import dataclasses

import pytest

from kvt import paths
from kvt.config import load as L
from kvt.config import schema as s
from kvt.config.validate import check_pair, check_pipeline, scope_evals, validate_all


@pytest.fixture(scope="module")
def tree() -> dict[str, object]:
    return {"models": L.load_models(), "evals": L.load_evals(), "endpoints": L.load_endpoints(),
            "prompts": L.load_prompt_sets(), "rules": L.load_globals()}


def _check(pair: s.PairConfig, tree: dict[str, object], **kw: object) -> None:
    check_pair(pair, **tree, **kw)   # type: ignore[arg-type]


def _fails(pair: s.PairConfig, tree: dict[str, object], match: str, **kw: object) -> None:
    with pytest.raises(s.ConfigError, match=match):
        _check(pair, tree, **kw)


def test_shipped_tree_is_valid() -> None:
    validate_all()


def test_selection_rules(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-4b")
    sel = pair.evals
    _fails(dataclasses.replace(pair, evals=dataclasses.replace(sel, suite="nope")), tree, "unknown suite")
    _fails(dataclasses.replace(pair, evals=dataclasses.replace(sel, add=("ghost",))), tree, "unknown evals")
    _fails(dataclasses.replace(pair, evals=dataclasses.replace(sel, drop=("qmsum_think",))), tree, "not in the suite")
    _fails(dataclasses.replace(pair, evals=dataclasses.replace(sel, add=("hellaswag",))), tree, "duplicates")
    _fails(dataclasses.replace(pair, evals=dataclasses.replace(sel, n={"qmsum_think": 10})), tree,
           "not in the resolved selection")


def test_arm_rules(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-4b")
    _fails(dataclasses.replace(pair, arms=(*pair.arms, "map:task_*")), tree, "no map matches")
    _fails(dataclasses.replace(pair, arms=(*pair.arms, "control:*")), tree, "no control matches")
    _fails(dataclasses.replace(pair, arms=(*pair.arms, "native:qwen3-8b")), tree, "needs a native backend")


def test_scopes_and_own_task(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-8b")
    evals = tree["evals"]
    ids = pair.evals.resolve(evals.suites)   # type: ignore[attr-defined]
    assert scope_evals(pair.maps["task_quality"], ids, evals) == ("quality_think",)       # bench + thinking flag
    assert scope_evals(pair.maps["task_deveval"], ids, evals) == ("deveval",)
    assert scope_evals(pair.maps["ridge_task_quality"], ids, evals) == ("quality_think",)   # its traces eval's flag
    assert scope_evals(pair.controls["ft_distill_quality"], ids, evals) == ("quality_think",)
    assert scope_evals(pair.maps["sup1k"], ids, evals) == ids
    bad = dataclasses.replace(pair.maps["sup1k"], evals=("qmsum_think",))
    _fails(dataclasses.replace(pair, maps={**pair.maps, "sup1k": bad}), tree, "is not in the selection")
    no_bench = dataclasses.replace(pair.evals, drop=("math500",))
    _fails(dataclasses.replace(pair, evals=no_bench), tree, "own_task selects no eval")


def test_trace_and_sft_references(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-8b")
    entry = pair.maps["task_quality"]
    st2 = entry.method.stage2
    over = dataclasses.replace(st2.data, n_train=5000)
    m = dataclasses.replace(entry.method, stage2=dataclasses.replace(st2, data=over))
    _fails(dataclasses.replace(pair, maps={**pair.maps, "task_quality": dataclasses.replace(entry, method=m)}), tree,
           "n_train 5000 > quality_traces.n")
    long_ = dataclasses.replace(st2.data, trace_tokens=2048)
    m = dataclasses.replace(entry.method, stage2=dataclasses.replace(
        st2, data=long_, cont=dataclasses.replace(st2.cont, length=2048)))
    _fails(dataclasses.replace(pair, maps={**pair.maps, "task_quality": dataclasses.replace(entry, method=m)}), tree,
           "budget_first")
    ce = pair.controls["ft_distill_quality"]
    bad = dataclasses.replace(ce, control=dataclasses.replace(ce.control, target_eval="quality_off"))
    _fails(dataclasses.replace(pair, controls={**pair.controls, "ft_distill_quality": bad}), tree,
           "must be a generate eval")


def test_thinking_rules(tree: dict[str, object]) -> None:
    glm = L.load_pair("glm4.7-flash__glm5.3")
    off = dataclasses.replace(glm.evals, add=("quality_off", "deveval"))
    _fails(dataclasses.replace(glm, evals=off), tree, "thinking off requested")       # GLM-5.3 always thinks
    # a migrated legacy multi-provider set is checked against every endpoint it mixes
    from kvt.models.thinking import ThinkingUnsupported, check_supervise, resolve_thinking
    eps0 = tree["endpoints"]
    legacy = s.BackendId.legacy_set(glm.backends.legacy["native:glm5.3"], eps0)   # type: ignore[arg-type]
    rcv = tree["models"]["glm5.3"]   # type: ignore[index]
    assert resolve_thinking(True, rcv, legacy, None) is True
    with pytest.raises(ThinkingUnsupported, match="sail-research"):
        hidden = dataclasses.replace(legacy, endpoints=(legacy.endpoints[0], dataclasses.replace(
            legacy.endpoints[1], reasoning_returned="summary")))
        check_supervise("both", rcv, hidden, None)
    mistral = L.load_pair("ministral-3b__mistral-128b")
    on = dataclasses.replace(mistral.evals, add=("quality_think",))
    _fails(dataclasses.replace(mistral, evals=on), tree, "thinking on requested")     # Mistral never thinks
    # an answers endpoint that hides the reasoning cannot carry supervise = "think"
    eps = dict(tree["endpoints"])   # type: ignore[call-overload]
    eps["glm5.3-zai-fp8"] = dataclasses.replace(eps["glm5.3-zai-fp8"], reasoning_returned="none")
    entry = glm.maps["sup1k"]
    st2 = entry.method.stage2
    think = dataclasses.replace(entry.method, stage2=dataclasses.replace(
        st2, cont=dataclasses.replace(st2.cont, supervise="think", window="span")))
    _fails(dataclasses.replace(glm, maps={**glm.maps, "sup1k": dataclasses.replace(entry, method=think)}),
           {**tree, "endpoints": eps}, "full reasoning")


def test_length_and_effort_rules(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-4b")
    entry = pair.maps["sup1k"]
    docs = dataclasses.replace(entry.method.stage1.docs, context_len=40000)
    m = dataclasses.replace(entry.method, stage1=dataclasses.replace(entry.method.stage1, docs=docs))
    _fails(dataclasses.replace(pair, maps={**pair.maps, "sup1k": dataclasses.replace(entry, method=m)}), tree,
           "context_max 32768")
    glm = L.load_pair("glm4.7-flash__glm5.3")
    eps = dict(tree["endpoints"])   # type: ignore[call-overload]
    eps["glm5.3-zai-fp8"] = dataclasses.replace(eps["glm5.3-zai-fp8"], effort="low")
    _fails(glm, {**tree, "endpoints": eps}, "chat_options.effort")
    rules = tree["rules"]
    small = dataclasses.replace(rules, evals=dataclasses.replace(rules.evals, context_cap=40000))   # type: ignore[attr-defined]
    _fails(pair, {**tree, "rules": small}, "evals.context_cap 40000")


def test_tokenizer_fingerprints(tree: dict[str, object]) -> None:
    pair = L.load_pair("qwen3-1.7b__qwen3-4b")
    _check(pair, tree, fingerprints={"qwen3-1.7b": "a" * 16, "qwen3-4b": "a" * 16})
    _fails(pair, tree, "tokenizers differ", fingerprints={"qwen3-1.7b": "a" * 16, "qwen3-4b": "b" * 16})


def test_pipeline_rules(tree: dict[str, object]) -> None:
    pairs = {n: L.load_pair(n) for n in ("qwen3-1.7b__qwen3-4b", "glm4.7-flash__glm5.3")}
    pipe = L.load_pipeline(paths.configs_dir() / "pipelines" / "example.toml")
    pipe = dataclasses.replace(pipe, jobs=pipe.jobs[:2], plots=pipe.plots[:1])
    kw = {"pairs": pairs, "models": tree["models"], "evals": tree["evals"], "endpoints": tree["endpoints"]}
    check_pipeline(pipe, **kw)   # type: ignore[arg-type]
    for bad, match in ((dataclasses.replace(pipe, allow_paid=False), "without allow_paid"),
                       (dataclasses.replace(pipe, gpus=4), "GPUs > pipeline gpus"),
                       (dataclasses.replace(pipe, jobs=(dataclasses.replace(pipe.jobs[1], maps=("ghost",)),)),
                        "unknown map"),
                       (dataclasses.replace(pipe, jobs=(dataclasses.replace(pipe.jobs[1], evals=("qmsum_think",)),)),
                        "not in the pair's selection")):
        with pytest.raises(s.ConfigError, match=match):
            check_pipeline(bad, **kw)   # type: ignore[arg-type]
