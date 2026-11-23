"""kvt.config.validate: the shipped tree passes every cross-file check, and each check refuses one broken variant
(ext A1 #15; one broken case per rule, built by replacing one field of a shipped config)."""

from __future__ import annotations

import dataclasses
import re

import pytest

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
    job = next(j for j in L.load_pipeline(L.pipeline_path(pipeline)).jobs if j.pair == pair)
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
                           ("gemma4", "gemma-4-e2b__gemma-4-31b")):
        assert _problems(*_job(pipeline, pair), tree) == [], pipeline


def test_eval_rules(tree: dict[str, object]) -> None:
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    _fails(pair, R(job, evals=(*job.evals, "ghost")), tree, "unknown evals / datasets / suites")
    _fails(pair, R(job, n={"qmsum@on": 10}), tree, "'qmsum@on' is not one of the job's evals or datasets")
    assert _problems(pair, R(job, n={"quality": 10, "arc@off": 5}), tree) == []          # a dataset or an eval id
    assert _problems(pair, R(job, natives={"qwen3-4b": "hf"}), tree) == []               # overrides the pair's
    _fails(pair, R(job, natives={"ghost": "hf"}), tree, "must be a known model")


def test_arm_rules(tree: dict[str, object]) -> None:
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    _fails(pair, R(job, arms=(*job.arms, "map:task_*")), tree, "no map of the job matches")
    _fails(pair, R(job, arms=(*job.arms, "control:*")), tree, "no control of the job matches")
    _fails(pair, R(job, arms=(*job.arms, "native:qwen3-8b")), tree, "needs a backend in the job's natives")
    assert _problems(pair, R(job, arms=(*job.arms, "native:qwen3-8b"), natives={"qwen3-8b": "hf"}), tree) == []


def test_pipeline_maps_need_a_native_head(tree: dict[str, object]) -> None:
    pair, job = _job("example", "qwen3-1.7b__qwen3-8b")
    me = pair.maps[job.maps[0]]
    st2 = me.method.stage2
    bad = R(me, method=R(me.method, stage2=R(st2, data=R(st2.data, mapped="context"))))
    _fails(R(pair, maps={**pair.maps, job.maps[0]: bad}), job, tree, "use 'context_only'")


def test_scopes_and_own_task(tree: dict[str, object]) -> None:
    pair, job = _job("qwen8b-task", "qwen3-1.7b__qwen3-8b")
    evals = tree["evals"]
    ids = job.eval_ids(evals)   # type: ignore[arg-type]
    assert scope_evals(pair.maps["task_quality"], ids, evals) == ("quality@on",)       # bench + thinking flag
    assert scope_evals(pair.maps["task_deveval"], ids, evals) == ("deveval@off",)
    assert scope_evals(pair.controls["lora_r3_task_quality"], ids, evals) == ("quality@on",)
    assert scope_evals(pair.maps["sup1k_tok"], ids, evals) == ids
    bad = R(pair.maps["sup1k_tok"], evals=("qmsum@on",))
    _fails(R(pair, maps={**pair.maps, "sup1k_tok": bad}), job, tree, "is not one of the job's evals")


def test_trace_references(tree: dict[str, object]) -> None:
    pair, job = _job("qwen8b-task", "qwen3-1.7b__qwen3-8b")
    entry = pair.maps["task_quality"]
    st2 = entry.method.stage2
    over = R(st2.data, n_train=5000)
    m = R(entry.method, stage2=R(st2, data=over))
    _fails(R(pair, maps={**pair.maps, "task_quality": R(entry, method=m)}), job, tree, "n_train 5000 > quality@traces.n")
    long_ = R(st2.data, trace_tokens=2048)
    m = R(entry.method, stage2=R(st2, data=long_, cont=R(st2.cont, length=2048)))
    _fails(R(pair, maps={**pair.maps, "task_quality": R(entry, method=m)}), job, tree, "budget_first")
    ce = pair.controls["lora_r3_task_quality"]
    bad = R(ce, control=R(ce.control, data=R(ce.control.data, traces_eval="quality@on")))
    _fails(R(pair, controls={**pair.controls, "lora_r3_task_quality": bad}), job, tree, "must be a traces eval")


def test_qwen38_trace_aliases_keep_base_benchmark_identity(tree: dict[str, object]) -> None:
    evals = tree["evals"]
    expected = {
        "deveval_qwen38@traces": ("deveval_qwen38", "deveval"),
        "bcb_qwen38@traces": ("bcb_qwen38", "bcb"),
    }
    for eval_id, (dataset, bench) in expected.items():
        spec = evals.evals[eval_id]  # type: ignore[union-attr]
        assert spec.dataset == dataset
        assert spec.bench == bench
        assert spec.mode == "traces"

    pair, job = _job("qwen3.5-4b-q38-taskmaps-dev20-20261122", "qwen3.5-4b__qwen3.8-27b")
    assert _problems(pair, job, tree) == []


def test_qwen38_confirmation_scores_every_map_on_both_frozen_evals(tree: dict[str, object]) -> None:
    pair, job = _job("qwen3.5-4b-q38-taskmaps-confirm100-20261122", "qwen3.5-4b__qwen3.8-27b")
    evals = tree["evals"]
    ids = job.eval_ids(evals)  # type: ignore[arg-type]

    assert ids == ("deveval@off", "bcb@off")
    assert job.n_all == 100
    assert job.mapped == "hf"
    assert job.source_backend == "hf"
    pipeline = L.load_pipeline(L.pipeline_path("qwen3.5-4b-q38-taskmaps-confirm100-20261122"))
    assert pipeline.allow_paid is False
    for name in ("sup1k_s2_tok", "task_deveval_qwen38", "task_bcb_t1024_qwen38"):
        assert scope_evals(pair.maps[name], ids, evals) == ids  # type: ignore[arg-type]


def test_qwen38_confirmation_scope_does_not_change_fit_identity(tree: dict[str, object]) -> None:
    pair, _ = _job("qwen3.5-4b-q38-taskmaps-confirm100-20261122", "qwen3.5-4b__qwen3.8-27b")
    recipes, _ = L.load_recipes()
    for name in ("task_deveval_qwen38", "task_bcb_t1024_qwen38"):
        # Evaluation scope is MapEntry metadata. The resolved MethodConfig used
        # for stats/fit keys remains exactly the canonical recipe method.
        assert pair.maps[name].method == recipes[name].method
        assert pair.maps[name].evals == ("deveval@off", "bcb@off")


def test_qwen38_frozen_task_aliases_reuse_fits_and_cover_selection(tree: dict[str, object]) -> None:
    pair, job = _job("qwen3.5-4b-q38-taskmaps-frozen-parity-20261122", "qwen3.5-4b__qwen3.8-27b")
    evals = tree["evals"]
    ids = job.eval_ids(evals)  # type: ignore[arg-type]

    assert _problems(pair, job, tree) == []
    assert job.mapped == "hf"
    assert job.source_backend == "hf"
    pipeline = L.load_pipeline(L.pipeline_path("qwen3.5-4b-q38-taskmaps-frozen-parity-20261122"))
    assert pipeline.allow_paid is False
    recipes, _ = L.load_recipes()
    assert recipes["task_deveval_qwen38"].method.stage1.docs.n_train == 64
    assert recipes["task_deveval_qwen38"].method.stage1.docs.token_cap == 130_683
    assert recipes["task_deveval_qwen38_frozen"].method.stage1.docs.n_train == 64
    assert recipes["task_deveval_qwen38_frozen"].method.stage1.docs.token_cap == 130_683
    for original, alias in (
        ("task_deveval_qwen38", "task_deveval_qwen38_frozen"),
        ("task_bcb_t1024_qwen38", "task_bcb_t1024_qwen38_frozen"),
    ):
        assert pair.maps[alias].method == recipes[original].method
        assert pair.maps[alias].evals == "selection"
        assert scope_evals(pair.maps[alias], ids, evals) == ids  # type: ignore[arg-type]


def test_qwen38_frozen_parity_splits_partition_only_the_canonical_evals() -> None:
    stem = "qwen3.5-4b-q38-taskmaps-frozen-parity"
    canonical = L.load_pipeline(L.pipeline_path(f"{stem}-20261122"))
    splits = tuple(L.load_pipeline(L.pipeline_path(f"{stem}-split-{part}-20261122")) for part in ("a", "b"))

    assert set(splits[0].evals).isdisjoint(splits[1].evals)
    assert set(splits[0].evals) | set(splits[1].evals) == set(canonical.evals)
    assert tuple(len(split.evals) for split in splits) == (7, 6)
    for split in splits:
        assert split.evals == tuple(eval_id for eval_id in canonical.evals if eval_id in split.evals)

    runtime_fields = ("gpus", "retries", "retry_backoff_s", "allow_paid", "screen_n", "speed", "think", "pass_")
    for split in splits:
        assert all(getattr(split, field) == getattr(canonical, field) for field in runtime_fields)
        assert len(split.jobs) == len(canonical.jobs) == 1
        assert R(split.jobs[0], evals=canonical.jobs[0].evals) == canonical.jobs[0]
        assert R(split.plots[0], name=canonical.plots[0].name) == canonical.plots[0]


def test_qwen38_frozen_native_and_mapped_pipelines_partition_only_eval_arm_cells() -> None:
    canonical = L.load_pipeline(L.pipeline_path("qwen3.5-4b-q38-taskmaps-frozen-parity-20261122"))
    native = L.load_pipeline(L.pipeline_path("qwen3.8-27b-native-frozen-parity-lambda-20261123"))
    residual = L.load_pipeline(L.pipeline_path("qwen3.8-27b-native-frozen-parity-residual-runpod-20261123"))
    mapped_lambda = L.load_pipeline(
        L.pipeline_path("qwen3.5-4b-q38-taskmaps-frozen-parity-mapped-lambda-gpu0-20261123")
    )
    mapped_runpod = L.load_pipeline(
        L.pipeline_path("qwen3.5-4b-q38-taskmaps-frozen-parity-mapped-20261123")
    )

    for pipeline in (native, residual, mapped_lambda, mapped_runpod):
        assert pipeline.allow_paid is False
        assert pipeline.think == canonical.think
        assert pipeline.pass_ == canonical.pass_
        assert pipeline.screen_n == canonical.screen_n
        assert pipeline.retries == canonical.retries
        assert pipeline.retry_backoff_s == canonical.retry_backoff_s
        assert pipeline.speed.allow_slow == canonical.speed.allow_slow

    canonical_job = canonical.jobs[0]
    native_job, residual_job = native.jobs[0], residual.jobs[0]
    assert native_job.maps == residual_job.maps == ()
    assert native_job.arms == residual_job.arms == ("native:receiver",)
    assert set(native.evals).isdisjoint(residual.evals)
    assert set(native.evals) | set(residual.evals) == set(canonical.evals)
    assert native.evals == tuple(eval_id for eval_id in canonical.evals if eval_id not in residual.evals)
    assert residual.evals == ("parity_mrcr200", "parity_longbench2_200")

    assert mapped_lambda.evals == native.evals
    assert mapped_lambda.gpus == mapped_lambda.speed.tensor_parallel == 1
    assert mapped_runpod.evals == canonical.evals
    assert mapped_runpod.gpus == mapped_runpod.speed.tensor_parallel == 2

    generic, deveval, bcb = canonical_job.maps
    lambda_job = mapped_lambda.jobs[0]
    runpod_bcb, runpod_long = mapped_runpod.jobs
    assert lambda_job.maps == runpod_long.maps == (generic, deveval)
    assert runpod_bcb.maps == (bcb,)
    assert runpod_bcb.evals == canonical.evals
    assert runpod_long.evals == residual.evals
    for job in (*mapped_lambda.jobs, *mapped_runpod.jobs):
        assert job.natives == canonical_job.natives
        assert job.mapped == canonical_job.mapped
        assert job.source_backend == canonical_job.source_backend
        assert job.n == canonical_job.n == {}
        assert job.n_all == canonical_job.n_all is None

    mapped_arms = tuple(arm for arm in canonical_job.arms if arm.startswith("map:"))
    canonical_mapped_cells = {(eval_id, arm) for eval_id in canonical.evals for arm in mapped_arms}
    mapped_pieces = [
        {(eval_id, arm) for eval_id in job.evals for arm in job.arms}
        for pipeline in (mapped_lambda, mapped_runpod)
        for job in pipeline.jobs
    ]
    assert len(canonical_mapped_cells) == 3 * 13
    assert all(left.isdisjoint(right) for i, left in enumerate(mapped_pieces) for right in mapped_pieces[i + 1:])
    assert set().union(*mapped_pieces) == canonical_mapped_cells

    canonical_cells = {(eval_id, arm) for eval_id in canonical.evals for arm in canonical_job.arms}
    pieces = []
    for pipeline in (native, residual, mapped_lambda, mapped_runpod):
        for job in pipeline.jobs:
            pieces.append({(eval_id, arm) for eval_id in job.evals for arm in job.arms})
    assert all(left.isdisjoint(right) for i, left in enumerate(pieces) for right in pieces[i + 1:])
    assert set().union(*pieces) == canonical_cells


def test_qwen38_mixed_code_candidate_changes_only_stage2_data(tree: dict[str, object]) -> None:
    pair, job = _job("qwen3.5-4b-q38-code-mix-dev20-20261122", "qwen3.5-4b__qwen3.8-27b")
    assert _problems(pair, job, tree) == []
    base = pair.maps["sup1k_s2_tok"].method
    mixed = pair.maps["sup1k_s2_tok_code_mix_1of3"].method
    assert dataclasses.replace(mixed, stage2=dataclasses.replace(mixed.stage2, data=base.stage2.data)) == base
    assert isinstance(mixed.stage2.data, s.MixedData)
    data = mixed.stage2.data
    assert (data.generic.n_train, data.generic.n_heldout) == (1024, 80)
    assert [(t.task, t.task_pin, t.n_train, t.n_heldout) for t in data.traces] == [
        ("deveval", "deveval-qwen3.8", 256, 20),
        ("bcb", "bcb-qwen3.8", 256, 20),
    ]


def test_qwen38_retrieval_repair_pipeline_is_valid(tree: dict[str, object]) -> None:
    pair, job = _job("qwen3.5-4b-q38-retrieval-repair-dev39-20261122", "qwen3.5-4b__qwen3.8-27b")
    assert _problems(pair, job, tree) == []


def test_mixed_code_candidate_refuses_eval_or_unpinned_trace_source(tree: dict[str, object]) -> None:
    pair, job = _job("qwen3.5-4b-q38-code-mix-dev20-20261122", "qwen3.5-4b__qwen3.8-27b")
    entry = pair.maps["sup1k_s2_tok_code_mix_1of3"]
    data = entry.method.stage2.data
    bad_trace = R(data.traces[0], traces_eval="deveval@off")
    bad = R(entry.method.stage2, data=R(data, traces=(bad_trace, *data.traces[1:])))
    _fails(R(pair, maps={**pair.maps, "sup1k_s2_tok_code_mix_1of3": R(entry, method=R(entry.method, stage2=bad))}),
           job, tree, "must be a traces eval")
    with pytest.raises(s.ConfigError, match="task_pin"):
        R(data, traces=(R(data.traces[0], task_pin=None), *data.traces[1:]))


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
    entry = glm.maps["sup1k_tok"]
    st2 = entry.method.stage2
    think = R(entry.method, stage2=R(st2, cont=R(st2.cont, supervise="think", window="span")))
    _fails(R(glm, maps={**glm.maps, "sup1k_tok": R(entry, method=think)}), gjob, {**tree, "endpoints": eps},
           "full reasoning")


def test_length_and_effort_rules(tree: dict[str, object]) -> None:
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    entry = pair.maps["sup1k_tok"]
    docs = R(entry.method.stage1.docs, context_len=40000)
    m = R(entry.method, stage1=R(entry.method.stage1, docs=docs))
    _fails(R(pair, maps={**pair.maps, "sup1k_tok": R(entry, method=m)}), job, tree, "context_max 32768")
    # fair-evals: no eval length cap is checked (each item runs within its pair's own window, kvt.evals.lengths)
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
    full = L.load_pipeline(L.pipeline_path("pod-1020"))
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


def test_job_natives_override_a_pair_model(tree: dict[str, object]) -> None:
    """A job's ``natives`` may override the pair's backend of a pair model (reason4-gemma4-e4b: the 31B natives on a
    vLLM server, hf key); the pair's other pipelines keep the pair's backend and keys; ``pair_refused`` and the
    pipeline rule read the override."""
    from kvt.config.keys import arm_fields
    from kvt.config.validate import job_natives, pipeline_natives
    from kvt.evals.arms import ArtifactRef, resolve_arms
    from kvt.evals.base import BenchItem
    from kvt.evals.lengths import pair_refused

    name = "gemma-4-e4b__gemma-4-31b"
    pair, job = _job("reason4-gemma4-e4b", name)
    assert dict(job.natives) == {"gemma-4-31b": "vllm:gemma-4-31b-b300n"}
    assert pair.backends.natives["gemma-4-31b"] == "openrouter:gemma4-31b-crusoe-bf16"
    assert _problems(pair, job, tree) == []
    _fails(pair, R(job, natives={"gemma-4-31b": "vllm:ghost"}), tree, "unknown backend")
    _fails(pair, R(job, natives={"gemma-4-31b": "vllm:qwen3-4b-h200"}), tree, "standing for gemma-4-31b")

    evals, eps, models = tree["evals"], tree["endpoints"], tree["models"]
    spec = evals.evals["gsminf@on"]   # type: ignore[attr-defined]

    def receiver_native(p: s.PairConfig, j: s.JobConfig) -> dict[str, object]:
        refs = {m: ArtifactRef(key="k", digest="d") for m in j.maps}
        arms = resolve_arms(p, j, spec, maps=refs, controls={}, endpoints=eps, evals=evals)   # type: ignore[arg-type]
        return arm_fields(next(a for a in arms if a.label == "native:receiver"), models)   # type: ignore[arg-type]

    assert receiver_native(pair, job)["backend"] == {"kind": "hf"}          # vLLM rows share the hf key
    crusoe = {"kind": "openrouter", **eps["gemma4-31b-crusoe-bf16"].identity()}   # type: ignore[index]
    shipped = L.pipeline_path("reason4-gemma4-e4b").parent
    others = [f for f in sorted([*shipped.glob("*.toml"), *shipped.glob("archive/*.toml")])
              if f.stem != "reason4-gemma4-e4b" and any(j.pair == name for j in L.load_pipeline(f).jobs)]
    assert len(others) >= 4, others                # gemma4-e4b-tok, -n500, gemma4-natives, archive/gemma4-tad
    for other in others:
        o = L.load_pipeline(other)
        for j in (j for j in o.jobs if j.pair == name):
            p = L.load_pair(name, maps=j.maps)
            assert job_natives(p, j) == dict(p.backends.natives), other
            assert receiver_native(p, R(j, evals=("gsminf",), think=("on",)))["backend"] == crusoe, other

    big = [BenchItem(id="big", doc="d", context="x" * 1_100_000, question="q", options=(), gold="[]")]
    assert pair_refused(spec, big, pair, pair.backends.natives, eps) == {"big"}   # type: ignore[arg-type]
    assert pair_refused(spec, big, pair, job_natives(pair, job), eps) == frozenset()   # type: ignore[arg-type]

    pipe = L.load_pipeline(L.pipeline_path("reason4-gemma4-e4b"))
    assert pipeline_natives(pair, pipe.jobs) == job_natives(pair, job)
    kw = {"pairs": {name: pair}, **tree}
    check_pipeline(pipe, **kw)   # type: ignore[arg-type]
    with pytest.raises(s.ConfigError, match="differs from"):
        check_pipeline(R(pipe, jobs=(*pipe.jobs, R(job, natives={}))), **kw)   # type: ignore[arg-type]


def test_map_arm_names_a_job_map(tree: dict[str, object]) -> None:
    """``map:<name or glob>`` must match a map of the job; the old ``+nativehead`` suffix is no arm grammar any more
    (the native chat head is the protocol of every mapped arm, D27)."""
    pair, job = _job("ladder-qwen1.7b", "qwen3-1.7b__qwen3-4b")
    maps = [a for a in job.arms if a.startswith("map:")]
    assert maps
    assert _problems(pair, job, tree) == []
    _fails(pair, R(job, arms=(*job.arms, maps[0] + "+nativehead")), tree, "no map of the job matches")
