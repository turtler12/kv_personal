"""Arm resolution on the real pair configs and a job: grammar, globs over the job's maps / controls, the entries' eval
scopes over the job's evals (own task, DECISIONS #21), qonly only on long-input datasets, missing artifacts, local-only
choice evals, extra natives and the keyed ArmId fields."""

from __future__ import annotations

import pytest

from kvt.config.load import load_endpoints, load_evals, load_pair, recipe_table
from kvt.config.schema import JobConfig
from kvt.evals.arms import ArtifactRef, resolve_arms

Q8 = "qwen3-1.7b__qwen3-8b"


@pytest.fixture(scope="module")
def cfg():
    """The 1.7B -> 8B pair with every non-smoke recipe, and a job running all of them (the 1013 plot's arms)."""
    t = recipe_table()
    maps = tuple(n for n in t["maps"] if "smoke" not in n)
    controls = tuple(n for n in t["controls"] if "smoke" not in n)
    job = JobConfig(pair=Q8, maps=maps, controls=controls, evals=("full18", "deveval@on", "bcb@on"), think=("off",),
                    arms=("native:source", "map:sup1k", "map:task_*", "control:*", "native:qwen3-4b",
                          "native:receiver", "qonly:receiver"), natives={"qwen3-4b": "hf"})
    return load_evals(), load_endpoints(), load_pair(Q8, maps=maps, controls=controls), job


def arms(cfg, eval_id, **kw):  # noqa: ANN001, ANN003, ANN201
    evals, eps, pair, job = cfg
    maps = kw.pop("maps", {n: ArtifactRef(key=f"{i:016x}", digest=f"{i:016d}") for i, n in enumerate(pair.maps)})
    ctrls = kw.pop("controls", {n: ArtifactRef(key=f"c{i:015x}", digest=f"{i:016d}")
                                for i, n in enumerate(pair.controls)})
    return resolve_arms(kw.pop("pair", pair), kw.pop("job", job), evals.evals[eval_id], maps=maps, controls=ctrls,
                        endpoints=eps, evals=evals)


def labels(arms):  # noqa: ANN001, ANN201
    return [a.label for a in arms]


def test_task_arms_only_on_their_bench_and_thinking(cfg):
    think = labels(arms(cfg, "quality@on"))
    assert think == ["native:source", "map:sup1k", "map:task_quality", "control:lora_r3_task_quality",
                     "control:lora_r32_task_quality", "control:ft_distill_quality", "native:qwen3-4b",
                     "native:receiver", "qonly:receiver"]
    off = labels(arms(cfg, "quality@off"))
    assert off == ["native:source", "map:sup1k", "native:qwen3-4b", "native:receiver", "qonly:receiver"]
    math = labels(arms(cfg, "math500@off"))
    assert {"map:task_math500", "map:task_math500_t1024", "control:ft_distill_math500",
            "control:ft_gold_math500"} <= set(math)
    assert not any("task" in a or "ft_" in a for a in labels(arms(cfg, "bcb@on")))   # bcb traces are thinking-off


def test_qonly_only_on_long_input_datasets(cfg):
    """The qonly floor is a long-context control: planned only where the dataset's ``input`` is long (not on a short
    prompt with a context piece, e.g. ZebraLogic's puzzle or a MATH-500 problem)."""
    evals = cfg[0].evals
    for eid in ("quality@off", "quality@on", "longbench2@off", "deveval@off", "qmsum@off", "deveval@on"):
        assert evals[eid].input == "long" and "qonly:receiver" in labels(arms(cfg, eid)), eid
    for eid in ("arc@off", "hellaswag@off", "zebralogic@on", "math500@off", "bcb@off", "bcb@on"):
        assert evals[eid].input == "short" and "qonly:receiver" not in labels(arms(cfg, eid)), eid


def test_arm_fields(cfg):
    _, _, pair, _ = cfg
    by = {a.label: a for a in arms(cfg, "quality@on")}
    m = by["map:task_quality"]
    assert (m.kind, m.model, m.source, m.pair, m.map_dtype) == ("mapped", pair.receiver, pair.source, pair.name, "bf16")
    assert m.map_run_key and m.map_digest and m.backend.kind == "hf"
    c = by["control:ft_distill_quality"]
    assert (c.kind, c.model, c.pair) == ("control", pair.source, pair.name) and c.control_key and c.ckpt_digest
    assert by["native:qwen3-4b"].model == "qwen3-4b" and by["qonly:receiver"].kind == "qonly"
    assert c.path_segment() == f"control/{pair.name}" and by["native:receiver"].path_segment() == "native/qwen3-8b"


def test_scopes(cfg):
    assert "map:task_deveval" in labels(arms(cfg, "deveval@off"))                # deveval traces: thinking off
    assert "map:task_deveval" not in labels(arms(cfg, "deveval@on"))
    assert "control:ft_distill_zebralogic" in labels(arms(cfg, "zebralogic@on"))
    assert not any("zebralogic" in a for a in labels(arms(cfg, "quality@on")))


def test_missing_artifacts_and_errors(cfg):
    evals, eps, pair, job = cfg
    with pytest.raises(KeyError, match="task_quality"):
        arms(cfg, "quality@on", maps={"sup1k": ArtifactRef("k" * 16, "d" * 16)})
    with pytest.raises(ValueError, match="traces evals"):
        arms(cfg, "quality@traces")
    with pytest.raises(ValueError, match="native arm needs a backend"):
        arms(cfg, "quality@off", job=JobConfig(pair=Q8, maps=(), controls=(), evals=("quality@off",), think=("off",),
                                               arms=("native:qwen3-4b",)))
    glm = load_pair("glm4.7-flash__glm5.3", maps=("sup1k",))
    gjob = JobConfig(pair=glm.name, maps=("sup1k",), controls=(), evals=("think_only", "quality@off"), think=("on",),
                     arms=("native:source", "map:sup1k", "native:receiver"))
    one = {"sup1k": ArtifactRef("k" * 16, "d" * 16)}
    with pytest.raises(ValueError, match="choice evals run locally"):
        arms(cfg, "quality@off", pair=glm, job=gjob, maps=one, controls={})
    got = arms(cfg, "quality@on", pair=glm, job=gjob, maps=one, controls={})
    assert [a.backend.kind for a in got] == ["openrouter", "hf", "openrouter"]       # both GLM natives on OpenRouter


def test_native_head_variant(cfg):
    """``map:<name or glob>+nativehead``: the same mapped arms (same map, digest, dtype) with ``native_head`` set and
    the variant in the label; plain map arms keep ``native_head`` off; unknown / repeated variants are refused."""
    from dataclasses import replace

    from kvt.evals.base import ArmRef

    evals, eps, pair, job = cfg
    both = replace(job, arms=("map:sup1k", "map:sup1k+nativehead", "map:task_*+nativehead"))
    got = {a.label: a for a in arms(cfg, "quality@on", job=both)}
    assert list(got) == ["map:sup1k", "map:sup1k+nativehead", "map:task_quality+nativehead"]
    plain, head = got["map:sup1k"], got["map:sup1k+nativehead"]
    assert not plain.native_head and head.native_head and head.entry == "sup1k" and plain.entry == "sup1k"
    assert replace(head, label=plain.label, native_head=False) == plain
    assert got["map:task_quality+nativehead"].native_head
    ref = ArmRef.parse("map:task_*+nativehead")
    assert (ref.name, ref.variants, str(ref)) == ("task_*", ("nativehead",), "map:task_*+nativehead")
    assert ArmRef.parse("map:sup1k").variants == ()
    for bad in ("map:sup1k+other", "map:sup1k+nativehead+nativehead", "map:+nativehead"):
        with pytest.raises(ValueError, match="variants"):
            ArmRef.parse(bad)
    assert ArmRef.parse("control:x+y").name == "x+y"            # only map arms take variants


def test_native_head_prefix_provider(cfg):
    """A native-head arm's mapped prefix carries the receiver's head ids (refused without them); a plain mapped arm
    ignores any head it is given."""
    from dataclasses import replace

    from kvt.evals.arms import MappedPrefix, prefix_provider

    evals, eps, pair, job = cfg
    got = {a.label: a for a in arms(cfg, "quality@on", job=replace(job, arms=("map:sup1k", "map:sup1k+nativehead")))}
    src, sm = object(), object()
    p = prefix_provider(got["map:sup1k+nativehead"], "k", (1, 2, 3), source=src, slot_map=sm, head=(1, 2))
    assert isinstance(p, MappedPrefix) and p.head == (1, 2)
    assert prefix_provider(got["map:sup1k"], "k", (1, 2, 3), source=src, slot_map=sm, head=(1, 2)).head is None
    with pytest.raises(ValueError, match="head ids"):
        prefix_provider(got["map:sup1k+nativehead"], "k", (1, 2, 3), source=src, slot_map=sm)
