"""Arm resolution on the real pair configs: grammar, globs, the entries' eval scopes (own task, DECISIONS #21), qonly
only on context splits, missing artifacts, local-only choice evals, legacy natives and the keyed ArmId fields."""

from __future__ import annotations

import pytest

from kvt.config.load import load_endpoints, load_evals, load_pair
from kvt.evals.arms import ArtifactRef, resolve_arms


@pytest.fixture(scope="module")
def cfg():
    return load_evals(), load_endpoints(), load_pair("qwen3-1.7b__qwen3-8b")


def arms(cfg, eval_id, **kw):  # noqa: ANN001, ANN003, ANN201
    evals, eps, pair = cfg
    maps = kw.pop("maps", {n: ArtifactRef(key=f"{i:016x}", digest=f"{i:016d}") for i, n in enumerate(pair.maps)})
    ctrls = kw.pop("controls", {n: ArtifactRef(key=f"c{i:015x}", digest=f"{i:016d}")
                                for i, n in enumerate(pair.controls)})
    return resolve_arms(kw.pop("pair", pair), evals.evals[eval_id], maps=maps, controls=ctrls, endpoints=eps,
                        evals=evals)


def labels(arms):  # noqa: ANN001, ANN201
    return [a.label for a in arms]


def test_task_arms_only_on_their_bench_and_thinking(cfg):
    think = labels(arms(cfg, "quality_think"))
    assert think == ["native:source", "map:sup1k", "map:task_quality", "control:lora_r3_task_quality",
                     "control:lora_r32_task_quality", "control:ft_distill_quality", "native:qwen3-4b",
                     "native:receiver", "qonly:receiver"]
    off = labels(arms(cfg, "quality_off"))
    assert off == ["native:source", "map:sup1k", "native:qwen3-4b", "native:receiver", "qonly:receiver"]
    math = labels(arms(cfg, "math500"))
    assert {"map:task_math500", "map:task_math500_t1024", "control:ft_distill_math500",
            "control:ft_gold_math500"} <= set(math)
    assert not any("task" in a or "ft_" in a for a in labels(arms(cfg, "bcb_think")))   # bcb traces are thinking-off


def test_qonly_only_with_a_context_split(cfg):
    assert "qonly:receiver" not in labels(arms(cfg, "hellaswag"))
    assert "qonly:receiver" in labels(arms(cfg, "zebralogic"))


def test_arm_fields(cfg):
    evals, _, pair = cfg
    by = {a.label: a for a in arms(cfg, "quality_think")}
    m = by["map:task_quality"]
    assert (m.kind, m.model, m.source, m.pair, m.map_dtype) == ("mapped", pair.receiver, pair.source, pair.name, "bf16")
    assert m.map_run_key and m.map_digest and m.backend.kind == "hf"
    c = by["control:ft_distill_quality"]
    assert (c.kind, c.model, c.pair) == ("control", pair.source, pair.name) and c.control_key and c.ckpt_digest
    assert by["native:qwen3-4b"].model == "qwen3-4b" and by["qonly:receiver"].kind == "qonly"
    assert c.path_segment() == f"control/{pair.name}" and by["native:receiver"].path_segment() == "native/qwen3-8b"


def test_scopes(cfg):
    assert "map:task_deveval" in labels(arms(cfg, "deveval"))                # deveval traces: thinking off
    assert "map:task_deveval" not in labels(arms(cfg, "deveval_think"))
    assert "control:ft_distill_zebralogic" in labels(arms(cfg, "zebralogic"))
    assert not any("zebralogic" in a for a in labels(arms(cfg, "quality_think")))


def test_missing_artifacts_and_errors(cfg):
    evals, eps, pair = cfg
    with pytest.raises(KeyError, match="task_quality"):
        arms(cfg, "quality_think", maps={"sup1k": ArtifactRef("k" * 16, "d" * 16)})
    with pytest.raises(ValueError, match="traces evals"):
        arms(cfg, "quality_traces")
    glm = load_pair("glm4.7-flash__glm5.3")
    with pytest.raises(ValueError, match="choice evals run locally"):
        arms(cfg, "quality_off", pair=glm, maps={"sup1k": ArtifactRef("k" * 16, "d" * 16)}, controls={})
    got = arms(cfg, "quality_think", pair=glm, maps={"sup1k": ArtifactRef("k" * 16, "d" * 16)}, controls={})
    assert [a.backend.kind for a in got] == ["openrouter", "hf", "legacy"]           # the migrated GLM-5.3 natives
