"""Step sizing for a long stage 1 (``kvt.models.placement.step_need``; configs/pipelines/mistral-longdoc.toml).

* the stats step is sized by the stage-1 capture (``"capture"``: source + receiver cache of one doc), the fit by what
  the fit itself runs (stage 2 at its own context, the held-out pass at the stage-1 length when ``n_select`` > 0, the
  capture when the method has no stats node); an answers step by its prompt set's length;
* every current recipe keeps the size it had (stage-1 32,768 = ``evals.context_cap``);
* a 262,144-token stage 1 of the 128B pair plans on 4 x H200 (TP 4) where the old rule (the training working set at
  the stage-1 length) did not fit, with a short stage 2 its fit sized at 32,768;
* ``SpeedConfig.moments_device`` takes "auto" / "cpu" / "cuda[:n]" only. CPU only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvt.config.load import load_globals, load_models, load_pair, recipe_table
from kvt.config.schema import ConfigError, SpeedConfig
from kvt.models import placement as P
from tests.pins_pending import PINS_PENDING

PAIR = "ministral-3b__mistral-128b"
MAPS = ("s1_nu16", "s1_ld200x32k", "s1_ld25x256k", "sup1k_nu16")
MISTRAL = SimpleNamespace(model_type="ministral3", num_attention_heads=96, num_key_value_heads=8, head_dim=128,
                          hidden_size=12288, intermediate_size=28672, num_hidden_layers=88, vocab_size=131072,
                          tie_word_embeddings=False)   # what tp_dims reads of the 128B's pinned config.json
MINISTRAL = SimpleNamespace(model_type="ministral3", num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                            hidden_size=3072, intermediate_size=9216, num_hidden_layers=26, vocab_size=131072,
                            tie_word_embeddings=True)   # the 3B source (GQA: never sharded as a source)
CONFIGS = {"mistral-128b": MISTRAL, "ministral-3b": MINISTRAL}
PIPES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"


@pytest.fixture(scope="module")
def pair():  # noqa: ANN201
    return load_pair(PAIR, maps=MAPS)


@pytest.fixture(scope="module")
def models():  # noqa: ANN201
    return load_models()


def test_work_bytes() -> None:
    assert P.work_bytes(10, 3, 5, True) == 10 * (3 + 15)
    assert P.work_bytes(10, 3, 5, False) == 10 * (3 + 10)
    assert P.work_bytes(10, 3, 5, "capture") == 10 * (3 + 5)
    assert P.work_bytes(10, 30, 5, True) == 10 * (30 + 30)


def test_step_need_per_recipe(pair, models) -> None:  # noqa: ANN001
    rules, src, tgt = load_globals(), models["ministral-3b"], models["mistral-128b"]

    def need(name: str, step: str, **kw: object) -> tuple[int, P.Work]:
        return P.step_need(rules, pair.maps[name].method, src, tgt, step=step, **kw)   # type: ignore[arg-type]

    assert need("s1_ld25x256k", "stats") == (262144, "capture")
    assert need("s1_ld25x256k", "fit") == (0, False)          # moments from the stats node, no held-out docs
    assert need("s1_ld200x32k", "stats") == (32768, "capture")
    assert need("s1_nu16", "fit") == (32768, False)           # the held-out pass over its 32 select docs
    assert need("sup1k_nu16", "fit") == (32768, True)         # stage 2 at context_cap (its own 9,216 is shorter)
    assert need("s1_ld25x256k", "fit", stats=False) == (262144, "capture")   # a captures method captures in its fit
    # a 262,144-token stage 1 under a short stage 2: the fit is sized by the stage 2, the stats by the capture
    m = pair.maps["sup1k_nu16"].method
    long1 = replace(m, stage1=replace(m.stage1, docs=replace(m.stage1.docs, context_len=262144, n_select=0)))
    assert P.step_need(rules, long1, src, tgt, step="fit") == (32768, True)
    assert P.step_need(rules, long1, src, tgt, step="stats") == (262144, "capture")
    assert P.perf_need(rules, long1, src, tgt) == (262144, "capture")
    # ... and a held-out pass at 262,144 would dominate it (an inference working set at the stage-1 length)
    held = replace(long1, stage1=replace(long1.stage1, docs=replace(long1.stage1.docs, n_select=4)))
    assert P.step_need(rules, held, src, tgt, step="fit") == (262144, False)


def test_current_recipes_keep_their_fit_size(models) -> None:  # noqa: ANN001
    """Every map recipe of every pair: the fit's working set is what the old rule gave (the training working set at
    max(context_cap, stage-1 length)) unless it is a stage-1-only map (then at most that)."""
    rules = load_globals()
    names = [n for n in recipe_table()["maps"] if not n.startswith("s1_ld")]
    checked = 0
    for pname in ("qwen3-1.7b__qwen3-8b", PAIR):
        maps = {}
        for n in names:
            try:
                maps.update(load_pair(pname, maps=(n,)).maps)
            except ConfigError:        # a recipe that does not resolve for this pair (task recipes on Mistral)
                continue
        p = load_pair(pname)
        src, tgt = models[p.source], models[p.receiver]
        s, t = P.kv_bytes_per_token(src), P.kv_bytes_per_token(tgt)
        for name, e in maps.items():
            checked += 1
            old = P.work_bytes(P.stage_tokens(rules, e.method), s, t, True)
            tokens, work = P.step_need(rules, e.method, src, tgt, step="fit")
            new = P.work_bytes(tokens, s, t, work)
            assert new == old if e.method.stage2 is not None else new <= old, (pname, name, tokens, work)
    assert checked > 40


def test_answers_tokens() -> None:
    rules = load_globals()
    m = load_pair("qwen3-1.7b__qwen3-8b", maps=("sup1k", "sup1k_retr")).maps
    for name in ("sup1k", "sup1k_retr"):
        got = P.answers_tokens(rules, m[name].method.stage2.data)   # type: ignore[union-attr]
        assert got == P.stage_tokens(rules) == 32768
    d = m["sup1k"].method.stage2.data   # type: ignore[union-attr]
    assert P.answers_tokens(rules, replace(d, prompt_cap=130048, context_len=131072)) == 131072


@pytest.mark.parametrize("pod", ["4x150.75", "4x141"])
def test_256k_stage1_fits_4_h200_at_tp4(models, pod: str) -> None:  # noqa: ANN001
    src, tgt = models["ministral-3b"], models["mistral-128b"]
    dims = P.tp_dims(MISTRAL, tgt.weights)
    gpus = P.Gpus.parse(pod)
    lay = P.tp_layout(src, tgt, gpus, 262144, train="capture", degree=4, dims=dims)
    assert (lay.gpus, lay.tp, lay.source_tp) == (4, 4, False)
    with pytest.raises(P.LayoutError):          # the old size: the stage-2 training working set at 262,144
        P.tp_layout(src, tgt, gpus, 262144, train=True, degree=4, dims=dims)


@PINS_PENDING
@pytest.mark.parametrize("pod", ["4x150.75", "4x141"])
def test_longdoc_pipeline_plans(pod: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.models.placement import Gpus
    from kvt.pipeline import dag as D

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(D, "_hf_config", lambda spec: CONFIGS[spec.name])
    ctx = D.load_context(PIPES / "mistral-longdoc.toml", gpus=Gpus.parse(pod))
    dag = D.plan(ctx)
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    gpu = {(n.key.kind, n.spec.args.get("map")): (n.res.gpus, n.res.tp) for n in dag.steps.values()
           if n.key.kind in ("stats", "fit")}
    assert gpu[("fit", "s1_ld25x256k")] == gpu[("fit", "s1_ld200x32k")] == (4, 4)
    stats = [v for (k, _), v in gpu.items() if k == "stats"]
    assert stats == [(4, 4)] * 3
    lines = D.plan_lines(dag)
    assert any("ministral-3b -> mistral-128b capture @ 262144 tensor_parallel 4" in x for x in lines), "\n".join(lines)
    assert ctx.pipeline.speed.moments_device == "cpu"
    assert not [i for i in dag.issues if "moment sums" in i.msg]


def test_moment_sums_are_not_in_the_stats_size(models, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """The stats step is sized by the capture alone: right only with the sums on the host. Under any other
    moments_device a stats step longer than evals.context_cap is a plan warning naming the ~49.7 GB sums."""
    from kvt.models.placement import Gpus
    from kvt.pipeline import dag as D

    assert P.moment_sums_bytes(models["ministral-3b"], models["mistral-128b"]) == 2 * 8 * (26624 ** 2 + 26624 * 90112)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(D, "_hf_config", lambda spec: CONFIGS[spec.name])
    ctx = D.load_context(PIPES / "mistral-longdoc.toml", gpus=Gpus.parse("4x150.75"))
    ctx.pipeline = replace(ctx.pipeline, speed=replace(ctx.pipeline.speed, moments_device="auto"))
    warned = [i for i in D.plan(ctx).issues if "moment sums" in i.msg]
    assert len(warned) == 1 and "262144" in warned[0].msg and "49.7 GB" in warned[0].msg, warned


def test_moments_device_values() -> None:
    for ok in ("auto", "cpu", "cuda", "cuda:1"):
        assert SpeedConfig(moments_device=ok).moments_device == ok
    for bad in ("gpu", "cuda:x", "CPU"):
        with pytest.raises(ConfigError, match="moments_device"):
            SpeedConfig(moments_device=bad)
