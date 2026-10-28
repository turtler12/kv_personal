"""``stage2.teacher = "vllm"`` recipes on the DeepSeek-V4 pair: each is its HF twin plus the teacher, with the twin's
stats node, stats key and stage-1 key and another run key; the schema's refusals."""

from __future__ import annotations

import types

import pytest

from kvt.config.keys import plain
from kvt.config.load import load_method, load_pair
from kvt.config.schema import ConfigError

PAIR = "deepseek-v4-flash__deepseek-v4-pro"
TWINS = [("sup1k_tad_tok_masked", "sup1k_tad_tok_masked_vt"), ("smoke_tad_tok_masked", "smoke_tad_tok_masked_vt")]


@pytest.mark.parametrize(("hf", "vt"), TWINS)
def test_vt_recipe_is_its_twin_plus_the_teacher(hf: str, vt: str) -> None:
    p = load_pair(PAIR, maps=[hf, vt])
    a, b = p.maps[hf].method, p.maps[vt].method
    assert a.stage2.teacher == "hf" and b.stage2.teacher == "vllm"   # type: ignore[union-attr]
    pa, pb = plain(a), plain(b)
    assert "teacher" not in pa["stage2"] and pb["stage2"].pop("teacher") == "vllm"   # type: ignore[index]
    assert pa == pb and a.stage1 == b.stage1 and a.train_rows == b.train_rows == "hf"


@pytest.mark.parametrize(("hf", "vt"), TWINS)
def test_vt_recipe_keeps_the_stats_node(hf: str, vt: str) -> None:
    """The planner's stats node id (step ``stats-<pair>/<first 8 hex>``) of both recipes is one id."""
    from kvt.config.load import load_globals, load_models
    from kvt.methods.base import stage1_plugin
    from kvt.pipeline.dag import stats_out

    p, models, rules = load_pair(PAIR, maps=[hf, vt]), load_models(), load_globals()
    outs = {n: stats_out(models[p.source], models[p.receiver], p.maps[n].method,
                         stage1_plugin(p.maps[n].method.stage1.kind).target_cov, rules) for n in (hf, vt)}
    assert outs[hf] == outs[vt], outs


@pytest.mark.parametrize(("hf", "vt"), TWINS)
def test_vt_recipe_keeps_the_stats_key(hf: str, vt: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``kvt.fit._fit_inputs`` on the shipped configs (doc set, tokenizer, prompts and answers faked: no pins): the
    stats and stage-1 keys equal the twin's, the run key differs, the teacher server is ``backends.mapped``'s."""
    from kvt import fit as fit_mod
    from kvt.pipeline.dag import PlanContext

    docs = types.SimpleNamespace(sha="d" * 16, train=(), select=())
    monkeypatch.setattr(fit_mod, "doc_set", lambda *a, **k: docs)
    monkeypatch.setattr(fit_mod, "check_prompt_tokenizer", lambda *a, **k: None)
    monkeypatch.setattr(fit_mod, "answer_set", lambda *a, **k: types.SimpleNamespace(answers_key="a" * 16))
    monkeypatch.setattr(PlanContext, "tokenizer", lambda self, model: None)
    monkeypatch.setattr(PlanContext, "prompt_set", lambda self, name: types.SimpleNamespace(name=name, sha="p" * 16))
    try:
        ctx = fit_mod.config_context((PAIR,), (hf, vt))
        a, b = (fit_mod._fit_inputs(ctx, PAIR, n) for n in (hf, vt))
    except (ConfigError, FileNotFoundError, OSError) as e:   # model configs this host cannot read
        pytest.skip(f"{type(e).__name__}: {e}")
    assert a.stats_key is not None and a.stats_key == b.stats_key
    assert a.stage1_key == b.stage1_key and a.tok_stats_keys == b.tok_stats_keys
    assert a.run_key != b.run_key
    assert a.servers == {} and {r: s.name for r, s in b.servers.items()} == {"receiver": "deepseek-v4-pro-b300"}


def _s2(**over: object) -> dict[str, object]:
    return {"stage2.teacher": "vllm", **over}


def test_teacher_vllm_refusals() -> None:
    load_method("kvlingo-32k", _s2())
    with pytest.raises(ConfigError, match="already reads the teacher"):
        load_method("kvlingo-32k", _s2(**{"stage1.states": "masked", "train_rows": "vllm"}))
    with pytest.raises(ConfigError, match="no student rollouts"):
        load_method("kvlingo-32k", _s2(**{"stage2.cont.source": "student"}))
