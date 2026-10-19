"""kvt.config.load: extends, dotted overrides, the "none" spelling, kind dispatch, unknown / missing keys, round trips."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cfg_tree import write

from kvt.config import load as L
from kvt.config import schema as s


def _round_trip(obj: object) -> None:
    d = json.loads(json.dumps(L.to_dict(obj)))
    assert L.build(type(obj), d) == obj


# ------------------------------------------------------------------------------------------------- models
def test_model_extends_and_name(cfg_root: Path) -> None:
    a = L.load_model("tiny-a", root=cfg_root)
    assert a.name == "tiny-a" and a.adapter == "gqa" and a.seq_prefix == () and a.prefill_chunk is None
    assert a.fp8_bwd_dtype is None and a.rope == {"k": "half", "v": "none"} and isinstance(a.rope, s.FrozenMap)
    assert set(L.load_models(root=cfg_root)) == {"tiny-a", "tiny-b"}   # _gqa is a base only
    _round_trip(a)


def test_model_checks(cfg_root: Path) -> None:
    write(cfg_root, "models/bad-name.toml", 'extends = "tiny-a"\nname = "other"\n')
    with pytest.raises(s.ConfigError, match="must equal"):
        L.load_model("bad-name", root=cfg_root)
    write(cfg_root, "models/bad-chat.toml", 'extends = "tiny-a"\nchat = "nope"\n')
    with pytest.raises(s.ConfigError, match="unknown chat format"):
        L.load_model("bad-chat", root=cfg_root)
    write(cfg_root, "models/extra.toml", 'extends = "tiny-a"\nbos = true\n')
    with pytest.raises(s.ConfigError, match=r"unknown key\(s\) \['bos'\]"):
        L.load_model("extra", root=cfg_root)
    with pytest.raises(s.ConfigError, match="no config file"):
        L.load_model("missing", root=cfg_root)
    with pytest.raises(s.ConfigError, match="bad model name"):
        L.load_model("../x", root=cfg_root)


def test_extends_cycle(cfg_root: Path) -> None:
    write(cfg_root, "methods/c1.toml", 'extends = "c2"\nseed = 0\n')
    write(cfg_root, "methods/c2.toml", 'extends = "c1"\n')
    with pytest.raises(s.ConfigError, match="extends cycle"):
        L.load_method("c1", root=cfg_root)


# ------------------------------------------------------------------------------------------------- methods
def test_method_preset(cfg_root: Path) -> None:
    m = L.load_method("kvlingo", root=cfg_root)
    assert isinstance(m.stage1, s.ReldepthRidgeConfig) and isinstance(m.stage2, s.KLDistillConfig)
    assert isinstance(m.stage2.data, s.SelfStudyData)
    assert m.stage2.loss.teacher_topk is None and m.stage2.adapter.alpha is None
    assert m.stage2.loss.kl == 1.0 and isinstance(m.stage2.loss.kl, float)          # int -> float
    assert m.stage1.docs.families == {} and m.stage1.intercept_for("index") == "none"
    ridge = L.load_method("ridge", root=cfg_root)
    assert ridge.stage2 is None and ridge.stage1.k_candidates == (1, 2, 4)
    for x in (m, ridge, m.stage1.docs):
        _round_trip(x)


def test_extends_child_wins_and_keeps_rest(cfg_root: Path) -> None:
    base, child = L.load_method("kvlingo", root=cfg_root), L.load_method("kvlingo-nu2", root=cfg_root)
    assert child.stage1.nu == 2 and child.stage1.docs == base.stage1.docs and child.stage2 == base.stage2


def test_overrides(cfg_root: Path) -> None:
    m = L.load_method("kvlingo", {"stage1.nu": 16, "stage1.docs.context_len": 31488,
                                  "stage1.intercept": {"index": "auto"}, "stage2.loss.teacher_topk": 64},
                      root=cfg_root)
    assert m.stage1.nu == 16 and m.stage1.docs.context_len == 31488 and m.stage2.loss.teacher_topk == 64
    assert dict(m.stage1.intercept) == {"*": "none", "index": "auto"}                 # tables merge
    assert L.load_method("kvlingo", {"stage2": "none"}, root=cfg_root).stage2 is None
    with pytest.raises(s.ConfigError, match="is not a table"):
        L.load_method("kvlingo", {"stage3.nu": 1}, root=cfg_root)
    with pytest.raises(s.ConfigError, match=r"stage2\.optim: unknown key\(s\) \['lrr'\]"):
        L.load_method("kvlingo", {"stage2.optim.lrr": 1e-3}, root=cfg_root)


def test_kind_switch_replaces_table() -> None:
    base = {"data": {"kind": "selfstudy", "prompts": "p", "n_train": 1}, "x": {"a": 1, "b": 2}}
    out = L.apply_overrides(base, {"data": {"kind": "corpus", "name": "c"}, "x": {"b": 3}})
    assert out["data"] == {"kind": "corpus", "name": "c"} and out["x"] == {"a": 1, "b": 3}
    assert base["x"] == {"a": 1, "b": 2}                                              # input untouched
    assert L.merge_tables(base, {"data": {"n_train": 5}})["data"]["prompts"] == "p"


def test_strict_building(cfg_root: Path) -> None:
    data = L.read_toml(cfg_root / "methods/kvlingo.toml")
    del data["stage2"]["loss"]["teacher_topk"]                                         # omitted optional != None
    with pytest.raises(s.ConfigError, match=r"stage2\.loss: missing required key\(s\) \['teacher_topk'\]"):
        L.build(s.MethodConfig, data)
    with pytest.raises(s.ConfigError, match="needs kind = one of"):
        L.load_method("kvlingo", {"stage1.kind": "bogus"}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="nu = .none. does not match"):
        L.load_method("kvlingo", {"stage1.nu": "none"}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="does not match"):
        L.load_method("kvlingo", {"stage2.optim.steps": 6.5}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="early_stop needs schedule"):
        L.load_method("kvlingo", {"stage2.optim.schedule": "cosine"}, root=cfg_root)


# ------------------------------------------------------------------------------------------------- evals
def test_evals(cfg_root: Path) -> None:
    reg = L.load_evals(root=cfg_root)
    assert set(reg.evals) == {"quality_off", "quality_think", "hellaswag"} and reg.suites["core"] == (
        "quality_off", "quality_think")
    off, think = reg.evals["quality_off"], reg.evals["quality_think"]
    assert off.sampling is None and off.chance == 0.25 and off.screen_n == 100 and think.chance is None
    assert think.sampling == s.Sampling(temperature=0.6, top_p=0.95, top_k=20) and think.budget_retry == 8192
    _round_trip(reg)


def test_evals_conflicts(cfg_root: Path) -> None:
    write(cfg_root, "evals/dup.toml", (cfg_root / "evals/short.toml").read_text())
    with pytest.raises(s.ConfigError, match="'hellaswag' is defined twice"):
        L.load_evals(root=cfg_root)
    (cfg_root / "evals/dup.toml").unlink()
    write(cfg_root, "evals/_bad.toml", '[defaults]\nseed = 0\n[x]\nbench = "b"\n')
    with pytest.raises(s.ConfigError, match="only \\[defaults\\]"):
        L.load_evals(root=cfg_root)


# ------------------------------------------------------------------------------------------------- pairs, pipelines
def test_pair(cfg_root: Path) -> None:
    pair = L.load_pair("tiny-a__tiny-b", root=cfg_root)
    assert pair.maps["sup1k"].method == L.load_method("kvlingo", root=cfg_root)
    nu16 = pair.maps["nu16"]
    assert nu16.method.stage1.nu == 16 and nu16.override["stage1.intercept"] == {"index": "auto"}
    assert isinstance(nu16.override["stage1.intercept"], s.FrozenMap) and dict(pair.maps["sup1k"].override) == {}
    assert isinstance(pair.controls["ft_gold"], s.SftControl) and pair.controls["ft_gold"].traces_eval is None
    assert pair.speed.teacher_memo_gb == 420.0 and pair.speed.train_batch == "auto"
    assert pair.evals.n_all is None
    _round_trip(pair)


def test_pair_checks(cfg_root: Path) -> None:
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    write(cfg_root, "pairs/tiny-b__tiny-a.toml", text.replace('source = "tiny-a"\nreceiver = "tiny-b"',
                                                             'source = "tiny-b"\nreceiver = "tiny-a"')
          .replace("openrouter:tiny-b-pinned", "openrouter:nope"))
    with pytest.raises(s.ConfigError, match="unknown backend 'openrouter:nope'"):
        L.load_pair("tiny-b__tiny-a", root=cfg_root)
    write(cfg_root, "pairs/tiny-a__ghost.toml", text.replace('receiver = "tiny-b"', 'receiver = "ghost"'))
    with pytest.raises(s.ConfigError, match="no model file for 'ghost'"):
        L.load_pair("tiny-a__ghost", root=cfg_root)
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace('[maps.sup1k]\npreset = "kvlingo"',
                                                             '[maps.sup1k]\npreset = "kvlingo"\nmethod = {}'))
    with pytest.raises(s.ConfigError, match="method is derived"):
        L.load_pair("tiny-a__tiny-b", root=cfg_root)


def test_pipeline(cfg_root: Path) -> None:
    pipe = L.load_pipeline(cfg_root / "pipelines/pod.toml")
    assert pipe.name == "pod" and pipe.jobs[0].maps == ("sup1k",) and pipe.plots[0].pair is None
    assert pipe.speed == s.SpeedConfig()
    _round_trip(pipe)
