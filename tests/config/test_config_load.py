"""kvt.config.load: extends, dotted overrides, the "none" spelling, kind dispatch, unknown / missing keys, round trips,
prompt sets, control presets, pair-level map resolution, model adapter / chat checks."""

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
    base = (cfg_root / "models/_gqa.toml").read_text()
    implicit = base.replace("presence_penalty = 0.0 }\nsampling.nothink", "}\nsampling.nothink").replace(", }", " }")
    assert implicit != base
    write(cfg_root, "models/implicit.toml", implicit + 'hf_id = "Qwen/Qwen3-1.7B"\ngeometry = { layers = 28 }\n'
                                                       'revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"\n')
    with pytest.raises(s.ConfigError, match=r"sampling.think must write every field \(missing \['presence_penalty'\]"):
        L.load_model("implicit", root=cfg_root)   # a card profile is written out in full, no-op values included


def test_model_sampling(cfg_root: Path) -> None:
    a = L.load_model("tiny-a", root=cfg_root)
    assert a.sampling.for_thinking(True) == s.Sampling(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                                                        presence_penalty=0.0)
    assert a.sampling.for_thinking(False).temperature == 0.7 and "sampling" not in a.identity()
    write(cfg_root, "models/pen.toml", 'extends = "tiny-a"\nsampling.nothink = { temperature = 1, top_p = 1, '
                                         'top_k = 20, min_p = 0, presence_penalty = 2 }\n')
    pen = L.load_model("pen", root=cfg_root)
    assert pen.sampling.nothink.presence_penalty == 2.0 and pen.sampling.think == a.sampling.think   # tables merge
    _round_trip(pen)
    with pytest.raises(s.ConfigError, match="bad sampling"):
        s.Sampling(temperature=1.0, top_p=1.0, top_k=20, min_p=0.0, presence_penalty=2.5)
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
    kl = m.stage2.loss.terms["kl"]
    assert isinstance(kl, s.KLTerm) and kl.teacher_topk is None and m.stage2.adapter.alpha is None
    assert kl.weight == 1.0 and isinstance(kl.weight, float)                          # int -> float
    assert isinstance(m.stage2.adapter, s.LowRankAdapter) and isinstance(m.stage2.stop, s.EarlyStop)
    assert m.stage2.heldout.path == "train_fp32" and not m.stage2.loss.per_layer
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
                                  "stage1.intercept": {"index": "auto"}, "stage2.loss.terms.kl.teacher_topk": 64},
                      root=cfg_root)
    assert m.stage1.nu == 16 and m.stage1.docs.context_len == 31488 and m.stage2.loss.terms["kl"].teacher_topk == 64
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
    del data["stage2"]["loss"]["terms"]["kl"]["teacher_topk"]                          # omitted optional != None
    with pytest.raises(s.ConfigError, match=r"stage2\.loss\.terms\.kl: missing required key\(s\) \['teacher_topk'\]"):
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
    assert set(reg.evals) == {"quality_off", "quality_think", "hellaswag", "deveval_traces", "deveval_task"}
    assert reg.suites["core"] == ("quality_off", "quality_think")
    off, think = reg.evals["quality_off"], reg.evals["quality_think"]
    assert off.sampling is None and off.chance == 0.25 and think.chance is None and not off.generates
    assert think.sampling == "think" and think.budget_retry == 8192 and think.generates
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
    ft = pair.controls["ft_gold"]
    assert isinstance(ft, s.ControlEntry) and (ft.preset, ft.task, ft.evals) == ("ft-gold", "deveval", ("quality_think",))
    assert isinstance(ft.control, s.SftControl) and ft.control.target_eval is None and ft.control.n_train == 454
    assert pair.layout == s.LayoutConfig.one_gpu() and pair.stage1_context_len == {} and pair.backends.parity_n == 20
    assert pair.maps["sup1k"].evals == "selection" and pair.arms[1] == "map:sup1k"
    assert pair.maps["sup1k"].legacy_run_key is None and pair.backends.legacy == {}
    assert pair.speed.teacher_memo_gb == 420.0 and pair.speed.ring_slots == "auto"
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
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace('preset = "kvlingo"\nevals = "selection"\noverride',
                                                             'preset = "kvlingo"\noverride'))
    with pytest.raises(s.ConfigError, match="needs preset and evals"):           # the eval scope is explicit
        L.load_pair("tiny-a__tiny-b", root=cfg_root)
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace('evals = "selection"\noverride', 'evals = "own_task"\n'
                                                             'override'))
    with pytest.raises(s.ConfigError, match="own_task' needs a task-specific recipe"):
        L.load_pair("tiny-a__tiny-b", root=cfg_root)


def test_pipeline(cfg_root: Path) -> None:
    pipe = L.load_pipeline(cfg_root / "pipelines/pod.toml")
    assert pipe.name == "pod" and pipe.jobs[0].maps == ("sup1k",) and isinstance(pipe.plots[0], s.LadderPlot)
    assert pipe.speed == s.SpeedConfig() and pipe.allow_paid and pipe.screen_n is None and pipe.jobs[0].evals == ()
    _round_trip(pipe)
    text = (cfg_root / "pipelines/pod.toml").read_text()
    write(cfg_root, "pipelines/smoke.toml", text.replace("allow_paid = true", "allow_paid = false")
          .replace('screen_n = "none"', "screen_n = 10").replace("evals = []", 'evals = ["quality_off"]'))
    smoke = L.load_pipeline(cfg_root / "pipelines/smoke.toml")
    assert not smoke.allow_paid and smoke.screen_n == 10 and smoke.jobs[0].evals == ("quality_off",)
    write(cfg_root, "pipelines/nopaid.toml", text.replace("allow_paid = true\n", ""))
    with pytest.raises(s.ConfigError, match="allow_paid"):          # explicit: never assumed
        L.load_pipeline(cfg_root / "pipelines/nopaid.toml")


# ------------------------------------------------------------------------------------------------- DECISIONS
def test_none_is_never_a_name(cfg_root: Path) -> None:
    """TOML has no null: "none" means None, so it is refused as a name (DECISIONS #11)."""
    with pytest.raises(s.ConfigError, match="bad model name 'none'"):
        L.load_model("none", root=cfg_root)
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("[maps.nu16]", "[maps.none]"))
    with pytest.raises(s.ConfigError, match="bad map name 'none'"):
        L.load_pair("tiny-a__tiny-b", root=cfg_root)
    write(cfg_root, "evals/x.toml", (cfg_root / "evals/short.toml").read_text().replace("[hellaswag]", "[none]"))
    with pytest.raises(s.ConfigError, match="bad eval name 'none'"):
        L.load_evals(root=cfg_root)


def test_eval_scorer_registry(cfg_root: Path) -> None:
    reg = L.load_evals(root=cfg_root)
    assert reg.evals["quality_off"].scorer is None and reg.evals["quality_think"].scorer == "letter"
    write(cfg_root, "evals/long.toml", (cfg_root / "evals/long.toml").read_text().replace('scorer = "letter"',
                                                                                         'scorer = "nope"'))
    with pytest.raises(s.ConfigError, match="unknown scorer 'nope'"):
        L.load_evals(root=cfg_root)


def test_legacy_map_entry(cfg_root: Path) -> None:
    """DECISIONS #7: a migrated map trained under another identity is addressed by its explicit legacy run key."""
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    entry = '[maps.old]\npreset = "kvlingo"\nevals = "selection"\nlegacy_run_key = "rc-f6d4a0544319"\n'
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("[maps.nu16]", entry + "[maps.nu16]"))
    pair = L.load_pair("tiny-a__tiny-b", root=cfg_root)
    assert pair.maps["old"].legacy_run_key == "rc-f6d4a0544319" and pair.maps["old"].method == pair.maps["sup1k"].method
    _round_trip(pair)
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("[maps.nu16]", entry.replace("rc-f6d4", "0123")
                                                             + "[maps.nu16]"))
    with pytest.raises(s.ConfigError, match="legacy_run_key must be"):
        L.load_pair("tiny-a__tiny-b", root=cfg_root)


def test_backend_rules(cfg_root: Path) -> None:
    """A pair backend names a non-legacy endpoint of its own model; legacy multi-provider sets name known endpoints."""
    ep = (cfg_root / "openrouter.toml").read_text()
    write(cfg_root, "openrouter.toml", ep + ep.replace("tiny-b-pinned", "tiny-b-old").replace("novita", "sail")
          + "legacy = true\n" + ep.replace("tiny-b-pinned", "tiny-a-pinned").replace('model = "tiny-b"',
                                                                                     'model = "tiny-a"'))
    eps = L.load_endpoints(root=cfg_root)
    assert eps["tiny-b-old"].legacy and not eps["tiny-b-pinned"].legacy
    assert eps["tiny-b-old"].identity() == {**eps["tiny-b-pinned"].identity(), "provider": "sail"}   # legacy unhashed
    assert s.BackendId.legacy_set(["tiny-b-pinned", "tiny-b-old"], eps).identity() == {
        "kind": "legacy-multi-provider", "endpoints": [eps["tiny-b-pinned"].identity(), eps["tiny-b-old"].identity()]}
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    ok = text.replace("parity_n = 20", 'parity_n = 20\nlegacy = { "native:tiny-b" = ["tiny-b-pinned", "tiny-b-old"] }')
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", ok)
    assert L.load_pair("tiny-a__tiny-b", root=cfg_root).backends.legacy["native:tiny-b"] == ("tiny-b-pinned",
                                                                                            "tiny-b-old")
    bad = {"names a legacy": text.replace("openrouter:tiny-b-pinned", "openrouter:tiny-b-old"),
           "stands for 'tiny-a', not 'tiny-b'": text.replace("openrouter:tiny-b-pinned", "openrouter:tiny-a-pinned"),
           "unknown endpoint 'ghost'": ok.replace('"tiny-b-old"]', '"ghost"]'),
           "not an artifact of this pair": ok.replace('"native:tiny-b" =', '"native:tiny-c" ='),
           ">= 2 distinct endpoints": ok.replace('["tiny-b-pinned", "tiny-b-old"]', '["tiny-b-old"]')}
    for msg, body in bad.items():
        write(cfg_root, "pairs/tiny-a__tiny-b.toml", body)
        with pytest.raises(s.ConfigError, match=msg):
            L.load_pair("tiny-a__tiny-b", root=cfg_root)


# ------------------------------------------------------------------------------------------------- R1 additions
def test_model_adapter_and_thinking_checks(cfg_root: Path) -> None:
    """ext A2 #1: the adapter names a registry entry; A1 #10: options need the adapter's check_options hook; A1 #17:
    the chat format must serve the thinking rule."""
    write(cfg_root, "models/bad-adapter.toml", 'extends = "tiny-a"\nadapter = "ssm"\n')
    with pytest.raises(s.ConfigError, match="unknown adapter 'ssm'"):
        L.load_model("bad-adapter", root=cfg_root)
    write(cfg_root, "models/opts.toml", 'extends = "tiny-a"\nadapter_options = { dense = true }\n')
    with pytest.raises(s.ConfigError, match="adapter_options"):
        L.load_model("opts", root=cfg_root)
    a = L.load_model("tiny-a", root=cfg_root)
    assert a.identity()["adapter"] == "gqa" and a.identity()["adapter_options"] == {}


def test_chat_must_serve_thinking(cfg_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    monkeypatch.setattr("kvt.models.chat.FORMATS", {"qwen3": SimpleNamespace(supports_thinking=False, think_open=None)})
    with pytest.raises(s.ConfigError, match="has no toggle"):
        L.load_model("tiny-a", root=cfg_root)
    write(cfg_root, "models/always.toml", 'extends = "tiny-a"\nthinking = "always"\n')
    with pytest.raises(s.ConfigError, match="no reasoning markers"):
        L.load_model("always", root=cfg_root)
    write(cfg_root, "models/never.toml", 'extends = "tiny-a"\nthinking = "never"\n')
    assert L.load_model("never", root=cfg_root).thinking == "never"


def test_prompt_set(cfg_root: Path) -> None:
    ps = L.load_prompts("generic-selfstudy-v1", root=cfg_root)
    assert ps.name == "generic-selfstudy-v1" and [t.name for t in ps.families["dialogue"].templates] == [
        "summarize", "speaker"]                                                       # order = assignment index
    assert ps.assemble.template == "{context}\n\n{instruction}" and ps.families["chat"].thinking
    assert set(L.load_prompt_sets(root=cfg_root)) == {"generic-selfstudy-v1"}
    _round_trip(ps)
    text = (cfg_root / "prompts/generic-selfstudy-v1.toml").read_text()
    write(cfg_root, "prompts/dup.toml", text.replace('name = "speaker"', 'name = "summarize"'))
    with pytest.raises(s.ConfigError, match="unique names"):
        L.load_prompts("dup", root=cfg_root)
    write(cfg_root, "prompts/noctx.toml", text.replace('template = "{context}', 'template = "{ctx}'))
    with pytest.raises(s.ConfigError, match="must place"):
        L.load_prompts("noctx", root=cfg_root)


def test_control_presets_and_overrides(cfg_root: Path) -> None:
    c = L.load_control("ft-gold", task="deveval", root=cfg_root)
    assert isinstance(c, s.SftControl) and c.supervise == "both" and (c.task, c.prompts_eval) == ("deveval", "deveval_task")
    assert L.load_control("ft-gold", {"epochs": 3, "checkpoint_epoch": 3}, task="deveval", root=cfg_root).epochs == 3
    with pytest.raises(s.ConfigError, match="gold targets supervise 'both'"):
        L.load_control("ft-gold", {"supervise": "answer"}, task="deveval", root=cfg_root)
    with pytest.raises(s.ConfigError, match="bad control preset name"):
        L.load_control("_base", root=cfg_root)
    with pytest.raises(s.ConfigError, match="is a task template"):
        L.load_control("ft-gold", root=cfg_root)
    with pytest.raises(s.ConfigError, match=r"no \[tasks.qmsum\] row"):            # the template's own task list
        L.load_control("ft-gold", task="qmsum", root=cfg_root)


def test_pair_level_map_resolution(cfg_root: Path) -> None:
    """ext A2 #13: map_override and stage1_context_len apply to every map before its own override (key-neutral)."""
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace(
        "arms =", 'stage1_context_len = { "32768" = 31488 }\nmap_override = { "stage1.intercept" = { index = "auto" } }\n'
        "arms ="))
    pair = L.load_pair("tiny-a__tiny-b", root=cfg_root)
    want = L.load_method("kvlingo", {"stage1.docs.context_len": 31488, "stage1.intercept": {"index": "auto"}},
                         root=cfg_root)
    assert pair.maps["sup1k"].method == want and dict(pair.maps["sup1k"].override) == {}
    assert pair.maps["nu16"].method.stage1.nu == 16 and pair.maps["nu16"].method.stage1.docs.context_len == 31488
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("arms =", 'map_override = { "stage3.x" = 1 }\narms ='))
    with pytest.raises(s.ConfigError, match="is not a table"):
        L.load_pair("tiny-a__tiny-b", root=cfg_root)


def test_supervision_rules(cfg_root: Path) -> None:
    """DECISIONS #15 / #19: supervise / window / question are explicit and consistent with the data."""
    m = L.load_method("kvlingo", root=cfg_root)
    assert (m.stage2.cont.supervise, m.stage2.cont.window, m.stage2.cont.supervise_question) == (
        "both", "turn_prefix", False)
    with pytest.raises(s.ConfigError, match="spelled with window 'turn_prefix'"):
        L.load_method("kvlingo", {"stage2.cont.window": "span"}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="supervise_question needs mapped"):
        L.load_method("kvlingo", {"stage2.cont.supervise_question": True}, root=cfg_root)
    assert L.load_method("kvlingo", {"stage2.cont.supervise_question": True, "stage2.data.mapped": "context"},
                         root=cfg_root).stage2.data.mapped == "context"
    with pytest.raises(s.ConfigError, match="prompt_cap 8000 \\+ cont.length 1024 != context_len 9216"):
        L.load_method("kvlingo", {"stage2.data.prompt_cap": 8000}, root=cfg_root)
    ans = L.load_method("kvlingo", {"stage2.cont.supervise": "answer", "stage2.cont.window": "span"}, root=cfg_root)
    assert ans.stage2.cont.on_unclosed == "drop"


def test_tagged_unions_have_no_filler(cfg_root: Path) -> None:
    """DECISIONS #18: adapters, stop rules and loss terms dispatch on kind; absent loss terms are off."""
    m = L.load_method("kvlingo", {"stage2.adapter": {"kind": "mlp", "hidden": 16, "activation": "gelu_erf",
                                                     "init_std": 0.02, "train_means": False}}, root=cfg_root)
    assert isinstance(m.stage2.adapter, s.MlpAdapter)
    with pytest.raises(s.ConfigError, match=r"unknown key\(s\) \['rank'\]"):
        L.load_method("kvlingo", {"stage2.adapter": {"kind": "full", "train_means": False, "rank": 0}}, root=cfg_root)
    fb = L.load_method("kvlingo", {"stage2.stop": {"kind": "fixed_best"}, "stage2.optim.schedule": "cosine"},
                       root=cfg_root)
    assert isinstance(fb.stage2.stop, s.FixedBest)
    per = L.load_method("kvlingo", {"stage2.loss.terms.hidden": {"kind": "hidden", "weight": 0.1, "layer_every": 4}},
                        root=cfg_root)
    assert per.stage2.loss.per_layer and set(per.stage2.loss.terms) == {"kl", "hidden"}
    with pytest.raises(s.ConfigError, match="must equal its kind"):
        L.load_method("kvlingo", {"stage2.loss.terms.attn": {"kind": "hidden", "weight": 0.1, "layer_every": 4}},
                      root=cfg_root)


def test_eval_prompt_and_protocol(cfg_root: Path) -> None:
    reg = L.load_evals(root=cfg_root)
    think, off = reg.evals["quality_think"], reg.evals["quality_off"]
    assert think.prompt.answer_pattern is not None and think.prompt.boxed_fallback and off.prompt.answer_pattern is None
    proto = think.protocol()
    assert proto["prompt"]["question"] == "Question: {question}" and proto["sampling"] == "think"
    assert "order" not in proto and think.order == "round_robin"                    # DECISIONS #43: fill order only
    text = (cfg_root / "evals/long.toml").read_text()
    write(cfg_root, "evals/long.toml", text.replace('sampling = "none"\nn = 500\nscorer = "none"\ngroup = "long-off"',
                                                    'sampling = "think"\nn = 500\nscorer = "none"\ngroup = "long-off"'))
    with pytest.raises(s.ConfigError, match="no budgets or sampling"):
        L.load_evals(root=cfg_root)


def test_eval_selection_resolve_and_clip(cfg_root: Path) -> None:
    """ext A1 #16: the selection rule and the n clip live in the schema."""
    reg = L.load_evals(root=cfg_root)
    sel = s.EvalSelection(suite="core", add=("hellaswag",), drop=("quality_off",), substitute={}, n={"hellaswag": 900},
                          n_all=200)
    assert sel.resolve(reg.suites) == ("quality_think", "hellaswag")
    assert sel.n_for(reg.evals["hellaswag"]) == 500 and sel.n_for(reg.evals["quality_think"]) == 200
    with pytest.raises(s.ConfigError, match="unknown suite"):
        s.EvalSelection(suite="nope", add=(), drop=(), substitute={}, n={}, n_all=None).resolve(reg.suites)


def test_globals(cfg_root: Path) -> None:
    """SPEC section 2: one GlobalsConfig per root; keys read named sections; a bench without limits adds nothing."""
    g = L.load_globals(root=cfg_root)
    assert g is L.load_globals(root=cfg_root) and g.runner.heartbeat_s < g.runner.stale_after_s
    assert g.sampling.sampler == "continuous-v1"                    # the profiles are per model (ModelSpec.sampling)
    with pytest.raises(s.ConfigError, match="generating model"):
        g.part("sampling")
    assert set(g.part("fit", "benches.qmsum", "benches.hellaswag")) == {"fit", "benches.qmsum"}
    assert g.bench("hellaswag") == {} and g.scorer("bcb")["chunk"] == 240 and g.bench("qmsum")["eval"] == (274, 34)
    with pytest.raises(s.ConfigError, match="unknown section"):
        g.part("fitt")
    write(cfg_root, "globals.toml", (cfg_root / "globals.toml").read_text().replace("stale_after_s = 300",
                                                                                    "stale_after_s = 10"))
    assert L.load_globals(root=cfg_root) is g                                    # loaded once per root
    L._globals_at.cache_clear()
    with pytest.raises(s.ConfigError, match="heartbeat_s < stale_after_s"):
        L.load_globals(root=cfg_root)


def test_task_templates(cfg_root: Path) -> None:
    """SPEC section 2: one template per method + the per-bench table; pairs expand {preset, tasks}."""
    m = L.load_method("kvlingo-task", task="qmsum", root=cfg_root)
    d, docs = m.stage2.data, m.stage1.docs
    assert isinstance(d, s.TraceData) and (d.task, d.traces_eval, d.n_train, d.trace_tokens) == ("qmsum", "qmsum_traces",
                                                                                                 1280, 512)
    assert (docs.source, docs.name, docs.n_train, docs.families) == ("task", "qmsum", 178, {}) and m.stage2.cont.length == 512
    assert m.stage2.adapter == L.load_method("kvlingo", root=cfg_root).stage2.adapter       # the rest is inherited
    with pytest.raises(s.ConfigError, match="is a task template"):
        L.load_method("kvlingo-task", root=cfg_root)
    with pytest.raises(s.ConfigError, match="is not a task template"):
        L.load_method("kvlingo", task="qmsum", root=cfg_root)
    with pytest.raises(s.ConfigError, match="unknown task 'nope'"):
        L.load_method("kvlingo-task", task="nope", root=cfg_root)
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    entry = '[maps."task_{task}"]\npreset = "kvlingo-task"\ntasks = ["deveval", "qmsum"]\nevals = "selection"\n'
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("[maps.nu16]", entry + "[maps.nu16]"))
    pair = L.load_pair("tiny-a__tiny-b", root=cfg_root)
    assert pair.maps["task_qmsum"].task == "qmsum" and pair.maps["task_qmsum"].method == m
    assert pair.maps["task_deveval"].method.stage2.data.n_train == 454 and pair.maps["sup1k"].task is None
    _round_trip(pair)
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("[maps.nu16]", entry.replace('"task_{task}"', "tasks")
                                                             + "[maps.nu16]"))
    with pytest.raises(s.ConfigError, match="several tasks"):
        L.load_pair("tiny-a__tiny-b", root=cfg_root)


def test_extends_list_and_kindless_base(cfg_root: Path) -> None:
    """``extends`` takes a list; a base table without ``kind`` merges under a child that sets one."""
    write(cfg_root, "methods/_docs.toml", '[stage1.docs]\nn_train = 7\nfamilies = { web = 7 }\n')
    write(cfg_root, "methods/combo.toml", 'extends = ["ridge", "_docs"]\n')
    assert L.load_method("combo", root=cfg_root).stage1.docs.n_train == 7
    assert L.merge_tables({"t": {"a": 1}}, {"t": {"kind": "x", "b": 2}})["t"] == {"a": 1, "kind": "x", "b": 2}
