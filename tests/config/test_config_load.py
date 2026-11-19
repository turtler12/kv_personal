"""kvt.config.load: extends, dotted overrides, the "none" spelling, kind dispatch, unknown / missing keys, round trips,
prompt sets, control presets, recipes and pair-level map resolution, jobs, model adapter / chat checks."""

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
    assert ridge.stage2 is None and ridge.stage1.nu == 4 and ridge.stage1.center
    for x in (m, ridge, m.stage1.docs):
        _round_trip(x)


def test_identity_kl16_preset_has_no_ridge_keys(cfg_root: Path) -> None:
    write(cfg_root, "methods/identity-kl16.toml", """
extends = "kvlingo"
[stage1]
kind = "identity"
[stage1.docs]
source = "pool"
name = "generic-mix-v1"
families = { web = 200 }
n_train = 200
n_select = 25
context_len = 16384
stride = 16
scan_limit = 160000
token_cap = 0
""")
    m = L.load_method("identity-kl16", root=cfg_root)
    assert isinstance(m.stage1, s.IdentityConfig) and isinstance(m.stage2, s.KLDistillConfig)
    assert m.stage2.adapter.rank == 16
    assert m.stage2.loss.terms["kl"].divergence == "forward"
    assert not any(hasattr(m.stage1, key) for key in ("nu", "lam", "center", "intercept"))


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
    with pytest.raises(s.ConfigError, match=r"stage1: needs kind = one of .* got 'bogus'"):
        L.load_method("kvlingo", {"stage1.kind": "bogus"}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="nu = .none. does not match"):
        L.load_method("kvlingo", {"stage1.nu": "none"}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="does not match"):
        L.load_method("kvlingo", {"stage2.optim.steps": 6.5}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="early_stop needs schedule"):
        L.load_method("kvlingo", {"stage2.optim.schedule": "cosine"}, root=cfg_root)


# ------------------------------------------------------------------------------------------------- evals
def test_evals(cfg_root: Path) -> None:
    """One table per dataset; each mode resolves to ``<dataset>@<mode>`` (shared fields under the mode's), the trace
    protocol to ``<dataset>@traces``."""
    reg = L.load_evals(root=cfg_root)
    assert set(reg.evals) == {"quality@off", "quality@on", "hellaswag@off", "deveval@off", "deveval@traces"}
    assert dict(reg.datasets) == {"quality": ("off", "on"), "deveval": ("off",), "hellaswag": ("off",)}
    assert reg.suites["core"] == ("quality@off", "quality@on")
    off, think = reg.evals["quality@off"], reg.evals["quality@on"]
    assert (off.dataset, off.think, think.dataset, think.think) == ("quality", "off", "quality", "on")
    assert not off.thinking and think.thinking and off.output == think.output == "short"
    assert off.sampling is None and off.chance == 0.25 == think.chance and not off.generates
    assert think.sampling == "think" and think.budget_retry == 8192 and think.generates and think.label == "QuALITY (think)"
    tr = reg.evals["deveval@traces"]
    assert (tr.mode, tr.think, tr.budget_first, tr.n, tr.input, tr.output) == ("traces", "off", 1024, 454, "long", "long")
    _round_trip(reg)


def test_eval_dataset_rules(cfg_root: Path) -> None:
    text = (cfg_root / "evals/long.toml").read_text()
    for old, new, msg in (('modes = ["off"]\ninput = "long"', 'modes = []\ninput = "long"', "modes = a non-empty"),
                          ('modes = ["off"]\ninput = "long"', 'modes = ["on"]\ninput = "long"',
                           r"\[deveval.off\] for a mode not in modes"),
                          ('[deveval.off]\nmode = "generate"', '[deveval.off]\nthink = "on"\nmode = "generate"',
                           "sets think"),
                          ('[deveval.off]\nmode = "generate"', '[deveval.off]\noutput = "short"\nmode = "generate"',
                           "dataset-level"),
                          ('[deveval.traces]\nthink = "off"\n', "[deveval.traces]\n", "think"),
                          ('modes = ["off"]\ninput = "long"\n', 'modes = ["off"]\n', r"\['input'\] must be set on"),
                          ("extends = \"_base\"\n", "extends = \"_base\"\n[defaults]\noutput = \"long\"\n",
                           "never in \\[defaults\\]")):
        write(cfg_root, "evals/long.toml", text.replace(old, new))
        with pytest.raises(s.ConfigError, match=msg):
            L.load_evals(root=cfg_root)


def test_evals_conflicts(cfg_root: Path) -> None:
    write(cfg_root, "evals/dup.toml", (cfg_root / "evals/short.toml").read_text())
    with pytest.raises(s.ConfigError, match="'hellaswag' is defined twice"):
        L.load_evals(root=cfg_root)
    (cfg_root / "evals/dup.toml").unlink()
    write(cfg_root, "evals/_bad.toml", '[defaults]\nseed = 0\n[x]\nbench = "b"\n')
    with pytest.raises(s.ConfigError, match="only \\[defaults\\]"):
        L.load_evals(root=cfg_root)


# ------------------------------------------------------------------------------------------------- pairs, pipelines
def _tiny_pair(cfg_root: Path, **kw: object) -> s.PairConfig:
    return L.load_pair("tiny-a__tiny-b", root=cfg_root, **kw)   # type: ignore[arg-type]


def test_pair(cfg_root: Path) -> None:
    bare = _tiny_pair(cfg_root)
    assert not bare.maps and not bare.controls                                  # only the recipes a caller names
    pair = _tiny_pair(cfg_root, maps=("sup1k", "nu16"), controls=("lora",))
    assert pair.maps["sup1k"].method == L.load_method("kvlingo", root=cfg_root)
    nu16 = pair.maps["nu16"]
    assert nu16.method.stage1.nu == 16 and nu16.override["stage1.intercept"] == {"index": "auto"}
    assert isinstance(nu16.override["stage1.intercept"], s.FrozenMap) and dict(pair.maps["sup1k"].override) == {}
    ce = pair.controls["lora"]
    assert isinstance(ce, s.ControlEntry) and (ce.preset, ce.task, ce.evals) == ("lora", "deveval", ("quality@on",))
    assert isinstance(ce.control, s.LoraKLControl) and ce.control.rank == 3 and ce.control.data.n_train == 454
    assert pair.maps["sup1k"].evals == "selection"
    assert pair.speed.teacher_memo_gb == 420.0 and pair.speed.ring_slots == "auto"
    _round_trip(pair)
    maps, controls = L.load_recipes(root=cfg_root)
    assert set(maps) == {"sup1k", "nu16"} and set(controls) == {"lora"} and maps["nu16"] == nu16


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
    for body in ("arms = []\n" + text, text + '[maps.x]\npreset = "kvlingo"\nevals = "selection"\n',
                 text + '[evals]\nsuite = "core"\n'):
        write(cfg_root, "pairs/tiny-a__tiny-b.toml", body)                      # pipeline choices, never pair fields
        with pytest.raises(s.ConfigError, match="are pipeline choices"):
            _tiny_pair(cfg_root)
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text)
    with pytest.raises(s.ConfigError, match=r"unknown map recipe\(s\) \['ghost'\]"):
        _tiny_pair(cfg_root, maps=("ghost",))
    recipes = (cfg_root / "recipes.toml").read_text()
    write(cfg_root, "recipes.toml", recipes.replace('[maps.sup1k]\npreset = "kvlingo"',
                                                    '[maps.sup1k]\npreset = "kvlingo"\nmethod = {}'))
    with pytest.raises(s.ConfigError, match="method is derived"):
        _tiny_pair(cfg_root, maps=("sup1k",))
    write(cfg_root, "recipes.toml", recipes.replace('preset = "kvlingo"\nevals = "selection"\noverride',
                                                    'preset = "kvlingo"\noverride'))
    assert _tiny_pair(cfg_root, maps=("nu16",)).maps["nu16"].evals == "selection"   # default scope
    write(cfg_root, "recipes.toml", recipes.replace('evals = "selection"\noverride', 'evals = "own_task"\noverride'))
    with pytest.raises(s.ConfigError, match="own_task' needs a task-specific recipe"):
        _tiny_pair(cfg_root, maps=("nu16",))
    write(cfg_root, "recipes.toml", recipes + '[controls.bare]\npreset = "lora"\nevals = "own_task"\n')
    with pytest.raises(s.ConfigError, match="controls are task templates"):
        L.load_recipes(root=cfg_root)


def test_pipeline(cfg_root: Path) -> None:
    pipe = L.load_pipeline(cfg_root / "pipelines/pod.toml")
    assert pipe.name == "pod" and pipe.jobs[0].maps == ("sup1k",) and pipe.plots[0] == s.PlotConfig(name="ladder", pairs=("tiny-a__tiny-b",))
    assert pipe.speed == s.SpeedConfig() and pipe.allow_paid and pipe.screen_n is None
    job = pipe.jobs[0]
    assert (job.evals, job.think, job.arms[1], job.n, job.n_all, job.natives) == (("core",), ("off",), "map:sup1k", {},
                                                                                  None, {})
    assert job.eval_ids(L.load_evals(root=cfg_root)) == ("quality@off", "quality@on")
    _round_trip(pipe)
    assert set(L.load_pipeline_pairs(pipe, root=cfg_root)["tiny-a__tiny-b"].maps) == {"sup1k"}
    text = (cfg_root / "pipelines/pod.toml").read_text()
    write(cfg_root, "pipelines/smoke.toml", text.replace("allow_paid = true", "allow_paid = false")
          .replace('screen_n = "none"', "screen_n = 10").replace('evals = ["core"]', 'evals = ["quality"]'))
    smoke = L.load_pipeline(cfg_root / "pipelines/smoke.toml")
    assert not smoke.allow_paid and smoke.screen_n == 10 and smoke.jobs[0].evals == ("quality",)
    for old, new, msg in (('evals = ["core"]\n', "", "has no evals: set the job's evals or the pipeline's"),
                          ('evals = ["core"]', "evals = []", "evals: non-empty"),
                          ('think = ["off"]\n', "", "has no think: set the job's think or the pipeline's"),
                          ('think = ["off"]', 'think = ["maybe"]', "think"),
                          ('arms = ["native:source", ', 'arms = ["bad", ', "bad arm 'bad'"),
                          ('screen_n = "none"', 'screen_n = "none"\npass = "half"', "pass_")):
        write(cfg_root, "pipelines/bad.toml", text.replace(old, new))
        with pytest.raises(s.ConfigError, match=msg):
            L.load_pipeline(cfg_root / "pipelines/bad.toml")


def test_pipeline_evals_and_pass(cfg_root: Path) -> None:
    """A job without ``evals`` / ``think`` runs the pipeline's; ``pass`` (TOML) is the ``pass_`` field, else globals
    runner."""
    assert L.load_pipeline(cfg_root / "pipelines/pod.toml").pass_ is None
    assert L.load_globals(root=cfg_root).runner.pass_ == "screen"
    text = (cfg_root / "pipelines/pod.toml").read_text().replace('evals = ["core"]\nthink = ["off"]\n', "")
    job2 = ('[[jobs]]\npair = "tiny-a__tiny-b"\nmaps = []\ncontrols = []\nevals = ["hellaswag"]\n'
            'arms = ["native:source"]\n')
    write(cfg_root, "pipelines/two.toml", text.replace('screen_n = "none"', 'screen_n = "none"\npass = "screen"\n'
                                                       'evals = ["quality", "deveval"]\nthink = ["on", "off"]') + job2)
    pipe = L.load_pipeline(cfg_root / "pipelines/two.toml")
    assert pipe.pass_ == "screen" and (pipe.evals, pipe.think) == (("quality", "deveval"), ("on", "off"))
    assert [j.evals for j in pipe.jobs] == [("quality", "deveval"), ("hellaswag",)]   # the job's own wins
    reg = L.load_evals(root=cfg_root)
    assert pipe.jobs[0].eval_ids(reg) == ("quality@on", "quality@off", "deveval@off")  # deveval has no "on"
    assert pipe.jobs[1].eval_ids(reg) == ("hellaswag@off",)
    _round_trip(pipe)


def test_pipeline_defaults(cfg_root: Path) -> None:
    """A pipeline needs only evals + think and its jobs' pairs: the rest defaults (globals [runner] for retries)."""
    write(cfg_root, "pipelines/min.toml", 'evals = ["core"]\nthink = ["off"]\n[[jobs]]\npair = "tiny-a__tiny-b"\n'
          'maps = ["sup1k"]\n[[jobs]]\npair = "tiny-a__tiny-b"\n')
    pipe, runner = L.load_pipeline(cfg_root / "pipelines/min.toml"), L.load_globals(root=cfg_root).runner
    assert (pipe.gpus, pipe.allow_paid, pipe.screen_n, pipe.pass_) == ("auto", False, None, None)
    assert (pipe.retries, pipe.retry_backoff_s) == (runner.retries, runner.retry_backoff_s)
    assert [(j.maps, j.controls, j.arms) for j in pipe.jobs] == [
        (("sup1k",), (), ("native:source", "map:*", "native:receiver", "qonly:receiver")),
        ((), (), ("native:source", "native:receiver", "qonly:receiver"))]
    assert pipe.plots == (s.PlotConfig(name="tiny-a__tiny-b", pairs=("tiny-a__tiny-b",),
                                       arms=("natives", "generic", "qonly")),)
    _round_trip(pipe)


# ------------------------------------------------------------------------------------------------- DECISIONS
def test_none_is_never_a_name(cfg_root: Path) -> None:
    """TOML has no null: "none" means None, so it is refused as a name (DECISIONS #11)."""
    with pytest.raises(s.ConfigError, match="bad model name 'none'"):
        L.load_model("none", root=cfg_root)
    text = (cfg_root / "recipes.toml").read_text()
    write(cfg_root, "recipes.toml", text.replace("[maps.nu16]", "[maps.none]"))
    with pytest.raises(s.ConfigError, match="bad map name 'none'"):
        L.load_recipes(root=cfg_root)
    write(cfg_root, "evals/x.toml", (cfg_root / "evals/short.toml").read_text().replace("[hellaswag]", "[none]"))
    with pytest.raises(s.ConfigError, match="bad dataset name 'none'"):
        L.load_evals(root=cfg_root)


def test_eval_scorer_registry(cfg_root: Path) -> None:
    reg = L.load_evals(root=cfg_root)
    assert reg.evals["quality@off"].scorer is None and reg.evals["quality@on"].scorer == "letter"
    write(cfg_root, "evals/long.toml", (cfg_root / "evals/long.toml").read_text().replace('scorer = "letter"',
                                                                                         'scorer = "nope"'))
    with pytest.raises(s.ConfigError, match="unknown scorer 'nope'"):
        L.load_evals(root=cfg_root)


def test_backend_rules(cfg_root: Path) -> None:
    """A pair backend names an endpoint of its own model."""
    ep = (cfg_root / "openrouter.toml").read_text()
    write(cfg_root, "openrouter.toml", ep + ep.replace("tiny-b-pinned", "tiny-a-pinned").replace('model = "tiny-b"',
                                                                                                'model = "tiny-a"'))
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    bad = {"stands for 'tiny-a', not 'tiny-b'": text.replace("openrouter:tiny-b-pinned", "openrouter:tiny-a-pinned")}
    for msg, body in bad.items():
        write(cfg_root, "pairs/tiny-a__tiny-b.toml", body)
        with pytest.raises(s.ConfigError, match=msg):
            L.load_pair("tiny-a__tiny-b", root=cfg_root)


def test_auto_backend_resolves_from_the_model_card(cfg_root: Path) -> None:
    """``"auto"`` = the card's ``openrouter`` endpoint when it names one, else ``hf``; resolved at load (the loaded pair
    holds concrete strings); the card field is not identity."""
    before = L.load_model("tiny-b", root=cfg_root).identity()
    b = (cfg_root / "models/tiny-b.toml").read_text()
    write(cfg_root, "models/tiny-b.toml", b + 'openrouter = "tiny-b-pinned"\n')
    assert L.load_model("tiny-b", root=cfg_root).identity() == before
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace('answers = "hf"', 'answers = "auto"').replace(
        '"tiny-a" = "hf", "tiny-b" = "openrouter:tiny-b-pinned"', '"tiny-a" = "auto", "tiny-b" = "auto"'))
    pair = _tiny_pair(cfg_root)
    assert pair.backends.answers == "openrouter:tiny-b-pinned"
    assert dict(pair.backends.natives) == {"tiny-a": "hf", "tiny-b": "openrouter:tiny-b-pinned"}
    write(cfg_root, "models/tiny-b.toml", b + 'openrouter = "tiny-b-ghost"\n')
    with pytest.raises(s.ConfigError, match="unknown backend 'openrouter:tiny-b-ghost'"):
        _tiny_pair(cfg_root)


def test_repo_auto_backends_and_endpoints() -> None:
    """The repo pairs (2026-10-24): Qwen3.8-27B natives on DeepInfra bf16 (answers stay hf: stored set), Gemma-4-31B
    answers + natives on Crusoe bf16, Qwen3-32B local, every source local."""
    eps = L.load_endpoints()
    q38 = eps["qwen3.8-27b-deepinfra-bf16"]
    assert (q38.model, q38.slug, q38.provider, q38.quantization, q38.effort) == \
        ("qwen3.8-27b", "qwen/qwen3.8-27b", "deepinfra", "bf16", "xhigh")
    assert set(q38.thinking_modes) == {"on", "off"} and q38.reasoning_returned == "full"
    models = L.load_models()
    assert L.load_model("qwen3.8-27b").chat_options["reasoning_effort"] == q38.effort
    assert {m: s.openrouter for m, s in models.items() if s.openrouter} == {
        "qwen3.8-27b": "qwen3.8-27b-deepinfra-bf16", "gemma-4-31b": "gemma4-31b-crusoe-bf16",
        "mistral-128b": "mistral-128b-mistral"}
    p = L.load_pair("ministral-3b__mistral-128b")   # the 3B's endpoint caps at 131k: its natives stay local
    assert p.backends.answers == "openrouter:mistral-128b-mistral"
    assert dict(p.backends.natives) == {"ministral-3b": "hf", "mistral-128b": "openrouter:mistral-128b-mistral"}
    for src in ("qwen3.5-2b", "qwen3.5-4b"):
        p = L.load_pair(f"{src}__qwen3.8-27b")
        assert p.backends.answers == "hf"
        assert dict(p.backends.natives) == {src: "hf", "qwen3.8-27b": "openrouter:qwen3.8-27b-deepinfra-bf16"}
    for src in ("gemma-4-e2b", "gemma-4-e4b"):
        p = L.load_pair(f"{src}__gemma-4-31b")
        assert p.backends.answers == "openrouter:gemma4-31b-crusoe-bf16"
        assert dict(p.backends.natives) == {src: "hf", "gemma-4-31b": "openrouter:gemma4-31b-crusoe-bf16"}
    for src in ("qwen3-1.7b", "qwen3-4b"):
        p = L.load_pair(f"{src}__qwen3-32b")
        assert p.backends.answers == "hf" and set(p.backends.natives.values()) == {"hf"}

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
    c = L.load_control("lora", task="deveval", root=cfg_root)
    assert isinstance(c, s.LoraKLControl) and c.cont.supervise == "both"
    assert (c.task, c.data.traces_eval, c.cont.length) == ("deveval", "deveval@traces", 1024)
    assert L.load_control("lora", {"optim.steps": 20}, task="deveval", root=cfg_root).optim.steps == 20
    with pytest.raises(s.ConfigError, match="rank >= 1"):
        L.load_control("lora", {"rank": 0}, task="deveval", root=cfg_root)
    with pytest.raises(s.ConfigError, match="bad control preset name"):
        L.load_control("_base", root=cfg_root)
    with pytest.raises(s.ConfigError, match="is a task template"):
        L.load_control("lora", root=cfg_root)
    with pytest.raises(s.ConfigError, match=r"no \[tasks.qmsum\] row"):            # the template's own task list
        L.load_control("lora", task="qmsum", root=cfg_root)


def test_pair_level_map_resolution(cfg_root: Path) -> None:
    """ext A2 #13: a pair's map_override (its model rules) applies to every recipe before its own override
    (key-neutral)."""
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace(
        "[backends]", 'map_override = { "stage1.intercept" = { index = "auto" }, "stage1.docs.name" = "pool-b" }\n'
        "[backends]"))
    pair = _tiny_pair(cfg_root, maps=("sup1k", "nu16"))
    want = L.load_method("kvlingo", {"stage1.docs.name": "pool-b", "stage1.intercept": {"index": "auto"}},
                         root=cfg_root)
    assert pair.maps["sup1k"].method == want and dict(pair.maps["sup1k"].override) == {}
    assert pair.maps["nu16"].method.stage1.nu == 16 and pair.maps["nu16"].method.stage1.docs.name == "pool-b"
    write(cfg_root, "pairs/tiny-a__tiny-b.toml", text.replace("[backends]", 'map_override = { "stage3.x" = 1 }\n'
                                                             "[backends]"))
    with pytest.raises(s.ConfigError, match="is not a table"):
        _tiny_pair(cfg_root, maps=("sup1k",))


def test_supervision_rules(cfg_root: Path) -> None:
    """DECISIONS #15 / #19: supervise / window / question are explicit and consistent with the data."""
    m = L.load_method("kvlingo", root=cfg_root)
    assert (m.stage2.cont.supervise, m.stage2.cont.window, m.stage2.cont.supervise_question) == (
        "both", "turn_prefix", False)
    with pytest.raises(s.ConfigError, match="spelled with window 'turn_prefix'"):
        L.load_method("kvlingo", {"stage2.cont.window": "span"}, root=cfg_root)
    with pytest.raises(s.ConfigError, match="supervise_question needs a native instruction"):
        L.load_method("kvlingo", {"stage2.cont.supervise_question": True, "stage2.data.mapped": "context+instruction"},
                      root=cfg_root)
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
    think, off = reg.evals["quality@on"], reg.evals["quality@off"]
    assert think.prompt.answer_pattern is not None and think.prompt.boxed_fallback and off.prompt.answer_pattern is None
    proto = think.protocol()
    assert proto["prompt"]["question"] == "Question: {question}" and proto["sampling"] == "think"
    assert "order" not in proto and think.order == "round_robin"                    # DECISIONS #43: fill order only
    text = (cfg_root / "evals/long.toml").read_text()
    write(cfg_root, "evals/long.toml", text.replace('sampling = "none"\nscorer = "none"',
                                                    'sampling = "think"\nscorer = "none"'))
    with pytest.raises(s.ConfigError, match="no budgets or sampling"):
        L.load_evals(root=cfg_root)


def test_job_evals_and_clip(cfg_root: Path) -> None:
    """ext A1 #16: a job names datasets, pinned evals and suites (expanded in order, no duplicates) under its thinking
    modes; the answered-item count (D29) is the job's n (per eval id or dataset), else n_all, else full_n."""
    reg = L.load_evals(root=cfg_root)

    def job(evals: tuple[str, ...], think: tuple[str, ...] = ("off",), **kw: object) -> s.JobConfig:
        return s.JobConfig(pair="tiny-a__tiny-b", maps=(), controls=(), evals=evals, think=think,  # type: ignore[arg-type]
                           arms=("native:source",), **kw)   # type: ignore[arg-type]

    j = job(("hellaswag", "core", "quality"), n={"hellaswag": 900, "quality@on": 300}, n_all=200)
    assert j.eval_ids(reg) == ("hellaswag@off", "quality@off", "quality@on")
    assert j.n_for(reg.evals["hellaswag@off"], 500) == 900 and j.n_for(reg.evals["quality@on"], 500) == 300
    assert j.n_for(reg.evals["quality@off"], 500) == 200 and job(("quality",)).n_for(reg.evals["quality@off"], 500) == 500
    assert job(("quality",), ("on", "off")).eval_ids(reg) == ("quality@on", "quality@off")
    assert job(("quality@on", "deveval"), ("off",), n={"quality": 7}).n_for(reg.evals["quality@on"], 500) == 7
    with pytest.raises(s.ConfigError, match="unknown evals / datasets / suites"):
        job(("nope",)).eval_ids(reg)
    with pytest.raises(s.ConfigError, match="trace protocol is never selected"):
        job(("deveval@traces",)).eval_ids(reg)
    with pytest.raises(s.ConfigError, match="selects none"):
        job(("hellaswag",), ("on",)).eval_ids(reg)
    write(cfg_root, "evals/clash.toml", '[suites]\nhellaswag = ["quality"]\n')
    with pytest.raises(s.ConfigError, match="names a dataset"):
        L.load_evals(root=cfg_root)


def test_globals(cfg_root: Path) -> None:
    """SPEC section 2: one GlobalsConfig per root; keys read named sections; a bench without limits adds nothing."""
    g = L.load_globals(root=cfg_root)
    assert g is L.load_globals(root=cfg_root) and g.runner.heartbeat_s < g.runner.stale_after_s
    assert g.sampling.sampler == "continuous-v1"                    # the profiles are per model (ModelSpec.sampling)
    with pytest.raises(s.ConfigError, match="generating model"):
        g.part("sampling")
    assert set(g.part("fit", "benches.math500", "benches.hellaswag")) == {"fit", "benches.math500"}
    assert g.bench("hellaswag") == {} and g.scorer("bcb")["chunk"] == 240 and g.bench("math500")["n"] == 500
    assert g.bench("qmsum") == {} and g.runner.eval_window is None   # no eval-set length rule; pair-dependent windows
    with pytest.raises(s.ConfigError, match="unknown section"):
        g.part("fitt")
    write(cfg_root, "globals.toml", (cfg_root / "globals.toml").read_text().replace("stale_after_s = 300",
                                                                                    "stale_after_s = 10"))
    assert L.load_globals(root=cfg_root) is g                                    # loaded once per root
    L._globals_at.cache_clear()
    with pytest.raises(s.ConfigError, match="heartbeat_s < stale_after_s"):
        L.load_globals(root=cfg_root)


def test_task_templates(cfg_root: Path) -> None:
    """SPEC section 2: one template per method + the per-bench table; recipes expand {preset, tasks}."""
    m = L.load_method("kvlingo-task", task="qmsum", root=cfg_root)
    d, docs = m.stage2.data, m.stage1.docs
    assert isinstance(d, s.TraceData) and (d.task, d.traces_eval, d.n_train, d.trace_tokens) == ("qmsum", "qmsum@traces",
                                                                                                 1280, 512)
    assert (docs.source, docs.name, docs.n_train, docs.families) == ("task", "qmsum", 178, {}) and m.stage2.cont.length == 512
    assert m.stage2.adapter == L.load_method("kvlingo", root=cfg_root).stage2.adapter       # the rest is inherited
    with pytest.raises(s.ConfigError, match="is a task template"):
        L.load_method("kvlingo-task", root=cfg_root)
    with pytest.raises(s.ConfigError, match="is not a task template"):
        L.load_method("kvlingo", task="qmsum", root=cfg_root)
    with pytest.raises(s.ConfigError, match="unknown task 'nope'"):
        L.load_method("kvlingo-task", task="nope", root=cfg_root)
    text = (cfg_root / "recipes.toml").read_text()
    entry = '[maps."task_{task}"]\npreset = "kvlingo-task"\ntasks = ["deveval", "qmsum"]\nevals = "selection"\n'
    write(cfg_root, "recipes.toml", text.replace("[maps.nu16]", entry + "[maps.nu16]"))
    pair = _tiny_pair(cfg_root, maps=("task_qmsum", "task_deveval", "sup1k"))
    assert pair.maps["task_qmsum"].task == "qmsum" and pair.maps["task_qmsum"].method == m
    assert pair.maps["task_deveval"].method.stage2.data.n_train == 454 and pair.maps["sup1k"].task is None
    _round_trip(pair)
    write(cfg_root, "recipes.toml", text.replace("[maps.nu16]", entry.replace('"task_{task}"', "tasks")
                                                 + "[maps.nu16]"))
    with pytest.raises(s.ConfigError, match="several tasks"):
        L.load_recipes(root=cfg_root)


def test_extends_list_and_kindless_base(cfg_root: Path) -> None:
    """``extends`` takes a list; a base table without ``kind`` merges under a child that sets one."""
    write(cfg_root, "methods/_docs.toml", '[stage1.docs]\nn_train = 7\nfamilies = { web = 7 }\n')
    write(cfg_root, "methods/combo.toml", 'extends = ["ridge", "_docs"]\n')
    assert L.load_method("combo", root=cfg_root).stage1.docs.n_train == 7
    assert L.merge_tables({"t": {"a": 1}}, {"t": {"kind": "x", "b": 2}})["t"] == {"a": 1, "kind": "x", "b": 2}


def test_speed_over_unions_allow_slow() -> None:
    pipe = s.SpeedConfig(allow_slow=("eager decode", "kernel *"), cuda_graphs=False)
    pair = s.SpeedConfig(allow_slow=("kernel torch grouped_mm experts", "eager decode"), prefill_chunk=4096)
    got = pipe.over(pair)
    assert got.allow_slow == ("eager decode", "kernel *", "kernel torch grouped_mm experts")
    assert got.cuda_graphs is False and got.prefill_chunk == 4096
    assert s.SpeedConfig().over(pair).allow_slow == pair.allow_slow and pipe.over(s.SpeedConfig()) == pipe
