"""kvt.config.keys: canonical JSON, key stability (non-hashed fields never move a key; additive variants never re-key),
never-hashed field guard, teacher keys by loss rows, step digests / ids."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest

from kvt.config import keys as K
from kvt.config import load as L
from kvt.config import schema as s
from kvt.evals.base import ArmId
from kvt.stats.base import FeatureGroup

PINNED_RUN_KEY = "cc63daaffbfd8197"

HF = s.BackendId(kind="hf")
SS = {"source": "gqa-kv-v1", "receiver": "gqa-kv-v1"}
SI = {"answers": "a" * 16, "prompts": "p" * 16}


def test_canonical_json() -> None:
    assert K.canonical_json({"b": (1, 2), "a": s.FrozenMap({"y": None, "x": "é"})}) == \
        '{"a":{"x":"é","y":null},"b":[1,2]}'
    assert K.canonical_json(s.Sampling(temperature=1, top_p=1, top_k=1, min_p=0, presence_penalty=0)) == \
        '{"temperature":1.0,"top_k":1,"top_p":1.0}'           # int -> float; no-op (KEY_NEUTRAL) fields left out
    assert K.canonical_json(s.Sampling(temperature=1, top_p=1, top_k=1, min_p=0.05, presence_penalty=1.5)) == \
        '{"min_p":0.05,"presence_penalty":1.5,"temperature":1.0,"top_k":1,"top_p":1.0}'
    with pytest.raises(TypeError):
        K.canonical_json({"a": {1, 2}})                                               # sets have no order
    with pytest.raises(ValueError):
        K.canonical_json({"a": math.nan})
    with pytest.raises(TypeError):
        K.canonical_json({1: "a"})
    # pinned: any change to the serialisation forks every key
    assert K.h16({"b": [1, 2], "a": 1.0}) == "51a8c02417d90a49"  # = sha256 of {"a":1.0,"b":[1,2]}


def test_float_spelling_hashes_alike(cfg_root: Path) -> None:
    a = L.load_method("kvlingo", {"stage2.optim.grad_clip": 1}, root=cfg_root)
    b = L.load_method("kvlingo", {"stage2.optim.grad_clip": 1.0}, root=cfg_root)
    assert K.h16(a) == K.h16(b)


def _models(cfg_root: Path) -> tuple[s.ModelSpec, s.ModelSpec]:
    return L.load_model("tiny-a", root=cfg_root), L.load_model("tiny-b", root=cfg_root)


def test_run_key_stability(cfg_root: Path) -> None:
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    m = L.load_method("kvlingo", root=cfg_root)
    key = K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="d" * 16, stage2_inputs=SI, slot_schemes=SS)
    assert key == PINNED_RUN_KEY   # pinned: identity(), the payload layout or the schema changed
    # non-identity ModelSpec fields (weight size, cache dir, chunking, name, ...) never move the key
    for change in ({"weight_gb": 4.0}, {"prefill_chunk": 2048}, {"hf_cache": "disk"}, {"context_max": 8192},
                   {"geometry": {"layers": 1}}, {"name": "renamed"}, {"skip_modules": ("vision",)},
                   {"thinking": "never"}):
        moved = dataclasses.replace(rcv, **change)
        assert K.run_key(rules=g, method=m, source=src, receiver=moved, docs_sha="d" * 16, stage2_inputs=SI, slot_schemes=SS) == key
    # identity fields, the method, docs and stage-2 inputs do
    other = dataclasses.replace(rcv, revision="0" * 40)
    assert K.run_key(rules=g, method=m, source=src, receiver=other, docs_sha="d" * 16, stage2_inputs=SI, slot_schemes=SS) != key
    m16 = L.load_method("kvlingo", {"stage1.nu": 16}, root=cfg_root)
    assert K.run_key(rules=g, method=m16, source=src, receiver=rcv, docs_sha="d" * 16, stage2_inputs=SI, slot_schemes=SS) != key
    assert K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="e" * 16, stage2_inputs=SI, slot_schemes=SS) != key
    assert K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="d" * 16, stage2_inputs={**SI, "answers": "b" * 16}, slot_schemes=SS) != key
    with pytest.raises(K.KeyPayloadError):
        K.run_key(rules=g, method=L.load_method("ridge", root=cfg_root), source=src, receiver=rcv, docs_sha="d",
                  stage2_inputs=SI, slot_schemes=SS)
    with pytest.raises(K.KeyPayloadError, match="stage2_inputs is set iff"):
        K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="d", stage2_inputs=None, slot_schemes=SS)
    with pytest.raises(K.KeyPayloadError, match="slot_schemes"):
        K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="d", stage2_inputs=SI, slot_schemes={"source": "x"})
    other_scheme = {**SS, "receiver": "gqa-kv-v2"}
    assert K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="d" * 16, stage2_inputs=SI,
                     slot_schemes=other_scheme) != key


def test_train_identity_only_in_training_keys(cfg_root: Path) -> None:
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    bf = dataclasses.replace(rcv, weights="fp8_native", fp8_bwd_dtype="bf16")
    f32 = dataclasses.replace(bf, fp8_bwd_dtype="fp32")
    assert bf.identity() == f32.identity()
    m = L.load_method("kvlingo", root=cfg_root)
    keys = {K.run_key(rules=g, method=m, source=src, receiver=r, docs_sha="d", stage2_inputs=SI, slot_schemes=SS)
            for r in (bf, f32)}
    assert len(keys) == 2


def test_pair_speed_never_reaches_run_key(cfg_root: Path) -> None:
    pair = L.load_pair("tiny-a__tiny-b", maps=("sup1k",), root=cfg_root)
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    (cfg_root / "pairs/tiny-a__tiny-b.toml").write_text(
        text.replace("teacher_memo_gb = 420", "teacher_memo_gb = 8\nring_slots = 2"))
    moved = L.load_pair("tiny-a__tiny-b", maps=("sup1k",), root=cfg_root)
    assert moved.speed != pair.speed
    assert K.h16(moved.maps["sup1k"].method) == K.h16(pair.maps["sup1k"].method)


def test_additive_variants_never_rekey(cfg_root: Path) -> None:
    """DECISIONS #18: the canonical JSON of a recipe names only its own variant's fields (no filler), so adding a
    union arm or a loss term kind elsewhere cannot move it; an absent loss term is off."""
    m = L.load_method("kvlingo", root=cfg_root)
    plain = K.plain(m)
    assert plain["stage2"]["adapter"] == {"kind": "lowrank", "rank": 16, "init_std": 0.02, "alpha": None,
                                          "train_means": False}
    assert set(plain["stage2"]["loss"]["terms"]) == {"kl"} and plain["stage2"]["stop"] == {
        "kind": "early_stop", "patience": 4, "min_delta": 0.0}
    on = L.load_method("kvlingo", {"stage2.loss.terms.hidden": {"kind": "hidden", "weight": 0.5, "layer_every": 2}},
                       root=cfg_root)
    assert K.h16(on) != K.h16(m) and K.h16(L.load_method("kvlingo", root=cfg_root)) == K.h16(m)


def test_model_identity_includes_adapter(cfg_root: Path) -> None:
    """ext A1 #10: the adapter and its options are identity (they decide what the slots hold)."""
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    m = L.load_method("kvlingo", root=cfg_root)
    key = K.run_key(rules=g, method=m, source=src, receiver=rcv, docs_sha="d", stage2_inputs=SI, slot_schemes=SS)
    for change in ({"adapter": "mla_dsa"}, {"adapter_options": {"dense": True}}):
        moved = dataclasses.replace(rcv, **change)
        assert K.run_key(rules=g, method=m, source=src, receiver=moved, docs_sha="d", stage2_inputs=SI,
                         slot_schemes=SS) != key


def test_result_key_stability(cfg_root: Path) -> None:
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    think = L.load_evals(root=cfg_root).evals["quality@on"]
    arm = ArmId(kind="mapped", label="map:sup1k", model="tiny-b", backend=HF, source="tiny-a",
                pair="tiny-a__tiny-b", map_digest="50ee6faa75361234", map_dtype="bf16", map_run_key="r" * 16)
    models = {"tiny-a": src, "tiny-b": rcv}
    fields = K.arm_fields(arm, models)
    sp = rcv.sampling   # the decoding model's profiles
    key = K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=fields, sampling=sp)
    for change in ({"n": 200}, {"scorer": "x"}, {"input": "long", "output": "long", "label": "l"}, {"chance": 0.5}, {"order": "bench"}):
        assert K.result_key(rules=g, spec=dataclasses.replace(think, **change), bench_version="v1", items="eval",
                            arm=fields, sampling=sp) == key
    for change in ({"budget_retry": 16384}, {"split": "full", "input": "short"}, {"sampling": "nothink"}, {"map_dtype": "fp32"}):
        if "map_dtype" in change:   # map_dtype enters through the arm
            moved = K.arm_fields(dataclasses.replace(arm, map_dtype="fp32"), models)
            assert K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=moved, sampling=sp) != key
        else:
            assert K.result_key(rules=g, spec=dataclasses.replace(think, **change), bench_version="v1", items="eval",
                                arm=fields, sampling=sp) != key
    # the decoding model's profile of the eval's mode is keyed, the other mode's too (one hashed section)
    for prof in (dataclasses.replace(sp, think=dataclasses.replace(sp.think, presence_penalty=1.5)),
                 dataclasses.replace(sp, think=dataclasses.replace(sp.think, min_p=0.01)),
                 dataclasses.replace(sp, nothink=dataclasses.replace(sp.nothink, temperature=1.0))):
        assert K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=fields, sampling=prof) != key
    # labels / pair names / artifact dir keys are display / path only; the prompt kind (native vs qonly) is keyed
    relabelled = dataclasses.replace(arm, label="map:renamed", pair="other__pair", map_run_key="rc-f6d4a0544319")
    assert K.arm_fields(relabelled, models) == fields
    with pytest.raises(ValueError):                    # a mapped arm must locate its map
        dataclasses.replace(arm, map_run_key=None)
    ctrl = ArmId(kind="control", label="control:ft", model="tiny-a", backend=HF, pair="tiny-a__tiny-b",
                 ckpt_digest="c" * 16, control_key="k" * 16)
    assert K.arm_fields(ctrl, models) == K.arm_fields(dataclasses.replace(ctrl, control_key="j" * 16), models)
    with pytest.raises(ValueError):
        dataclasses.replace(ctrl, control_key=None)
    native = ArmId(kind="native", label="native:receiver", model="tiny-b", backend=HF)
    qonly = dataclasses.replace(native, kind="qonly", label="qonly:receiver")
    assert K.arm_fields(native, models) != K.arm_fields(qonly, models)
    with pytest.raises(K.KeyPayloadError, match="task splits"):
        K.result_key(rules=g, spec=think, bench_version="v1", items="task_train", arm=fields, sampling=sp)


def test_answers_key(cfg_root: Path) -> None:
    g = L.load_globals(root=cfg_root)
    _, rcv = _models(cfg_root)
    kw = dict(receiver=rcv, prompt_sha="a1b2", cap=1024, thinking_rule="toggle",
              seed_rule={"fn": "item_seed", "seed": 0, "item_id": "str(seed_index)", "salt": ""},
              index_rule="prompt_order", backend=HF.identity())
    key = K.answers_key(rules=g, stop_ids=(151643, 151645), **kw)
    assert K.answers_key(rules=g, stop_ids=(151645, 151643), **kw) == key                       # a set
    assert K.answers_key(rules=g, stop_ids=(151643, 151645), **{**kw, "cap": 4096}) != key
    # the index rule decides every row's sample stream (hidden_constants I3); the prompt set's NAME is not hashed
    assert K.answers_key(rules=g, stop_ids=(151643, 151645), **{**kw, "index_rule": "legacy_fit_order(n_train=1280,"
                                                                           "n_heldout=100)"}) != key
    assert K.answers_key(rules=g, stop_ids=(151643, 151645), **{**kw, "prompt_sha": "a1b3"}) != key
    pen = dataclasses.replace(rcv.sampling, think=dataclasses.replace(rcv.sampling.think, presence_penalty=1.5))
    assert K.answers_key(rules=g, stop_ids=(151643, 151645), **{**kw, "receiver": dataclasses.replace(
        rcv, sampling=pen)}) != key                                                 # the receiver's profiles
    assert K.answers_key(rules=g, stop_ids=(151643, 151645), **{**kw, "receiver": dataclasses.replace(
        rcv, label="x", weight_gb=2.0)}) == key
    with pytest.raises(K.KeyPayloadError, match="never be hashed"):
        K.answers_key(rules=g, stop_ids=(1,), **{**kw, "backend": {"kind": "hf", "gpu": "NVIDIA H200"}})
    with pytest.raises(K.KeyPayloadError, match="thinking_rule"):
        K.answers_key(rules=g, stop_ids=(1,), **{**kw, "thinking_rule": "sometimes"})


def test_stats_control_teacher_keys(cfg_root: Path) -> None:
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    groups = (FeatureGroup("k", ("k",), (0, 1), (1024,)), FeatureGroup("v", ("v",), (0, 1), (1024,)))
    kw = dict(source=src, receiver=rcv, docs_sha="d", stride=16, context_len=32768, groups=groups, target_cov=False,
              scheme="stream-bf16round-fp64-v1", slot_schemes=SS, rules=g)
    sk = K.stats_key(**kw)
    assert len(sk) == 16 and int(sk, 16) >= 0
    # ext A1 #11: what the moments are a function of (docs sha, stride, length), not the selection spelling
    for change in ({"target_cov": True}, {"docs_sha": "e"}, {"stride": 8}, {"context_len": 31488},
                   {"slot_schemes": {**SS, "source": "x"}}):
        assert K.stats_key(**{**kw, **change}) != sk
    ctrl = L.load_pair("tiny-a__tiny-b", controls=("lora",), root=cfg_root).controls["lora"].control
    ck = K.control_key(rules=g, control=ctrl, model=src, receiver=rcv, data_key="g" * 16)
    assert ck != K.control_key(rules=g, control=dataclasses.replace(ctrl, rank=4), model=src, receiver=rcv, data_key="g" * 16)
    tk = dict(receiver=rcv, example_id="x", prefix=(1, 2, 3), cont=(4, 5))
    # one entry per (receiver, example, tokens); the prefix / continuation split is part of the tokens
    assert K.teacher_key(**tk) != K.teacher_key(**{**tk, "prefix": (1, 2), "cont": (3, 4, 5)})
    assert K.teacher_key(**tk) != K.teacher_key(**{**tk, "example_id": "y"})


def test_step_and_job_keys() -> None:
    a = K.step_key("eval", "r" * 16, {"n": 100, "phase": "screen", "shard": None})
    assert a != K.step_key("eval", "r" * 16, {"n": 500, "phase": "full", "shard": None}) and len(a) == 16
    assert a != K.step_key("eval", "r" * 16, {"n": 100, "phase": "screen", "shard": [0, 2]})   # shard steps (critic2 #6)
    assert K.step_key("weights", "m", {}) != K.step_key("stats", "m", {})
    assert K.step_id("eval", "qwen3-1.7b__qwen3-8b", "map:sup1k", "quality@off", "screen") == \
        "eval/qwen3-1.7b__qwen3-8b/map:sup1k/quality@off/screen"
    with pytest.raises(K.KeyPayloadError, match="bad step id segment"):
        K.step_id("fit", "a/b")
    assert K.step_key("fit", "k", {}) != K.step_key("stats", "k", {})
    with pytest.raises(K.KeyPayloadError, match="extent must have exactly"):
        K.step_key("eval", "r", {"n": 100, "phase": "screen", "shard": None, "batch": 8})
    with pytest.raises(K.KeyPayloadError, match="unknown step kind"):
        K.step_key("train", "r", {})
    assert K.job_key("stage2", "run", {"base": "b"}) != K.job_key("stage2", "run", {"base": "c"})
    with pytest.raises(K.KeyPayloadError, match="never be hashed"):
        K.job_key("moments", "s", {"gpu": "H200"})
    with pytest.raises(K.KeyPayloadError, match="unknown job kind"):
        K.job_key("select_k", "s", {})                        # select_k / NRMSE states live in one stage1 unit
    assert K.job_key("stage1", "run", {}) != K.job_key("stage2", "run", {})
    assert K.score_name("deveval", "v2-clean") == "deveval@v2-clean"
    with pytest.raises(K.KeyPayloadError):
        K.score_name("a@b", "v1")


def test_keys_hash_only_the_globals_they_read(cfg_root: Path) -> None:
    """SPEC section 2: a globals section re-keys exactly the artifacts that read it."""
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    reg = L.load_evals(root=cfg_root)
    m, ridge = L.load_method("kvlingo", root=cfg_root), L.load_method("ridge", root=cfg_root)
    assert K.run_globals(m) == ("docs", "fit", "stage2") and K.run_globals(ridge) == ("docs", "fit")
    assert K.result_globals(reg.evals["quality@off"]) == ("items", "evals", "benches.quality_d50q10")
    prof = dataclasses.replace(rcv.sampling, think=s.Sampling(temperature=1.0, top_p=1.0, top_k=1, min_p=0.0,
                                                              presence_penalty=0.0))
    fit = dataclasses.replace(g, fit=dataclasses.replace(g.fit, solve_dtype="float64"))
    runner = dataclasses.replace(g, runner=dataclasses.replace(g.runner, screen_n=7))
    arm = K.arm_fields(ArmId(kind="native", label="native:receiver", model="tiny-b", backend=HF),
                       {"tiny-a": src, "tiny-b": rcv})

    def rk(rules: s.GlobalsConfig, method: s.MethodConfig = m) -> str:
        return K.run_key(method=method, source=src, receiver=rcv, docs_sha="d", rules=rules, slot_schemes=SS,
                         stage2_inputs=None if method.stage2 is None else SI)

    def res(rules: s.GlobalsConfig, eid: str, sampling: s.SamplingProfiles = rcv.sampling) -> str:
        return K.result_key(spec=reg.evals[eid], bench_version="v1", items="eval", arm=arm, sampling=sampling,
                            rules=rules)

    assert rk(g) != rk(fit) and rk(runner) == rk(g)
    assert res(g, "quality@on", prof) != res(g, "quality@on")               # a generating eval reads sampling
    assert res(g, "quality@off", prof) == res(g, "quality@off") == res(fit, "quality@off") == res(runner, "quality@off")
    bench = dataclasses.replace(g, benches={**g.benches, "quality_d50q10": {"max_article_chars": 1}})
    assert res(bench, "quality@off") != res(g, "quality@off") and res(bench, "hellaswag@off") == res(g, "hellaswag@off")


# Keys computed on lily f0d2aa43, BEFORE sampling moved from globals [sampling] into ModelSpec.sampling (2026-10-22):
# answers_key with fixed arguments and result keys of native (hf), mapped, control and traces arms (the full snapshot
# over every pair x eval x arm and every pipeline DAG was compared too: 0 changed).
# fair-evals (2026-10-22): ZebraLogic (every grid size, bench v2) and QMSum (no length rule, bench v2) changed item sets,
# so their keys changed by design; every other pinned key is unchanged.
# re-key: filter_tokenizer removed (lily-merge 2026-10-23, decision 5): GlobalsConfig.items lost its tokenizer field, so
# every RESULT key (result_globals hashes the items section) changed by design; answers keys are unchanged.
# re-key: DevEval loader v2 (lily-merge track C, decision 5: eval-deveval-v2, no 28k Qwen3 rule): the deveval keys below.
# re-key: GLM-5.3 card sampling + effort Max (2026-10-26; no GLM results existed): its pins (a786368fb2bddd40 answers,
# a84daafe694ba158 zebralogic@on) left PINNED_*, NEW_GLM5 checks the profile instead.
PINNED_ANSWERS = {
    "glm4.7-flash": "4e414a17f144126d",
    "ministral-3b": "06a17b7f3866164e", "mistral-128b": "e928e1d495207c87",
    "qwen3-0.6b": "e03dbb7c3b803ccb", "qwen3-1.7b": "39168c73aec53bbb", "qwen3-14b": "0938a5ec6623d924",
    "qwen3-32b": "282435868b5f3c96", "qwen3-4b": "ccffcd2a4b21676a", "qwen3-8b": "1b3f9273d26e8ac4"}
OLD_QWEN35_ANSWERS = {"qwen3.5-0.8b": "2c31aa29f36b05b6", "qwen3.5-4b": "291d4e53c35f7637"}   # Qwen3 profile
NEW_QWEN35 = {"qwen3.5-2b", "qwen3.5-9b", "qwen3.5-27b"}   # the 2B ladder (2026-10-22): card profiles from the start
NEW_QWEN38 = {"qwen3.8-27b"}   # 2026-10-22: its card's thinking profile has presence_penalty 0.0
NEW_GLM5 = {"glm5.3"}   # 2026-10-26: its card profile (generation_config.json: T 1.0, top_p .95, no top_k)
NEW_GEMMA4 = {"gemma-4-e2b", "gemma-4-31b", "gemma-4-e4b"}   # 2026-10-22: the Gemma 4 card profile (T 1.0, top_p .95, top_k 64)
NEW_HY = {"hy3": (0.9, 1.0, 120832), "hy-1.8b": (0.7, 0.8, 20)}   # card profiles (Hy3: no top_k cut = the vocab)
PINNED_RESULTS = {   # (model, eval) -> native hf result key on the eval items
    ("qwen3-1.7b", "zebralogic@on"): "8d65e8c96a32a3c4", ("qwen3-1.7b", "math500@on"): "b92bbde64f97aed2",
    ("qwen3-1.7b", "deveval@on"): "437e80be68af214d", ("qwen3-1.7b", "quality@off"): "51e2ab2ba2e4052d",
    ("qwen3-4b", "zebralogic@on"): "db8cad1f3f6faf43", ("qwen3-4b", "math500@off"): "7848e05d8850a1bc",
    ("qwen3-4b", "deveval@off"): "9a1367419d40f344", ("qwen3-4b", "qmsum@on"): "2004f56238c79080",
    ("qwen3-8b", "zebralogic@off"): "e64a9b8a81460a2a", ("qwen3-8b", "bcb@on"): "f00c1ca426055e70",
    ("qwen3-14b", "math500@on"): "52bc84a26ac706f9", ("qwen3-32b", "zebralogic@on"): "0f238db95ead8ef9",
    ("qwen3-0.6b", "hellaswag@off"): "904f51022e52bf04", ("glm4.7-flash", "deveval@on"): "aaa61b3225054ae5",
    ("ministral-3b", "math500@off"): "ed493e1dbbd8e0c7",
    ("mistral-128b", "zebralogic@off"): "ceeece15e3776a0f"}
PINNED_ARMS = {   # (source, receiver, eval, items, arm kind) -> result key (mapped: receiver decodes; control: source)
    # mapped: re-keyed by D27 (the native chat head, arm_fields native_head: true; pre-D27 e8fac483 / 1651e925)
    ("qwen3-1.7b", "qwen3-8b", "zebralogic@on", "eval", "mapped"): "4c6e0ed2b2f00889",
    ("qwen3-1.7b", "qwen3-8b", "zebralogic@on", "eval", "control"): "357fb37c9a494e04",
    ("qwen3-1.7b", "qwen3-8b", "math500@traces", "task_train", "native"): "bd4a87bb0a347774",
    ("ministral-3b", "mistral-128b", "zebralogic@off", "eval", "mapped"): "8583fd11c20b3626"}


def test_model_sampling_keeps_existing_keys() -> None:
    """Every model but Qwen3.5 carries exactly the old global profile (presence_penalty / min_p 0, left out of the
    canonical JSON), so its answer-set and result keys are unchanged; Qwen3.5's card profiles re-key its sets."""
    from kvt.evals.benches import bench as get_bench

    models, g, reg = L.load_models(), L.load_globals(), L.load_evals()
    assert set(models) == (set(PINNED_ANSWERS) | set(OLD_QWEN35_ANSWERS) | NEW_QWEN35 | NEW_QWEN38 | NEW_GEMMA4
                           | NEW_GLM5 | set(NEW_HY))
    for name, m in models.items():
        key = K.answers_key(receiver=m, prompt_sha="0123456789abcdef", cap=8192, thinking_rule=m.thinking,
                            stop_ids=(1, 2), seed_rule={"fn": "item_seed"}, index_rule="prompt_order",
                            backend=HF.identity(), rules=g)
        if name in OLD_QWEN35_ANSWERS:
            assert key != OLD_QWEN35_ANSWERS[name] and m.sampling.think.presence_penalty == 1.5, name
        elif name in NEW_QWEN35:
            assert m.sampling.think.presence_penalty == 1.5, name
        elif name in NEW_QWEN38:
            assert m.sampling.think.presence_penalty == 0.0 and m.sampling.nothink.presence_penalty == 1.5, name
        elif name in NEW_GLM5:
            assert m.sampling.think == m.sampling.nothink and (m.sampling.think.temperature, m.sampling.think.top_p,
                                                               m.sampling.think.top_k) == (1.0, 0.95, 154880), name
        elif name in NEW_GEMMA4:
            assert m.sampling.think == m.sampling.nothink and m.sampling.think.top_k == 64, name
        elif name in NEW_HY:
            assert m.sampling.think == m.sampling.nothink and (m.sampling.think.temperature, m.sampling.think.top_p,
                                                               m.sampling.think.top_k) == NEW_HY[name], name
        else:
            assert key == PINNED_ANSWERS[name], name

    def rkey(eid: str, items: str, arm: ArmId) -> str:
        spec = reg.evals[eid]
        return K.result_key(spec=spec, bench_version=get_bench(spec.bench).version,
                            items=items,  # type: ignore[arg-type]
                            arm=K.arm_fields(arm, models), sampling=models[arm.model].sampling, rules=g)

    for (name, eid), want in PINNED_RESULTS.items():
        assert rkey(eid, "eval", ArmId(kind="native", label="native:x", model=name, backend=HF)) == want, (name, eid)
    for (src, rcv, eid, items, kind), want in PINNED_ARMS.items():
        pair = f"{src}__{rcv}"
        arm = {"mapped": ArmId(kind="mapped", label="map:x", model=rcv, backend=HF, source=src, pair=pair,
                               map_digest="d" * 16, map_dtype="bf16", map_run_key="r" * 16),
               "control": ArmId(kind="control", label="control:x", model=src, backend=HF, pair=pair,
                                ckpt_digest="c" * 16, control_key="k" * 16),
               "native": ArmId(kind="native", label="native:receiver", model=rcv, backend=HF)}[kind]
        assert rkey(eid, items, arm) == want, (src, rcv, eid, items, kind)


PINNED_MAPPED_RESULT_KEY = "76f60b94060ffc49"   # D27 (native_head: true); before it "15628dd2f3ea1fce" (lily-merge,
#                                                filter_tokenizer removal) and "aaba1017a8e8a682" (branch gemma4)


def test_mapped_arm_keys_the_native_head(cfg_root: Path) -> None:
    """Every mapped arm follows the mapping protocol D27: ``arm_fields`` = the map, both identities, map_dtype and
    ``native_head: true`` (so no pre-D27 all-mapped result is ever read as a D27 one); the key is pinned."""
    g = L.load_globals(root=cfg_root)
    src, rcv = _models(cfg_root)
    think = L.load_evals(root=cfg_root).evals["quality@on"]
    models = {"tiny-a": src, "tiny-b": rcv}
    arm = ArmId(kind="mapped", label="map:sup1k", model="tiny-b", backend=HF, source="tiny-a",
                pair="tiny-a__tiny-b", map_digest="50ee6faa75361234", map_dtype="bf16", map_run_key="r" * 16)
    fields = K.arm_fields(arm, models)
    assert set(fields) == {"kind", "map", "source", "receiver", "map_dtype", "native_head"}
    assert fields["native_head"] is True
    key = K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=fields, sampling=rcv.sampling)
    assert key == PINNED_MAPPED_RESULT_KEY
    pre = {k: v for k, v in fields.items() if k != "native_head"}
    assert K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=pre, sampling=rcv.sampling) != key
