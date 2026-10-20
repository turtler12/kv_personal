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
    assert K.canonical_json(s.Sampling(temperature=1, top_p=1, top_k=1)) == \
        '{"temperature":1.0,"top_k":1,"top_p":1.0}'                                   # int -> float in configs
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
    # non-identity ModelSpec fields (GPU count, cache dir, chunking, name, ...) never move the key
    for change in ({"gpus": 4}, {"prefill_chunk": 2048}, {"hf_cache": "disk"}, {"context_max": 8192},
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


def test_pair_speed_and_layout_never_reach_run_key(cfg_root: Path) -> None:
    pair = L.load_pair("tiny-a__tiny-b", root=cfg_root)
    text = (cfg_root / "pairs/tiny-a__tiny-b.toml").read_text()
    (cfg_root / "pairs/tiny-a__tiny-b.toml").write_text(
        text.replace("teacher_memo_gb = 420", "teacher_memo_gb = 8\ntrain_batch = 2")
        .replace("[backends]", "[layout]\nfit = { gpus = 3, source = [0], receiver = [0, 1, 2], first_share = 0.6 }\n"
                 "eval = { gpus = 1, source = [0], receiver = [0], first_share = 1.0 }\n[backends]"))
    moved = L.load_pair("tiny-a__tiny-b", root=cfg_root)
    assert moved.speed != pair.speed and moved.layout != pair.layout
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
    think = L.load_evals(root=cfg_root).evals["quality_think"]
    arm = ArmId(kind="mapped", label="map:sup1k", model="tiny-b", backend=HF, source="tiny-a",
                pair="tiny-a__tiny-b", map_digest="50ee6faa75361234", map_dtype="bf16", map_run_key="r" * 16)
    models = {"tiny-a": src, "tiny-b": rcv}
    fields = K.arm_fields(arm, models)
    key = K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=fields)
    for change in ({"n": 200}, {"scorer": "x"}, {"group": "g", "label": "l"}, {"chance": 0.5}, {"order": "bench"}):
        assert K.result_key(rules=g, spec=dataclasses.replace(think, **change), bench_version="v1", items="eval",
                            arm=fields) == key
    for change in ({"budget_retry": 16384}, {"split": "full"}, {"sampling": "nothink"}, {"map_dtype": "fp32"}):
        if "map_dtype" in change:   # map_dtype enters through the arm
            moved = K.arm_fields(dataclasses.replace(arm, map_dtype="fp32"), models)
            assert K.result_key(rules=g, spec=think, bench_version="v1", items="eval", arm=moved) != key
        else:
            assert K.result_key(rules=g, spec=dataclasses.replace(think, **change), bench_version="v1", items="eval",
                                arm=fields) != key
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
        K.result_key(rules=g, spec=think, bench_version="v1", items="task_train", arm=fields)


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
    ctrl = L.load_pair("tiny-a__tiny-b", root=cfg_root).controls["ft_gold"].control
    ck = K.control_key(rules=g, control=ctrl, model=src, receiver=rcv, data_key="g" * 16)
    assert ck != K.control_key(rules=g, control=dataclasses.replace(ctrl, epochs=3), model=src, receiver=rcv, data_key="g" * 16)
    both = (True,) * 8
    tk = dict(receiver=rcv, example_id="x", tokens_sha="t", loss_rows=both)
    assert K.teacher_key(teacher_topk=None, **tk) != K.teacher_key(teacher_topk=64, **tk)
    # ext A1 #5: an `answer` run never reads the stored teacher of a `both` run over the same tokens
    answer = (False,) * 3 + (True,) * 5
    assert K.teacher_key(teacher_topk=None, **tk) != K.teacher_key(teacher_topk=None, **{**tk, "loss_rows": answer})
    with pytest.raises(K.KeyPayloadError, match="bool mask"):
        K.teacher_key(teacher_topk=None, **{**tk, "loss_rows": (0, 8)})


def test_step_and_job_keys() -> None:
    a = K.step_key("eval", "r" * 16, {"n": 100, "phase": "screen", "shard": None})
    assert a != K.step_key("eval", "r" * 16, {"n": 500, "phase": "full", "shard": None}) and len(a) == 16
    assert a != K.step_key("eval", "r" * 16, {"n": 100, "phase": "screen", "shard": [0, 2]})   # shard steps (critic2 #6)
    assert K.step_key("weights", "m", {}) != K.step_key("stats", "m", {})
    assert K.step_id("eval", "qwen3-1.7b__qwen3-8b", "map:sup1k", "quality_off", "screen") == \
        "eval/qwen3-1.7b__qwen3-8b/map:sup1k/quality_off/screen"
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
    assert K.result_globals(reg.evals["quality_off"]) == ("items", "evals", "benches.quality_d50q10")
    sampling = dataclasses.replace(g, sampling=dataclasses.replace(g.sampling, think=s.Sampling(
        temperature=1.0, top_p=1.0, top_k=1)))
    fit = dataclasses.replace(g, fit=dataclasses.replace(g.fit, solve_dtype="float64"))
    runner = dataclasses.replace(g, runner=dataclasses.replace(g.runner, screen_n=7))
    arm = K.arm_fields(ArmId(kind="native", label="native:receiver", model="tiny-b", backend=HF),
                       {"tiny-a": src, "tiny-b": rcv})

    def rk(rules: s.GlobalsConfig, method: s.MethodConfig = m) -> str:
        return K.run_key(method=method, source=src, receiver=rcv, docs_sha="d", rules=rules, slot_schemes=SS,
                         stage2_inputs=None if method.stage2 is None else SI)

    def res(rules: s.GlobalsConfig, eid: str) -> str:
        return K.result_key(spec=reg.evals[eid], bench_version="v1", items="eval", arm=arm, rules=rules)

    assert rk(sampling) == rk(g) != rk(fit) and rk(runner) == rk(g)
    assert res(sampling, "quality_think") != res(g, "quality_think")             # a generating eval reads sampling
    assert res(sampling, "quality_off") == res(g, "quality_off") == res(fit, "quality_off") == res(runner, "quality_off")
    bench = dataclasses.replace(g, benches={**g.benches, "quality_d50q10": {"max_article_chars": 1}})
    assert res(bench, "quality_off") != res(g, "quality_off") and res(bench, "hellaswag") == res(g, "hellaswag")
