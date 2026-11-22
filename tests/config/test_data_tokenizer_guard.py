"""Decision 4 (lily-merge 2026-10-23): nothing defaults to a Qwen tokenizer. Every pair names its own data pins
(``[data]``: pool, prompts) that fill the presets' ``"{pool}"`` / ``"{prompts}"`` slots, and
``kvt.config.validate.check_data_tokenizers`` refuses any pool, prompt set, task data or generated eval set counted
with another tokenizer than the receiver's; the pool source refuses a mismatched pin at run time too. CPU, configs
only (tokenizer fingerprints are faked from the tokenizer ids: no tokenizer files needed)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from kvt.config.keys import h16, plain
from kvt.config.load import (
    PAIR_SLOTS,
    load_evals,
    load_globals,
    load_models,
    load_pair,
    load_prompt_sets,
    load_recipes,
    unfilled_slots,
)
from kvt.config.schema import ConfigError
from kvt.config.validate import check_data_tokenizers, pool_builds

REPO = Path(__file__).resolve().parents[2]


def fake_fp(spec) -> str:  # noqa: ANN001
    """One fingerprint per real tokenizer: the Qwen3 sizes share one (as registry.tokenizer_fingerprint finds), so do
    Ministral-3B / Mistral-128B (one pinned tokenizer) and GLM-4.7-Flash / GLM-5.3."""
    tid = spec.tokenizer_id
    return "2eb4363eec701dc7" if re.fullmatch(r"Qwen/Qwen3-[0-9.]+B(-Base)?", tid) else tid   # the real Qwen3 one


def check(pair: str, maps=(), controls=(), evals=()) -> list[str]:  # noqa: ANN001
    p = load_pair(pair, maps=maps, controls=controls)
    return check_data_tokenizers(p, eval_ids=evals, models=load_models(), prompts=load_prompt_sets(),
                                 evals=load_evals(), rules=load_globals(), fingerprint=fake_fp)


# Resolved map methods (h16 of the canonical JSON) on datamix ff7cc23d, before [data] existed (computed on the pod):
# the Qwen3 pairs' generic / task maps are byte-equal. (The Mistral / GLM / Qwen3.5 / Qwen3.8 maps RE-KEY with their own
# v2 pins of lily-merge track C: user-accepted, the maps are redone; their old keys were 3baa1fe0bcefb4a2 (Mistral
# sup1k_nu16), d656c0619580ada0 (GLM sup1k), 2cc502ee01fdd425 (Qwen3.5 2B -> 4B sup1k_s2).)
UNCHANGED = {
    ("qwen3-1.7b__qwen3-8b", "sup1k"): "17d0eb234a986aa7",
    ("qwen3-1.7b__qwen3-8b", "sup1k_tok"): "e4b023b1437bd136",
    ("qwen3-1.7b__qwen3-8b", "sup1k_tok_copy"): "243c49ddcb5df5dd",
    ("qwen3-1.7b__qwen3-8b", "task_quality"): "945f791d6af2769e",
    ("qwen3-0.6b__qwen3-1.7b", "smoke"): "1b4441ab35b8e4b6",
}
# The non-Qwen3 pairs' own data (track C pins) and their canonical generic map (configs/recipes.toml header).
OWN = {"ministral-3b__mistral-128b": ("sup1k_nu16_tok", "generic-mix-v4-mistral-128b",
                                      "generic-selfstudy-v4-mistral-128b"),
       "glm4.7-flash__glm5.3": ("sup1k_tok", "generic-mix-v4-glm5.3-v2", "generic-selfstudy-v4-glm5.3"),
       "qwen3.5-0.8b__qwen3.5-4b": ("sup1k_s2_tok", "generic-mix-v4-qwen3.5", "generic-selfstudy-v4-qwen3.5"),
       "qwen3.5-2b__qwen3.5-4b": ("sup1k_s2_tok", "generic-mix-v4-qwen3.5", "generic-selfstudy-v4-qwen3.5"),
       "qwen3.5-2b__qwen3.5-9b": ("sup1k_s2_tok", "generic-mix-v4-qwen3.5", "generic-selfstudy-v4-qwen3.5"),
       "qwen3.5-2b__qwen3.5-27b": ("sup1k_s2_tok", "generic-mix-v4-qwen3.5", "generic-selfstudy-v4-qwen3.5"),
       "qwen3.5-2b__qwen3.8-27b": ("sup1k_s2_tok", "generic-mix-v4-qwen3.8", "generic-selfstudy-v4-qwen3.8"),
       "qwen3.5-4b__qwen3.8-27b": ("sup1k_s2_tok", "generic-mix-v4-qwen3.8", "generic-selfstudy-v4-qwen3.8"),
       "gemma-4-e2b__gemma-4-31b": ("sup1k_nu15_p128_tok", "generic-mix-v4-gemma4", "generic-selfstudy-v4-gemma4")}


# D43 (2026-10-24): the pairs' data moved to the v3 pins (+ the v3 stage-2 sizing of the generic recipes).
V3_DATA = {"generic-mix-v4-qwen3": "generic-mix-v1", "generic-selfstudy-v4-qwen3": "generic-selfstudy-v1"}
V3_SIZE = {"n_train": (1536, 1280), "n_heldout": (120, 100), "prompt_cap": (31744, 8192), "context_len": (32768, 9216)}


@pytest.mark.parametrize(("pair", "m"), list(UNCHANGED))
def test_map_keys_unchanged(pair: str, m: str) -> None:
    """Byte-equal but for the mapping protocol D27 (2026-10-23: the self-study recipes that took the preset's
    ``stage2.data.mapped``, "context+instruction" -> "context_only") and the v3 data of D43 (the pair's v3 pool /
    prompt set and their stage-2 sizing 1,536 / 120 / 31,744 / 32,768): with those set back, nothing else differs."""
    from dataclasses import replace

    method = load_pair(pair, maps=[m]).maps[m].method
    docs = method.stage1.docs
    method = replace(method, stage1=replace(method.stage1, docs=replace(docs, name=V3_DATA.get(docs.name, docs.name))))
    data = getattr(method.stage2, "data", None)
    if data is not None and hasattr(data, "prompts"):
        back = {k: old for k, (new, old) in V3_SIZE.items() if getattr(data, k) == new and data.prompts in V3_DATA}
        data = replace(data, prompts=V3_DATA.get(data.prompts, data.prompts), **back)
        if data.mapped == "context_only":
            data = replace(data, mapped="context+instruction")
        method = replace(method, stage2=replace(method.stage2, data=data))
    assert h16(plain(method)) == UNCHANGED[(pair, m)]


def test_every_pair_names_its_data() -> None:
    for p in sorted((REPO / "configs" / "pairs").glob("*.toml")):
        pair = load_pair(p.stem, maps=["sup1k"])
        assert pair.data is not None and not unfilled_slots(pair.maps["sup1k"].method), p.stem
        assert pair.maps["sup1k"].method.stage1.docs.name == pair.data.pool
        assert pair.maps["sup1k"].method.stage2.data.prompts == pair.data.prompts       # type: ignore[union-attr]
        assert "stage1.docs.name" not in pair.map_override, p.stem                     # the pool lives in [data]


def test_pairless_recipes_keep_their_slots() -> None:
    maps, _ = load_recipes()
    assert maps["sup1k"].method.stage1.docs.name == "{pool}" and set(PAIR_SLOTS) == {"{pool}", "{prompts}"}
    assert unfilled_slots(maps["sup1k"].method) == ["stage1.docs.name={pool}", "stage2.data.prompts={prompts}"]
    assert maps["sup1k_tok_copy"].method.stage2.data.prompts == "generic-selfstudy-copy-qwen3-v1"  # type: ignore[union-attr]


def test_a_pair_without_data_is_refused(tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "configs"
    shutil.copytree(REPO / "configs", root)
    p = root / "pairs" / "qwen3-1.7b__qwen3-8b.toml"
    p.write_text(re.sub(r"\n\[data\]\npool = [^\n]*\nprompts = [^\n]*\n", "\n", p.read_text()))
    with pytest.raises(ConfigError, match=r"\[data\]"):
        load_pair("qwen3-1.7b__qwen3-8b", maps=["sup1k"], root=root)


def test_qwen3_pairs_pass() -> None:
    assert check("qwen3-1.7b__qwen3-8b", maps=["sup1k", "sup1k_tok", "sup1k_tok_copy", "task_quality"],
                 controls=["lora_r3_task_quality"], evals=["ruler@off", "mrcr@off", "quality@off"]) == []
    assert check("qwen3-0.6b__qwen3-1.7b", maps=["smoke", "smoke_tok"]) == []


def test_qwen38_task_maps_use_receiver_counted_pins() -> None:
    pair = "qwen3.5-4b__qwen3.8-27b"
    assert check(pair, maps=["task_deveval_qwen38", "task_bcb_t1024_qwen38"],
                 evals=["deveval@off", "bcb@off"]) == []
    assert check(pair, maps=["sup1k_s2_tok_code_mix_1of3"], evals=["deveval@off", "bcb@off"]) == []
    errs = check(pair, maps=["task_deveval", "task_bcb_t1024"], evals=["deveval@off", "bcb@off"])
    assert any("deveval" in e and "qwen3-1.7b" in e for e in errs)
    assert any("bcb" in e and "qwen3-1.7b" in e for e in errs)


def _on_prompts(pair: str, m: str, prompts: str) -> list[str]:
    """check() of ``pair``'s map ``m`` with its stage-2 prompt set replaced by ``prompts``."""
    from dataclasses import replace

    p = load_pair(pair, maps=[m])
    e = p.maps[m]
    s2 = e.method.stage2
    meth = replace(e.method, stage2=replace(s2, data=replace(s2.data, prompts=prompts)))   # type: ignore[arg-type]
    p = replace(p, maps={m: replace(e, method=meth)})
    return check_data_tokenizers(p, eval_ids=(), models=load_models(), prompts=load_prompt_sets(),
                                 evals=load_evals(), rules=load_globals(), fingerprint=fake_fp)


@pytest.mark.parametrize("pair", sorted(OWN))
def test_non_qwen3_pairs_plan_on_their_own_pins(pair: str) -> None:
    m, pool, prompts = OWN[pair]
    p = load_pair(pair, maps=[m])
    assert (p.data.pool, p.data.prompts) == (pool, prompts)                         # type: ignore[union-attr]
    assert check(pair, maps=[m]) == []
    errs = _on_prompts(pair, m, "generic-selfstudy-v1")                              # the Qwen-counted v1 set
    assert len(errs) == 1 and "prompt set generic-selfstudy-v1" in errs[0], errs


def test_a_pool_rendered_with_other_chat_options_is_refused() -> None:
    """GLM-5.3 renders effort Max: its Max pool passes, the effort-High v4 build is refused at plan time."""
    from dataclasses import replace

    from kvt.config.validate import pool_chat_options

    opts = pool_chat_options()
    assert opts["generic-mix-v4-glm5.3"] == {"effort": "high"} and opts["generic-mix-v4-glm5.3-v2"] == {"effort": "max"}
    assert opts["generic-mix-v4-qwen3.8"] == {"reasoning_effort": "xhigh"} and opts["generic-mix-v4-qwen3.5"] == {}
    p = load_pair("glm4.7-flash__glm5.3", maps=["sup1k_tok"])
    e = p.maps["sup1k_tok"]
    s1 = e.method.stage1
    m = replace(e.method, stage1=replace(s1, docs=replace(s1.docs, name="generic-mix-v4-glm5.3")))
    p = replace(p, maps={"sup1k_tok": replace(e, method=m)})
    errs = check_data_tokenizers(p, eval_ids=(), models=load_models(), prompts=load_prompt_sets(),
                                 evals=load_evals(), rules=load_globals(), fingerprint=fake_fp)
    assert len(errs) == 1 and "generic-mix-v4-glm5.3 rendered its chats with chat_options {'effort': 'high'}" in errs[0]


def test_a_set_of_another_family_is_refused() -> None:
    errs = _on_prompts("qwen3.5-2b__qwen3.5-4b", "sup1k_s2", "generic-selfstudy-v2-mistral-128b")
    assert len(errs) >= 1 and all("generic-selfstudy-v2-mistral-128b" in e for e in errs)
    assert _on_prompts("qwen3.5-2b__qwen3.5-4b", "sup1k_s2", "generic-selfstudy-v2-qwen3.8") == []   # one tokenizer


def test_mistral_on_qwen_data_is_refused() -> None:
    errs = check("ministral-3b__mistral-128b", maps=["sup1k_tok_copy"])
    assert any("generic-selfstudy-copy-qwen3-v1" in e for e in errs)
    errs = check("ministral-3b__mistral-128b", maps=["task_quality"], controls=["lora_r3_task_quality"])
    assert any("task data" in e for e in errs) and any("control lora_r3_task_quality" in e for e in errs)
    assert check("ministral-3b__mistral-128b", evals=["ruler_mistral@off"]) == []          # its own tokenizer's RULER


def test_generated_eval_sets_follow_their_tokenizer() -> None:
    errs = check("qwen3-1.7b__qwen3-8b", evals=["ruler_mistral@off"])
    assert len(errs) == 1 and "eval-ruler-mistral" in errs[0]


def test_recorded_fingerprints_match_the_tokenizer_files() -> None:
    """configs/data_tokenizers.toml [fingerprints] == registry.tokenizer_fingerprint of each pinned tokenizer (those
    cached locally; the rest skip)."""
    from huggingface_hub import constants

    from kvt.config.validate import data_tokenizers
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    models, checked = load_models(), 0
    for name, want in data_tokenizers()["fingerprints"].items():   # type: ignore[union-attr]
        spec = models[name]
        try:
            tok = load_tokenizer(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
        except OSError:
            continue
        assert tokenizer_fingerprint(tok) == want, name
        checked += 1
    if not checked:
        pytest.skip("no pinned tokenizer files in the local HF cache")


def test_unknown_pool_pin_is_refused() -> None:
    builds = pool_builds()
    assert builds["generic-mix-v1"] == "qwen3-1.7b" and builds["generic-mix-v1-mistral-128b"] == "mistral-128b"
    from dataclasses import replace

    p = load_pair("qwen3-1.7b__qwen3-8b", maps=["sup1k"])
    e = p.maps["sup1k"]
    m = replace(e.method, stage1=replace(e.method.stage1, docs=replace(e.method.stage1.docs, name="mystery-pool")))
    p = replace(p, maps={"sup1k": replace(e, method=m)})
    errs = check_data_tokenizers(p, eval_ids=(), models=load_models(), prompts=load_prompt_sets(),
                                 evals=load_evals(), rules=load_globals(), fingerprint=fake_fp)
    assert errs == ["map sup1k stage 1: pool pin 'mystery-pool' is built by no configs/pools/*.toml [builds] rule"]


def test_runtime_pool_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pool pin whose manifest records another tokenizer's fingerprint is refused by the pool source."""
    from kvt.config.schema import DocSetConfig
    from kvt.data import sources

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    rules = load_globals().docs
    pin = tmp_path / "hot" / "data" / "toy"
    pin.mkdir(parents=True)
    rows = [{"id": f"r{i}", "text": "x " * 40, "family": "web"} for i in range(4)]
    body = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (pin / "toy.jsonl").write_bytes(body)
    import hashlib

    man = {"pin": "toy", "files": [{"path": "toy.jsonl", "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}],
           "provenance": {"selection": {"namespace": rules.namespace, "dataset_name": "d", "split": "train"},
                          "count_tokenizer": {"model": "other", "id": "o/t@r", "fingerprint": "aaaa"}}}
    (pin / "MANIFEST.json").write_text(json.dumps(man))
    monkeypatch.setattr(sources, "tok_fingerprint", lambda tok: "bbbb")
    from kvt.models.chat import chat_format

    src = sources.PoolSource(rules, chat_format("qwen3", {}))
    cfg = DocSetConfig(source="pool", name="toy", families={}, n_train=1, n_select=1, context_len=4, stride=1,
                       scan_limit=4, token_cap=0)
    with pytest.raises(ValueError, match="counted with other"):
        src.select(cfg, object(), ())  # type: ignore[arg-type]
