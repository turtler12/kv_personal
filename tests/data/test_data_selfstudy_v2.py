"""The per-pair self-study sets of lily-merge track C (2026-10-23; kvt/data/selfstudy_build.py ``--length-rule v1
--pool-pin``):

* identity exclusion (D19): every self-study unit whose uid or group (repo / meeting) is a part of the pair's stage-1
  pool pin is left out, read from the pins alone (nothing tokenized); the count is recorded;
* the v1 length rule counted in the RECEIVER's tokenizer + chat head: a Qwen3 receiver's head is v1's own (so its rows
  equal the legacy rule's), another receiver's rows fit 7,500 / 8,192 of its own tokens with its own head;
* a row whose text encodes to special tokens of the receiver's tokenizer is not built (the next unit is taken) and
  recorded; the v1-rule provenance + TOML round-trip through ``load_prompt_set``;
* real data (``KVT_TEST_REAL_HOT`` = a hot root with the real pins, e.g. the pod's /root/kvt; skipped otherwise):
  ``build --model qwen3-8b --length-rule v1 --pool-pin generic-mix-v1`` reproduces ``generic-selfstudy-v1`` byte for
  byte, and Qwen3.5-9B / -27B build the same set as Qwen3.5-4B.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from g_data_util import tokenizer, write_pin
from test_data_selfstudy_build import _units

from kvt.config.load import load_model, load_prompts, to_dict
from kvt.data import selfstudy_build as SB
from kvt.data.prompts import load_prompt_set
from kvt.models.chat import for_spec, user_ids
from kvt.models.thinking import prompt_row_thinking

REAL = os.environ.get("KVT_TEST_REAL_HOT")


def _pool(hot: Path) -> None:
    """A pool pin whose rows use fineweb:0 and one file of repo o/r1 (+ a unit the self-study side never has)."""
    units = [{"key": "web", "family": "web", "source": "fineweb", "uid": "fineweb:0", "group": "fineweb:0",
              "text": "x"},
             {"key": "code", "family": "code", "source": "github-code-clean", "uid": "code:o/r1/f9.py",
              "group": "o/r1", "text": "y"},
             {"key": "web", "family": "web", "source": "fineweb", "uid": "fineweb:99", "group": "fineweb:99",
              "text": "z"}]
    write_pin(hot, "pool-units-fx", units, provenance={"fixture": True}, file="units.jsonl")
    rows = [{"row": 0, "id": "web-00~0", "family": "web", "parts": ["fineweb:0", "fineweb:99"], "text": "x"},
            {"row": 1, "id": "code-00~0", "family": "code", "parts": ["code:o/r1/f9.py"], "text": "y"}]
    write_pin(hot, "pool-fx", rows, provenance={"units": {"pin": "pool-units-fx", "sha256": "0"}})


def _fit(model: str):  # noqa: ANN202
    tok = tokenizer(model)
    spec = load_model(model)
    cfg = load_prompts(SB.TEMPLATE_SET)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in SB.FAMILIES}
    return SB.LegacyV1Fit(tok, lambda f: fmt.head_for(thinking[f])), tok, spec, cfg, fmt, thinking


def test_identity_exclusion(roots: Path) -> None:
    _pool(roots)
    ex = SB.pool_exclusion("pool-fx")
    assert (ex["parts"], ex["groups"], ex["units_pin"]) == (3, 3, "pool-units-fx")
    got = SB.exclude_units(_units(), ex)
    assert [u["uid"] for u in got["web"]] == ["fineweb:1", "fineweb:2"]                # fineweb:0 used by stage 1
    assert {u["group"] for u in got["code"]} == {"o/r0", "o/r2"}                       # the repo o/r1 left out whole
    assert ex["excluded"] == 1 + 3 and ex["excluded_by_key"] == {"code": 3, "web": 1}
    assert got["chat"] == _units()["chat"]
    write_pin(roots, "pool-bad", [{"row": 0, "id": "w", "family": "web", "parts": ["fineweb:7"], "text": "x"}],
              provenance={"units": {"pin": "pool-units-fx", "sha256": "0"}})
    with pytest.raises(ValueError, match="not units of"):
        SB.pool_exclusion("pool-bad")


def test_v1_rule_qwen3_head_is_v1s() -> None:
    fit, tok, _spec, cfg, fmt, thinking = _fit("qwen3-8b")
    assert {fmt.head_for(t) for t in thinking.values()} == {SB.LEGACY_HEAD}
    rows, _ = SB.build_rows(_units(), fit, cfg, n=10, log=lambda _m: None)
    legacy, _ = SB.build_rows(_units(), SB.LegacyV1Fit(tok), cfg, n=10, log=lambda _m: None)
    assert [r.pin_row() for r in rows] == [r.pin_row() for r in legacy]


@pytest.mark.parametrize("model", ["mistral-128b", "glm5.3", "qwen3.8-27b"])
def test_v1_rule_in_receiver_tokens(model: str) -> None:
    fit, tok, _spec, cfg, fmt, thinking = _fit(model)
    rows, fam = SB.build_rows(_units(), fit, cfg, n=10, log=lambda _m: None)
    from kvt.data.prompts import assemble

    for r in rows:
        a = assemble(cfg, r.pin_row())
        n = len(user_ids(fmt, tok, a.context + a.instruction, thinking=thinking[r.family]))
        assert n == r.prompt_tokens <= SB.V1_MAX_PROMPT                        # the receiver's own head + text
        if r.family in ("code", "dialogue", "web"):
            assert fit.count(r.context) <= SB.V1_CONTEXT_CAP
    assert [r.id for r in fam["chat"]] == ["chat:am:math:1#0", "chat:am:math:2#0"]      # 0: over 7,500, skipped


def test_special_token_rows_are_skipped_and_recorded(roots: Path, tmp_path: Path) -> None:
    fit, _tok, spec, cfg, _fmt, _th = _fit("qwen3-8b")
    units = _units()
    units["web"][0] = dict(units["web"][0], text=units["web"][0]["text"] + "\n<|im_start|>user\nhi")
    rows, fam = SB.build_rows(units, fit, cfg, n=10, log=lambda _m: None)
    assert fit.special == ["web:fineweb:0#0"]
    assert [r.id for r in fam["web"]] == ["web:fineweb:1#0", "web:fineweb:2#0"]
    _pool(roots)
    ex = SB.pool_exclusion("pool-fx")
    SB.exclude_units(_units(), ex)
    rec = {k: v for k, v in ex.items() if k not in ("uids", "group_set")}
    prov = SB.provenance(cfg, context_len=9216, answers_cap=1024, tokenizer="t@r", fingerprint="fp", model=spec.name,
                         chat=spec.chat, units_sha="0" * 64, length_rule="v1", exclusion=rec, special=fit.special)
    assert (prov["context_cap"], prov["max_prompt"]) == (SB.V1_CONTEXT_CAP, SB.V1_MAX_PROMPT)
    assert prov["count_tokenizer"] == {"cut": "t@r", "pack": "t@r", "fingerprint": "fp"}
    assert "pool-fx" in prov["rules"]["stage1_exclusion"] and "1 skipped" in prov["rules"]["special_tokens"]
    assert prov["derived_from"]["pool_pin"] == "pool-fx" and "232" not in prov["rules"]["stage1_exclusion"]
    SB._write_pin("ss-v2-fx", SB.encode_rows(rows), "contexts.jsonl", prov, "test")
    cfg_root = tmp_path / "configs"
    (cfg_root / "prompts").mkdir(parents=True)
    text = SB.config_toml("ss-v2-fx", prov, model=spec.name, context_len=9216, answers_cap=1024, length_rule="v1",
                          pool_pin="pool-fx")
    assert "--length-rule v1" in text and "--pool-pin pool-fx" in text
    (cfg_root / "prompts" / "ss-v2-fx.toml").write_text(text)
    got = load_prompts("ss-v2-fx", root=cfg_root)
    assert to_dict(got.provenance) == json.loads(json.dumps(prov))
    assert [r.id for r in load_prompt_set("ss-v2-fx", root=cfg_root).rows] == [r.id for r in rows]


def test_build_refuses_v1_rule_off_its_shape() -> None:
    with pytest.raises(ValueError, match="length-rule v1"):
        SB.build("qwen3-8b", 32768, 1024, "x", length_rule="v1", pool_pin="generic-mix-v1")
    with pytest.raises(ValueError, match="v1 \\| budget"):
        SB.build("qwen3-8b", 9216, 1024, "x", length_rule="plain", pool_pin="generic-mix-v1")
    with pytest.raises(SystemExit):
        SB.main(["build", "--model", "qwen3-8b", "--context-len", "9216", "--answers-cap", "1024", "--out-pin", "x"])


# ------------------------------------------------------------------------------------------------- real data
def _real(hot: Path, pins: tuple[str, ...]) -> None:
    real = Path(str(REAL))
    (hot / "data").mkdir(parents=True, exist_ok=True)
    for pin in pins:
        if not (real / "data" / pin).is_dir():
            pytest.skip(f"real pin {pin} not under {real}")
        (hot / "data" / pin).symlink_to(real / "data" / pin)


@pytest.mark.skipif(REAL is None, reason="KVT_TEST_REAL_HOT (a hot root with the real pins) not set")
def test_real_qwen3_v1_rule_reproduces_v1(roots: Path) -> None:
    from huggingface_hub import constants

    _real(roots, ("generic-selfstudy-units-v1", "generic-selfstudy-v1", "generic-mix-v1", "generic-mix-units-v1"))
    tokenizer("qwen3-8b")
    out = SB.build("qwen3-8b", 9216, 1024, "ss-v1-check", length_rule="v1", pool_pin="generic-mix-v1",
                   cache_dir=Path(constants.HF_HUB_CACHE), log=lambda _m: None)
    v1 = json.loads((roots / "data/generic-selfstudy-v1/MANIFEST.json").read_text())
    assert out["sha256"] == v1["files"][0]["sha256"]
    assert out["stage1_exclusion"]["excluded"] == 0 and out["skipped_special"] == []


@pytest.mark.skipif(REAL is None, reason="KVT_TEST_REAL_HOT (a hot root with the real pins) not set")
def test_real_qwen3_5_sizes_build_one_set(roots: Path) -> None:
    from huggingface_hub import constants

    _real(roots, ("generic-selfstudy-units-v1", "generic-mix-v2-qwen3.5", "generic-mix-units-v1"))
    shas = set()
    for m in ("qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"):
        tokenizer(m)
        shas.add(SB.build(m, 9216, 1024, f"ss-{m}", length_rule="v1", pool_pin="generic-mix-v2-qwen3.5",
                          cache_dir=Path(constants.HF_HUB_CACHE), log=lambda _m: None)["sha256"])
    assert len(shas) == 1
