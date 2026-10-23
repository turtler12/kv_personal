"""kvt/data/chain_gen.py + the ``chain`` family of kvt/data/selfstudy_build.py with the TOY tokenizer of
test_data_copy_gen (no HF files needed). The real build (Qwen3-8B tokenizer, the long units pin) runs on the pod:
``python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 9216 --answers-cap 1024 --add-family chain``.

* Generators: deterministic per seed, hops / distractors in range, look-alike names / values present, no banned
  (RULER) phrase and never 'var', code styles in definition order, every gold re-derived from the context by
  :func:`kvt.data.chain_gen.verify` (and corrupted golds / damaged contexts are caught).
* parse: every style's line formats (incl. the prose 'Whatever b ... a' order).
* build_added(chain) on fixture pins: v1 rows byte-identical and in order, held-out = v1's 100 + the first chain rows
  (same chain share as train), excluded docs (incl. the copy set's) never used, every whole prompt <= its target <=
  L - A, every gold recomputed from the stored context, deterministic sha, TOML + pin load, split_rows shares.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from test_data_copy_gen import TOK, _fixture_pins, _hay

from kvt.data import chain_gen as CH
from kvt.data import copy_gen as CG
from kvt.data import retrieval_gen as RG


def _place(t: CH.ChainTask, hay: str, seed: int) -> str:
    return CG.insert_blocks(hay, t.blocks, RG.fractions(random.Random(seed), len(t.blocks), t.ordered), t.sep)[0]


def _one_off(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1


def test_generators() -> None:
    hay = _hay(1)
    looks = 0
    for seed in range(400):
        style, mode = CH.STYLES[seed % 4], CH.MODES[seed % 10]
        t = CH.make_task(style, mode, random.Random(seed))
        assert t == CH.make_task(style, mode, random.Random(seed))
        assert not CH.banned_in(t)
        assert "var" not in " ".join([*t.blocks, t.question]).lower()
        d = t.detail
        assert CH.HOPS[0] <= d["hops"] <= CH.HOPS[1] and len(d["names"]) == d["hops"] + 1
        assert CH.DISTRACTORS[0] <= len(d["distractor_chains"]) <= CH.DISTRACTORS[1]
        assert len(t.blocks) == len(set(t.blocks)) == sum(len(c["names"]) for c in d["distractor_chains"]) + len(
            d["names"])
        assert t.ordered or style == "prose"
        first = d["distractor_chains"][0]["names"][0]
        assert any(_one_off(first, n) for n in d["names"])                       # look-alike of a chain name
        if d["lookalike_value"]:
            assert _one_off(d["distractor_chains"][1]["value"], d["value"])
            looks += 1
        if mode == "reverse":
            assert t.gold.split(", ") == d["names"] and d["value"] in t.question
        else:
            assert t.gold == d["value"] and d["names"][-1] in t.question
        ctx = _place(t, hay, seed)
        assert CH.verify(ctx, t) == [], (seed, CH.verify(ctx, t))
        # corrupted golds are caught
        if mode == "reverse":
            assert CH.verify(ctx, replace(t, gold=", ".join(d["names"][:-1])))
            assert CH.verify(ctx, replace(t, gold=t.gold + ", " + first))
        else:
            assert CH.verify(ctx, replace(t, gold=d["distractor_chains"][0]["value"]))
    assert 100 < looks < 300


def test_verify_catches_damaged_contexts() -> None:
    hay = _hay(3)
    for seed in range(80):
        t = CH.make_task(CH.STYLES[seed % 4], CH.MODES[seed % 10], random.Random(seed))
        ctx = _place(t, hay, seed)
        link = next(b for b in t.blocks if t.detail["names"][1] in b and t.detail["names"][0] in b)
        assert CH.verify(ctx.replace(link + "\n", "", 1).replace(link, ""), t)              # a hop removed
        lit = next(b for b in t.blocks if t.detail["value"] in b)
        assert CH.verify(ctx + "\n" + lit, t)                                                 # defined twice
        if t.ordered:                                                                         # copy before its source
            i, j = ctx.index(lit), ctx.index(link)
            swapped = ctx[:i] + link + ctx[i + len(lit): j] + lit + ctx[j + len(link):]
            assert any("before it is defined" in x for x in CH.verify(swapped, t))


def test_parse_styles() -> None:
    cases = {
        "shell": ("export cfg_ab=$cfg_cd\nexport cfg_cd=91234567\nexport OPT_X1=$cfg_ab", {
            "cfg_ab": ("ref", "cfg_cd"), "cfg_cd": ("lit", "91234567"), "OPT_X1": ("ref", "cfg_ab")}),
        "python": ('x_7 = y_2\ny_2 = "a1b2-c3"\nz_9 = 4410', {
            "x_7": ("ref", "y_2"), "y_2": ("lit", "a1b2-c3"), "z_9": ("lit", "4410")}),
        "yaml": ("key_a: ${key_b}\nkey_b: 0f3e9a", {"key_a": ("ref", "key_b"), "key_b": ("lit", "0f3e9a")}),
        "prose": ("The setting n_a is copied from n_b.\nWhatever n_b contains is reused for n_c.\n"
                  "n_d takes its value from n_c.\nn_e mirrors whatever n_d holds.\nn_b holds 77123.\n"
                  "The stored value of n_f is ab12.\nThe setting n_g is set to 9f-2.", {
                      "n_a": ("ref", "n_b"), "n_c": ("ref", "n_b"), "n_d": ("ref", "n_c"), "n_e": ("ref", "n_d"),
                      "n_b": ("lit", "77123"), "n_f": ("lit", "ab12"), "n_g": ("lit", "9f-2")}),
    }
    for style, (text, want) in cases.items():
        got = {k: (v[0][0], v[0][1]) for k, v in CH.parse("Some prose line.\n" + text, style).items()}
        assert got == want, style


def test_shares() -> None:
    modes = [CH.MODES[k % len(CH.MODES)] for k in range(400)]
    assert modes.count("reverse") == 280 and modes.count("forward") == 120
    styles = [CH.STYLES[k % len(CH.STYLES)] for k in range(400)]
    assert all(styles.count(s) == 100 for s in CH.STYLES)
    for b in ("assigned the value", "find all variables", "variable"):                      # RULER vt wording
        assert b in CH.BANNED
    for q in [*CH.PHRASINGS["reverse"], *CH.PHRASINGS["forward"]]:
        assert not any(b in q.lower() for b in CH.BANNED) and "var" not in q.lower()


# ------------------------------------------------------------------------------------------------- the build
def test_chain_build(roots: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from g_data_util import write_pin

    from kvt.config.load import load_model
    from kvt.data import selfstudy_build as SB
    from kvt.data.prompts import load_prompt_set, split_rows
    from kvt.models.chat import for_spec, tail_ids, user_ids

    spec = load_model("qwen3-8b")
    monkeypatch.setattr(SB, "_tokenizer", lambda model, cache_dir: (spec, TOK, "fp"))
    base = _fixture_pins(roots)
    write_pin(roots, "generic-selfstudy-copy-qwen3-v1",                                    # the copy set's docs
              [{"id": "copy:fineweb:3#0", "family": "copy", "context": "x", "fill": {}}], provenance={"f": 1},
              file="contexts.jsonl")
    cfg_root = tmp_path / "configs"
    (cfg_root / "prompts").mkdir(parents=True)
    L, A, n_add, n_held = 9216, 1024, 20, 3
    kw = {"add_family": "chain", "n_add": n_add, "n_heldout_add": n_held, "log": lambda _m: None}
    out1 = SB.build_added("qwen3-8b", L, A, "chain-fixture", config_out=cfg_root / "prompts" / "chain-fixture.toml",
                          **kw)
    assert SB.build_added("qwen3-8b", L, A, "chain-fixture", **kw)["sha256"] == out1["sha256"]    # deterministic
    raw = (roots / "data/chain-fixture/contexts.jsonl").read_bytes().split(b"\n")
    rows = [json.loads(x) for x in raw if x]
    base_raw = (roots / f"data/{SB.TEMPLATE_SET}/contexts.jsonl").read_bytes().split(b"\n")
    assert [x for x, r in zip(raw, rows, strict=False) if r["family"] != "chain"] == [x for x in base_raw if x]
    assert len(rows) == len(base) + n_add and out1["heldout"] == 100 + n_held
    assert [r["family"] for r in rows[:100 + n_held]].count("chain") == n_held
    assert {r["id"] for r in rows[:100 + n_held] if r["family"] != "chain"} == {r["id"] for r in base[:100]}
    side = json.loads((roots / "data/chain-fixture/chain_facts.json").read_text())
    assert [(s["style"], s["mode"]) for s in side] == [(CH.STYLES[k % 4], CH.MODES[k % 10]) for k in range(n_add)]
    used = {s["haystack"]["uid"] for s in side}
    assert len(used) == n_add and not used & {"fineweb:0", "fineweb:1", "fineweb:2", "fineweb:3"}  # excluded docs
    assert {s["haystack"]["side"] for s in side} == {"stream"}
    by_id = {r["id"]: r for r in rows}
    for s in side:
        ctx = by_id[s["id"]]["context"]
        assert by_id[s["id"]]["fill"] == {"question": s["question"]}
        assert s["prompt_tokens"] <= s["target_tokens"] <= L - A
        assert all(ctx.count(b["text"]) == 1 and ctx[b["offset"]:].startswith(b["text"]) for b in s["blocks"])
        t = CH.ChainTask(s["style"], s["mode"], [b["text"] for b in s["blocks"]], s["ordered"], s["question"],
                         s["gold"], "\n", s["detail"])
        assert CH.verify(ctx, t) == []                     # the gold is computable from the stored context alone
    pset = load_prompt_set("chain-fixture", root=cfg_root)
    fmt = for_spec(spec)
    for r in pset.rows:
        if r.family == "chain":
            assert r.thinking is False
            n = len(user_ids(fmt, TOK, r.context + r.instruction, thinking=False)) + len(tail_ids(fmt, TOK, False))
            s = next(x for x in side if x["id"] == r.id)
            assert n == s["prompt_tokens"] and r.instruction == s["question"]
    train, held = split_rows(pset, n_train=len(rows) - 100 - n_held, n_heldout=100 + n_held)
    assert sum(r.family == "chain" for r in held) == n_held and sum(r.family == "chain" for r in train) == n_add - n_held


def test_real_split_shares() -> None:
    from kvt.data import selfstudy_build as SB
    from kvt.data.selfstudy_build import interleave

    n_held, n_train = SB.N_HELDOUT + SB.CHAIN_HELDOUT, 1_280 + SB.CHAIN_ROWS - SB.CHAIN_HELDOUT
    assert (n_held, n_train) == (129, 1_651)                 # = the sup1k_tok_chain recipe's n_heldout / n_train
    assert abs(SB.CHAIN_HELDOUT / n_held - SB.CHAIN_ROWS / (1_380 + SB.CHAIN_ROWS)) < 0.005
    assert abs((SB.CHAIN_ROWS - SB.CHAIN_HELDOUT) / n_train - SB.CHAIN_ROWS / (1_380 + SB.CHAIN_ROWS)) < 0.005
    out = interleave(list(range(1_280)), [f"c{i}" for i in range(371)])
    for n in (100, 400, 1_000, 1_651):                       # the chain share of every train prefix stays ~22.5%
        assert abs(sum(isinstance(x, str) for x in out[:n]) - n * 371 / 1_651) < 1
