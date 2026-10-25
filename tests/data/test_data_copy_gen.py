"""kvt/data/copy_gen.py + the ``copy`` family of kvt/data/selfstudy_build.py with a TOY tokenizer (word / space /
punctuation tokens; no HF files needed). The real build (Qwen3-8B tokenizer, the long units pin) runs on the pod:
``python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 9216 --answers-cap 1024 --add-family copy``.

* Generators: deterministic per seed, no banned (RULER) phrase, sizes in range, look-alikes present, every gold
  re-derived from the context by :func:`kvt.data.copy_gen.verify` (and a corrupted gold is caught).
* Span: a unique line of lo..hi tokens, quoted by its first 8 words; None when no line qualifies.
* insert_blocks: blocks on lines of their own, the haystack text otherwise unchanged.
* interleave: exact counts, evenly spread.
* build_added(copy) on fixture pins: v1 rows verbatim in order, held-out = v1's 100 + the first copy rows, excluded
  docs never used, every whole prompt <= its target <= L - A, deterministic sha, TOML + pin load.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.data import copy_gen as CG


class ToyTok:
    """Reversible toy tokenizer: tokens = runs of word characters, single whitespace, single other characters."""

    all_special_ids: tuple[int, ...] = ()
    unk_token_id = None

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.inv: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = []
        for t in re.findall(r"\w+|\s|[^\w\s]", text):
            if t not in self.vocab:
                self.vocab[t] = len(self.inv)
                self.inv.append(t)
            out.append(self.vocab[t])
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inv[i] for i in ids)


TOK = ToyTok()


def count(text: str) -> int:
    return len(TOK.encode(text))


def _hay(seed: int, n_par: int = 40) -> str:
    rng = random.Random(seed)
    words = ("river", "delta", "sediment", "coast", "builds", "land", "slowly", "over", "centuries", "the", "of",
             "storm", "season", "farmers", "plant", "rice", "near", "banks", "water", "rises")
    pars = []
    for i in range(n_par):
        n = rng.choice((8, 30, 60, 90, 200))
        pars.append(f"Part {seed}-{i} " + " ".join(rng.choice(words) for _ in range(n)) + ".")
    return "\n".join(pars)


@pytest.mark.parametrize("subtype", ["table", "log", "chain", "freq"])
def test_generators(subtype: str) -> None:
    hay = _hay(1)
    for seed in range(60):
        a = CG.make_task(subtype, random.Random(seed), CG.SIZES.get(subtype, (0, 0))[0] + 3 * seed or None)
        assert a == CG.make_task(subtype, random.Random(seed), CG.SIZES.get(subtype, (0, 0))[0] + 3 * seed or None)
        assert not CG.banned_in(a)
        ctx, offs = CG.insert_blocks(hay, a.blocks, [random.Random(seed + k).random() for k in range(len(a.blocks))],
                                     a.sep)
        assert [ctx[o:o + len(b)] for o, b in zip(offs, a.blocks, strict=True)] == a.blocks
        assert CG.verify(ctx, a) == []
        d = a.detail
        if subtype == "table":
            assert 3 <= len(d["asked"]) <= 8 and d["rows"] >= CG.SIZES["table"][0]
            assert len(a.gold.split("\n")) == len(d["asked"])
        elif subtype == "log":
            assert 2 <= d["matches"] <= 6 and d["lookalike_id"][:19] == d["request_id"][:19]
            assert d["lookalike_id"] != d["request_id"] and len(set(a.blocks[0].split("\n"))) == d["lines"] + 1
        elif subtype == "chain":
            assert CG.CHAIN_VARS[0] <= d["vars"] <= CG.CHAIN_VARS[1]
            assert a.gold.split(" -> ")[-1] == d["value"] and len(a.blocks) == len(set(a.blocks))
        else:
            top = list(d["top11"].values())
            assert top == sorted(top, reverse=True) and len(set(top)) == 11 and d["tags"] >= CG.SIZES["freq"][0]
        # a corrupted gold is caught
        bad = replace(a, gold=a.gold[:-1] + ("0" if a.gold[-1] != "0" else "1"))
        assert CG.verify(ctx, bad)


def test_lookalikes_in_table_and_chain() -> None:
    n_table = n_chain = 0
    for seed in range(40):
        t = CG.make_task("table", random.Random(seed), 40)
        n_table += t.detail["lookalikes"]
        c = CG.make_task("chain", random.Random(seed))
        start_vars = set(c.detail["chain"])
        first = c.detail["distractor_chains"][0]["vars"][0]
        assert first not in start_vars and any(len(first) == len(v) and sum(x != y for x, y in zip(first, v)) == 1
                                               for v in start_vars)
        n_chain += 1
    assert n_table > 20 and n_chain == 40


def test_span_task() -> None:
    hay = _hay(2)
    hits = 0
    for seed in range(30):
        t = CG.span_task(random.Random(seed), hay, count, 60, 300)
        assert t is not None
        hits += 1
        assert 60 <= count(t.gold) <= 300 and hay.count(t.gold) == 1
        start = " ".join(t.gold.split()[:CG.SPAN_WORDS])
        assert t.detail["start"] == start and f'"{start}"' in t.question and hay.count(start) == 1
        assert t.gold != hay.split("\n")[-1]                      # never the last (possibly cut) line
        assert CG.verify(hay, t) == []
    assert hits == 30
    assert CG.span_task(random.Random(0), "short line one.\nshort line two.\nthree.", count) is None


def test_insert_blocks_keeps_text() -> None:
    hay = "First sentence here. Second sentence.\nNext paragraph. More text. End"
    out, offs = CG.insert_blocks(hay, ["B1", "B2\nB2b", "B3"], [0.0, 0.5, 1.0], "\n")
    assert [out[o:o + len(b)] for o, b in zip(offs, ["B1", "B2\nB2b", "B3"], strict=True)] == ["B1", "B2\nB2b", "B3"]
    lines = out.split("\n")
    assert "B1" in lines and "B2" in lines and "B2b" in lines and "B3" in lines
    rest = [x for x in lines if x and x not in ("B1", "B2", "B2b", "B3")]
    assert " ".join(rest).replace("  ", " ") == hay.replace("\n", " ")
    out2, _ = CG.insert_blocks(hay, ["TABLE\nrow"], [0.5], "\n\n")
    assert "\n\nTABLE\nrow\n\n" in out2


def test_interleave() -> None:
    from kvt.data.selfstudy_build import interleave

    base, add = list(range(100)), [f"c{i}" for i in range(45)]
    out = interleave(base, add)
    assert [x for x in out if isinstance(x, int)] == base and [x for x in out if isinstance(x, str)] == add
    for n in (10, 50, 100, 145):                                  # the copy share of every prefix stays ~31%
        assert abs(sum(isinstance(x, str) for x in out[:n]) - n * 45 / 145) < 1


# ------------------------------------------------------------------------------------------------- the build
def _fixture_pins(roots: Path) -> list[dict]:
    from g_data_util import write_pin

    from kvt.config.load import load_prompts, to_dict
    from kvt.data import selfstudy_build as SB

    web = [{"key": "web", "family": "web", "source": "fineweb", "uid": f"fineweb:{i}", "group": f"fineweb:{i}",
            "side": ("stream", "selfstudy")[i % 7 == 6], "text": _hay(100 + i, 400)} for i in range(40)]
    write_pin(roots, SB.LONG_UNITS_PIN, web, provenance={"fixture": True}, file="units.jsonl")
    base = []
    for j in range(105):
        f = SB.FAMILIES[j % 5]
        base.append({"id": f"{f}:u{j}#0", "family": f, "context": f"context of row {j} " * 30, "fill": {}})
    write_pin(roots, SB.TEMPLATE_SET, base, provenance=to_dict(load_prompts(SB.TEMPLATE_SET).provenance),
              file="contexts.jsonl")
    one = {"generic-selfstudy-L32k-qwen3-v1": ("web", 0), "generic-selfstudy-retr-qwen3-v1": ("retrieval", 1)}
    for pin, (fam, i) in one.items():
        write_pin(roots, pin, [{"id": f"{fam}:fineweb:{i}#0", "family": fam, "context": "x", "fill": {}}],
                  provenance={"f": 1}, file="contexts.jsonl")
    for pin in SB.COPY_EXCLUDE_POOL_PINS:
        write_pin(roots, pin, [{"id": "d", "parts": ["fineweb:2"] if pin.endswith("retr") else ["web:pool0"]}],
                  provenance={"f": 1})
    return base


def test_copy_build(roots: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.config.load import load_model
    from kvt.data import selfstudy_build as SB
    from kvt.data.prompts import load_prompt_set, split_rows
    from kvt.models.chat import for_spec, tail_ids, user_ids

    spec = load_model("qwen3-8b")
    monkeypatch.setattr(SB, "_tokenizer", lambda model, cache_dir: (spec, TOK, "fp"))
    base = _fixture_pins(roots)
    cfg_root = tmp_path / "configs"
    (cfg_root / "prompts").mkdir(parents=True)
    L, A, n_add, n_held = 9216, 1024, 10, 2
    kw = {"add_family": "copy", "n_add": n_add, "n_heldout_add": n_held, "log": lambda _m: None}
    out1 = SB.build_added("qwen3-8b", L, A, "copy-fixture", config_out=cfg_root / "prompts" / "copy-fixture.toml",
                          **kw)
    assert SB.build_added("qwen3-8b", L, A, "copy-fixture", **kw)["sha256"] == out1["sha256"]     # deterministic
    rows = [json.loads(x) for x in (roots / "data/copy-fixture/contexts.jsonl").read_bytes().split(b"\n") if x]
    assert len(rows) == len(base) + n_add and out1["heldout"] == 100 + n_held
    assert [r for r in rows if r["family"] != "copy"] == base                                  # v1 verbatim, in order
    assert [r["family"] for r in rows[:102]].count("copy") == n_held
    assert {r["id"] for r in rows[:102] if r["family"] != "copy"} == {r["id"] for r in base[:100]}
    side = json.loads((roots / "data/copy-fixture/copy_facts.json").read_text())
    assert [s["subtype"] for s in side] == list(CG.SUBTYPES) * 2
    used = {s["haystack"]["uid"] for s in side}
    assert len(used) == n_add and not used & {"fineweb:0", "fineweb:1", "fineweb:2"}           # excluded docs
    assert {s["haystack"]["side"] for s in side} == {"stream"}
    by_id = {r["id"]: r for r in rows}
    for s in side:
        ctx = by_id[s["id"]]["context"]
        assert by_id[s["id"]]["fill"] == {"question": s["question"]}
        assert s["prompt_tokens"] <= s["target_tokens"] <= L - A
        assert all(ctx.count(b["text"]) == 1 and ctx[b["offset"]:].startswith(b["text"]) for b in s["blocks"])
        if s["subtype"] in ("span", "log"):
            assert all(ctx.count(x) >= 1 for x in s["gold"].split("\n"))
    pset = load_prompt_set("copy-fixture", root=cfg_root)
    fmt = for_spec(spec)
    for r in pset.rows:
        if r.family == "copy":
            assert r.thinking is False
            n = len(user_ids(fmt, TOK, r.context + r.instruction, thinking=False)) + len(tail_ids(fmt, TOK, False))
            s = next(x for x in side if x["id"] == r.id)
            assert n == s["prompt_tokens"] and r.instruction == s["question"]
    train, held = split_rows(pset, n_train=len(rows) - 102, n_heldout=102)
    assert sum(r.family == "copy" for r in held) == n_held and sum(r.family == "copy" for r in train) == n_add - n_held
