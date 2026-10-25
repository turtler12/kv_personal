"""kvt/data/selfstudy_build.py on synthetic units (the real units pin and the v1 byte check run on the pod:
``python -m kvt.data.selfstudy_build check-v1``).

* BudgetFit: every row's WHOLE prompt (receiver head + assembled user text + assistant-open tail, re-encoded from the
  assembled prompt set exactly as kvt.gen.answers feeds it) is <= L - A; long contexts are cut, an over-budget chat
  prefix is skipped whole, a short puzzle is kept whole.
* The written pin + generated TOML load through ``load_prompt_set`` (provenance block equal), with v1's templates.
"""

from __future__ import annotations

import json
from pathlib import Path

from g_data_util import tokenizer

from kvt.config.load import load_model, load_prompts, to_dict
from kvt.data import selfstudy_build as SB
from kvt.data.prompts import load_prompt_set
from kvt.models.chat import for_spec, tail_ids, user_ids

L, A = 4096, 1024


def _units() -> dict[str, list[dict]]:
    line = "    value = compute_something(alpha, beta, gamma)  # keep going\n"
    code = [{"key": "code", "family": "code", "source": "github-code-clean", "uid": f"code:o/r{r}/f{i}.py",
             "group": f"o/r{r}", "path": f"f{i}.py", "license": "mit",
             "text": f"# file: o/r{r}/f{i}.py\n" + line * (150 + 40 * i)} for r in range(3) for i in range(3)]
    seg = "Speaker 1: We discussed the budget for the new library branch and the parking ordinance. " * 40
    dialogue = [{"key": "dialogue", "family": "dialogue", "source": "meetingbank", "uid": f"meetingbank:m{m}",
                 "group": f"meetingbank:m{m}",
                 "segments": [{"text": seg, "reference": "Approval of the library branch budget for fiscal 2024"}] * 6}
                for m in range(2)]
    web = [{"key": "web", "family": "web", "source": "fineweb", "uid": f"fineweb:{i}", "group": f"fineweb:{i}",
            "text": ("The river delta formed over millennia. Sediment builds new land.\n" * 400).strip()}
           for i in range(3)]
    puz = {s: [{"key": s, "family": "puzzle", "source": s, "uid": f"{s}:{i}", "group": f"{s}:{i}",
                "problem": f"Problem {s} {i}: how many ways to tile a 2 x {i + 3} board?"} for i in range(3)]
           for s in SB.PUZZLE_SOURCES}
    chat = [{"key": "chat", "family": "chat", "source": "am-qwen3", "uid": f"am:math:{i}", "group": f"am:math:{i}",
             "prefix": SB.LEGACY_HEAD + ("What is 2 + 2? " * (3000 if i == 0 else 5)).strip()} for i in range(3)]
    return {"code": code, "dialogue": dialogue, "web": web, **puz, "chat": chat}


def test_budget_rule_and_pin_roundtrip(roots: Path, tmp_path: Path) -> None:
    tok = tokenizer("qwen3-8b")
    spec = load_model("qwen3-8b")
    cfg = load_prompts(SB.TEMPLATE_SET)
    fmt = for_spec(spec)
    thinking = {f: cfg.families[f].thinking for f in SB.FAMILIES}
    fit = SB.BudgetFit(tok, fmt, thinking, L, A)
    rows, fam_rows = SB.build_rows(_units(), fit, cfg, n=10, log=lambda _m: None)
    assert [r.family for r in rows] == list(SB.FAMILIES) * 2
    assert all(r.prompt_tokens <= L - A for r in rows)
    assert max(r.prompt_tokens for r in fam_rows["web"]) > L - A - 200          # cut close to the budget
    assert [r.id for r in fam_rows["chat"]] == ["chat:am:math:1#0", "chat:am:math:2#0"]   # 0 over budget: skipped
    assert fam_rows["puzzle"][0].context.startswith("Problem openthoughts 0")
    prov = SB.provenance(cfg, context_len=L, answers_cap=A, tokenizer="t@r", fingerprint="fp", model=spec.name,
                         chat=spec.chat, units_sha="0" * 64)
    SB._write_pin("ss-build-fixture", SB.encode_rows(rows), "contexts.jsonl", prov, "test")
    cfg_root = tmp_path / "configs"
    (cfg_root / "prompts").mkdir(parents=True)
    (cfg_root / "prompts" / "ss-build-fixture.toml").write_text(
        SB.config_toml("ss-build-fixture", prov, model=spec.name, context_len=L, answers_cap=A))
    got = load_prompts("ss-build-fixture", root=cfg_root)
    assert to_dict(got.provenance) == json.loads(json.dumps(prov))
    assert to_dict(got.families) == to_dict(cfg.families) and got.assign == cfg.assign
    pset = load_prompt_set("ss-build-fixture", root=cfg_root)
    for r, b in zip(pset.rows, rows, strict=True):
        assert r.id == b.id
        n = len(user_ids(fmt, tok, r.context + r.instruction, thinking=r.thinking)) + len(tail_ids(fmt, tok, r.thinking))
        assert n == b.prompt_tokens <= L - A


def test_long_selection(roots: Path) -> None:
    """--select long: whole documents in candidate order; short ones skipped unless a family runs short, then the
    longest remaining fill up (counted); every prompt <= L - A and long rows sit near it; puzzle / chat as natural."""
    tok = tokenizer("qwen3-8b")
    spec = load_model("qwen3-8b")
    cfg = load_prompts(SB.TEMPLATE_SET)
    thinking = {f: cfg.families[f].thinking for f in SB.FAMILIES}
    fit = SB.BudgetFit(tok, for_spec(spec), thinking, L, A)
    base = _units()
    para = "The river delta formed over millennia. Sediment builds new land.\n"
    web = [{"key": "web", "family": "web", "source": "fineweb", "uid": f"fineweb:{i}", "group": f"fineweb:{i}",
            "side": "stream", "text": (para * n).strip()} for i, n in enumerate((20, 400, 30, 500, 350))]
    code = [dict(u, side="selfstudy", shard=i % 5) for i, u in enumerate(base["code"])]
    dialogue = [dict(u, side="stream") for u in base["dialogue"]]
    counts: dict = {}
    rows, fam = SB.build_rows(base, fit, cfg, n=10, log=lambda _m: None,
                              long_units={"code": code, "web": web, "dialogue": dialogue}, counts=counts)
    assert [r.id for r in fam["web"]] == ["web:fineweb:1#0", "web:fineweb:3#0"]        # 0 and 2 too short
    assert all(L - A - 300 < r.prompt_tokens <= L - A for r in fam["web"])
    assert counts["web"]["rows_fallback"] == 0 and counts["web"]["sides"] == {"stream": 2}
    natural, _ = SB.build_rows(base, fit, cfg, n=10, log=lambda _m: None)
    nat = {r.id: r.pin_row() for r in natural}
    assert all(nat[r.id] == r.pin_row() for f in ("puzzle", "chat") for r in fam[f])
    m = 100_000                                                    # nothing reaches it: all rows are fallback
    _, fam2 = SB.build_rows(base, fit, cfg, n=10, log=lambda _m: None, min_context_tokens=m,
                            long_units={"code": code, "web": web, "dialogue": dialogue}, counts=(c2 := {}))
    assert [r.id for r in fam2["web"]] == ["web:fineweb:1#0", "web:fineweb:3#0"]        # the two longest, in order
    assert c2["web"]["rows_fallback"] == 2 and c2["web"]["rows_below_budget"] == 0
    assert all(r.prompt_tokens <= L - A for f in fam2.values() for r in f)


# ------------------------------------------------------------------------------------------------- retrieval family
def test_retrieval_generator_properties() -> None:
    """Over many seeds: deterministic, no RULER phrase, the answer is recoverable from the records."""
    import random

    from kvt.data import retrieval_gen as RG

    for seed in range(400):
        st = RG.SUBTYPES[seed % 4]
        a, b = RG.make_facts(st, random.Random(seed)), RG.make_facts(st, random.Random(seed))
        assert a == b
        text = " ".join(a.records + [a.question]).lower()
        assert not any(p in text for p in RG.BANNED)
        assert len(set(a.records)) == len(a.records)
        if st == "kv":
            for v in a.answer.split(", "):
                assert sum(v in r for r in a.records) == 1          # each asked value stated exactly once
        elif st == "multihop":
            assert sum(a.answer in r for r in a.records) == 1 and 2 <= a.detail["hops"] <= 5
        elif st == "ordinal":
            mine = [r for r in a.records if f" {a.detail['subject']} " in f" {r} " or
                    r.startswith(a.detail["subject"] + " ")]
            assert len(mine) == a.detail["n_subject"] and a.answer in mine[a.detail["asked"] - 1]
        else:
            c = a.detail["counts"]
            assert sorted(c.values())[-1] > sorted(c.values())[-2]
    hay = "First paragraph here. Second sentence.\nNext paragraph. More text. End"
    out, offs = RG.insert_records(hay, ["R1.", "R2.", "R3."], [0.0, 0.5, 1.0])
    assert [out[o:o + 3] for o in offs] == ["R1.", "R2.", "R3."] and out.startswith("R1.\n")
    assert out.replace("R1.\n", "").replace("R2. ", "").replace("R2.\n", "").replace("\nR3.\n", "") == hay


def test_retrieval_rows_and_added_pin(roots: Path, tmp_path: Path, monkeypatch) -> None:
    """build_added on fixture pins: v1 rows verbatim at 6 * (j // 5) + j % 5, retrieval rows deterministic, every
    whole prompt <= its target <= L - A, records present once, excluded docs never used, TOML + pin load."""
    from g_data_util import write_pin

    from kvt.data import retrieval_gen as RG

    tok = tokenizer("qwen3-8b")
    spec = load_model("qwen3-8b")
    monkeypatch.setattr(SB, "_tokenizer", lambda model, cache_dir: (spec, tok, "fp"))
    para = "Sediment builds new land along the delta. The river shifts its course every few decades.\n"
    web = [{"key": "web", "family": "web", "source": "fineweb", "uid": f"fineweb:{i}", "group": f"fineweb:{i}",
            "side": ("selfstudy", "stream")[i % 2], "text": (para * 260).strip()} for i in range(12)]
    write_pin(roots, SB.LONG_UNITS_PIN, web, provenance={"fixture": True}, file="units.jsonl")
    per = 4
    base = []
    for j in range(per * 5):
        f = SB.FAMILIES[j % 5]
        base.append({"id": f"{f}:u{j}#0", "family": f, "context": f"context of row {j} " * 30, "fill": {}})
    v1cfg = load_prompts(SB.TEMPLATE_SET)
    write_pin(roots, SB.TEMPLATE_SET, base, provenance=to_dict(v1cfg.provenance), file="contexts.jsonl")
    write_pin(roots, "generic-selfstudy-L32k-qwen3-v1",
              [{"id": "web:fineweb:0#0", "family": "web", "context": "x", "fill": {}}], provenance={"f": 1},
              file="contexts.jsonl")
    cfg_root = tmp_path / "configs"
    (cfg_root / "prompts").mkdir(parents=True)
    out1 = SB.build_added("qwen3-8b", L, A, "retr-fixture", add_family="retrieval", n_add=per,
                          config_out=cfg_root / "prompts" / "retr-fixture.toml", log=lambda _m: None)
    sha1 = out1["sha256"]
    assert SB.build_added("qwen3-8b", L, A, "retr-fixture", add_family="retrieval", n_add=per,
                          log=lambda _m: None)["sha256"] == sha1                     # deterministic
    rows = [json.loads(x) for x in (roots / "data/retr-fixture/contexts.jsonl").read_bytes().split(b"\n") if x]
    assert [r["family"] for r in rows] == list(SB.FAMILIES6) * per
    for j, r in enumerate(base):
        assert rows[6 * (j // 5) + j % 5] == r
    side = json.loads((roots / "data/retr-fixture/retrieval_facts.json").read_text())
    assert [s["subtype"] for s in side] == list(RG.SUBTYPES)
    assert all(s["haystack"]["uid"] != "fineweb:0" for s in side)                   # excluded (L32k web row)
    retr = [r for r in rows if r["family"] == "retrieval"]
    for r, s in zip(retr, side, strict=True):
        assert r["id"] == s["id"] and r["fill"] == {"question": s["question"]}
        assert all(r["context"].count(x["text"]) == 1 for x in s["records"])
        assert s["prompt_tokens"] <= s["target_tokens"] <= L - A
    pset = load_prompt_set("retr-fixture", root=cfg_root)
    fmt = for_spec(spec)
    for r in pset.rows:
        if r.family == "retrieval":
            n = len(user_ids(fmt, tok, r.context + r.instruction, thinking=False)) + len(tail_ids(fmt, tok, False))
            s = next(x for x in side if x["id"] == r.id)
            assert n == s["prompt_tokens"] and r.instruction.endswith(s["question"])


def test_retrieval_boundaries_skip_abbreviations() -> None:
    from kvt.data import retrieval_gen as RG

    t = "Smith et al. 2009 found it. The species n. sp. lives here. U.S. Army data per Dr. Lee. Then A. Brown left. Done"
    got = {t[b:b + 4] for b in RG.boundaries(t)}
    assert {"The ", "Done", "Smit", "Then"} <= got and not {"2009", "sp. ", "Army", "Lee.", "Brow"} & got
