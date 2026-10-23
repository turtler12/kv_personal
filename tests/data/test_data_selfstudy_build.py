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
