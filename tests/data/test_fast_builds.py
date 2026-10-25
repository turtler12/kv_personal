"""Fast data builds (docs/DATA.md "Fast data builds"; kvt/data/fastbuild.py): every fast path picks exactly what the
exhaustive rule picks, stops early instead of scanning everything, and gives the same result at any ``jobs``. CPU only
(the stage-2 ladder test needs the Qwen3 tokenizer files in the local HF cache, skipped otherwise)."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from g_data_util import tokenizer, write_pin

from kvt.data import fastbuild as FB
from kvt.data import multichat as MC
from kvt.data import pool as P
from kvt.models import chat
from kvt.models.chat import Message as M

WORDS = [f"w{i}" for i in range(5000)]


def test_pmap_is_map_at_any_jobs() -> None:
    xs = list(range(100))
    big = "y" * 1_000_000                      # a closure over a big object reaches the workers by fork
    assert FB.pmap(lambda x: x * x + len(big), xs, 1) == FB.pmap(lambda x: x * x + len(big), xs, 4) \
        == [x * x + 1_000_000 for x in xs]
    assert FB.pmap(lambda x: FB.pmap(lambda y: y + x, [1, 2], 4), [10, 20], 2, min_per_job=1) == [[11, 12], [21, 22]]
    assert 1 <= FB.default_jobs() <= FB.MAX_JOBS


# ------------------------------------------------------------------------------------------------- stage 1 multichat
class DenseTok:
    """Whitespace words are tokens, except a word opening with ``#`` counts one token per char (a dense chat:
    many tokens in few chars); a word holding ``<|im_start|>`` is the special id 7."""

    all_special_ids = (7,)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for w in text.split():
            out += [7] if "<|im_start|>" in w else [0] * (len(w) if w.startswith("#") else 1)
        return out


def _convs(n: int = 200, seed: int = 0) -> list[dict[str, object]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        dense = i % 9 == 4                     # every 9th chat: few chars, many tokens
        msgs = []
        for j in range(2 + rng.randrange(4)):
            body = (" ".join("#" + "x" * rng.randrange(20, 40) for _ in range(rng.randrange(20, 40))) if dense
                    else " ".join(rng.choice(WORDS) for _ in range(rng.randrange(60, 400))))
            msgs += [{"role": "user", "content": f"q{i}.{j} {body}"}, {"role": "assistant", "content": f"a{i}.{j} {body}"}]
        if i == 13:
            msgs[0]["content"] += " <|im_start|>"
        uid = f"wildchat:{i}"
        out.append({"key": "multichat", "uid": uid, "group": uid, "source": "wildchat-4.8m", "model": "m",
                    "license": "ODC-BY", "messages": msgs, "chars": sum(len(m["content"]) for m in msgs),
                    "user_turns": len(msgs) // 2, "redacted": False})
    return out


def _exhaustive(rows: list[dict[str, object]], rule: P.PoolRule, fmt: chat.ChatFormat, tok: DenseTok) -> list[str]:
    """The original rule (builder version 1): every conversation tokenized, longest first (ties: uid)."""
    scored = []
    for r in rows:
        msgs = [M(m["role"], m["content"]) for m in r["messages"]]  # type: ignore[index, union-attr]
        if r["chars"] + 16 * len(msgs) < rule.doc_tokens or chat.plain_problems(tok, chat.message_texts(msgs)):  # type: ignore[operator]
            continue
        n = len(tok.encode(chat.unit_text(fmt, msgs).strip()))
        if n >= rule.doc_tokens:
            scored.append((-n, r["uid"]))
    return [u for _n, u in sorted(scored)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_multichat_walk_picks_the_exhaustive_docs_and_stops_early(roots: Path, seed: int) -> None:
    rule = replace(P.load_rule("generic-mix-v4"), docs_per_family=3, doc_tokens=150, max_chars=10 ** 9)
    rows = _convs(seed=seed)
    write_pin(roots, "wildchat-multichat-units-v2", rows, provenance={"test": True}, file="units.jsonl")
    fmt, tok = chat.chat_format("qwen3", {}), DenseTok()
    want = _exhaustive(rows, rule, fmt, tok)
    for jobs in (1, 4):
        units, rec = P.multichat_units(rule, fmt, tok, jobs=jobs)
        assert [u.uid for u in units][:3] == want[:3]                                  # the docs: exactly v1's
        assert rec["walk"]["tokenized"] < rec["walk"]["candidates"]                    # early exit
        assert rec["builder_version"] == P.MULTICHAT_BUILDER_VERSION
    by_chars = sorted(rows, key=lambda r: (-r["chars"], r["uid"]))                     # type: ignore[operator]
    assert set(want[:3]) - {r["uid"] for r in by_chars[:4 * 3]}, "fixture: a char-ranked 4x proxy would miss a pick"


def test_token_bound_holds_for_every_tokenizer_on_odd_text() -> None:
    texts = ["plain words here", "日本語のテキスト" * 50, "🙂" * 300, "á" * 200, "x" * 5000, " \n\t " * 100]
    for name in ("qwen3-8b", "gemma-4-31b", "mistral-128b", "glm5.3"):
        tok = tokenizer(name)
        for t in texts:
            assert len(chat.encode(tok, t)) <= P.token_bound(t, 0), (name, t[:20])


# ------------------------------------------------------------------------------------------------- stage 2 multichat
def _long_convs(n: int, seed: int = 0) -> list[dict[str, object]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        msgs = []
        for j in range(4 + rng.randrange(10)):
            big = rng.random() < 0.4
            msgs += [{"role": "user", "content": f"Question {j}: "
                      + " ".join(rng.choice(WORDS) for _ in range(rng.randrange(5, 900 if big else 100)))},
                     {"role": "assistant", "content": " ".join(rng.choice(WORDS)
                                                               for _ in range(rng.randrange(20, 2500 if big else 300)))}]
        out.append({"uid": f"wildchat:{i}", "source": "wildchat-4.8m", "model": "m", "messages": msgs})
    return out


def _stage2(fit, convs, n, *, fast: bool, jobs: int, ladder=None):  # noqa: ANN001, ANN202
    def prompt_tokens(msgs, ask):  # noqa: ANN001, ANN202
        try:
            return fit.chat_prompt_tokens("multichat", msgs, ask)
        except ValueError:
            return fit.budget + 1
    kw = {}
    if fast:
        kw = {"ladder": ladder or (lambda m, cap: fit.history_ladder("multichat", m, cap)),
              "prompt_estimate": lambda ask, h: fit.chat_prompt_estimate("multichat", ask, h)}
    return MC.stage2_rows(convs, n, history_tokens=lambda m: fit.history_tokens("multichat", m),
                          prompt_tokens=prompt_tokens, plain=lambda t: True, budget=fit.budget,
                          log=lambda _s: None, jobs=jobs, **kw)


@pytest.mark.parametrize("model", ["qwen3-8b", "gemma-4-31b"])
def test_stage2_fast_counts_pick_the_exact_rows(model: str) -> None:
    from kvt.config.load import load_model
    from kvt.data.selfstudy_build import BudgetFit

    tok, spec = tokenizer(model), load_model(model)
    fit = BudgetFit(tok, chat.for_spec(spec, tok), {"multichat": False}, 32768, 1024)
    convs = _long_convs(40)
    exact, c0 = _stage2(fit, convs, 10, fast=False, jobs=1)
    fast, c1 = _stage2(fit, convs, 10, fast=True, jobs=4)
    assert fast == exact and c1 == c0 and "fast_fallback" not in c1
    assert c1["convs_scanned"] < len(convs)                                             # early exit
    for r in fast:                                                                      # every row: exact counts
        assert r["_prompt_tokens"] == fit.chat_prompt_tokens("multichat", r["messages"], r["fill"]["ask"])
    msgs = convs[0]["messages"]
    assert fit.history_ladder("multichat", msgs, 10 ** 9) == {k: fit.history_tokens("multichat", msgs[: 2 * k])
                                                              for k in range(1, len(msgs) // 2 + 1)}


def test_stage2_wrong_fast_ladder_falls_back_to_the_exact_rows() -> None:
    from kvt.config.load import load_model
    from kvt.data.selfstudy_build import BudgetFit

    tok, spec = tokenizer("qwen3-8b"), load_model("qwen3-8b")
    fit = BudgetFit(tok, chat.for_spec(spec, tok), {"multichat": False}, 32768, 1024)
    convs = _long_convs(30, seed=3)

    def off_by_one(m, cap):  # noqa: ANN001, ANN202
        return {k: t + (k == 2) for k, t in fit.history_ladder("multichat", m, cap).items()}

    exact, _ = _stage2(fit, convs, 10, fast=False, jobs=1)
    got, counts = _stage2(fit, convs, 10, fast=True, jobs=2, ladder=off_by_one)
    assert got == exact and counts["fast_fallback"]


# ------------------------------------------------------------------------------------------------- units pin
def _table(n: int, seed: int):  # noqa: ANN202 - pyarrow.Table of WildChat's columns
    import pyarrow as pa

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        turns = rng.choice([1, 2, 3, 4, 6, 8])
        conv = [{"role": "user" if t % 2 == 0 else "assistant", "turn_identifier": seed * 10 ** 6 + i * 10 + t,
                 "content": (None if rng.random() < 0.02 else
                             " ".join(rng.choice(WORDS) for _ in range(rng.randrange(10, 1500))))}
                for t in range(turns)]
        rows.append({"conversation_hash": f"h{seed}-{i}", "model": "gpt-4", "conversation": conv,
                     "language": rng.choice(["English", "English", "English", "Russian", None]),
                     "openai_moderation": [{"flagged": rng.random() < 0.05} for _ in conv],
                     "toxic": rng.random() < 0.05, "redacted": False})
    return pa.Table.from_pylist(rows)


def test_prefilter_drops_only_what_filter_conv_drops() -> None:
    tbl = _table(400, 0)
    keep, cnt = MC.prefilter(tbl)
    assert sum(cnt.values()) == int((~keep).sum()) and 0 < keep.sum() < len(keep)
    for k, row in zip(keep, tbl.to_pylist(), strict=True):
        msgs = [{"role": m["role"], "content": m["content"] or ""} for m in row["conversation"]]
        flagged = bool(row["toxic"]) or any(x["flagged"] for x in row["openai_moderation"])
        if not k:
            assert MC.filter_conv(msgs, language=str(row["language"]), flagged=flagged) is not None


def test_pin_units_quota_reads_fewer_files_and_jobs_give_the_same_pin(roots: Path, tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow.parquet as pq

    from kvt import paths

    raw = tmp_path / "wc"
    (raw / "data").mkdir(parents=True)
    for f in range(6):
        pq.write_table(_table(120, f + 1), raw / "data" / f"train-{f:05d}.parquet")
    monkeypatch.setattr(MC, "eval_benches", lambda jobs=None: ({}, {}))             # (no eval data in a unit test)
    full1 = MC.pin_units({"wildchat-4.8m": raw}, jobs=1, pin="u-a", log=lambda _s: None)
    full2 = MC.pin_units({"wildchat-4.8m": raw}, jobs=3, pin="u-b", log=lambda _s: None)
    assert full1["sha256"] == full2["sha256"] and full1["units"] > 10
    quota = MC.pin_units({"wildchat-4.8m": raw}, jobs=2, max_units=5, pin="u-q", log=lambda _s: None)
    man = (paths.hot(paths.data_rel("u-q")) / "MANIFEST.json").read_text()
    import json

    q = json.loads(man)["provenance"]["quota"]
    assert quota["units"] == 5 and q["files_read"] < q["files_total"] == 6
    again = MC.pin_units({"wildchat-4.8m": raw}, jobs=4, max_units=5, pin="u-q2", log=lambda _s: None)
    assert again["sha256"] == quota["sha256"]                                          # seeded: same files, same units


# ------------------------------------------------------------------------------------------------- eval item lengths
def test_lazy_lengths_build_only_what_the_walk_reaches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import kvt.evals.benches.sources as sources
    import kvt.evals.protocol as protocol
    from kvt import paths
    from kvt.config.load import load_evals, load_models
    from kvt.evals.base import BenchItem
    from kvt.evals.lengths import LazyLengths, item_lengths, pair_walk
    from kvt.evals.protocol import Prompt

    spec = load_evals().evals["quality@off"]
    model = load_models()["qwen3-8b"]
    items = [BenchItem(id=f"i{j}", doc=f"d{j}", context="x" * (j % 97) * 200, question="q", options=("a",), gold="A")
             for j in range(2000)]                                                      # 4 chars / token below
    def build(spec, it, model, tok, qonly=False):  # noqa: ANN001, ANN202
        return Prompt(ids=tuple(range(len(it.context) // 4 + 3)), context_len=len(it.context) // 4, options=((1,),))

    monkeypatch.setattr(protocol, "build_prompt", build)
    monkeypatch.setattr(sources, "tokenizer_digest", lambda tok: "t")
    monkeypatch.setattr(paths, "token_table", lambda name: tmp_path / name)
    ids = [it.id for it in items]
    lazy = LazyLengths(spec, items, model, None, bench_version="v", chunk=32)
    got = pair_walk(ids, 100, 3000, [lazy, lazy])
    assert lazy.built == lazy.computed < 400                                           # not the 2,000 items
    again = LazyLengths(spec, items, model, None, bench_version="v", chunk=32)        # a later plan: cache only
    assert pair_walk(ids, 100, 3000, [again, again]) == got and again.built == 0
    from kvt.evals.lengths import walk_chunk

    est = walk_chunk(spec, items, 100, 3000)                                           # chars / 3: errs long
    assert 100 + got[1] <= est < len(items)
    monkeypatch.setattr(paths, "token_table", lambda name: tmp_path / "one-round" / name)
    one = LazyLengths(spec, items, model, None, bench_version="v", chunk=est)
    assert pair_walk(ids, 100, 3000, [one, one]) == got and one.built == est          # one round
    monkeypatch.setattr(paths, "token_table", lambda name: tmp_path / "full" / name)
    full = item_lengths(spec, items, model, None, bench_version="v")
    assert got == pair_walk(ids, 100, 3000, [full, full])                              # same items, same skipped


# ------------------------------------------------------------------------------------------------- stage 2 v1 / v2 sets
def test_selfstudy_families_in_parallel_equal_serial() -> None:
    from test_data_selfstudy_build import _units

    from kvt.config.load import load_model, load_prompts
    from kvt.data import selfstudy_build as SB

    tok, spec = tokenizer("qwen3-8b"), load_model("qwen3-8b")
    cfg = load_prompts(SB.TEMPLATE_SET)
    fmt = chat.for_spec(spec)
    thinking = {f: cfg.families[f].thinking for f in SB.FAMILIES}
    out = []
    for jobs in (1, 5):
        fit = SB.BudgetFit(tok, fmt, thinking, 4096, 1024)
        rows, _ = SB.build_rows(_units(), fit, cfg, n=10, log=lambda _m: None, jobs=jobs)
        out.append(([r.pin_row() for r in rows], [r.prompt_tokens for r in rows], list(fit.special)))
    assert out[0] == out[1]


def test_pool_sources_packed_in_parallel_equal_serial() -> None:
    rule = replace(P.load_rule("generic-mix-v1"), docs_per_family=3, doc_tokens=300)
    rng = np.random.default_rng(0)
    units = {s: [P.Unit(key=s, uid=f"{s}:{i}", source=s, text=" ".join(WORDS[j] for j in rng.integers(0, 5000, 120)))
                 for i in range(40)] for f in rule.families for s in rule.sources[f]}

    def count(t: str) -> int:
        return len(t.split())

    assert P.pool_rows(units, count, rule, jobs=1) == P.pool_rows(units, count, rule, jobs=4)


def test_mix_plan_runs_each_step_when_its_pins_exist(roots: Path, tmp_path: Path) -> None:
    import sys

    def make(pin: str, wait: float = 0.0) -> str:
        return (f"{sys.executable} -c \"import pathlib, time; time.sleep({wait}); p = pathlib.Path(r'{roots}') / "
                f"'data' / '{pin}'; p.mkdir(parents=True); (p / 'MANIFEST.json').write_text('{{}}')\"")

    (roots / "data" / "old").mkdir(parents=True)
    (roots / "data" / "old" / "MANIFEST.json").write_text("{}")
    plan = tmp_path / "mix.toml"
    plan.write_text("\n".join([
        "[[step]]", 'makes = "pool-a"', f"cmd = '''{make('pool-a', 0.5)}'''",
        "[[step]]", 'makes = "pool-b"', f"cmd = '''{make('pool-b')}'''",
        "[[step]]", 'makes = "set-a"', 'needs = ["pool-a", "old"]', f"cmd = '''{make('set-a')}'''",
        "[[step]]", 'makes = "set-x"', 'needs = ["missing"]', f"cmd = '''{make('set-x')}'''",
        "[[step]]", 'makes = "old"', f"cmd = '''{make('old')}'''"]) + "\n")
    lines: list[str] = []
    out = FB.run_plan(plan, poll=0.05, log=lines.append)
    assert out == {"old": "exists", "pool-a": 0, "pool-b": 0, "set-a": 0, "set-x": "blocked"}
    started = [x.split(":")[0].removeprefix("[mix] ") for x in lines if "started" in x]
    assert started.index("set-a") > started.index("pool-a") and set(started[:2]) == {"pool-a", "pool-b"}
