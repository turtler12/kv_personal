"""1014 generation benchmarks (QMSum) + the thinking-off task stage-2 plumbing: offline tests (no data, no API, no GPU).

* tools/qmsum_score.py: key-fact / judge-reply parsing, the pinned request body, finish_reason / empty / HTTP-error
  retries (missing != 0), zero scores for looped / out-of-budget / empty answers, the scores file + load_scores.
* tools/gen_analyze.py: first pass + retry merged per item (kvt.reason.merge_retry) with each file's scores; pending
  while a judgment is missing; clustered bootstrap on continuous scores.
* kvt.task_stage2: thinking-off trace items (eval's thinking-off template, stop token stripped, out-of-budget kept and
  counted), trace_file keyed by the bench's max_new; kvt.task_configs: T = the bench budget, 1013 configs unchanged.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import qmsum_score as Q  # noqa: E402

try:
    import rouge_score  # noqa: F401
    HAVE_ROUGE = True
except ModuleNotFoundError:
    HAVE_ROUGE = False


@pytest.fixture(autouse=True)
def _rouge(monkeypatch):
    """Without rouge-score installed, a stand-in LCS F1 (whitespace tokens); the real one is checked when present."""
    if not HAVE_ROUGE:
        def lcs_f(ref, hyp):
            r, h = ref.lower().split(), hyp.lower().split()
            dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
            for i in range(len(r)):
                for j in range(len(h)):
                    dp[i + 1][j + 1] = dp[i][j] + 1 if r[i] == h[j] else max(dp[i][j + 1], dp[i + 1][j])
            lcs = dp[-1][-1]
            return 0.0 if not lcs else 2 * lcs / (len(r) + len(h))
        monkeypatch.setattr(Q, "rouge_l", lcs_f)


@pytest.mark.skipif(not HAVE_ROUGE, reason="rouge-score not installed")
def test_rouge_l_stemmed():
    assert Q.rouge_l("The cats were running fast.", "the cat ran fast") == pytest.approx(
        __import__("rouge_score.rouge_scorer", fromlist=["x"]).RougeScorer(["rougeL"], use_stemmer=True).score(
            "The cats were running fast.", "the cat ran fast")["rougeL"].fmeasure)

from kvt import reason as R  # noqa: E402
from kvt import reason_benches  # noqa: E402,F401


# ------------------------------------------------------------------------------------------------ parsing
def test_parse_facts():
    assert Q.parse_facts("Facts:\n- A did X.\n  - B said Y\n-\nnot a fact\n- ") == ["A did X.", "B said Y"]
    assert Q.parse_facts("") is None and Q.parse_facts(None) is None and Q.parse_facts("1. x\n2. y") is None


@pytest.mark.parametrize("text,n,want", [
    ("[1, 3]", 4, [1, 3]), ("[]", 3, []), ("```json\n[2,1,2]\n```", 3, [1, 2]), ("Supported: [4]", 4, [4]),
    ("[5]", 4, None), ("[0]", 4, None), ("[1] and [2]", 3, None), ("none", 3, None), ("", 3, None), (None, 3, None),
    ('["1"]', 3, None), ("[1.5]", 3, None), ("[true]", 3, None),
])
def test_parse_support(text, n, want):
    assert Q.parse_support(text, n) == want


def test_prompts_are_the_pilots():
    import gen_pilot

    assert Q.FACTS_PROMPT == gen_pilot.JUDGE_FACTS and Q.SUPPORT_PROMPT == gen_pilot.JUDGE_API_SUPPORT


# ------------------------------------------------------------------------------------------------ API retries
def _resp(content, finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}], "provider": "Google",
            "model": Q.JUDGE_MODEL}


def test_judge_body_pinned_and_retries():
    seen = []
    replies = iter([_resp("[1", "length"), _resp(None), RuntimeError("429"), _resp("[9]"), _resp("[2]")])

    def post(body):
        seen.append(body)
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    j = Q.Judge("k", post=post, attempts=6, sleep=lambda s: None)
    val, info = j.ask("p", 77, lambda t: Q.parse_support(t, 3))
    assert val == [2] and info["attempts"] == 5 and info["finish_reason"] == "stop" and info["provider"] == "Google"
    assert all(b == {"model": Q.JUDGE_MODEL, "temperature": 0, "max_tokens": 77, "reasoning": Q.REASONING,
                     "messages": [{"role": "user", "content": "p"}]} for b in seen)


def test_judge_missing_after_attempts():
    j = Q.Judge("k", post=lambda b: _resp("[1", "length"), attempts=3, sleep=lambda s: None)
    val, info = j.ask("p", 10, lambda t: Q.parse_support(t, 3))
    assert val is None and info["attempts"] == 3 and "length" in info["error"]


# ------------------------------------------------------------------------------------------------ scoring rows
ITEM = R.ReasonItem(id="m#s0", context="ctx", question="q", answer="The team chose a red case.", meta={"query": "q?"})
BASE = {"who": "native:8B:full", "scorer_version": Q.SCORER_VERSION, "judge_model": Q.JUDGE_MODEL,
        "reasoning": Q.REASONING, "keyfacts_sha256": "f" * 64}


def _row(text, outcome="correct", finished=True, looped=False):
    return {"id": ITEM.id, "text": text, "outcome": outcome, "finished": finished, "looped": looped}


def test_score_row_zero_and_missing_and_judged():
    facts = ["a", "b", "c", "d"]
    never = Q.Judge("k", post=lambda b: pytest.fail("must not call the API"), attempts=1)
    for row, why in ((_row("long " * 5, "out_of_budget", False), "out_of_budget"),
                     (_row("x x x x", "looped", False, True), "looped"), (_row("  <|im_end|>"), "empty")):
        r = Q.score_row(row, ITEM, facts, never, BASE)
        assert (r["score"], r["judged"], r["zero_reason"]) == (0.0, False, why)
    bad = Q.Judge("k", post=lambda b: _resp(""), attempts=2, sleep=lambda s: None)
    r = Q.score_row(_row("The case is red.<|im_end|>"), ITEM, facts, bad, BASE)
    assert r["score"] is None and r["missing"] and r["text_sha256"] == Q.sha256_text("The case is red.<|im_end|>")
    ok = Q.Judge("k", post=lambda b: _resp("[1, 4]"), attempts=1)
    r = Q.score_row(_row("The case is red.<|im_end|>"), ITEM, facts, ok, BASE)
    assert (r["score"], r["supported"], r["judged"], r["words"]) == (0.5, [1, 4], True, 4)
    assert 0 < r["rougeL"] <= 1 and r["who"] == "native:8B:full"


# ------------------------------------------------------------------------------------------------ files + merge
ITEMS = [R.ReasonItem(id=f"m{i // 2}#s{i % 2}", context=f"meeting {i // 2}", question=f"q{i}", answer=f"ref {i}",
                      meta={"document": f"m{i // 2}", "query": f"q{i}"}) for i in range(6)]


def _write_results(path, settings, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([json.dumps({"settings": settings})] + [json.dumps(r) for r in rows]) + "\n")


def _gen_row(i, text, fin=True, looped=False):
    return {"id": ITEMS[i].id, "arm": "x", "pred": None, "gold": ITEMS[i].answer, "correct": False, "finished": fin,
            "looped": looped, "gen_tokens": 3, "text": text}


@pytest.fixture
def fake_qmsum(tmp_path, monkeypatch):
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    bench = R.ReasonBench(name="qmsum", load=lambda: list(ITEMS), extract=lambda t: t.strip() or None,
                          check=lambda p, it: p is not None, max_new=512, thinking=False)
    monkeypatch.setitem(R.REASON_BENCHES, "qmsum", bench)
    return tmp_path


def _native_settings(model, native, **kw):
    st = {"bench": "qmsum", "version": "v1", "sampling": R.SAMPLING_NOTHINK, "seed": 0, "max_new": 512,
          "thinking": False, "native": native, "model": model, "batch": 8}
    st.update(kw)
    return st


def test_judge_file_and_gen_merge(fake_qmsum):
    import gen_analyze as GA

    root = fake_qmsum / "qmsum"
    kf = {"header": {}, "facts": {it.id: ["f1", "f2"] for it in ITEMS}}
    items = {it.id: it for it in ITEMS}
    # B: item 1 out of budget in the first pass, retried; A: item 2 judged missing
    b_first = root / "native" / "8B" / "full-aaa.jsonl"
    _write_results(b_first, _native_settings("8B", "full"),
                   [_gen_row(i, "t <|im_end|>" if i != 1 else "trunc", fin=i != 1) for i in range(6)])
    b_retry = root / "native" / "8B" / "full-bbb.jsonl"
    _write_results(b_retry, _native_settings("8B", "full", max_new=1024, retry_of_max_new=512, context_cap=32768),
                   [_gen_row(1, "done now<|im_end|>")])
    a_first = root / "native" / "1.7B" / "full-ccc.jsonl"
    _write_results(a_first, _native_settings("1.7B", "full"), [_gen_row(i, f"answer {i}<|im_end|>") for i in range(6)])
    calls = {"n": 0}

    def post(body):
        calls["n"] += 1
        summ = body["messages"][0]["content"].split("Summary:\n", 1)[1]
        if summ == "answer 2":
            return _resp("", "length")
        return _resp("[1, 2]" if summ in ("t", "done now") else "[2]")

    judge = Q.Judge("k", post=post, attempts=2, sleep=lambda s: None)
    for p in (b_first, b_retry, a_first):
        Q.judge_file(p, items, kf, "e" * 64, judge, workers=2)
    n_calls = calls["n"]
    assert n_calls == 5 + 1 + 6 + 1  # B first pass: 5 judged (the out-of-budget row scores 0 unjudged); A: 2 tries
    Q.judge_file(b_first, items, kf, "e" * 64, judge, workers=2)  # nothing new to judge
    assert calls["n"] == n_calls
    sc = Q.read_score_rows(Q.scores_path(b_first))
    assert sc[ITEMS[1].id]["zero_reason"] == "out_of_budget" and sc[ITEMS[0].id]["who"] == "native:8B:full"
    per = GA.arm_scores("qmsum", "1.7B-8B")
    assert per["B"][ITEMS[1].id]["score"] == 1.0 and per["B"][ITEMS[1].id]["first_score"] == 0.0
    assert per["B"][ITEMS[1].id]["retried"] and "missing its judgment" in per["A"]  # A: incomplete, not 0
    res = GA.analyze_gen("qmsum", "1.7B-8B", [])
    assert [r["arm"] for r in res["rows"]] == ["B"] and res["rows"][0]["acc"]["est"] == 1.0
    assert res["rows"][0]["acc_first"]["est"] == pytest.approx(5 / 6) and res["clusters"] == 3
    assert any(p["arm"] == "A" and "missing its judgment" in p["status"] for p in res["pending"])
    assert res["noun"] == "meetings" and res["metric"] == "key-fact recall"
    # a re-judge fills the missing judgment -> A enters with continuous scores
    Q.judge_file(a_first, items, kf, "e" * 64, Q.Judge("k", post=lambda b: _resp("[2]"), attempts=1), workers=2)
    res = GA.analyze_gen("qmsum", "1.7B-8B", [])
    by = {r["arm"]: r for r in res["rows"]}
    assert by["A"]["acc"]["est"] == pytest.approx(0.5) and by["A"]["d_vs_B"]["est"] == pytest.approx(-0.5)
    # a regenerated row (different text) never matches a stale score
    rows = R.read_results(a_first)
    rows[ITEMS[0].id] = {**rows[ITEMS[0].id], "text": "other"}
    assert ITEMS[0].id not in Q.load_scores(a_first, rows)
    # the analyzer API shared with kvt.gen_deveval / tools/generic_screen.py
    from kvt import gen_qmsum as G

    got = G.arm_scores(b_first, b_retry, ids=[ITEMS[1].id, ITEMS[0].id])
    assert set(got) == {ITEMS[0].id, ITEMS[1].id} and got[ITEMS[1].id]["score"] == 1.0
    with pytest.raises(KeyError):
        G.arm_scores(b_first, b_retry, ids=["nope"])
    assert Q.scores_path(b_first).parent.name == "_scores"  # never globbed as a result file


def test_gen_analyze_missing_results_is_pending(fake_qmsum):
    import gen_analyze as GA

    res = GA.analyze_gen("qmsum", "1.7B-8B", [])
    assert res["status"] == "pending" and not res["rows"]
    assert GA.analyze_gen("deveval", "1.7B-8B", [])["status"].startswith("pending")


def test_chance_and_cluster_noun():
    import chance_levels
    import reason_ci

    assert chance_levels.chance("qmsum") is None and chance_levels.chance("deveval") is None
    assert reason_ci.cluster_noun("qmsum") == "meetings" and reason_ci.cluster_noun("qmsum_task_train") == "meetings"


# ------------------------------------------------------------------------------------------------ registry / loader
def test_registrations():
    from kvt.taskdata import EVAL_BENCH, TASK_BENCHES, nothink_budget

    q = R.REASON_BENCHES["qmsum"]
    assert (q.thinking, q.max_new, q.extract("  hi \n"), q.extract("  "), q.check("x", None)) == (False, 512, "hi",
                                                                                                    None, True)
    for s in ("train", "val"):
        t = R.REASON_BENCHES[f"qmsum_task_{s}"]
        assert (t.thinking, t.max_new, t.extract(" a ")) == (False, 512, "a")
    assert "qmsum" in TASK_BENCHES and EVAL_BENCH["qmsum"] == "qmsum"
    assert nothink_budget("qmsum") == 512 and nothink_budget("quality") is None and nothink_budget("nope") is None


def test_transcript_rendering_verbatim():
    from kvt import gen_qmsum as G

    rec = {"meeting_transcripts": [{"speaker": "Grad C", "content": "Nice ."},
                                   {"speaker": "PhD A", "content": "to {disfmarker} to  handle ."}]}
    assert G.transcript(rec) == "Grad C: Nice .\nPhD A: to {disfmarker} to  handle ."
    assert G.question(" What next? ") == ("Answer the following query about the meeting above in about 80 words.\n"
                                          "Query: What next?")


# ------------------------------------------------------------------------------------------------ task stage 2
class Tok:
    """Characters as tokens; special tokens as one id each."""

    SPECIAL = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            for s, v in self.SPECIAL.items():
                if text.startswith(s, i):
                    out.append(v)
                    i += len(s)
                    break
            else:
                out.append(1000 + ord(text[i]))
                i += 1
        return out


def test_build_trace_items_thinking_off():
    from kvt.task_stage2 import build_trace_items, response_text

    assert response_text("abc<|im_end|>") == "abc" and response_text("a<|im_end|>b") == "a<|im_end|>b"
    items = [R.ReasonItem(id=f"i{k}", context="CTX", question="Q?", answer=None, meta={"doc_id": "d"})
             for k in range(5)]
    rows = {"i0": {"text": "short<|im_end|>", "finished": True},
            "i1": {"text": "truncated response", "finished": False, "looped": False},
            "i2": {"text": "ab ab ab", "finished": False, "looped": True},
            "i3": {"text": "<|im_end|>", "finished": True}}
    tok = Tok()
    out, info = build_trace_items(tok, items, rows, 10, thinking=False)
    assert [t.id for t in out] == ["i0", "i1"]
    assert (info["missing_trace"], info["looped"], info["empty"], info["out_of_budget"], info["thinking"]) == (
        ["i4"], ["i2"], ["i3"], ["i1"], False)
    ids, split = R.build_ids(tok, items[0], thinking=False)
    assert R.NO_THINK.strip() and list(out[0].ids) == ids + tok.encode("short")  # no <|im_end|> target row
    assert (out[0].split, out[0].q_len, out[0].t_len) == (split, len(ids) - split, 5)
    assert out[1].t_len == 10  # first T tokens of the truncated response
    # thinking on (1013): unchanged -- thinking-on template, text as stored
    out_on, info_on = build_trace_items(tok, items[:1], rows, 50)
    ids_on, _ = R.build_ids(tok, items[0])
    assert list(out_on[0].ids) == ids_on + tok.encode("short<|im_end|>") and info_on["thinking"] is True


def test_trace_file_keyed_by_bench_budget(tmp_path, monkeypatch):
    from kvt.task_stage2 import trace_file, trace_meta

    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    d = tmp_path / "qmsum_task_train" / "native" / "8B"
    _write_results(d / "full-x.jsonl", {"seed": 0, "max_new": 512, "native": "full", "thinking": False}, [])
    _write_results(d / "full-y.jsonl", {"seed": 0, "max_new": 576, "native": "full"}, [])
    assert trace_file("qmsum", "train", "8B", 512).name == "full-x.jsonl"
    with pytest.raises(ValueError):
        trace_file("qmsum", "train", "8B", 1024)  # T beyond the responses' budget
    d2 = tmp_path / "quality_task_train" / "native" / "8B"
    _write_results(d2 / "full-z.jsonl", {"seed": 0, "max_new": 1088, "native": "full"}, [])
    assert trace_file("quality", "train", "8B", 1024).name == "full-z.jsonl"  # 1013 rule unchanged
    info = {"used": 3, "looped": ["a"], "empty": ["b"], "out_of_budget": ["c", "d"], "thinking": False,
            "mean_trace_tokens": 7.0, "path": "p", "sha256": "0" * 64}
    m = trace_meta("calib", info, {**info, "out_of_budget": []}, 1280, 512)
    assert json.loads(m["calib_dropped_empty"]) == {"train": 1, "val": 1}
    assert json.loads(m["calib_out_of_budget_kept"]) == {"train": 2, "val": 0}
    assert m["calib_targets"] == "responses (thinking off)"


def test_task_configs_thinking_off_and_1013_unchanged():
    from kvt.runconfig import RunConfig
    from kvt.task_configs import task_configs

    counts = {"train_docs": 178, "train_docs_all": 178, "train_tokens": 2_233_511, "val_docs": 13,
              "val_tokens": 170_000, "train_items": 1280, "val_items": 100}
    with mock.patch("kvt.taskdata.task_digest", lambda b: "e" * 64):
        q = task_configs("qmsum", counts)
        hf, kv = q["heterofold"].learned, q["kvlingo"].learned
        assert (hf.trace_tokens, hf.es_continuation, kv.trace_tokens, kv.continuation) == (512, 512, 512, 512)
        on = task_configs("bamboo", counts)
        assert on["heterofold"].learned.trace_tokens == 1024
        # differs from the thinking-on recipe ONLY in T
        diff = {k for k, v in dataclasses.asdict(hf).items() if dataclasses.asdict(on["heterofold"].learned)[k] != v}
        assert diff == {"trace_tokens", "es_continuation"}
        # the stored 1013 task configs rebuild field for field (=> identical hashes)
        for p in sorted((ROOT / "sweeps").glob("1013_task_*_kvlingo.json")):
            bench = p.name[len("1013_task_"):-len("_kvlingo.json")]
            if not (ROOT / "sweeps" / f"1013_task_{bench}_ridge.json").exists():
                continue  # KVLingo-only task configs (1015 builder 2: math500 / bcb) have no ridge/heterofold triple
            # (the stored calib_key / run_hash also cover the real task-file digest: compare every config field)
            raw = {m: json.loads((ROOT / "sweeps" / f"1013_task_{bench}_{m}.json").read_text())
                   for m in ("ridge", "heterofold", "kvlingo")}
            stored = {m: RunConfig.from_dict({k: v for k, v in d.items() if k not in ("calib_key", "run_hash")})
                      for m, d in raw.items()}
            c = {"train_docs": stored["ridge"].base.n_train, "train_docs_all": 0, "train_tokens": 0,
                 "val_docs": stored["ridge"].base.n_select, "val_tokens": 0,
                 "train_items": stored["kvlingo"].learned.n_train, "val_items": stored["kvlingo"].learned.n_heldout}
            again = task_configs(bench, c)
            for m in stored:
                assert again[m].to_dict() == stored[m].to_dict(), (bench, m)
