"""tools/or_native.py (1018 GLM-5 pair: native arms + policy answers via OpenRouter): rows are kvt.reason rows (same
fields, outcome rules, answer extraction), result files land where tools/reason_ci.discover finds a model-keyed native
with its retry, and policy turns are valid policy_continuations samples. CPU only, no network, no models."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import or_native as ON  # noqa: E402
import reason_ci as RC  # noqa: E402
from kvt import reason as R  # noqa: E402
from kvt.chat import GLM5, GLM4_FLASH  # noqa: E402
from kvt.reason import ReasonBench, ReasonItem  # noqa: E402
from kvt.reason_benches import _letter  # noqa: E402


class WordTok:
    """Whitespace 'tokenizer' with a few special tokens (stable ids)."""

    SPECIAL = {"<|user|>": 154827, "<|observation|>": 154829, "<|endoftext|>": 154820, "</think>": 154842}

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.replace("</think>", " </think> ").replace("<|user|>", " <|user|> ").split():
            out.append(self.SPECIAL.get(w) or self.vocab.setdefault(w, 1000 + len(self.vocab)))
        return out

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL.get(t)


BENCH = "or_native_test"
TEST_BENCH = ReasonBench(
    name=BENCH, load=lambda: [ReasonItem(id=f"q{i}", context=f"ctx {i}", question="Pick one.", answer="B")
                              for i in range(4)],
    extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"), check=lambda pred, it: pred == it.answer, max_new=8192)
ITEM = TEST_BENCH.load()[0]


@pytest.fixture(autouse=True)
def _test_bench():
    R.REASON_BENCHES[BENCH] = TEST_BENCH  # registered only while a test of this module runs
    yield
    R.REASON_BENCHES.pop(BENCH, None)


def reply(fin, reasoning="step one step two", content="Answer: B", cost=0.01, ctoks=50):
    return {"finish_reason": fin, "reasoning": reasoning, "content": content, "provider": "Z.AI", "model": "z-ai/glm-5.3",
            "usage": {"completion_tokens": ctoks, "cost": cost, "completion_tokens_details": {"reasoning_tokens": 40}},
            "attempts": 1}


def test_row_finished_and_out_of_budget():
    bench, tok = R.REASON_BENCHES[BENCH], WordTok()
    row = ON.make_row(bench, ITEM, reply("stop"), fmt=GLM5, tok=tok, prompt_tokens=30, context_tokens=20)
    assert row["text"] == "step one step two</think>Answer: B"
    assert R.final_part(row["text"], GLM5) == "Answer: B"
    assert (row["pred"], row["correct"], row["finished"], row["outcome"]) == ("B", True, True, "correct")
    assert row["think_closed"] and row["think_tokens"] == 40 and row["gen_tokens"] == 50
    assert row["api"]["provider"] == "Z.AI" and "max_new" not in row
    cut = ON.make_row(bench, ITEM, reply("length", content=""), fmt=GLM5, tok=tok, prompt_tokens=30,
                      context_tokens=20, budget=4096)
    assert cut["text"] == "step one step two" and not cut["think_closed"]
    assert (cut["pred"], cut["finished"], cut["outcome"], cut["max_new"]) == (None, False, "out_of_budget", 4096)
    assert R.think_answer(cut["text"], GLM5) is None
    wrong = ON.make_row(bench, ITEM, reply("stop", content="Answer: C"), fmt=GLM4_FLASH, tok=tok, prompt_tokens=3,
                        context_tokens=2)
    assert wrong["outcome"] == "wrong"


def test_user_content_matches_kvt_reason_prompt():
    tok = WordTok()
    ids, split = R._build_ids(tok, ITEM, with_context=True, thinking=True, chat=GLM5)
    assert ids == tok.encode(GLM5.head + ON.user_content(ITEM) + GLM5.assistant_open(True))
    assert ON.user_content(ITEM) == "ctx 0\n\nPick one."


def test_request_body():
    b = ON.request_body("glm5.3", "hi", max_tokens=4096, sampling=R.SAMPLING, seed=2**40 + 5, provider="z-ai/fp8")
    assert b["model"] == "z-ai/glm-5.3" and b["max_tokens"] == 4096 and b["reasoning"] == {"effort": "high"}
    assert b["provider"] == {"order": ["z-ai/fp8"], "allow_fallbacks": False}
    assert (b["temperature"], b["top_p"], b["top_k"]) == (0.6, 0.95, 20) and 0 <= b["seed"] < 2**31


def test_files_are_discovered_as_native_with_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    monkeypatch.setattr(ON, "read_key", lambda: "k")
    monkeypatch.setattr(ON, "Tok", lambda path: WordTok())
    monkeypatch.setattr(ON, "tokenizer_path", lambda model: Path("unused"))
    asked = []

    def fake_ask(key, body, attempts=8):
        asked.append(body["max_tokens"])
        # q0 / q1 run out of the 4096 first pass; their retry finishes
        if body["max_tokens"] == 4096 and body["messages"][0]["content"].startswith(("ctx 0", "ctx 1")):
            return reply("length", content="")
        return reply("stop")

    monkeypatch.setattr(ON, "ask", fake_ask)
    assert ON.main(["native", "--model", "glm5.3", "--bench", BENCH, "--examples", "4", "--workers", "2"]) == 0
    assert sorted(asked) == [4096] * 4 + [8192] * 2
    files = RC.discover(BENCH, "glm4.7-flash-to-glm5.3", first_max_new=4096, seed=0)
    assert set(files) == {"B"}
    f = files["B"]
    assert f.retry is not None and f.first_settings["model"] == "glm5.3"
    assert f.first_settings["api"]["provider"] == "z-ai/fp8" and f.first_settings["chat"] == "glm5_high"
    bench = R.REASON_BENCHES[BENCH]
    by_id = {it.id: it for it in bench.load()}
    merged = R.merge_retry(R.read_results(f.first, bench, by_id), R.read_results(f.retry, bench, by_id))
    assert all(r["correct"] for r in merged.values()) and sum(r["retried"] for r in merged.values()) == 2
    # resumable: a second run asks nothing
    asked.clear()
    assert ON.main(["native", "--model", "glm5.3", "--bench", BENCH, "--examples", "4", "--workers", "2"]) == 0
    assert asked == []


def test_turn_ids_valid_policy_samples():
    tok = WordTok()
    stop = {154827, 154829, 154820}
    fin = ON.turn_ids(tok, reply("stop"), cap=1022, stop_ids=stop, end_id=154827)
    assert fin[-1] == 154827 and 154842 in fin and not any(t in stop for t in fin[:-1])
    long = ON.turn_ids(tok, reply("length", reasoning="w " * 2000, content=""), cap=1022, stop_ids=stop,
                       end_id=154827)
    assert len(long) == 1022 and not any(t in stop for t in long)
    full = ON.turn_ids(tok, reply("stop", reasoning="w " * 1021, content="x"), cap=1022, stop_ids=stop,
                       end_id=154827)
    assert len(full) == 1022 and not any(t in stop for t in full)  # finished, but the stop id falls past the cap
    inner = ON.turn_ids(tok, reply("stop", content="a <|user|> b"), cap=1022, stop_ids=stop, end_id=154827)
    assert inner[-1] == 154827 and inner.count(154827) == 1
    for c in (fin, long, full, inner):  # = policy_continuations' validity check
        assert 1 <= len(c) <= 1022 and (len(c) == 1022 or c[-1] in stop) and not any(t in stop for t in c[:-1])


def test_policy_inputs_glm5_prompts():
    """Real GLM-5 tokenizer + the self-study corpus when present (the pod); else skipped."""
    from kvt.generic_data import selfstudy_path

    if not selfstudy_path().exists():
        pytest.skip("generic-selfstudy corpus not present")
    try:
        tok = ON._load_tok_hf("glm5.3")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"GLM-5 tokenizer unavailable: {type(e).__name__}")
    pi = ON.policy_inputs(tok)
    assert len(pi["contents"]) == 1380 and pi["fmt"].family == "glm5_high"
    assert pi["tail"] == tok.encode("<|assistant|><think>", add_special_tokens=False) and pi["cap"] == 1024 - len(pi["tail"])
    assert {154827, 154820} <= pi["stop_ids"]


def test_rate_wait_spaces_request_starts(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(ON, "RATE_DIR", tmp_path)
    t0 = time.time()
    for _ in range(5):
        ON.rate_wait("z-ai/glm-5.3", 600)  # 0.1 s spacing, shared through the lock file
    assert time.time() - t0 >= 0.39
    ON.rate_wait("z-ai/glm-4.7-flash", 0)  # no limit: returns at once, no file
    assert not (tmp_path / "z-ai_glm-4.7-flash.next").exists()


def test_only_limited_endpoints_are_throttled(monkeypatch):
    waits = []
    monkeypatch.setattr(ON, "rate_wait", lambda model, rpm: waits.append((model, rpm)))
    monkeypatch.setattr(ON, "post", lambda key, body: {"choices": [{"message": {"content": "x", "reasoning": "r"},
                                                                     "finish_reason": "stop"}]})
    for prov in ("z-ai/fp8", "sail-research/fp8", "venice/fp8"):
        model = "glm4.7-flash" if prov == "venice/fp8" else "glm5.3"
        ON.ask("k", ON.request_body(model, "hi", max_tokens=8, sampling=R.SAMPLING, seed=1, provider=prov))
    assert waits == [("z-ai/glm-5.3", 18.0), ("z-ai/glm-5.3", 0), ("z-ai/glm-4.7-flash", 0)]


def test_glm5_think_variants_registered():
    """1018: qmsum_think / math500_think = the qmsum / math500 items with thinking (GLM-5.3 has no off mode)."""
    import importlib

    import kvt.reason_benches as RB

    RB._register_b2()  # idempotent (registers math500 / bcb / their think variants)
    q, m = R.REASON_BENCHES["qmsum_think"], R.REASON_BENCHES["math500_think"]
    assert q.thinking and m.thinking and q.max_new == 4096 and m.max_new == 4096
    assert q.load is RB._qmsum_eval and m.load is RB._math500_eval
    assert q.extract("x") == "x" and q.extract("<think> never closed") is None
    from kvt.gen_math500 import answer_key

    item = ReasonItem(id="p", context="c", question="q", answer="\\frac{1}{2}")
    assert answer_key("math500_think", item) == answer_key("math500", item) == "\\frac{1}{2}"
    for mod in ("kvt.gen_math500_think", "kvt.gen_qmsum_think"):
        assert callable(importlib.import_module(mod).arm_scores)
    import qmsum_score as QS

    QS.set_bench("qmsum_think")
    try:
        assert QS.keyfacts_path().parent.name == "qmsum"
    finally:
        QS.set_bench("qmsum")
