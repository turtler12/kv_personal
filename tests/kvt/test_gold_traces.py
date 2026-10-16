"""1015 bigqwen targets (kvt/gold_traces.py): prompt == the eval's thinking-on prompt, the rejection rule, the target
file round-trip through kvt.reason.read_results and kvt.sft_small.build_example (CPU, fake tokenizer; one real-
tokenizer check that skips without the pinned Qwen3 tokenizer)."""

import json

import pytest

from kvt import gold_traces as G
from kvt.reason import HEAD, TAIL, ReasonItem, build_ids, read_results

IM_END = 1000


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text.startswith("<|im_end|>", i):
                out.append(IM_END)
                i += len("<|im_end|>")
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def decode(self, ids, skip_special_tokens=False):
        return "".join("<|im_end|>" if t == IM_END else chr(t) for t in ids)

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": IM_END}[t]


Q = 'Question: who?\nA. x\nB. y\n\nThink it through, then answer with the letter of the correct option, in the form "Answer: X".'


def _item(i="it1", ans="B", ctx="Document:\nsome text  \n"):
    return ReasonItem(id=i, context=ctx, question=Q, answer=ans, meta={"doc_id": "d", "bench": "quality"})


def _raw(i, s, reasoning="let me think", content="Answer: B", finish="stop", **kw):
    return {"id": i, "sample": s, "finish_reason": finish, "reasoning": reasoning, "content": content,
            "provider": "P", "model_requested": "m", "sampling": {"temperature": 0.6}, "usage": {"cost": 0.01}, **kw}


def test_prompt_is_the_eval_prompt():
    tok, it = FakeTok(), _item()
    ids = build_ids(tok, it, thinking=True)[0]
    assert tok.decode(ids) == HEAD + G.user_text(it) + TAIL
    assert G.prompt_ids(tok, it) == ids
    assert G.user_text(it) == "Document:\nsome text\n\n" + Q


def test_budget_is_the_retry_budget():
    assert G.budget(1000) == 8192
    assert G.budget(30000) == 32768 - 30000


def test_judge_and_keeper_rule():
    tok, it = FakeTok(), _item()
    rb = G.bench_of("quality")
    n = 100
    c_long = G.judge(tok, it, _raw("it1", 0, reasoning="x" * 50), n, rb)
    c_short = G.judge(tok, it, _raw("it1", 1), n, rb)
    c_wrong = G.judge(tok, it, _raw("it1", 2, content="Answer: A"), n, rb)
    c_cut = G.judge(tok, it, _raw("it1", 3, finish="length"), n, rb)
    assert c_long["keeper_ok"] and c_short["keeper_ok"]
    assert c_wrong["finished"] and not c_wrong["correct"] and c_wrong["pred"] == "A"
    assert not c_cut["finished"] and c_cut["gen_ids"] == []
    assert c_short["text"] == "<think>\nlet me think\n</think>\n\nAnswer: B"
    assert c_short["gen_ids"][-1] == IM_END and len(c_short["gen_ids"]) == len(c_short["text"]) + 1
    assert G.select_keeper([c_long, c_short, c_wrong, c_cut])["sample"] == 1
    tie = G.judge(tok, it, _raw("it1", 3), n, rb)
    assert G.select_keeper([tie, c_short])["sample"] == 1  # equal length -> lower sample index
    # over budget: prompt so long that the budget is below the trace length
    over = G.judge(tok, it, _raw("it1", 0, reasoning="y" * 200), 32768 - 100, rb)
    assert over["finished"] and over["correct"] and not over["fits"] and not over["keeper_ok"]
    assert G.needs_extra([c_wrong, c_cut]) and not G.needs_extra([c_short])
    # empty reasoning / empty answer = not finished
    assert not G.judge(tok, it, _raw("it1", 0, reasoning=""), n, rb)["finished"]
    assert not G.judge(tok, it, _raw("it1", 0, content="  "), n, rb)["finished"]


def test_split_response_inline_think():
    r, a, src = G.split_response({"reasoning": None, "content": "<think>\nhmm\n</think>\n\nAnswer: C"})
    assert (r, a, src) == ("hmm", "Answer: C", "inline")
    assert G.split_response({"reasoning": " r ", "content": "\n\nAnswer: C\n"}) == ("r", "Answer: C", "field")


def test_read_raw_success_beats_error_and_torn_lines(tmp_path):
    p = tmp_path / "raw.jsonl"
    rows = [{"id": "a", "sample": 0, "error": "HTTP 502"}, _raw("a", 0), {"id": "a", "sample": 0, "error": "late"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n{\"id\": \"a\", \"sam")
    got = G.read_raw([p])
    assert not got["a"][0].get("error") and got["a"][0]["content"] == "Answer: B"


def test_build_roundtrip_through_reason_and_sft(tmp_path):
    from kvt import sft_small as S

    tok = FakeTok()
    items = [_item("k1"), _item("k2", ans="A"), _item("n1")]
    raw = [_raw("k1", 0, reasoning="long " * 20), _raw("k1", 1),  # keeper = sample 1 (shorter)
           _raw("k2", 0), _raw("k2", 1), _raw("k2", 2), _raw("k2", 3, content="Answer: A"),  # keeper from phase 2
           _raw("n1", 0, finish="length"), _raw("n1", 1, content="Answer: C"),
           _raw("n1", 2, content="Answer: A"), {"id": "n1", "sample": 3, "error": "HTTP 500"}]
    rp = tmp_path / "raw.jsonl"
    rp.write_text("\n".join(json.dumps(r) for r in raw) + "\n")
    out = tmp_path / "bigqwen.jsonl"
    with pytest.raises(SystemExit):  # n1 has only 3 successful samples and no keeper: incomplete
        G.build("quality", [rp], out, tok=tok, items=items, task_digest="d")
    hdr = G.build("quality", [rp], out, tok=tok, items=items, task_digest="d", allow_partial=True)
    assert hdr["stats"]["keepers"] == 2 and hdr["stats"]["incomplete_items"] == 1
    with rp.open("a") as f:
        f.write(json.dumps(_raw("n1", 3, content="Answer: D")) + "\n")
    hdr = G.build("quality", [rp], out, tok=tok, items=items, task_digest="d")
    st = hdr["stats"]
    assert (st["keepers"], st["samples"], st["incomplete_items"], st["api_errors"]) == (2, 10, 0, 0)
    assert st["keeper_sample"] == {"1": 1, "3": 1} and st["items_extra_drawn"] == 2
    assert hdr["settings"]["targets"] == "bigqwen" and hdr["task_digest"] == "d"
    rows = G.load_targets("quality", out)
    assert set(rows) == {"k1", "k2", "n1"}
    assert rows["k1"]["outcome"] == "correct" and rows["k1"]["sample"] == 1
    assert rows["k2"]["outcome"] == "correct" and rows["k2"]["sample"] == 3
    assert rows["n1"]["outcome"] == "out_of_budget" and rows["n1"]["keeper"] is False
    # the student example: the eval's thinking-on prompt + the stored ids (= the text's tokens + stop)
    for it in items[:2]:
        r = rows[it.id]
        ids, n_ans = S.build_example(tok, it, r, thinking=True)
        assert ids[:-n_ans] == build_ids(tok, it, thinking=True)[0]
        assert ids[-n_ans:] == r["gen_ids"] and tok.decode(r["gen_ids"]) == r["text"]
        assert r["text"].startswith("<think>\n") and r["text"].endswith("<|im_end|>")
    with pytest.raises(ValueError):  # a non-keeper row can never become a (silent) empty target
        S.build_example(tok, items[2], rows["n1"], thinking=True)
    assert read_results(out)["k1"]["gen_ids"] == rows["k1"]["gen_ids"]


def test_real_tokenizer_matches_qwen3_thinking_output_format():
    try:
        from kvt.registry import load_tokenizer

        tok = load_tokenizer("1.7B")
    except Exception:  # noqa: BLE001
        pytest.skip("pinned Qwen3 tokenizer not available")
    text = G.target_text("Okay, let me think. The answer is A.", "Answer: A")
    ids = G.target_ids(tok, text)
    think, end_think, im_end = (tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>", "<|im_end|>"))
    assert ids[:2] == [think, tok.encode("\n", add_special_tokens=False)[0]]
    j = ids.index(end_think)
    assert tok.decode(ids[j + 1:j + 2]) == "\n\n" and ids[-1] == im_end
    assert tok.decode(ids) == text + "<|im_end|>"


def test_visible_mode_split_and_judge():
    tok, it = FakeTok(), _item()
    rb = G.bench_of("quality")
    content = "Step 1: the text says y.\nStep 2: so B.\n\n**Answer: B**\n"
    assert G.split_visible(content, rb) == ("Step 1: the text says y.\nStep 2: so B.", "**Answer: B**")
    assert G.split_visible("Reasoning.\nAnswer: B\nHope this helps.", rb) == ("", "")  # last line not an answer
    raw = _raw("it1", 0, reasoning="**Analyzing** summary (never used)", content=content, mode="visible")
    c = G.judge(tok, it, raw, 100, rb)
    assert c["reasoning_source"] == "visible" and c["keeper_ok"]
    assert c["text"] == "<think>\nStep 1: the text says y.\nStep 2: so B.\n</think>\n\n**Answer: B**"
    bad = G.judge(tok, it, _raw("it1", 1, content="Answer: B", mode="visible"), 100, rb)  # no reasoning lines
    assert not bad["finished"]
    assert G.VISIBLE_INSTRUCTION.startswith("\n\n") and '"Answer: X"' in G.VISIBLE_INSTRUCTION
