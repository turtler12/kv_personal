import json

from kvt.reason import OUTCOMES, ReasonItem, outcome, read_results
from kvt.reason_benches import _letter


def _row(text, *, finished=True, looped=False, gold="B"):
    return {"id": "q1", "text": text, "finished": finished, "looped": looped, "gold": gold, "pred": None,
            "correct": False}


def test_outcome_classes():
    assert outcome({"finished": False, "looped": True, "pred": None, "correct": False}) == "looped"
    assert outcome({"finished": False, "looped": False, "pred": None, "correct": False}) == "out_of_budget"
    assert outcome({"finished": True, "looped": False, "pred": None, "correct": False}) == "unparseable"
    assert outcome({"finished": True, "looped": False, "pred": "B", "correct": True}) == "correct"
    assert outcome({"finished": True, "looped": False, "pred": "C", "correct": False}) == "wrong"
    assert outcome({"finished": True, "pred": "B", "correct": True}) == "correct"  # old rows: no "looped" key


def test_read_results_reextracts_and_classifies(tmp_path):
    from kvt.reason import ReasonBench

    bench = ReasonBench(name="t", load=lambda: [], extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
                        check=lambda pred, it: pred == it.answer)
    rows = {"ok": _row("<think>x</think>\n\nAnswer: B<|im_end|>"),
            "bad": _row("<think>x</think>\n\nAnswer: C<|im_end|>"),
            "none": _row("<think>x</think>\n\nI am not sure.<|im_end|>"),
            "loop": _row("ab ab ab", finished=False, looped=True),
            "budget": _row("<think>still going", finished=False)}
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps({**r, "id": k}) + "\n" for k, r in rows.items()))
    items = {k: ReasonItem(id=k, context="", question="", answer="B") for k in rows}
    res = read_results(path, bench, items)
    got = {k: (r["outcome"], r["correct"]) for k, r in res.items()}
    assert got == {"ok": ("correct", True), "bad": ("wrong", False), "none": ("unparseable", False),
                   "loop": ("looped", False), "budget": ("out_of_budget", False)}
    assert set(o for o, _ in got.values()) == set(OUTCOMES)
