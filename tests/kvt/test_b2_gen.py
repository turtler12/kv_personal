"""CPU tests of kvt/gen_math500.py and kvt/gen_bcb.py (pure parts: answer extraction, splits, score keys/merge)."""

import json
from pathlib import Path

import pytest

from kvt import gen_bcb as B
from kvt import gen_math500 as M


def test_last_boxed():
    assert M.last_boxed(r"so \boxed{\frac{1}{2}} and \boxed{3}") == "3"
    assert M.last_boxed(r"x = \boxed{\{1, 2\}}") == r"\{1, 2\}"
    assert M.last_boxed(r"\boxed{a{b}c}") == "a{b}c"
    assert M.last_boxed(r"answer $\boxed 5$.") == "5"
    assert M.last_boxed(r"\fbox{7}") == "7"
    assert M.last_boxed("no box") is None
    assert M.last_boxed(r"\boxed{unclosed") is None


def test_strata_alloc():
    a = M.strata_alloc({"a": 50, "b": 30, "c": 20}, 10)
    assert a == {"a": 5, "b": 3, "c": 2}
    a = M.strata_alloc({"a": 1, "b": 1, "c": 1}, 2)
    assert sum(a.values()) == 2 and a == {"a": 1, "b": 1, "c": 0}


def _row(i, subj, lvl, prob, sol=r"\boxed{1}"):
    return {"id": f"math-{subj}-{i:04d}", "subject": subj, "level": lvl, "problem": prob, "solution": sol}


def test_split_pool():
    rows = [_row(i, s, f"Level {1 + i % 5}", f"problem {s} {i}") for s in ("algebra", "geometry") for i in range(100)]
    rows.append(_row(500, "algebra", "Level 1", "Problem   ALGEBRA 3"))  # whitespace/case duplicate of id 3
    rows.append(_row(501, "algebra", "Level 1", "an eval problem"))      # eval overlap
    rows.append(_row(502, "algebra", "Level 1", "nobox", sol="answer is 3"))
    sp = M.split_pool(rows, ["An  eval problem"], n_val=20)
    assert sp["no_box"] == ["math-algebra-0502"]
    assert sp["eval_overlap"] == ["math-algebra-0501"]
    assert sp["duplicates"] == ["math-algebra-0500"]
    assert len(sp["kept"]) == 200 and len(sp["val_ids"]) == 20
    subj = [i.split("-")[1] for i in sp["val_ids"]]
    assert subj.count("algebra") == 10  # stratified
    assert M.split_pool(rows, ["An  eval problem"], n_val=20)["val_ids"] == sp["val_ids"]  # deterministic


def test_answer_key():
    class It:
        answer = r"... so the answer is \boxed{42}."
    assert M.answer_key("math500_task_val", It) == "42"
    It.answer = "42"
    assert M.answer_key("math500", It) == "42"


def test_task_groups_and_splits(monkeypatch):
    std = frozenset({"os", "re", "json"})
    libs = {"t1": ["numpy", "pandas", "os"], "t2": ["numpy"], "t3": ["pandas", "rarelib"], "t4": ["os", "re"],
            "t5": ["re"], "t6": []}
    monkeypatch.setattr(B, "CORE_FRAC", 1.1)  # no core library
    g = B.task_groups(libs, std=std)
    # counts: numpy 2, pandas 2, rarelib 1, os 2, re 2
    assert g == {"t1": "numpy", "t2": "numpy", "t3": "rarelib", "t4": "std:os", "t5": "std:re", "t6": "_none"}
    monkeypatch.setattr(B, "CORE_FRAC", 0.3)  # numpy, pandas (2/6) are core
    g = B.task_groups(libs, std=std)
    assert g == {"t1": "core:os", "t2": "core:numpy", "t3": "rarelib", "t4": "std:os", "t5": "std:re", "t6": "_none"}
    monkeypatch.setattr(B, "BIG_GROUP", 2)
    assert B.assign_splits({"a": "big", "b": "big", "c": "big", "d": "s"})["big"] == "train"
    monkeypatch.setattr(B, "BIG_GROUP", 60)
    monkeypatch.setattr(B, "EVAL_TARGET", 3)
    monkeypatch.setattr(B, "EVAL_MAX", 3)
    monkeypatch.setattr(B, "VAL_TARGET", 1)
    monkeypatch.setattr(B, "VAL_MAX", 1)
    sp = B.assign_splits({f"t{i}": f"g{i % 4}" for i in range(12)})  # 4 groups x 3
    assert sorted(sp.values()).count("eval") == 1 and set(sp.values()) <= {"eval", "val", "train"}
    assert "val" not in sp.values()  # every group has 3 tasks > VAL_MAX


def test_gold_text_shape():
    r = {"complete_prompt": 'import os\ndef task_func(x):\n    """doc"""\n', "canonical_solution": "    return x\n"}
    t = B.gold_text(r)
    assert t.startswith("```python\nimport os\n") and t.endswith("    return x\n```")
    assert B.context_of(r) == '```python\nimport os\ndef task_func(x):\n    """doc"""\n```'


@pytest.mark.parametrize("mod", [M, B])
def test_scores_keyed_by_scorer_and_merged(tmp_path, monkeypatch, mod):
    monkeypatch.setattr(mod, "scorer_key", lambda: "v-test+env-abc")
    first = tmp_path / "A-x.jsonl"
    retry = tmp_path / "A-r.jsonl"
    hdr = {"settings": {"bench": "math500" if mod is M else "bcb"}}
    first.write_text("\n".join(json.dumps(x) for x in [hdr,
        {"id": "a", "text": "ta", "finished": True, "looped": False, "pred": "ta", "correct": True},
        {"id": "b", "text": "tb", "finished": False, "looped": False, "pred": None, "correct": False}]) + "\n")
    retry.write_text("\n".join(json.dumps(x) for x in [hdr,
        {"id": "b", "text": "tb2", "finished": True, "looped": False, "pred": "x", "correct": True}]) + "\n")
    sp = mod.scores_path(first)
    sp.parent.mkdir()
    sha = mod._sha
    sp.write_text("\n".join(json.dumps(x) for x in [
        {"id": "a", "text_sha256": sha("ta"), "scorer": "v-old", "pass": False, "kind": "ok"},  # other key: ignored
        {"id": "a", "text_sha256": sha("ta"), "scorer": "v-test+env-abc", "pass": True, "kind": "ok"},
        {"id": "b", "text_sha256": sha("tb"), "scorer": "v-test+env-abc", "pass": False, "kind": "out_of_budget"}]) + "\n")
    with pytest.raises(KeyError):
        mod.arm_scores(first, retry)  # retry row unscored
    mod.scores_path(retry).write_text(json.dumps(
        {"id": "b", "text_sha256": sha("tb2"), "scorer": "v-test+env-abc", "pass": True, "kind": "ok"}) + "\n")
    out = mod.arm_scores(first, retry)
    assert out["a"]["pass"] is True and out["b"]["pass"] is True and out["b"]["retried"]
    monkeypatch.setattr(mod, "scorer_key", lambda: "v-new+env-zzz")  # a new scorer env never reuses old rows
    with pytest.raises(KeyError):
        mod.arm_scores(first, retry)
