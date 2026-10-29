"""The result reader: exact paths, shards, retry merge, score join (by id, pass, text sha), pending counts, env, and
the paired item order / clusters."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from kvt.analysis.results import ItemList, item_list_of, merge_retry, pairing, read_result, values
from kvt.config.load import load_evals, load_models
from kvt.evals.base import BenchItem, ScoreRow
from kvt.scoring.common import text_sha
from tests.analysis.i_score_tree import BENCH_VERSION, RULES, mapped, native, row, write_result, write_scores

EVALS = load_evals()
MODELS = load_models()


def _score(r, correct: bool, *, lock: str | None = None, scorer: str = "letter@v1") -> ScoreRow:  # noqa: ANN001
    return ScoreRow(id=r.id, pass_=r.pass_, text_sha=text_sha(r.text), scorer=scorer, harness_lock=lock,
                    correct=correct, score=float(correct))


def test_choice_values_shards_and_pending(tmp_path: Path) -> None:
    spec = EVALS.evals["quality@off"]
    arm = native("qwen3-1.7b", "native:source")
    rows = [row(f"q{i}", doc=f"d{i // 2}", finish=None, correct=bool(i % 2)) for i in range(4)]
    write_result(tmp_path, spec, arm, MODELS, rows[:2], shard=0, n_shards=2)
    write_result(tmp_path, spec, arm, MODELS, rows[2:], shard=1, n_shards=2)
    av = values(spec, arm, wanted=["q0", "q1", "q2", "q3", "q4"], models=MODELS, rules=RULES,
                bench_version=BENCH_VERSION, root=tmp_path)
    assert av.values == {"q0": 0.0, "q1": 1.0, "q2": 0.0, "q3": 1.0}
    assert av.pending == 1
    assert av.env["gpu"] == ["NVIDIA H200"] and av.env["backend"] == ["hf"] and av.env["code_commit"] == ["dd434e7e"]
    other = native("qwen3-4b", "native:receiver")          # another arm: another key, nothing there
    assert values(spec, other, wanted=["q0"], models=MODELS, rules=RULES, bench_version=BENCH_VERSION,
                  root=tmp_path).pending == 1


def test_shards_found_without_base_or_shard0(tmp_path: Path) -> None:
    spec = EVALS.evals["quality@off"]
    arm = native("qwen3-1.7b", "native:source")
    rows = [row(f"q{i}", doc=f"d{i}", finish=None, correct=True) for i in range(4)]
    write_result(tmp_path, spec, arm, MODELS, rows[:2], shard=1, n_shards=3)
    write_result(tmp_path, spec, arm, MODELS, rows[2:], shard=2, n_shards=3)
    av = values(spec, arm, wanted=["q0", "q1", "q2", "q3"], models=MODELS, rules=RULES,
                bench_version=BENCH_VERSION, root=tmp_path)
    assert sorted(av.values) == ["q0", "q1", "q2", "q3"] and av.pending == 0


def test_retry_merge_and_score_join(tmp_path: Path) -> None:
    spec = EVALS.evals["zebralogic@on"]
    arm = mapped("qwen3-1.7b__qwen3-4b", "qwen3-1.7b", "qwen3-4b")
    first = [row("a", text="A1", finish="length"), row("b", text="B1"), row("c", text="C1", finish="length"),
             row("d", text="D1", finish="length", looped=True), row("e", text="E1")]
    retry = [row("a", pass_="retry", text="A2"), row("d", pass_="retry", text="D2")]
    base = write_result(tmp_path, spec, arm, MODELS, first + retry)
    merged, firsts, waiting = merge_retry(read_result(base)[1])
    assert merged["a"].pass_ == "retry" and merged["d"].pass_ == "first"        # a looped first pass is final
    assert waiting == {"c"} and firsts["a"].text == "A1"
    scores = [_score(retry[0], True), _score(first[1], False), _score(first[2], False), _score(first[3], False),
              _score(first[0], False)]
    write_scores(base, "letter@v1", scores)
    av = values(spec, arm, wanted=["a", "b", "c", "d", "e"], models=MODELS, rules=RULES,
                bench_version=BENCH_VERSION, root=tmp_path)
    assert av.values == {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}     # e has no score row: pending
    assert av.pending == 1 and av.retry_pending == 1
    assert av.harness_locks == (None,)
    strict = replace(RULES, plot=replace(RULES.plot, require_retry_complete=True))
    av = values(spec, arm, wanted=["a", "b", "c", "d", "e"], models=MODELS, rules=strict,
                bench_version=BENCH_VERSION, root=tmp_path)
    assert "c" not in av.values and av.pending == 2 and av.retry_pending == 0   # c waits for its retry row


def test_out_of_budget_rows_are_final_without_a_retry_budget(tmp_path: Path) -> None:
    """Thinking-off generate evals have no ``budget_retry``: a length-cut first pass never waits for a retry."""
    spec = EVALS.evals["ruler@off"]
    assert spec.budget_retry is None
    arm = native("qwen3-4b", "native:receiver")
    base = write_result(tmp_path, spec, arm, MODELS, [row("a", text="A1", finish="length"), row("b", text="B1")])
    write_scores(base, "ruler@v1", [_score(row("a", text="A1", finish="length"), False), _score(row("b", text="B1"), True)])
    strict = replace(RULES, plot=replace(RULES.plot, require_retry_complete=True))
    for rules in (RULES, strict):
        av = values(spec, arm, wanted=["a", "b"], models=MODELS, rules=rules, bench_version=BENCH_VERSION,
                    root=tmp_path)
        assert av.values == {"a": 0.0, "b": 1.0} and av.retry_pending == 0 and av.pending == 0


def test_stale_text_is_not_matched(tmp_path: Path) -> None:
    spec = EVALS.evals["zebralogic@on"]
    arm = native("qwen3-4b", "native:receiver")
    base = write_result(tmp_path, spec, arm, MODELS, [row("a", text="new text")])
    write_scores(base, "letter@v1", [ScoreRow(id="a", pass_="first", text_sha=text_sha("old text"),
                                             scorer="letter@v1", harness_lock=None, correct=True, score=1.0)])
    av = values(spec, arm, wanted=["a"], models=MODELS, rules=RULES, bench_version=BENCH_VERSION, root=tmp_path)
    assert av.values == {} and av.pending == 1


def test_pairing_rules() -> None:
    items = item_list_of([BenchItem(id=i, doc=f"doc:{d}", context="c", question="q", options=("x", "y"), gold="x")
                          for i, d in (("z9", 1), ("a1", 2), ("m5", 1))])
    assert isinstance(items, ItemList)
    ids, cl = pairing(EVALS.evals["quality@on"], items, {"m5", "a1", "z9"})
    assert ids == ("z9", "a1", "m5") and cl == {"z9": "doc:1", "a1": "doc:2", "m5": "doc:1"}
    ids, cl = pairing(EVALS.evals["quality@on"], items, {"m5", "z9"})      # a subset keeps the canonical order
    assert ids == ("z9", "m5")
    ids, cl = pairing(EVALS.evals["hellaswag@off"], items, {"z9", "a1"})  # short QA: sorted ids, each its own cluster
    assert ids == ("a1", "z9") and cl == {"a1": "a1", "z9": "z9"}
    with pytest.raises(KeyError):
        pairing(EVALS.evals["hellaswag@off"], items, {"nope"})


def test_too_long_rows_are_set_apart_not_pending(tmp_path: Path) -> None:
    spec = EVALS.evals["zebralogic@on"]
    arm = native("qwen3-1.7b", "native:source")
    rows = [row("a", text="A"), row("b", text="B"), row("c", text="C", finish="length"),
            replace(row("t", text=None), finish="too_long", text=None, gen_tokens=0)]
    base = write_result(tmp_path, spec, arm, MODELS, rows)
    merged, _, waiting = merge_retry(read_result(base)[1])
    assert merged["t"].finish == "too_long" and waiting == {"c"}
    write_scores(base, "letter@v1", [_score(r, True) for r in rows[:3]])
    av = values(spec, arm, wanted=["a", "b", "c", "t"], models=MODELS, rules=RULES, bench_version=BENCH_VERSION,
                root=tmp_path)
    assert av.too_long == {"t"} and sorted(av.values) == ["a", "b", "c"] and av.pending == 0
