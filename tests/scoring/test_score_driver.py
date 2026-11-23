"""The score step: exact score-file path, incremental (only unscored (id, pass, text_sha) rows), kill-safe (rows
yielded before a crash are kept), shards, retry rows, and the header's harness-lock pin."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.analysis.results import read_scores, score_path
from kvt.config.load import load_evals, load_models
from kvt.evals.base import BenchItem
from kvt.scoring import base as scoring_base
from kvt.scoring.score import score_result
from kvt.store.rowlog import RowLogError
from tests.analysis.i_score_tree import RULES, native, row, write_result, write_scores

EVALS = load_evals()
MODELS = load_models()
SPEC = EVALS.evals["quality@on"]          # scorer = letter
ARM = native("qwen3-8b", "native:receiver")


def _items(n: int) -> dict[str, BenchItem]:
    return {f"q{i}": BenchItem(id=f"q{i}", doc=f"d{i // 3}", context="c", question="q", options=("a", "b"),
                               gold="B") for i in range(n)}


def _rows(n: int, start: int = 0) -> list:
    return [row(f"q{i}", doc=f"d{i // 3}", text=f"<think>t{i}</think>\n\nAnswer: {'B' if i % 2 else 'A'}<|im_end|>")
            for i in range(start, n)]


def test_incremental_and_retry(tmp_path: Path) -> None:
    rows = _rows(6) + [row("q0", pass_="retry", doc="d0", text="<think>r</think>\n\nAnswer: B<|im_end|>")]
    base = write_result(tmp_path, SPEC, ARM, MODELS, rows)
    s1 = score_result(SPEC, base, items=_items(6), rules=RULES)
    assert (s1.rows, s1.had, s1.new, s1.pending, s1.scorer) == (7, 0, 7, 0, "letter@v1")
    assert s1.path == score_path(base, "letter@v1")
    assert s1.path.parent.name == f"{base.name.removesuffix('.jsonl')}.scores"
    head, srows = read_scores(s1.path)
    assert head["result_key"] == base.name.removesuffix(".jsonl") and head["harness_lock"] is None
    assert head["settings"] == {}                                     # letter has no [scorers.letter] settings
    assert "q0|retry|" + next(r["text_sha"] for r in srows.values() if r["pass"] == "retry") in srows
    s2 = score_result(SPEC, base, items=_items(6), rules=RULES)
    assert (s2.had, s2.new) == (7, 0)
    write_result(tmp_path, SPEC, ARM, MODELS, _rows(9, 6))            # the file grows: only new rows are scored
    s3 = score_result(SPEC, base, items=_items(9), rules=RULES, ids={"q6", "q7"})
    assert (s3.rows, s3.new) == (2, 2)


def test_exact_row_selector_scores_only_selected_retry(tmp_path: Path) -> None:
    rows = _rows(2) + [row("q0", pass_="retry", doc="d0", text="<think>r</think>\n\nAnswer: B<|im_end|>")]
    base = write_result(tmp_path, SPEC, ARM, MODELS, rows)

    summary = score_result(SPEC, base, items=_items(2), rules=RULES, rids={"q0|retry", "q1|first"})

    assert (summary.rows, summary.new, summary.pending) == (2, 2, 0)
    _, scores = read_scores(summary.path)
    assert {row["pass"] for row in scores.values()} == {"first", "retry"}
    assert all(not key.startswith("q0|first|") for key in scores)


def test_shards_are_scored(tmp_path: Path) -> None:
    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(2), shard=0, n_shards=2)
    write_result(tmp_path, SPEC, ARM, MODELS, _rows(4, 2), shard=1, n_shards=2)
    assert not base.exists()
    assert score_result(SPEC, base, items=_items(4), rules=RULES).new == 4


def test_kill_mid_scoring_keeps_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(6))
    real = scoring_base.scorer_fn("letter")

    def dying(rows, items, **kw) -> Iterator:  # noqa: ANN001
        for k, sr in enumerate(real(rows, items, **kw)):
            if k == 3:
                raise KeyboardInterrupt
            yield sr

    monkeypatch.setitem(scoring_base._SCORE_FNS, "letter", dying)
    with pytest.raises(KeyboardInterrupt):
        score_result(SPEC, base, items=_items(6), rules=RULES)
    assert len(read_scores(score_path(base, "letter@v1"))[1]) == 3
    monkeypatch.setitem(scoring_base._SCORE_FNS, "letter", real)
    s = score_result(SPEC, base, items=_items(6), rules=RULES)
    assert (s.had, s.new, s.pending) == (3, 3, 0)


def test_lock_pins_environment_settings_do_not(tmp_path: Path) -> None:
    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(2))
    write_scores(base, "letter@v1", [], lock="0123456789ab")
    with pytest.raises(RowLogError):
        score_result(SPEC, base, items=_items(2), rules=RULES)
    other = replace(RULES, scorers={**RULES.scorers, "letter": {"workers": 2}})
    base = write_result(tmp_path / "b", SPEC, ARM, MODELS, _rows(2))
    score_result(SPEC, base, items=_items(2), rules=RULES)
    s = score_result(SPEC, base, items=_items(2), rules=other)       # worker tuning resumes the same file
    assert (s.had, s.new) == (2, 0) and read_scores(s.path)[0]["settings"] == {}


def test_wrong_eval_and_unscored_eval(tmp_path: Path) -> None:
    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(2))
    with pytest.raises(ValueError):
        score_result(EVALS.evals["contractnli@on"], base, items=_items(2), rules=RULES)
    with pytest.raises(ValueError):
        score_result(EVALS.evals["quality@off"], base, items=_items(2), rules=RULES)


def test_score_node_done_needs_every_wanted_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial result file whose rows are all scored is not done while its eval still owes rows."""
    from kvt.pipeline import steps

    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(2))
    out = score_path(base, "letter@v1")
    assert not steps.scored(base, out)
    score_result(SPEC, base, items=_items(2), rules=RULES)
    assert steps.scored(base, out)
    body = object.__new__(steps.ScoreBody)
    monkeypatch.setattr(steps.ScoreBody, "_paths", lambda self: (base, out))
    monkeypatch.setattr(steps.EvalBody, "done", lambda self: False)          # the eval still owes rows
    assert not body.done()
    monkeypatch.setattr(steps.EvalBody, "done", lambda self: True)
    assert body.done()
    write_result(tmp_path, SPEC, ARM, MODELS, _rows(3, 2))                   # a new unscored row
    assert not body.done()


def test_lenient_side_score_is_its_own_file(tmp_path: Path) -> None:
    """``lenient=True`` writes ``math500_lenient@v1`` beside the strict file, never the strict one; others refuse."""
    from tests.analysis.i_score_tree import link_venv

    spec = EVALS.evals["math500@off"]
    items = {i: BenchItem(id=i, doc="d0", context="", question="q", options=(), gold="60") for i in ("m0", "m1")}
    base = write_result(tmp_path, spec, ARM, MODELS, [row("m0", text="So 60 people.<|im_end|>"),
                                                      row("m1", text="\\boxed{60}<|im_end|>")])
    env = link_venv(tmp_path / "mvenv")
    s = score_result(spec, base, items=items, rules=RULES, harness=env, lenient=True)
    assert (s.scorer, s.new, s.path) == ("math500_lenient@v1", 2, score_path(base, "math500_lenient@v1"))
    assert not score_path(base, "math500@v1").exists()
    assert all(r["correct"] for r in read_scores(s.path)[1].values())
    assert read_scores(s.path)[0]["scorer"] == "math500_lenient@v1"
    assert score_result(spec, base, items=items, rules=RULES, harness=env, lenient=True).new == 0
    with pytest.raises(ValueError, match="no lenient score"):
        score_result(SPEC, write_result(tmp_path, SPEC, ARM, MODELS, _rows(2)), items=_items(2), rules=RULES,
                     lenient=True)
