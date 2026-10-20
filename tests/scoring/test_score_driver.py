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
SPEC = EVALS.evals["quality_think"]          # scorer = letter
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


def test_lock_and_settings_pin_refuse_other_environment(tmp_path: Path) -> None:
    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(2))
    write_scores(base, "letter@v1", [], lock="0123456789ab")
    with pytest.raises(RowLogError):
        score_result(SPEC, base, items=_items(2), rules=RULES)
    other = replace(RULES, scorers={**RULES.scorers, "letter": {"workers": 2}})
    base = write_result(tmp_path / "b", SPEC, ARM, MODELS, _rows(2))
    score_result(SPEC, base, items=_items(2), rules=RULES)
    with pytest.raises(RowLogError):                                  # other settings never mix into one file
        score_result(SPEC, base, items=_items(2), rules=other)


def test_wrong_eval_and_unscored_eval(tmp_path: Path) -> None:
    base = write_result(tmp_path, SPEC, ARM, MODELS, _rows(2))
    with pytest.raises(ValueError):
        score_result(EVALS.evals["contractnli_think"], base, items=_items(2), rules=RULES)
    with pytest.raises(ValueError):
        score_result(EVALS.evals["quality_off"], base, items=_items(2), rules=RULES)
