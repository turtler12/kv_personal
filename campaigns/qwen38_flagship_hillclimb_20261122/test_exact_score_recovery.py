from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import exact_score_recovery as tool
from kvt.evals.base import ResultRow
from kvt.pipeline.base import StepKey
from kvt.pipeline.steps import ScoreBody
from kvt.scoring.score import ScoreSummary


def _lock(path: Path, eval_id: str, ids: tuple[str, ...], *, n: int | None = None, schema: int = 2) -> Path:
    path.write_text(json.dumps({
        "schema_version": schema,
        "evals": {eval_id: {"n": len(ids) if n is None else n, "items": [{"id": item_id} for item_id in ids]}},
    }))
    return path


def _body(base: Path, eval_id: str, ids: tuple[str, ...], scorer: str = "exact@v1") -> ScoreBody:
    body = object.__new__(ScoreBody)
    body.spec = SimpleNamespace(id=eval_id)
    body.scorer = scorer
    body.ctx = SimpleNamespace(rules=object())
    body.node = SimpleNamespace(key=StepKey("score", f"{scorer}/{eval_id}"))
    body._paths = lambda: (base, base.parent / f"{base.stem}.scores" / f"{scorer}.jsonl")
    body.wanted = lambda: [SimpleNamespace(id=item_id) for item_id in ids]
    body.items_by_id = lambda: {item_id: SimpleNamespace(id=item_id) for item_id in ids}
    return body


def _row(
    item_id: str, *, pass_: str = "first", text: str | None = "answer", finish: str | None = "stop",
) -> ResultRow:
    return ResultRow.from_json({
        "rid": f"{item_id}|{pass_}", "id": item_id, "doc": item_id, "arm": "test", "pass": pass_,
        "pred": None, "gold": None, "correct": None, "score": None, "finish": finish, "looped": False,
        "think_closed": False, "think_tokens": 0, "gen_tokens": 1, "prompt_tokens": 1, "context_tokens": 0,
        "max_new": 1, "text": text, "gen_ids": None, "option_nll": None, "option_mass": None, "sampler": None,
    })


@pytest.mark.parametrize("eval_id", ["arc-challenge@letter", "mbpp@off", "math-500@off"])
def test_resolves_exact_generic_score_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eval_id: str,
) -> None:
    base = (tmp_path / f"{eval_id}.jsonl").resolve()
    body = _body(base, eval_id, ("a", "b"))
    key = StepKey("score", f"exact@v1/{eval_id}")
    monkeypatch.setattr(tool, "load_context", lambda path: object())
    monkeypatch.setattr(tool, "nodes", lambda ctx: SimpleNamespace(steps={key: SimpleNamespace(body=lambda: body)}))

    target = tool.resolve_target(tmp_path / "pipeline.toml", str(key), _lock(tmp_path / "lock.json", eval_id, ("a", "b")), base)

    assert target.body is body
    assert target.base == base
    assert target.score == base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    assert target.locked_ids == ("a", "b")


def test_resolve_rejects_nonexact_key_path_and_item_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eval_id, ids = "mbpp@off", ("a", "b")
    base = (tmp_path / "canonical.jsonl").resolve()
    body = _body(base, eval_id, ids)
    key = StepKey("score", "exact@v1/mbpp")
    monkeypatch.setattr(tool, "load_context", lambda path: object())
    monkeypatch.setattr(tool, "nodes", lambda ctx: SimpleNamespace(steps={key: SimpleNamespace(body=lambda: body)}))
    lock = _lock(tmp_path / "lock.json", eval_id, ("b", "a"))

    with pytest.raises(tool.ExactScoringError, match="ordered subset"):
        tool.resolve_target(tmp_path / "pipeline.toml", str(key), lock, base)
    with pytest.raises(tool.ExactScoringError, match="not canonical"):
        tool.resolve_target(tmp_path / "pipeline.toml", str(key), _lock(tmp_path / "lock2.json", eval_id, ids), tmp_path / "other.jsonl")
    with pytest.raises(tool.ExactScoringError, match="not found"):
        tool.resolve_target(tmp_path / "pipeline.toml", "score-missing", lock, base)


def test_resolves_arc_300_lock_from_broader_500_item_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eval_id = "arc-challenge@letter"
    pipeline_ids = tuple(f"arc-{index:03d}" for index in range(500))
    locked_ids = pipeline_ids[:300]
    base = (tmp_path / "arc.jsonl").resolve()
    body = _body(base, eval_id, pipeline_ids)
    key = StepKey("score", f"exact@v1/{eval_id}")
    monkeypatch.setattr(tool, "load_context", lambda path: object())
    monkeypatch.setattr(tool, "nodes", lambda ctx: SimpleNamespace(steps={key: SimpleNamespace(body=lambda: body)}))

    target = tool.resolve_target(
        tmp_path / "pipeline.toml", str(key), _lock(tmp_path / "lock.json", eval_id, locked_ids), base,
    )

    assert target.locked_ids == locked_ids


def test_resolve_rejects_lock_id_absent_from_broader_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eval_id = "arc-challenge@letter"
    base = (tmp_path / "arc.jsonl").resolve()
    body = _body(base, eval_id, ("a", "b", "c"))
    key = StepKey("score", f"exact@v1/{eval_id}")
    monkeypatch.setattr(tool, "load_context", lambda path: object())
    monkeypatch.setattr(tool, "nodes", lambda ctx: SimpleNamespace(steps={key: SimpleNamespace(body=lambda: body)}))

    with pytest.raises(tool.ExactScoringError, match="ordered subset"):
        tool.resolve_target(
            tmp_path / "pipeline.toml", str(key), _lock(tmp_path / "lock.json", eval_id, ("a", "missing")), base,
        )


@pytest.mark.parametrize("schema,n", [(1, 2), (2, 3)])
def test_lock_fails_closed_on_schema_or_count(tmp_path: Path, schema: int, n: int) -> None:
    with pytest.raises(tool.ExactScoringError):
        tool.load_locked_ids(_lock(tmp_path / "lock.json", "math-500@off", ("a", "b"), n=n, schema=schema), "math-500@off")


def test_base_requires_canonical_header_count_and_complete_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = (tmp_path / "result-key.jsonl").resolve()
    target = tool.ExactScoreTarget(_body(base, "arc@letter", ("a", "b")), base, tmp_path / "score.jsonl", ("a", "b"))

    monkeypatch.setattr(tool, "read_result", lambda path: (
        {"result_key": "result-key", "eval_id": "arc@letter"},
        {"a|first": _row("a"), "b|first": _row("b")},
    ))
    final_rows, accepted_rows = tool.validate_base(target)
    assert set(final_rows) == {"a", "b"}
    assert set(accepted_rows) == {"a|first", "b|first"}

    monkeypatch.setattr(tool, "read_result", lambda path: (
        {"result_key": "wrong", "eval_id": "arc@letter"}, {"a|first": _row("a"), "b|first": _row("b")},
    ))
    with pytest.raises(tool.ExactScoringError, match="result_key"):
        tool.validate_base(target)

    monkeypatch.setattr(tool, "read_result", lambda path: (
        {"result_key": "result-key", "eval_id": "arc@letter"}, {"a|first": _row("a")},
    ))
    with pytest.raises(tool.ExactScoringError, match="finished IDs are not exact"):
        tool.validate_base(target)

    monkeypatch.setattr(tool, "read_result", lambda path: (
        {"result_key": "result-key", "eval_id": "arc@letter"},
        {"a|first": _row("a"), "b|first": _row("b", finish=None)},
    ))
    with pytest.raises(tool.ExactScoringError, match="pending result rows"):
        tool.validate_base(target)


def test_run_is_incremental_and_rejects_pending_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = (tmp_path / "result-key.jsonl").resolve()
    body = _body(base, "math-500@off", ("a", "b"), "math@v2")
    score = base.parent / f"{base.stem}.scores" / "math@v2.jsonl"
    target = tool.ExactScoreTarget(body, base, score.resolve(), ("a", "b"))
    rows = {"a|first": _row("a"), "b|first": _row("b")}
    monkeypatch.setattr(tool, "read_result", lambda path: (
        {"result_key": "result-key", "eval_id": "math-500@off"}, rows,
    ))
    monkeypatch.setattr(tool, "read_scores", lambda path: (
        {"result_key": "result-key", "scorer": "math@v2"},
        {f"{row.id}|{row.pass_}|{tool.text_sha(row.text or '')}": {"score": 1.0} for row in rows.values()},
    ))
    calls: list[tuple[object, Path, object, object, object, object]] = []

    def score_result(
        spec: object, path: Path, *, items: object, rules: object, ids: object, rids: object,
    ) -> ScoreSummary:
        calls.append((spec, path, items, rules, ids, rids))
        return ScoreSummary(score, "math@v2", None, rows=2, had=1, new=1, pending=0)

    monkeypatch.setattr(tool, "score_result", score_result)
    summary = tool.run_exact_score(target)
    assert (summary.had, summary.new) == (1, 1)
    assert calls == [(body.spec, base, body.items_by_id(), body.ctx.rules, ("a", "b"), {"a|first", "b|first"})]

    monkeypatch.setattr(tool, "score_result", lambda *args, **kwargs: ScoreSummary(
        score, "math@v2", None, rows=2, had=1, new=0, pending=1,
    ))
    with pytest.raises(tool.ExactScoringError, match="unscored results remain"):
        tool.run_exact_score(target)


def test_rejects_extra_finished_and_existing_or_new_score_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = (tmp_path / "result-key.jsonl").resolve()
    body = _body(base, "arc-challenge@letter", ("a", "b", "extra"))
    score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    target = tool.ExactScoreTarget(body, base, score.resolve(), ("a", "b"))
    header = {"result_key": "result-key", "eval_id": "arc-challenge@letter"}
    rows = {"a|first": _row("a"), "b|first": _row("b"), "extra|first": _row("extra")}
    monkeypatch.setattr(tool, "read_result", lambda path: (header, rows))

    with pytest.raises(tool.ExactScoringError, match="finished IDs are not exact"):
        tool.validate_base(target)

    rows.pop("extra|first")
    score_header = {"result_key": "result-key", "scorer": "exact@v1"}
    wanted = {f"{row.id}|{row.pass_}|{tool.text_sha(row.text or '')}": {"score": 1.0} for row in rows.values()}
    extra_key = f"extra|first|{tool.text_sha('answer')}"
    monkeypatch.setattr(tool, "read_scores", lambda path: (score_header, {**wanted, extra_key: {}}))
    with pytest.raises(tool.ExactScoringError, match="score IDs are not exact"):
        tool.validate_score_ids(target, rows, rows, require_complete=False)
    with pytest.raises(tool.ExactScoringError, match="score IDs are not exact"):
        tool.validate_scores(target, ScoreSummary(score, "exact@v1", None, 2, 1, 1, 0), rows, rows)


def test_arc_like_retries_score_and_validate_only_final_selected_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = tuple(f"arc-{index:03d}" for index in range(300))
    retry_ids = set(ids[:11])
    base = (tmp_path / "result-key.jsonl").resolve()
    body = _body(base, "arc-challenge@letter", ids)
    score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    target = tool.ExactScoreTarget(body, base, score.resolve(), ids)
    rows = {f"{item_id}|first": _row(item_id, finish="length" if item_id in retry_ids else "stop") for item_id in ids}
    rows.update({f"{item_id}|retry": _row(item_id, pass_="retry", text="recovered") for item_id in retry_ids})
    header = {"result_key": "result-key", "eval_id": "arc-challenge@letter"}
    final_rows = {item_id: rows[f"{item_id}|{'retry' if item_id in retry_ids else 'first'}"] for item_id in ids}
    score_rows = {
        f"{row.id}|{row.pass_}|{tool.text_sha(row.text or '')}": {"score": 1.0} for row in rows.values()
    }
    monkeypatch.setattr(tool, "read_result", lambda path: (header, rows))
    monkeypatch.setattr(tool, "read_scores", lambda path: (
        {"result_key": "result-key", "scorer": "exact@v1"}, score_rows,
    ))
    calls: list[set[str]] = []

    def score_result(*args: object, **kwargs: object) -> ScoreSummary:
        calls.append(set(kwargs["rids"]))
        return ScoreSummary(score, "exact@v1", None, rows=300, had=300, new=0, pending=0)

    monkeypatch.setattr(tool, "score_result", score_result)
    tool.run_exact_score(target)

    assert len(rows) == 311
    assert len(score_rows) == 311
    assert calls == [{row.rid for row in final_rows.values()}]
    assert all(f"{item_id}|first" not in calls[0] for item_id in retry_ids)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("unknown_pass", "extra"),
        ("wrong_hash", "extra"),
        ("missing_final", "missing"),
        ("nonfinite_final", "invalid"),
    ],
)
def test_retry_score_provenance_still_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, match: str,
) -> None:
    base = (tmp_path / "result-key.jsonl").resolve()
    body = _body(base, "arc@letter", ("a", "b"))
    score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    target = tool.ExactScoreTarget(body, base, score.resolve(), ("a", "b"))
    rows = {
        "a|first": _row("a", finish="length"),
        "a|retry": _row("a", pass_="retry", text="recovered"),
        "b|first": _row("b"),
    }
    final_rows = {"a": rows["a|retry"], "b": rows["b|first"]}
    scores = {
        f"{row.id}|{row.pass_}|{tool.text_sha(row.text or '')}": {"score": 1.0}
        for row in rows.values()
    }
    if mutation == "unknown_pass":
        scores[f"a|third|{tool.text_sha('recovered')}"] = {"score": 1.0}
    elif mutation == "wrong_hash":
        scores["a|first|wrong-hash"] = {"score": 1.0}
    elif mutation == "missing_final":
        del scores[f"a|retry|{tool.text_sha('recovered')}"]
    else:
        scores[f"a|retry|{tool.text_sha('recovered')}"] = {"score": float("nan")}
    monkeypatch.setattr(tool, "read_scores", lambda path: (
        {"result_key": "result-key", "scorer": "exact@v1"}, scores,
    ))

    with pytest.raises(tool.ExactScoringError, match=match):
        tool.validate_score_ids(target, final_rows, rows, require_complete=True)


@pytest.mark.parametrize("case", ["dangling", "pending_retry", "extra_retry", "duplicate_first"])
def test_retry_rows_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    base = (tmp_path / "result-key.jsonl").resolve()
    target = tool.ExactScoreTarget(_body(base, "arc@letter", ("a", "b")), base, tmp_path / "score.jsonl", ("a", "b"))
    rows = {"a|first": _row("a", finish="length"), "b|first": _row("b")}
    if case == "dangling":
        pass
    elif case == "pending_retry":
        rows["a|retry"] = _row("a", pass_="retry", finish=None)
    elif case == "extra_retry":
        rows["a|retry"] = _row("a", pass_="retry")
        rows["b|retry"] = _row("b", pass_="retry")
    else:
        duplicate = SimpleNamespace(id="a", rid="a|first-duplicate", pass_="first", looped=False, finish="stop")
        rows[duplicate.rid] = duplicate
    monkeypatch.setattr(tool, "read_result", lambda path: (
        {"result_key": "result-key", "eval_id": "arc@letter"}, rows,
    ))

    with pytest.raises(tool.ExactScoringError):
        tool.validate_base(target)
