"""An eval step's planned tokens size its layout only: its items are the pair walk's (same for every arm), a longer
item resizes the step or fails it loudly, and a result missing any of them is not done; an item too long for the
backend sizes nothing, stays in the decode (its too_long row) and needs no exported file."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import kvt.evals.benches as benches
import kvt.evals.lengths as lengths
import kvt.evals.run as evrun
import kvt.pipeline.steps as steps
import kvt.store.rowlog as rowlog
from kvt.evals.base import ResultRow
from kvt.evals.lengths import ItemLength
from kvt.models.placement import LayoutError
from kvt.pipeline.base import StepKey

WINDOW = 131072
NEED = {f"i{k}": 100_000 if k == 0 else 1_000 for k in range(100)}
ROWS: dict[str, dict[str, str]] = {}
LIMIT = {"tokens": 10**9}   # the arm's backend context (kvt.evals.lengths.request_limit)


@pytest.fixture
def body(monkeypatch: pytest.MonkeyPatch) -> steps.EvalBody:
    """A mapped LongBench-like node planned for 32768 tokens (lengths unknown at plan time); item i0 needs 100k."""
    items = [SimpleNamespace(id=i) for i in NEED]
    monkeypatch.setattr(steps, "eval_items_of", lambda ctx, spec, which: items)
    monkeypatch.setattr(steps, "pair_items_of", lambda ctx, spec, pair, n: (list(NEED), 0))
    monkeypatch.setattr(benches, "bench", lambda name: SimpleNamespace(version="v"))
    monkeypatch.setattr(lengths, "item_lengths", lambda spec, its, *a, **k: {i.id: ItemLength(0, 0, NEED[i.id])
                                                                            for i in its})

    def within_window(spec, its, arm, *, max_tokens=None, **k):  # noqa: ANN001, ANN202
        cap = WINDOW if max_tokens is None else min(WINDOW, max_tokens)
        return [it for it in its if NEED[it.id] <= cap]

    monkeypatch.setattr(lengths, "within_window", within_window)
    monkeypatch.setattr(lengths, "request_limit", lambda arm, models: LIMIT["tokens"])
    LIMIT["tokens"] = 10**9
    monkeypatch.setattr(steps.EvalBody, "score_inline", lambda self: None)
    monkeypatch.setattr(steps.EvalBody, "base", lambda self: Path("/nonexistent/r"))
    monkeypatch.setattr(rowlog, "read_with_shards", lambda base: ({}, ROWS))
    monkeypatch.setattr(ResultRow, "from_json", staticmethod(lambda r: r))
    ROWS.clear()
    b = object.__new__(steps.EvalBody)
    args = {"eval": "lb", "pair": "p", "arm": "map:m", "items": "eval", "n": 100, "tokens": 32768}
    b.node = SimpleNamespace(key=StepKey("eval", "p/map:m/lb/screen"), spec=SimpleNamespace(args=args))
    b.ctx = SimpleNamespace(cached=lambda key, make: make(), models={"rx": "RX", "sx": "SX"},
                            tokenizer=lambda m: None, rules=None)
    b.spec = SimpleNamespace(id="lb", bench="lb", budget_retry=None, mode="generate", strata=None)
    b.items, b.n, b.shard, b.n_shards, b.pair = "eval", 100, None, 1, None
    b._arm, b._scored_inline = SimpleNamespace(model="rx", source="sx", kind="mapped", label="map:m",
                                               backend=SimpleNamespace(spec_str=lambda: "hf")), False
    return b


def _run(body: steps.EvalBody, monkeypatch: pytest.MonkeyPatch, fits: int, got: dict[str, object]) -> None:
    got["sizes"] = []

    def loaded(self, arm, speed, tokens=None):  # noqa: ANN001, ANN202
        got["sizes"].append(tokens)   # type: ignore[union-attr]
        if tokens > fits:
            raise LayoutError(f"{tokens} tokens do not fit")
        return "loaded"

    monkeypatch.setattr(steps.EvalBody, "loaded", loaded)
    monkeypatch.setattr(evrun, "run_works", lambda works, arm, ld, **k: got.update(ids=works[0].ids))
    steps.EvalBody.run_group([body], SimpleNamespace(speed=None, log=lambda m: None))


def test_planned_tokens_never_cut_the_wanted_items(body: steps.EvalBody) -> None:
    assert body.tokens == 32768 and len(body.wanted()) == 100


def test_an_item_the_arm_cannot_run_fails_loudly(body: steps.EvalBody, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lengths, "within_window", lambda spec, its, arm, **k: [it for it in its if it.id != "i0"])
    with pytest.raises(ValueError, match="1 of 100 items do not fit arm map:m"):
        body.wanted()


def test_a_longer_item_resizes_the_step(body: steps.EvalBody, monkeypatch: pytest.MonkeyPatch) -> None:
    got: dict[str, object] = {}
    _run(body, monkeypatch, fits=WINDOW, got=got)
    assert got["sizes"] == [100_000] and "i0" in got["ids"] and len(got["ids"]) == 100   # type: ignore[arg-type]


def test_an_item_too_long_for_the_gpus_fails_the_step_after_the_rest(body: steps.EvalBody,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    got: dict[str, object] = {}
    with pytest.raises(ValueError, match="1 wanted item"):
        _run(body, monkeypatch, fits=32768, got=got)
    assert got["sizes"] == [100_000, 32768] and len(got["ids"]) == 99   # type: ignore[arg-type]


def test_done_is_false_while_a_wanted_item_has_no_row(body: steps.EvalBody) -> None:
    ROWS.update({f"{i}|first": {"rid": f"{i}|first"} for i in NEED if i != "i0"})   # the 32768-sized run's rows
    assert not body.done() and [it.id for it in body.todo()] == ["i0"]
    ROWS["i0|first"] = {"rid": "i0|first"}
    assert body.done()


def test_a_finished_long_item_does_not_resize_or_fail_the_step(body: steps.EvalBody,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    ROWS["i0|first"] = {"rid": "i0|first"}
    got: dict[str, object] = {}
    _run(body, monkeypatch, fits=32768, got=got)
    assert got["sizes"] == [32768] and len(got["ids"]) == 100   # type: ignore[arg-type]


def test_under_tp_a_longer_item_runs_the_rest_at_the_planned_size(body: steps.EvalBody,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """A TP layout never raises LayoutError, so a TP step stays at its planned size and reports the longer item."""
    from kvt.dist import tp

    monkeypatch.setattr(type(tp), "active", property(lambda self: True))
    got: dict[str, object] = {}
    with pytest.raises(ValueError, match="1 wanted item"):
        _run(body, monkeypatch, fits=WINDOW, got=got)
    assert got["sizes"] == [32768] and len(got["ids"]) == 99   # type: ignore[arg-type]


def test_a_too_long_item_sizes_nothing_and_stays_in_the_decode(body: steps.EvalBody,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    LIMIT["tokens"] = 50_000                      # i0 (100k) is beyond the backend: its decode writes a too_long row
    got: dict[str, object] = {}
    _run(body, monkeypatch, fits=32768, got=got)
    assert got["sizes"] == [32768] and len(got["ids"]) == 100 and "i0" in got["ids"]   # type: ignore[arg-type]
    assert [it.id for it in body.sent(body.todo())] == [i for i in NEED if i != "i0"]


def test_an_export_needs_no_file_for_a_too_long_item(body: steps.EvalBody, monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    import json

    exp = object.__new__(steps.ExportBody)
    exp.__dict__.update(body.__dict__)
    idx = tmp_path / "items-screen.json"
    monkeypatch.setattr(steps.ExportBody, "index_path", lambda self: idx)
    files = {i: f"{i}.safetensors" for i in NEED if i != "i0"}
    for f in files.values():
        (tmp_path / f).write_bytes(b"x")
    idx.write_text(json.dumps({"files": files, "deferred": 0}))
    assert not exp.done()                          # i0 fits the backend: its file is missing
    LIMIT["tokens"] = 50_000
    assert exp.done()
    ROWS.update({f"{i}|first": {"rid": f"{i}|first"} for i in files})   # every row that fits landed
    assert exp.done() and [it.id for it in exp.sent(exp.todo())] == []
