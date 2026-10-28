"""Sanity anchors of the plot: a map cell above the receiver native's CI, or within it on >= ``anchor_min_evals``
evals, and a map significantly below the source native are flagged (bar flags, CSV ``flags``, the table's
``anchors``, ``kvt compare``, ``kvt status`` alerts); flags never change a number."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from kvt.analysis.plot import (
    ABOVE_RECEIVER,
    BELOW_SOURCE,
    NEAR_RECEIVER,
    Bar,
    Group,
    anchor_flags,
    build_table,
    compare,
    plot,
    read_csv,
)
from kvt.analysis.stats import Stat
from tests.analysis.test_plot import EVAL_IDS, PAIR, RULES, _arms, _fill, _inputs, _pipeline

PAIRS = {"p": ("src", "rcv", 0)}


def _bar(arm: str, role: str, mean: float, lo: float, hi: float, vs_src: tuple[float, float] | None = None) -> Bar:
    diffs = {} if vs_src is None else {"vs native:src": Stat(n=50, mean=sum(vs_src) / 2, lo=vs_src[0], hi=vs_src[1],
                                                             items_sha="x")}
    return Bar(arm=arm, pair="p", role=role, label=arm, face="", edge="", hatch="", status="ok", env={},
               stat=Stat(n=50, mean=mean, lo=lo, hi=hi, items_sha="x"), diffs=diffs)


def _group(eid: str, *bars: Bar, category: str | None = None) -> Group:
    return Group(eval_id=eid, label=eid, detail="", dataset=eid, section="short context", reasoning=False,
                 output="short", n=50, N=50, clusters=10, chance=None, bars=bars, qonly=(), scorer=None,
                 harness_lock=None, note="", category=category)


def _cells(mine: list[tuple[float, tuple[float, float] | None]], rcv=(0.8, 0.7, 0.9)) -> list[Group]:  # noqa: ANN001
    return [_group(f"e{i}@off", _bar("native:src", "source", 0.5, 0.4, 0.6),
                   _bar("map:m@p", "map", m, m - .1, m + .1, d), _bar("native:rcv", "receiver", *rcv))
            for i, (m, d) in enumerate(mine)]


def _flags(groups: list[Group]) -> list[tuple[str, ...]]:
    return [g.bars[1].flags for g in groups]


def test_near_the_receiver_on_enough_evals_is_flagged() -> None:
    near = [(0.75, None), (0.85, None)]
    got, lines = anchor_flags(_cells(near), PAIRS, 3)
    assert _flags(got) == [(), ()] and lines == []             # 2 evals within the CI: not flagged
    got, lines = anchor_flags(_cells([*near, (0.6, None), (0.72, None)]), PAIRS, 3)
    want = f"{NEAR_RECEIVER} (3 evals at or above it)"
    assert _flags(got) == [(want,), (want,), (), (want,)]
    assert len(lines) == 3 and all("injection missing?" in ln and "receiver native 0.800" in ln for ln in lines)


def test_above_the_receiver_is_flagged_alone_and_counts_as_near() -> None:
    got, _ = anchor_flags(_cells([(0.95, None)]), PAIRS, 3)
    assert _flags(got) == [(ABOVE_RECEIVER,)]
    got, _ = anchor_flags(_cells([(0.95, None), (0.75, None), (0.85, None)]), PAIRS, 3)
    assert _flags(got)[0] == (ABOVE_RECEIVER,) and all(f and f[0].startswith(NEAR_RECEIVER) for f in _flags(got)[1:])


def test_below_the_source_needs_a_significant_paired_diff() -> None:
    got, lines = anchor_flags(_cells([(0.3, (-0.3, -0.1)), (0.45, (-0.2, 0.05))]), PAIRS, 3)
    assert _flags(got) == [(BELOW_SOURCE,), ()]
    assert lines == ["map:m@p on e0@off: below source native (paired diff -0.200 [-0.300, -0.100])"]


def test_flags_change_nothing_else_and_skip_breakdowns() -> None:
    groups = _cells([(0.95, (-0.3, -0.1))])
    got, _ = anchor_flags(groups, PAIRS, 3)
    assert got[0].bars[1].flags == (ABOVE_RECEIVER, BELOW_SOURCE)
    assert dataclasses.replace(got[0].bars[1], flags=()) == groups[0].bars[1] and got[0].bars[0] == groups[0].bars[0]
    split = [dataclasses.replace(g, category="small") for g in groups]
    assert anchor_flags(split, PAIRS, 1) == (split, [])


def test_plot_csv_compare_and_status_carry_the_flags(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """A map scoring like the receiver native on every eval (injection missing) through the real table."""
    assert RULES.plot.anchor_min_evals == 3
    arms = _arms()
    for k, eid in enumerate(EVAL_IDS):
        for name in ("src", "map", "recv"):
            _fill(tmp_path, eid, arms[name], {"src": 0.3, "map": 0.8, "recv": 0.8}[name],
                  seed=10 * k + (5 if name == "src" else 0), lock="a" * 12 if eid == "deveval@off" else None)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    maps = [b for g in t.groups for b in g.bars if b.role == "map"]
    assert len(maps) == len(EVAL_IDS) and all(b.flags and b.flags[0].startswith(NEAR_RECEIVER) for b in maps)
    assert len(t.anchors) == len(EVAL_IDS) and t.to_json()["anchors"] == list(t.anchors)
    recv = [b for g in t.groups for b in g.bars if b.role == "receiver"]
    assert [b.stat.mean for b in maps] == [b.stat.mean for b in recv]   # same seeds: the map's rows = the receiver's
    from kvt import paths
    from kvt.pipeline import status

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    out = plot(pipe.plots[0], pipe, phase="full", out=paths.hot(paths.run_plot_rel("fixture", "fixture-pair", "full")),
               inputs=_inputs(tmp_path))
    _, rows = read_csv(out.with_suffix(".csv"))
    assert all(r["flags"].startswith(NEAR_RECEIVER) for r in rows if r["role"] == "map")
    assert all(r["flags"] == "" for r in rows if r["role"] != "map")
    assert sum("FLAG" in ln for ln in compare(t, _inputs(tmp_path))) == len(EVAL_IDS)
    got = status.plot_anchors("fixture", "hot")
    assert got == [f"plot fixture-pair-full: {a}" for a in json.loads(out.with_suffix(".json").read_text())["anchors"]]
    assert len(got) == len(EVAL_IDS) and status.plot_anchors("fixture", "") == []
    assert PAIR in t.pairs
