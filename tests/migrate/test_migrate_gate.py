"""The bitwise gate's plumbing: the old-side collector in its own process (a stand-in old ``receiver_sweep_table``
module on its PYTHONPATH, never the new kvt), placeholder / overlay handling, and the exact bar comparison."""

from __future__ import annotations

import sys
from pathlib import Path

from kvt.migrate import gate
from kvt.migrate.spec import Manifest, PlotOfRecord, load_manifest

FAKE_TABLE = '''
def bench_items(regime, bench, n=None):
    return ["a", "b", "c"], {"a": "d1", "b": "d1", "c": "d2"}

def collect(regime, bench, models, maps, ids=None):
    return {"arms": {"X": {"a": 1.0, "b": 0.0, "c": 1.0}, "Y": {"a": 1.0, "b": 1.0, "c": 1.0}}, "notes": {}}

def analyze(regime, bench, models, maps, n=None):
    return {"n": 3, "clusters": 2, "acc": {"X": {"est": 2 / 3, "lo": 0.5, "hi": 1.0, "n": 3, "clusters": 2},
                                           "Y": {"est": 1.0, "lo": 1.0, "hi": 1.0, "n": 3, "clusters": 2}}}

def main(argv):
    import os
    assert os.environ["KVT_REASON_ROOT"].endswith("overlay/reason")
    analyze("off", "quality_d50q10", ["X", "Y"], {})
'''


def _plot(**kw) -> PlotOfRecord:  # noqa: ANN003
    base = dict(name="t", tool="receiver_sweep_table", argv=(), env={"KVT_REASON_ROOT": "{overlay:reason}"},
                kind="pair", pair="ernie-0.3b__ernie-21b", source=None, receivers=(), map=None, maps=("sup1k",),
                controls=(), arms={"X": "native:source", "Y": "map:sup1k"}, groups={},
                overlay={"reason": ("study/reason", "main/reason")}, fetch=())
    base.update(kw)
    return PlotOfRecord(**base)


def _man() -> Manifest:
    real = load_manifest()
    return Manifest(legacy_root=Path("/x"), models=real.models, benches=real.benches, studies=(), answers=(),
                    stats=())


def _new(mean: float = 2 / 3, sha: str | None = None) -> dict:
    from kvt.analysis.stats import items_sha

    s = sha or items_sha(["a", "b", "c"])
    return {"groups": [{"eval": "quality_off", "bars": [
        {"arm": "native:source", "status": "ok", "stat": {"n": 3, "mean": mean, "lo": 0.5, "hi": 1.0, "items_sha": s}},
        {"arm": "map:sup1k", "status": "ok", "stat": {"n": 3, "mean": 1.0, "lo": 1.0, "hi": 1.0, "items_sha": s}},
        {"arm": "native:receiver", "status": "ok", "stat": {"n": 3, "mean": 0.5, "lo": 0.0, "hi": 1.0,
                                                            "items_sha": s}}],
                        "qonly": None}]}


def test_old_collector_process_and_compare(tmp_path: Path) -> None:
    ref = tmp_path / "kvt_ref"
    (ref / "tools").mkdir(parents=True)
    (ref / "tools" / "receiver_sweep_table.py").write_text(FAKE_TABLE)
    mirror = tmp_path / "mirror"
    for root, name in (("study/reason", "x.jsonl"), ("main/reason", "x.jsonl"), ("main/reason", "y.jsonl")):
        (mirror / root).mkdir(parents=True, exist_ok=True)
        (mirror / root / name).write_text(root)
    plot = _plot()
    old = gate.run_old(plot, old_python=Path(sys.executable), kvt_ref=ref, mirror=mirror, workdir=tmp_path / "w")
    assert old["groups"]["off/quality_d50q10"]["n"] == 3
    overlay = tmp_path / "w" / "overlay" / "reason"
    assert (overlay / "x.jsonl").read_text() == "study/reason" and (overlay / "y.jsonl").exists()   # first root wins
    res = gate.compare(_man(), plot, old, _new())
    assert res["failed"] == 0 and res["ok"] == 2 and res["new_bars_without_old"] == ["quality_off:native:receiver"]
    bad = gate.compare(_man(), plot, old, _new(mean=0.6))
    assert bad["failed"] == 1 and bad["checks"][0]["mismatches"] == ["mean"]


def test_group_mapping_and_missing_bars() -> None:
    man, plot = _man(), _plot()
    assert gate.old_to_eval(man, plot, "off/quality_d50q10_bos") == "quality_off"
    assert gate.old_to_eval(man, plot, "on/quality_d50q10_think") == "quality_think"
    assert gate.old_to_eval(man, _plot(groups={"on/x": "zebralogic"}), "on/x") == "zebralogic"
    old = {"groups": {"off/quality_d50q10": {"n": 3, "ids_sha": "s", "rows": [
        {"arm": "Z", "label": "z", "est": 1.0, "lo": 1.0, "hi": 1.0, "n": 3}]}}}
    res = gate.compare(man, plot, old, _new())
    assert res["failed"] == 1 and res["checks"][0]["new_arm"] is None
    nan = float("nan")
    assert gate._same(nan, None) and not gate._same(0.5, None)
