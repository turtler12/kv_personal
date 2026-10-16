"""tools/generic_screen.py: prefix pairing, partial arms, stratified supergroup statistics, queue lines, gen plug-in.

CPU only, synthetic scores (no models, no datasets, no stores)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import generic_screen as GS  # noqa: E402
import reason_ci as RC  # noqa: E402

NB = 2000


def _bd(n_items=80, N=50, docs=8, seed=0):
    rng = np.random.default_rng(seed)
    order = [f"q{i:03d}" for i in range(n_items)]
    clusters = {i: f"d{j % docs}" for j, i in enumerate(order)}
    bd = GS.BenchData("bench", "on", order, clusters, N)
    bd.scores = {
        "A": {i: float(rng.random() < 0.4) for i in order},  # more items than the screen (natives' full set)
        "B": {i: float(rng.random() < 0.7) for i in order[:N]},
        "x": {i: float(rng.random() < 0.6) for i in order[:30]},  # partial: 30 of 50
        "gap": {i: 1.0 for i in order if i != order[12]},  # hole at item 12 -> prefix cover 12
        "none": {},
    }
    return bd


def test_prefix_cover_and_cap():
    bd = _bd()
    assert bd.cover("A") == 50  # capped at the screen N even though A has 80
    assert bd.cover("B") == 50 and bd.complete("B")
    assert bd.cover("x") == 30 and not bd.complete("x")
    assert bd.cover("gap") == 12  # a later item never counts past a hole in the canonical order
    assert bd.cover("none") == 0 and bd.cover("missing") == 0
    assert bd.paired_n("A", "B") == 50 and bd.paired_n("A", "x") == 30 and bd.paired_n("x", "gap") == 12


def test_delta_is_paired_on_the_common_prefix():
    bd = _bd()
    d, n = bd.delta("x", "A", n_boot=NB)
    assert n == 30
    ids = bd.order[:30]
    ref = RC.ClusterBoot([bd.clusters[i] for i in ids], n_boot=NB, seed=0).mean(
        np.array([bd.scores["x"][i] - bd.scores["A"][i] for i in ids]))
    np.testing.assert_allclose([d.est, d.lo, d.hi], [ref.est, ref.lo, ref.hi], atol=0)
    assert d.n == 30
    # full-screen pair: the first 50 items, NOT A's 80
    d2, n2 = bd.delta("B", "A", n_boot=NB)
    assert n2 == 50 and np.isclose(d2.est, np.mean([bd.scores["B"][i] - bd.scores["A"][i] for i in bd.order[:50]]))
    # below MIN_N paired items -> pending
    assert bd.delta("gap", "none")[0] is None and bd.acc("none")[0] is None


def test_longest_available_prefix_is_used():
    """A 50-row result that is later extended to 500 rows: the analyzer takes whatever prefix exists, up to N."""
    order = [f"r{i}" for i in range(500)]
    bd = GS.BenchData("quality_d50q10", "off", order, {i: f"d{int(i[1:]) // 10}" for i in order}, 500)
    bd.scores = {"A": {i: 1.0 for i in order}, "m": {i: 1.0 for i in order[:50]}}
    assert bd.cover("m") == 50 and bd.n_clusters(50) == 5 and not bd.complete("m")
    bd.scores["m"].update({i: 0.0 for i in order[50:]})
    assert bd.complete("m") and bd.n_clusters(500) == 50
    d, n = bd.delta("m", "A", n_boot=NB)
    assert n == 500 and np.isclose(d.est, -0.9)


def test_acc_uses_own_prefix():
    bd = _bd()
    st, n = bd.acc("x", n_boot=NB)
    assert n == 30 and np.isclose(st.est, np.mean([bd.scores["x"][i] for i in bd.order[:30]]))


def test_macro_gap_closed_and_delta():
    b1, b2 = _bd(seed=1), _bd(seed=2)
    for bd in (b1, b2):
        bd.scores["likeB"] = dict(bd.scores["B"])
        bd.scores["likeA"] = {i: bd.scores["A"][i] for i in bd.order[:bd.N]}
    done = [(0, b1), (1, b2)]
    g = GS.macro(done, [(1.0, "likeB"), (-1.0, "A")], [(1.0, "B"), (-1.0, "A")], n_boot=NB)
    assert np.isclose(g.est, 1.0) and np.isclose(g.lo, 1.0) and np.isclose(g.hi, 1.0)
    g0 = GS.macro(done, [(1.0, "likeA"), (-1.0, "A")], [(1.0, "B"), (-1.0, "A")], n_boot=NB)
    assert np.isclose(g0.est, 0.0)
    m = GS.macro(done, [(1.0, "B"), (-1.0, "A")], n_boot=NB)
    per = [np.mean([bd.scores["B"][i] - bd.scores["A"][i] for i in bd.order[:50]]) for bd in (b1, b2)]
    assert np.isclose(m.est, np.mean(per)) and m.lo <= m.est <= m.hi


def test_job_lines_match_the_coordinator_scheme():
    lines = GS.job_lines(["kvlingo_pre1k_sup1k"])
    assert "off_hellaswag_pre1k_sup1k||offj hellaswag kvlingo_pre1k_sup1k 50" in lines
    assert "off500_longbench2_28k_pre1k_sup1k||offj longbench2_28k kvlingo_pre1k_sup1k 500" in lines
    assert "off500_quality_d50q10_pre1k_sup1k||offj quality_d50q10 kvlingo_pre1k_sup1k 500" in lines
    assert "on_zebralogic_pre1k_sup1k||evj zebralogic kvlingo_pre1k_sup1k 50" in lines
    assert "#PENDING gen_qmsum_pre1k_sup1k||genj qmsum kvlingo_pre1k_sup1k 50" in lines
    assert sum(ln.startswith("off_") for ln in lines) == 3 and sum(ln.startswith("off500_") for ln in lines) == 5 and sum(ln.startswith("on_") for ln in lines) == 6
    fit = GS.job_lines(["heterofold_x"], with_fit=True, regimes=("on",), on_n=100, after="smoke_ok")
    assert fit[0] == "fit_heterofold_x|smoke_ok|fitj heterofold_x"
    assert fit[1] == "on_zebralogic_heterofold_x|fit_heterofold_x|evj zebralogic heterofold_x 100"


def test_queued_ids(tmp_path):
    q = tmp_path / "jobs.txt"
    q.write_text("# id|deps|command\noff_piqa_pre1k_sup1k||offj piqa kvlingo_pre1k_sup1k 200\n\n")
    assert GS.queued_ids(q) == {"off_piqa_pre1k_sup1k"}


def test_gen_loader_is_pluggable(monkeypatch):
    items = [SimpleNamespace(id=f"r{i}", context=f"ctx{i // 5}", meta={"document": f"repo{i // 5}"}) for i in range(60)]
    monkeypatch.setattr(RC, "load_bench", lambda b: SimpleNamespace(load=lambda: items))
    seen = {}

    def loader(bench, arms, ctx):
        seen["arms"] = [a.key for a in arms]
        return {"A": {f"r{i}": 0.25 for i in range(60)}, "B": {f"r{i}": 0.75 for i in range(40)}}

    arms = [GS.Arm("A", "A", "native"), GS.Arm("B", "B", "native")]
    bd = GS.collect_bench("deveval", "gen", arms, {"gen_loaders": {"deveval": loader}}, 50)
    assert seen["arms"] == ["A", "B"] and bd.status == "ok"
    assert bd.cover("A") == 50 and bd.cover("B") == 40
    d, n = bd.delta("B", "A", n_boot=NB)
    assert n == 40 and np.isclose(d.est, 0.5)
    assert bd.clusters["r7"] == "document:repo1"
    # no loader registered -> pending, never an error
    bd2 = GS.collect_bench("qmsum", "gen", arms, {"gen_loaders": {}}, 50)
    assert bd2.status.startswith("pending")


def test_read_scores_merges_and_skips_missing(tmp_path):
    p = tmp_path / "x.scores.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [{"id": "a", "score": 1}, {"id": "b", "recall": 0.5},
                                                    {"id": "c", "score": 0.3, "missing": True}, {"id": "d"}]))
    assert GS._read_scores(p) == {"a": 1.0, "b": 0.5}
    assert GS._scores_file(tmp_path / "x.jsonl") == p


def test_module_arm_scores_longest_scored_prefix():
    order = [f"i{k}" for k in range(20)]
    scored = set(order[:13]) | {"i15"}  # i13 unscored -> the scored prefix is 13

    def arm_scores(first, retry, ids=None):
        if any(i not in scored for i in ids):
            raise KeyError("not scored")
        return {i: {"pass": int(i[1:]) % 2 == 0} for i in ids}

    got = GS._module_arm_scores(arm_scores, Path("f"), None, order)
    assert sorted(got, key=lambda i: int(i[1:])) == order[:13] and got["i2"] == 1.0 and got["i3"] == 0.0


def test_render_marks_partial_and_pending():
    bd = _bd()
    arms = [GS.Arm("A", "1.7B (A)", "native"), GS.Arm("B", "8B (B)", "native"),
            GS.Arm("x", "x", "new", "rc-x"), GS.Arm("none", "none", "new", "rc-n")]
    bd.outcomes = {k: {i: "correct" for i in v} for k, v in bd.scores.items()}
    txt = "\n".join(GS.render_bench(bd, arms, NB))
    assert "30/50 (partial) (8 documents; too few documents)" in txt and "pending" in txt
    assert "(n=30; 8 clusters: too few documents)" in txt


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
