"""tools/reason_ci.py + tools/sweep1013_report.py: cluster bootstrap, pairing, retry merge, balanced accuracy, report.

CPU only, synthetic result files (no models, no datasets)."""

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import reason_ci as RC  # noqa: E402
import sweep1013_report as REP  # noqa: E402
from kvt import reason as R  # noqa: E402
from kvt.reason import ReasonBench, ReasonItem  # noqa: E402
from kvt.reason_benches import _letter  # noqa: E402

LETTER = _letter(r"Answer:\s*\**\s*\(?([A-J])\b")


# ------------------------------------------------------------------------------------------------ bootstrap engine
def test_matches_paired_delta_exactly():
    """Same resampling scheme as kvt.analysis.paired_delta: identical CI at the same seed / n_boot."""
    from kvt.analysis import paired_delta

    rng = np.random.default_rng(1)
    ids = [f"q{i}" for i in range(120)]
    doc = {i: f"d{int(j) // 7}" for j, i in enumerate(ids)}
    xa = {i: (float(rng.random() < 0.6), 0.0) for i in ids}
    xb = {i: (float(rng.random() < 0.5), 0.0) for i in ids}
    ref = paired_delta(xa, xb, 0, n_boot=10_000, cluster_of=doc)
    boot = RC.ClusterBoot([doc[i] for i in ids], n_boot=10_000, seed=0)
    st = boot.mean(np.array([xa[i][0] - xb[i][0] for i in ids]))
    assert st.n == ref[3] == 120
    np.testing.assert_allclose([st.est, st.lo, st.hi], ref[:3], rtol=0, atol=1e-12)


def _width(st):
    return st.hi - st.lo


def test_cluster_constant_difference_widens_ci():
    """A difference constant within each of G clusters of m items carries G (not G*m) independent observations:
    clustered CI ~ sqrt(m) wider than a per-item bootstrap of the same values; a per-item (iid) difference does not."""
    rng = np.random.default_rng(0)
    G, m = 40, 10
    clusters = [f"d{g}" for g in range(G) for _ in range(m)]
    per_item = [f"i{k}" for k in range(G * m)]
    d_cluster = np.repeat(rng.choice([-1.0, 0.0, 1.0], G), m)  # cluster-constant
    d_iid = rng.choice([-1.0, 0.0, 1.0], G * m)
    cb, ib = RC.ClusterBoot(clusters), RC.ClusterBoot(per_item)
    ratio_c = _width(cb.mean(d_cluster)) / _width(ib.mean(d_cluster))
    ratio_i = _width(cb.mean(d_iid)) / _width(ib.mean(d_iid))
    assert 2.4 < ratio_c < 4.2, ratio_c  # sqrt(10) = 3.16
    assert 0.7 < ratio_i < 1.4, ratio_i
    # clustered width ~ the normal-theory width over G cluster means
    cm = d_cluster.reshape(G, m).mean(1)
    analytic = 2 * 1.96 * cm.std(ddof=0) / np.sqrt(G)
    assert abs(_width(cb.mean(d_cluster)) / analytic - 1) < 0.15


def test_seed_determinism():
    clusters = [f"d{i // 3}" for i in range(60)]
    v = (np.arange(60) % 4 == 0).astype(float)
    s1 = RC.ClusterBoot(clusters, seed=0).mean(v)
    s2 = RC.ClusterBoot(clusters, seed=0).mean(v)
    s3 = RC.ClusterBoot(clusters, seed=1).mean(v)
    assert (s1.lo, s1.hi) == (s2.lo, s2.hi)
    assert (s1.lo, s1.hi) != (s3.lo, s3.hi)
    assert s1.est == s3.est == v.mean()


def test_ratio_and_balanced_accuracy():
    boot = RC.ClusterBoot([f"d{i}" for i in range(6)], n_boot=2000)
    st = boot.ratio([1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0])
    assert st.est == pytest.approx(0.5)
    # recall per class: A 2/2, B 1/2, C 0/2 -> balanced 0.5 (accuracy 0.5 too)
    gold = ["A", "A", "B", "B", "C", "C"]
    correct = [1, 1, 1, 0, 0, 0]
    assert boot.balanced_accuracy(correct, gold).est == pytest.approx(0.5)
    # one-class predictor on an imbalanced set: accuracy = majority rate, balanced = 1/3
    gold = ["A"] * 8 + ["B", "C"]
    pred_a = [1.0] * 8 + [0.0, 0.0]
    b10 = RC.ClusterBoot([f"d{i}" for i in range(10)], n_boot=2000)
    assert b10.mean(pred_a).est == pytest.approx(0.8)
    assert b10.balanced_accuracy(pred_a, gold).est == pytest.approx(1 / 3)


# ------------------------------------------------------------------------------------------------ synthetic results
DOCS = 4


def _items(n=12):
    return [ReasonItem(id=f"it{i}", context=f"document {i % DOCS}", question=f"q{i}", answer="ABC"[i % 3],
                       meta={"bench": "t"}) for i in range(n)]


@pytest.fixture
def bench(monkeypatch, tmp_path):
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path / "reason"))
    for name in ("t_think", "contractnli_t_think"):
        R.REASON_BENCHES[name] = ReasonBench(name=name, load=_items, extract=LETTER,
                                             check=lambda pred, it: pred == it.answer, max_new=4096)
    yield tmp_path / "reason"
    for name in ("t_think", "contractnli_t_think"):
        R.REASON_BENCHES.pop(name, None)


def _row(item, *, ok=True, finished=True, pred=None):
    if not finished:
        text = "<think>still thinking"
    else:
        p = pred or (item.answer if ok else "ABC"[("ABC".index(item.answer) + 1) % 3])
        text = f"<think>x</think>\n\nAnswer: {p}<|im_end|>"
    return {"id": item.id, "text": text, "finished": finished, "looped": False, "pred": None, "correct": False,
            "gen_tokens": 10}


def _write(path, settings, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([json.dumps({"settings": settings, "batch": 32})] + [json.dumps(r) for r in rows]) + "\n")


def _native(root, bench, model, kind, rows, max_new=4096, retry_of=None):
    st = {"bench": bench, "version": "v1", "seed": 0, "max_new": max_new, "native": kind, "model": model, "batch": 32}
    if retry_of:
        st.update({"retry_of_max_new": retry_of, "context_cap": 32768})
    _write(root / bench / "native" / model / f"{kind}-{max_new}{retry_of or ''}.jsonl", st, rows)


def _mapped(root, bench, cfg, rows, max_new=4096, retry_of=None, digest="d1"):
    st = {"bench": bench, "arm": f"A->B@{cfg}", "version": "v1", "seed": 0, "max_new": max_new,
          "mapper_digest": digest}
    if retry_of:
        st.update({"retry_of_max_new": retry_of, "context_cap": 32768})
    _write(root / bench / "1.7B-to-8B" / f"{cfg}-{max_new}{retry_of or ''}{digest}.jsonl", st, rows)


def _setup(root, bench="t_think"):
    its = _items()
    _native(root, bench, "1.7B", "full", [_row(it, ok=i % 3 == 0) for i, it in enumerate(its)])  # A: 4/12
    _native(root, bench, "8B", "full", [_row(it, ok=i % 4 != 0) for i, it in enumerate(its)])  # B: 9/12
    _native(root, bench, "8B", "qonly", [_row(it, ok=False) for it in its])
    _native(root, bench, "8B", "full", [_row(it, ok=False) for it in its], max_new=8192)  # not a 4096 first pass
    first = [_row(it, ok=True) for it in its[:10]]
    first[3] = _row(its[3], finished=False)  # out of budget, retried below -> correct
    first[4] = _row(its[4], finished=False)  # out of budget, no retry -> stays out_of_budget (wrong)
    first[5] = _row(its[5], ok=False)
    _mapped(root, bench, "rc-kv", first)
    _mapped(root, bench, "rc-kv", [_row(its[3], ok=True), _row(its[5], ok=True)], max_new=8192, retry_of=4096)
    _mapped(root, bench, "rc-kv", [_row(its[4], ok=True)], max_new=8192, retry_of=4096, digest="OTHER")
    return its


MAPS = [RC.MapSpec("KVLingo", "generic", "rc-kv"), RC.MapSpec("ridge", "generic", "rc-ridge")]


def test_merge_retry_pairing_and_pending(bench):
    _setup(bench)
    res = RC.analyze_think("t_think", "1.7B-8B", MAPS, n_boot=500)
    # default n = common prefix of the arms covering the screen (12 = full set here); the map covers 10 -> pending
    assert res["n"] == 12 and not res["screen"]
    pend = {p["label"]: p["status"] for p in res["pending"]}
    assert pend["KVLingo generic"].startswith("pending (10/12") and pend["ridge generic"] == "pending"
    res = RC.analyze_think("t_think", "1.7B-8B", MAPS, examples=10, n_boot=500)
    assert res["n"] == 10 and res["screen"] and RC.n_label(res) == "n=10 (screen)"
    rows = {r["label"]: r for r in res["rows"]}
    assert set(rows) == {"A", "B", "Bq", "KVLingo generic"}
    assert rows["A"]["acc"]["est"] == pytest.approx(4 / 10)  # restricted to the first 10 items: it0,3,6,9
    assert rows["B"]["acc"]["est"] == pytest.approx(7 / 10)
    kv = rows["KVLingo generic"]
    # first pass: 7 correct (3, 4 oob; 5 wrong); merged: 3 retried -> correct; 5 is NOT replaced (not oob); 4 pending
    assert kv["acc_first"]["est"] == pytest.approx(0.7)
    assert kv["acc"]["est"] == pytest.approx(0.8)
    assert kv["outcomes_first"] == {"correct": 7, "wrong": 1, "unparseable": 0, "looped": 0, "out_of_budget": 2}
    assert kv["outcomes_after"] == {"correct": 8, "wrong": 1, "unparseable": 0, "looped": 0, "out_of_budget": 1}
    assert kv["retry_pending"] == 1
    assert kv["d_vs_A"]["est"] == pytest.approx(0.4) and kv["d_vs_B"]["est"] == pytest.approx(0.1)
    assert res["clusters"] == DOCS
    if res["b_minus_a"]["sig"]:
        assert kv["gap_closed"]["est"] == pytest.approx(0.4 / 0.3)
    md = "\n".join(RC.render(res))
    assert "n=10 (screen)" in md and "pending" in md and "| KVLingo generic (`rc-kv`) |" in md


def test_contrasts_and_task_vs_generic(bench):
    its = _items()
    _setup(bench)
    for cfg, ok in (("rc-hf", lambda i: i % 2 == 0), ("rc-kvt", lambda i: True)):
        _mapped(bench, "t_think", cfg, [_row(it, ok=ok(i)) for i, it in enumerate(its)])
    maps = [RC.MapSpec("KVLingo", "generic", "rc-kv"), RC.MapSpec("HeteroFold", "generic", "rc-hf"),
            RC.MapSpec("KVLingo", "task", "rc-kvt")]
    res = RC.analyze_think("t_think", "1.7B-8B", maps, examples=10, n_boot=500)
    con = {(c["kind"], c["label"]): c["stat"]["est"] for c in res["contrasts"]}
    assert con == {("generic", "KVLingo − HeteroFold"): pytest.approx(0.8 - 0.5)}
    tvg = {t["method"]: t["stat"]["est"] for t in res["task_vs_generic"]}
    assert tvg == {"KVLingo": pytest.approx(1.0 - 0.8)}


def test_contractnli_confusion(bench):
    its = _items()
    b = "contractnli_t_think"
    _native(bench, b, "1.7B", "full", [_row(it, pred="A") for it in its])  # one-class predictor
    _native(bench, b, "8B", "full", [_row(it, ok=True) for it in its])
    res = RC.analyze_think(b, "1.7B-8B", [], n_boot=500)
    rows = {r["label"]: r for r in res["rows"]}
    assert rows["A"]["acc"]["est"] == pytest.approx(1 / 3)
    assert rows["A"]["balanced_acc"]["est"] == pytest.approx(1 / 3)
    assert rows["B"]["balanced_acc"]["est"] == pytest.approx(1.0)
    cm = rows["A"]["confusion"]["matrix"]
    assert cm["A"]["A"] == 4 and cm["B"]["A"] == 4 and cm["C"]["A"] == 4
    assert "A (No)" in "\n".join(RC.render(res))


def test_native_gate(bench):
    its = _items()
    _native(bench, "t_think", "1.7B", "full", [_row(it, ok=False) for it in its])
    _native(bench, "t_think", "8B", "full", [_row(it, ok=True) for it in its])
    g = RC.native_gate("t_think", "1.7B-8B", n_boot=500)
    assert g["gate"] == "headroom" and g["b_minus_a"]["est"] == 1.0
    _native(bench, "t_think", "8B", "full", [_row(it, ok=False) for it in its])
    g = RC.native_gate("t_think", "1.7B-8B", n_boot=500)
    assert g["gate"] == "no headroom" and "no headroom" in RC.gate_line(g)
    assert RC.native_gate("contractnli_t_think", "1.7B-8B", n_boot=500)["gate"] == "pending"
    _native(bench, "contractnli_t_think", "1.7B", "full", [_row(it) for it in its])  # A only
    g = RC.native_gate("contractnli_t_think", "1.7B-8B", n_boot=500)
    assert g["gate"] == "pending" and "pending (B missing)" in RC.gate_line(g)


def test_maps_from_cfgs():
    cfgs = {"1.7B-8B": {"kvlingo": {"generic": "rc-1", "task:quality": "rc-2", "task:zebralogic": "rc-3"},
                        "ridge": {"generic": "rc-4"}}}
    on = RC.maps_from_cfgs(cfgs, "1.7B->8B", "quality_d50q10_think")
    assert [(m.label, m.cfg) for m in on] == [("ridge generic", "rc-4"), ("KVLingo generic", "rc-1"),
                                              ("KVLingo task", "rc-2")]
    assert [m.cfg for m in RC.maps_from_cfgs(cfgs, "1.7B-8B", None)] == ["rc-4", "rc-1"]
    assert RC.maps_from_cfgs(cfgs, "8B-32B", "zebralogic") == []


# ------------------------------------------------------------------------------------------------ thinking off
def _fake_s1006(rows_by, clusters):
    def qa_rows(who, a, b, bench, split):
        return dict(rows_by.get((who, bench), {}))

    from kvt.analysis import stratified_delta

    return SimpleNamespace(qa_rows=qa_rows, doc_clusters=lambda benches: dict(clusters),
                           stratified_delta=stratified_delta)


def test_analyze_off_pairs_and_pending(monkeypatch):
    ids = [f"e{i}" for i in range(20)]
    clusters = {i: f"doc{j // 5}" for j, i in enumerate(ids)}
    rows_by = {("A", "quality_d50q10"): {i: (float(j % 2), 0.0) for j, i in enumerate(ids)},
               ("B", "quality_d50q10"): {i: (1.0, 0.0) for i in ids[:19]},  # one row missing -> 19 paired
               ("B", "quality_d50q10_qonly"): {i: (0.0, 0.0) for i in ids},
               ("rc-a", "quality_d50q10"): {i: (1.0, 0.0) for i in ids},
               ("rc-b", "quality_d50q10"): {i: (1.0, 0.0) for i in ids[:10]}}  # partial -> pending
    monkeypatch.setattr(REP, "_s1006", lambda: _fake_s1006(rows_by, clusters))
    maps = [RC.MapSpec("ridge", "generic", "rc-a"), RC.MapSpec("KVLingo", "generic", "rc-b")]
    res = REP.analyze_off("quality_d50q10", "1.7B-8B", maps, n_boot=500)
    assert res["n"] == 19 and res["clusters"] == 4
    assert RC.n_label(res) == "n=19 of 20 (partial: rows still missing)"
    rows = {r["label"]: r for r in res["rows"]}
    assert set(rows) == {"A", "B", "Bq", "ridge generic"}
    assert rows["A"]["acc"]["est"] == pytest.approx(9 / 19)
    assert rows["Bq"]["d_vs_B"]["est"] == pytest.approx(-1.0)
    assert [p["status"] for p in res["pending"]] == ["pending (10/19 rows)"]
    md = "\n".join(RC.render(res))
    assert "thinking off" in md and "first pass" not in md
    short = REP.analyze_off("piqa", "1.7B-8B", maps, n_boot=500)
    assert short["status"] == "pending" and all(p["status"] == "pending" for p in short["pending"])


# ------------------------------------------------------------------------------------------------ training cards
def _safetensors(path, meta):
    header = json.dumps({"__metadata__": {"artifact_json": json.dumps({"metadata": meta})}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def test_training_card_from_metadata(monkeypatch, tmp_path):
    f = tmp_path / "m.safetensors"
    _safetensors(f, {"distill_es_best_step": "15", "distill_es_stop_step": "35",
                     "distill_es_curve": json.dumps({"0": 0.9, "5": 0.5, "15": 0.31, "35": 0.33})})
    assert REP.safetensors_metadata(f)["distill_es_best_step"] == "15"
    rc = SimpleNamespace(slug=lambda: "kvlingo · fineweb", run_hash=lambda: "abc123",
                         base=SimpleNamespace(n_train=200, samples=409600), learned=SimpleNamespace(eff_batch=8))
    monkeypatch.setattr(REP, "_rc_and_record", lambda cfg, a, b: (rc, {"fit_device": "cuda:0", "gpu": "H200",
                                                                       "mapper_path": str(f)}, {}))
    q = tmp_path / "q"
    q.mkdir()
    (q / "runner.log").write_text("2026-10-14T01:00:00Z START gpu2 rc-abc__fit__1.7B-8B mem=40GB\n"
                                  "2026-10-14T02:30:00Z END gpu2 rc-abc__fit__1.7B-8B rc=0\n")
    c = REP.training_card("rc-abc", "1.7B-8B", queue_dir=q, task_bench="bamboo")
    assert (c["selected_step"], c["stop_step"], c["stage2_seen"], c["stage2_selected_seen"]) == (15, 35, 280, 120)
    assert (c["kl_step0"], c["kl_selected"]) == (0.9, 0.31) and not c["stage1_only"]
    assert c["wall"] == "1.5 h" and c["stage1_rows"] == 409600 and c["task"]["tiny"]
    table = "\n".join(REP.card_table([("KVLingo task:bamboo", c)]))
    assert "0.9000 → 0.3100" in table and "cuda:0 (H200)" in table


def test_build_report_smoke(monkeypatch, bench):
    _setup(bench)
    monkeypatch.setattr(REP, "_s1006", lambda: _fake_s1006({}, {}))
    monkeypatch.setattr(REP, "_rc_and_record", lambda cfg, a, b: (None, None, {}))
    cfgs = {"1.7B-8B": {"kvlingo": {"generic": "rc-kv"}, "ridge": {"generic": "rc-ridge"}}}
    md, dump = REP.build_report(cfgs, ["1.7B-8B"], think=("t_think", "missing_think"), short=("piqa",),
                                long=("quality_d50q10",), examples=10, n_boot=300, boot_seed=0, queue_dir=None)
    assert "## 1.7B→8B" in md and "#### t_think — 1.7B→8B, thinking on" in md
    assert "pending (benchmark missing_think" in md and "not registered)" in md
    assert "pending (run config not registered)" in md
    assert dump["1.7B-8B/on/t_think"]["n"] == 10
