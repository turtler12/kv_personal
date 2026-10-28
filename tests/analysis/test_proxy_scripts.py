"""``scripts/proxy_score.py`` and ``scripts/proxy_report.py`` on the tiny fp32 Qwen3 (real GqaAdapter) on CPU: the
receiver's own slots through an identity map give CBR 1 / KL 0, a random map gives finite proxies, the query / key
hook sees every key once under chunked prefill, and Spearman / bootstrap behave."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.perf_eq.stage2_r2_unpadded_test import _tiny_qwen3
from tests.stage2.conftest import toy_examples, toy_map, with_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import proxy_report as R  # noqa: E402
import proxy_score as P  # noqa: E402

HEAD = (7, 11, 13)


def _identity(tgt):  # noqa: ANN001, ANN202
    names = {s.name for s in tgt.cache.mapped_slots}
    return lambda s: {k: v for k, v in s.items() if k in names}


def _examples():  # noqa: ANN202
    ex = toy_examples(4, seed=6, vocab=97, prefix=(10, 20), cont=(6, 12))
    out = [replace(e, prefix=(*HEAD, *e.prefix), head=len(HEAD)) for e in ex]
    out[1] = replace(out[1], head=0)
    out[2] = with_rows(out[2], 2)
    return out


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    src, tgt = _tiny_qwen3(tmp_path_factory.mktemp("tiny"))
    return src, tgt


def test_identity_map_recovers_native(tiny) -> None:  # noqa: ANN001
    _, tgt = tiny
    rows = []
    with torch.no_grad():
        for ex in _examples():
            r = P.cbr_example(tgt, tgt, _identity(tgt), None, ex, seq_prefix=(), copy=(0.0, 2), roundtrip=True)
            assert r["kl"]["map"] < 1e-6 and r["kl"]["roundtrip"] < 1e-6
            assert r["nll"]["map"] == pytest.approx(r["nll"]["native"], abs=1e-4)
            assert r["kl"]["noctx"] > 1e-4
            rows.append(r)
    s = P.cbr_summary(rows)
    assert s["n"] == 4
    assert s["cbr"]["mean"] == pytest.approx(1.0, abs=1e-3)
    assert s["cbr_roundtrip"]["mean"] == pytest.approx(1.0, abs=1e-3)
    assert s["f_kl"]["mean"] == pytest.approx(0.0, abs=1e-4)


def test_random_map_and_copy_weight(tiny) -> None:  # noqa: ANN001
    src, tgt = tiny
    m = toy_map(src, tgt)
    with torch.no_grad():
        ex = _examples()[0]
        a = P.cbr_example(src, tgt, m, torch.float32, ex, seq_prefix=(), copy=(0.0, 2))
        b = P.cbr_example(src, tgt, m, torch.float32, ex, seq_prefix=(), copy=(4.0, 2))
    assert all(np.isfinite(v) for v in (*a["nll"].values(), *a["kl"].values()))
    assert a["kl"]["map"] > 1e-4 and a["nll"] == b["nll"]


def test_nll_rows_targets_next_token() -> None:
    logits = torch.zeros(3, 5)
    logits[0, 2] = 10.0     # row 0 predicts cont[1] = 2
    got = P.nll_rows(logits, (1, 2, 4), [0, 1, 2])
    assert got.shape == (2,) and float(got[0]) < 1e-3 and float(got[1]) > 1.0


def test_long_windows_and_identity_long(tiny) -> None:  # noqa: ANN001
    assert P.long_windows(range(100), (), (16, 64, 1000), 10) == [(16, 16, 73), (64, 64, 25), (1000, 89, 0)]
    assert P.long_windows(range(100), (0,), (16,), 10) == [(16, 16, 74)]
    _, tgt = tiny
    doc = type("D", (), {"id": "d0", "ids": tuple(torch.randint(4, 97, (60,), generator=torch.Generator()
                                                                    .manual_seed(1)).tolist())})()
    memo: dict = {}
    with torch.no_grad():
        rows = P.long_doc(tgt, tgt, _identity(tgt), None, doc, head=(), bins=(16, 32), tail=8, source_chunk=None,
                          memo=memo)
    assert [r["prefix"] for r in rows] == [16, 32]
    for r in rows:
        assert r["nll"]["map"] == pytest.approx(r["nll"]["native"], abs=1e-4)
    s = P.long_summary(rows)
    assert set(s) == {"16", "32"} and s["16"]["n"] == 1


def test_energy_dims() -> None:
    assert P.energy_dims(torch.tensor([90.0, 5.0, 4.0, 1.0])) == {"d90": 1, "d95": 2, "d99": 3}
    assert P.energy_dims(torch.tensor([1.0, 1.0, 1.0, 1.0])) == {"d90": 4, "d95": 4, "d99": 4}
    s = torch.diag(torch.tensor([1.0, 1.0, 1e-6]))
    assert P.qk_dims(s, torch.diag(torch.tensor([1e-6, 1.0, 1.0])))["d90"] == 1   # queries ignore the 3rd dim


def test_rank_stats_and_qk_hook(tiny) -> None:  # noqa: ANN001
    _, tgt = tiny
    ids = torch.randint(4, 97, (1, 23), generator=torch.Generator().manual_seed(2))
    with torch.no_grad(), P.qk_moments(tgt) as acc:
        slots = tgt.capture_slots(ids, chunk=5)        # chunked: keys must still be counted once
    assert tgt.model.config._attn_implementation != P.QK_IMPL
    n = tgt.cache.n_layers
    assert sorted(acc) == list(range(n))
    for i in range(n):   # RoPE preserves norms: trace of the post-RoPE key moment = RoPE-free slot energy
        k = slots["k"][i].float()
        assert float(acc[i][1].diagonal(dim1=-2, dim2=-1).sum()) == pytest.approx(float((k * k).sum()), rel=1e-4)
    r = P.rank_stats(tgt, [tuple(ids[0].tolist()), tuple(ids[0, :11].tolist())])
    assert set(r["slots"]) >= {"k", "v"} and len(r["qk"]) == n
    t = r["totals"]
    assert t["kv"]["d99"] <= t["kv"]["width"] and t["qk"]["d90"] <= t["qk"]["head_dim"]
    assert P.rank_expansion(r, r)["d95"] == 1.0


def test_spearman_and_report(tmp_path: Path) -> None:
    assert R.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert R.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert R.spearman([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)   # scipy, ties averaged
    ci = R.spearman_ci(list(range(8)), [x + 0.1 * (-1) ** x for x in range(8)])
    assert ci["rho"] > 0.9 and ci["lo"] > 0 and ci["sig"]
    scores = tmp_path / "scores"
    scores.mkdir()
    rows = []
    for i in range(6):
        rec = {"format": "kvt-proxy-v1", "pair": "p", "run_key": f"r{i}", "map_name": f"m{i}",
               "fit": {"best_kl": 1.0 - 0.1 * i}, "cbr": {"cbr": {"mean": 0.1 * i}}}
        (scores / f"r{i}.json").write_text(json.dumps(rec))
        rows.append({"set": "S1", "pair": "p", "run_key": f"r{i}", "era": "P3", "eval": "ruler", "g": 0.1 * i,
                     "map_minus_source": 0.01 * i, "n": 390})
    rows.append({**rows[0], "run_key": "gone"})
    with open(tmp_path / "out.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert R.main(["--scores", str(scores), "--outcomes", str(tmp_path / "out.csv"), "--out", str(tmp_path / "rep")]) == 0
    got = {(r["proxy"], r["outcome"]): r for r in csv.DictReader(open(tmp_path / "rep" / "proxy_rho.csv"))}
    assert float(got[("cbr", "g")]["rho"]) == pytest.approx(1.0)
    assert float(got[("best_kl", "g")]["rho"]) == pytest.approx(-1.0)
    assert (tmp_path / "rep" / "proxy_S1_P3_ruler.png").exists()
    assert "p/gone" in json.loads((tmp_path / "rep" / "proxy_points.json").read_text())["missing_maps"]
