"""ClusterBoot is bit-compatible with the old tools/reason_ci.py ClusterBoot (golden numbers dumped by the old code in a
separate process: tests/golden/I-score/make_clusterboot_golden.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from kvt.analysis.stats import ClusterBoot, Stat, items_sha

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "I-score" / "clusterboot.json"
CASES = json.loads(GOLDEN.read_text())["cases"]


def _hex(x: float) -> str:
    return float(x).hex()


def _check(got: Stat, want: dict, n_items: int) -> None:
    assert (_hex(got.mean), _hex(got.lo), _hex(got.hi)) == (want["est"], want["lo"], want["hi"])
    assert got.n == want["n"] == n_items
    assert got.clusters == want["clusters"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_bitwise_vs_reason_ci(case: dict) -> None:
    ids = case["ids"]
    clusters = dict(zip(ids, case["clusters"], strict=True))
    boot = ClusterBoot(ids, clusters, n_boot=case["n_boot"], seed=case["seed"])
    arms = {k: dict(zip(ids, v, strict=True)) for k, v in case["arms"].items()}
    st = case["stats"]
    n = len(ids)
    for k in ("A", "B", "M"):
        _check(boot.mean_ci(arms[k]), st[f"mean_{k}"], n)
    _check(boot.diff_ci(arms["M"], arms["A"]), st["diff_M_A"], n)
    _check(boot.diff_ci(arms["M"], arms["B"]), st["diff_M_B"], n)
    _check(boot.diff_ci(arms["B"], arms["A"]), st["diff_B_A"], n)
    diff = {i: arms["M"][i] - arms["A"][i] for i in ids}
    gap = {i: arms["B"][i] - arms["A"][i] for i in ids}
    _check(boot.ratio_ci(diff, gap), st["ratio_gap"], n)
    m = arms["M"] if case["kind"] == "binary" else {i: float(v > 0.5) for i, v in arms["M"].items()}
    _check(boot.balanced_accuracy(m, dict(zip(ids, case["gold"], strict=True))), st["bal_M"], n)


def test_items_sha_and_order_matter() -> None:
    case = CASES[0]
    ids = case["ids"]
    clusters = dict(zip(ids, case["clusters"], strict=True))
    vals = dict(zip(ids, case["arms"]["M"], strict=True))
    a = ClusterBoot(ids, clusters, n_boot=500, seed=0).mean_ci(vals)
    b = ClusterBoot(list(reversed(ids)), clusters, n_boot=500, seed=0).mean_ci(vals)
    assert a.items_sha == items_sha(ids) != b.items_sha
    assert a.mean == pytest.approx(b.mean)
    assert (a.lo, a.hi) != (b.lo, b.hi)       # cluster order = first appearance: the resamples differ


def test_gap_recovered_rules() -> None:
    ids = [f"q{i}" for i in range(40)]
    clusters = {i: i for i in ids}
    low = {i: 0.0 for i in ids}
    high = {i: 1.0 if k % 4 else 0.0 for k, i in enumerate(ids)}
    mapped = {i: 1.0 if k % 2 else 0.0 for k, i in enumerate(ids)}
    boot = ClusterBoot(ids, clusters, n_boot=2000, seed=0)
    strict = {"require_sig": True, "require_positive": True}
    none = {"require_sig": False, "require_positive": False}
    g = boot.gap_recovered(mapped, low, high, **strict)
    assert g is not None and g.mean == pytest.approx(20 / 30)
    assert boot.gap_recovered(mapped, high, low, **strict) is None          # negative gap
    assert boot.gap_recovered(mapped, high, low, require_sig=True, require_positive=False) is not None
    flat = {i: 0.0 for i in ids}
    assert boot.gap_recovered(mapped, flat, flat, **strict) is None         # no significant gap
    g0 = boot.gap_recovered(mapped, flat, flat, **none)                    # the 1013 plot of record: no check
    assert g0 is not None and math.isnan(g0.mean)
    assert boot.gap_recovered(mapped, low, high, **none) == g


def test_empty_and_missing() -> None:
    boot = ClusterBoot([], {}, n_boot=10, seed=0)
    assert math.isnan(boot.mean_vec(np.zeros(0)).mean)
    boot = ClusterBoot(["a", "b"], {"a": "x", "b": "x"}, n_boot=10, seed=0)
    with pytest.raises(KeyError):
        boot.mean_ci({"a": 1.0})
    with pytest.raises(ValueError):
        ClusterBoot(["a", "a"], {"a": "x"}, n_boot=10, seed=0)
