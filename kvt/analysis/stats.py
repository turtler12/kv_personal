"""Paired, document-clustered bootstrap statistics, bit-compatible with the old ``tools/reason_ci.py`` ``ClusterBoot``
(the plots of record and the phase-4 bitwise gate depend on it).

One :class:`ClusterBoot` holds ONE fixed item list and ONE set of cluster resamples; every statistic of a plotted group
(each arm's mean, paired differences, gap recovered) is computed from those same resamples, so differences get joint
CIs. A resample draws the G clusters with replacement: ``numpy.random.default_rng(seed).integers(0, G, (n_boot, G))``;
cluster index = order of first appearance in the item list; ``W[b, g]`` = how often cluster g is drawn in resample b.
Resample statistics come from per-cluster sums: ``(W @ sums) / (W @ counts)``. The CI is the 2.5 / 97.5 percentile
(``numpy.percentile``, linear) of the finite resample values (``PlotStats.ci = "percentile95"``). ``n_boot`` and
``seed`` have no defaults: they come from the plot's ``PlotStats`` (the plots of record: 10,000 / 0, old ``N_BOOT`` /
``BOOT_SEED``). Changing the item order, the cluster labels' partition, the seed or ``n_boot`` changes the CIs, so
callers pass the item list in the eval's canonical paired order (``kvt.analysis.results.pairing``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from kvt.config.keys import h16

__all__ = ["ClusterBoot", "Stat", "items_sha"]


def items_sha(ids: Sequence[str]) -> str:
    """h16 of the ordered item-id list a statistic was computed on (part of the bitwise gate's comparison)."""
    return h16(list(ids))


@dataclass(frozen=True)
class Stat:
    """A point estimate with its 95% cluster-bootstrap CI over ``n`` items in ``clusters`` clusters (``items_sha`` =
    :func:`items_sha` of the paired item list). ``lo`` / ``hi`` are NaN when no resample value is finite."""

    n: int
    mean: float
    lo: float
    hi: float
    items_sha: str
    clusters: int = 0

    @property
    def sig(self) -> bool:
        """The 95% CI excludes 0 (for a difference)."""
        return bool(self.lo > 0 or self.hi < 0)

    def to_json(self) -> dict[str, object]:
        def f(x: float) -> float | None:
            return None if not math.isfinite(x) else x

        return {"n": self.n, "mean": f(self.mean), "lo": f(self.lo), "hi": f(self.hi), "items_sha": self.items_sha,
                "clusters": self.clusters, "sig": self.sig}

    def fmt(self, signed: bool = False, digits: int = 3) -> str:
        if not math.isfinite(self.mean):
            return "—"
        f = f"{{:{'+' if signed else ''}.{digits}f}}"
        lo = f.format(self.lo) if math.isfinite(self.lo) else "?"
        hi = f.format(self.hi) if math.isfinite(self.hi) else "?"
        return f"{f.format(self.mean)} [{lo}, {hi}]" + (" *" if signed and self.sig else "")


class ClusterBoot:
    """Cluster bootstrap over one fixed item list (module doc). ``items`` = item ids in paired order; ``clusters`` =
    item id -> cluster label (only the partition and first-appearance order matter)."""

    def __init__(self, items: Sequence[str], clusters: Mapping[str, str], *, n_boot: int, seed: int) -> None:
        self.items = tuple(items)
        if len(set(self.items)) != len(self.items):
            raise ValueError("ClusterBoot: duplicate item ids")
        labels = [clusters[i] for i in self.items]
        keys = list(dict.fromkeys(labels))
        index = {k: j for j, k in enumerate(keys)}
        self.idx = np.array([index[c] for c in labels], dtype=np.int64)
        self.n, self.G, self.n_boot = len(labels), len(keys), n_boot
        self.sha = items_sha(self.items)
        if self.G == 0:
            self.W = np.zeros((n_boot, 0))
        else:
            pick = np.random.default_rng(seed).integers(0, self.G, (n_boot, self.G))
            flat = (np.arange(n_boot, dtype=np.int64)[:, None] * self.G + pick).ravel()
            del pick
            self.W = np.bincount(flat, minlength=n_boot * self.G).reshape(n_boot, self.G).astype(np.float64)
        self.cnt = np.bincount(self.idx, minlength=self.G).astype(np.float64)
        self.wcnt = self.W @ self.cnt

    # -- vectors ----------------------------------------------------------------------------------------------------
    def vector(self, values: Mapping[str, float]) -> np.ndarray:
        """Per-item values in item order (float64); every item must have one."""
        missing = [i for i in self.items if i not in values]
        if missing:
            raise KeyError(f"{len(missing)} of {self.n} items have no value, e.g. {missing[:3]}")
        return np.array([float(values[i]) for i in self.items], dtype=np.float64)

    def _sums(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        if v.shape != (self.n,):
            raise ValueError(f"expected {self.n} per-item values, got shape {v.shape}")
        return np.bincount(self.idx, weights=v, minlength=self.G)

    def _stat(self, point: float, boots: np.ndarray) -> Stat:
        boots = boots[np.isfinite(boots)]
        if not len(boots) or not np.isfinite(point):
            return Stat(self.n, float(point), float("nan"), float("nan"), self.sha, self.G)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return Stat(self.n, float(point), float(lo), float(hi), self.sha, self.G)

    def _nan(self) -> Stat:
        return Stat(self.n, float("nan"), float("nan"), float("nan"), self.sha, self.G)

    # -- statistics on vectors (old reason_ci.ClusterBoot.mean / ratio / balanced_accuracy) -------------------------
    def mean_vec(self, v: np.ndarray) -> Stat:
        """Item-weighted mean of ``v`` (a paired difference when ``v`` = x - y)."""
        if self.n == 0:
            return self._nan()
        s = self._sums(v)
        return self._stat(s.sum() / self.cnt.sum(), (self.W @ s) / self.wcnt)

    def ratio_vec(self, num: np.ndarray, den: np.ndarray) -> Stat:
        """sum(num) / sum(den); resamples with a zero denominator drop out of the percentiles."""
        if self.n == 0:
            return self._nan()
        sn, sd = self._sums(num), self._sums(den)
        with np.errstate(divide="ignore", invalid="ignore"):
            boots = (self.W @ sn) / (self.W @ sd)
            point = sn.sum() / sd.sum() if sd.sum() != 0 else float("nan")
        return self._stat(point, boots)

    # -- statistics on {item: value} ----------------------------------------------------------------------------------
    def mean_ci(self, values: Mapping[str, float]) -> Stat:
        """Mean of one arm's per-item values (accuracy / pass@1 / recall) with its CI."""
        return self.mean_vec(self.vector(values))

    def diff_ci(self, a: Mapping[str, float], b: Mapping[str, float]) -> Stat:
        """Paired difference mean(a - b) on the same items and resamples."""
        return self.mean_vec(self.vector(a) - self.vector(b))

    def ratio_ci(self, num: Mapping[str, float], den: Mapping[str, float]) -> Stat:
        return self.ratio_vec(self.vector(num), self.vector(den))

    def gap_recovered(self, mapped: Mapping[str, float], low: Mapping[str, float], high: Mapping[str, float], *,
                      require_sig: bool, require_positive: bool) -> Stat | None:
        """Share of the low -> high native gap the mapped arm recovers: sum(mapped - low) / sum(high - low), from the
        same resamples (``PlotStats.gap_require_*``). ``require_sig``: defined only when the gap high - low is
        significant (CI excludes 0; old ``reason_ci`` "gap closed"); ``require_positive``: only when the gap is
        positive (old ``receiver_sweep_table``). The 1013 plot of record checks neither. Returns None when undefined
        (and a NaN mean when sum(high - low) = 0)."""
        lo_v, hi_v, m_v = self.vector(low), self.vector(high), self.vector(mapped)
        if require_sig or require_positive:
            gap = self.mean_vec(hi_v - lo_v)
            if (require_sig and not gap.sig) or (require_positive and not gap.mean > 0):
                return None
        return self.ratio_vec(m_v - lo_v, hi_v - lo_v)

    def balanced_accuracy(self, correct: Mapping[str, float], gold: Mapping[str, str]) -> Stat:
        """Mean over gold classes of the per-class recall; resamples where a class is absent average over the classes
        present (old ``reason_ci.ClusterBoot.balanced_accuracy``)."""
        if self.n == 0:
            return self._nan()
        c = self.vector(correct)
        g = [gold[i] for i in self.items]
        num, den = [], []
        for cls in sorted(set(g)):
            ind = np.array([x == cls for x in g], dtype=np.float64)
            num.append(self._sums(c * ind))
            den.append(self._sums(ind))
        num_a, den_a = np.stack(num, 1), np.stack(den, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rec = (self.W @ num_a) / (self.W @ den_a)
            boots = np.nanmean(rec, axis=1)
            point = float(np.mean(num_a.sum(0) / den_a.sum(0)))
        return self._stat(point, boots)
