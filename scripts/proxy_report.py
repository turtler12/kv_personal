"""Rank agreement of map-quality proxies (``scripts/proxy_score.py`` JSONs) with eval outcomes.

Per (set, era, eval) group of the outcomes CSV (columns set, pair, run_key, era, eval, g, map_minus_source, n): Spearman
rho of every proxy vs g and vs map - source, 95% bootstrap CI over maps; one scatter figure per group.

    python scripts/proxy_report.py --scores <dir of proxy JSONs> --outcomes outcomes.csv --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

N_BOOT, SEED, MIN_MAPS = 2000, 0, 4
OUTCOMES = ("g", "map_minus_source")


def _get(d: Any, *keys: str) -> float | None:
    for k in keys:
        if not isinstance(d, Mapping) or k not in d:
            return None
        d = d[k]
    if isinstance(d, Mapping):
        d = d.get("mean")
    return float(d) if isinstance(d, int | float) and math.isfinite(d) else None


def _bin(r: Mapping[str, Any], b: str, what: str) -> float | None:
    if what == "cbr":
        return _get(r, "long", b, "cbr")
    m, n = _get(r, "long", b, "nll", "map"), _get(r, "long", b, "nll", "native")
    return None if m is None or n is None else m - n


PROXIES: dict[str, Callable[[Mapping[str, Any]], float | None]] = {
    "best_kl": lambda r: _get(r, "fit", "best_kl"),
    "base_kl": lambda r: _get(r, "fit", "base_kl"),
    "nrmse_k": lambda r: _get(r, "fit", "nrmse_k"),
    "nrmse_v": lambda r: _get(r, "fit", "nrmse_v"),
    "nrmse_pooled": lambda r: _get(r, "fit", "nrmse_pooled"),
    "map_params": lambda r: _get(r, "fit", "map_params"),
    "expansion_kv": lambda r: _get(r, "geometry", "expansion_kv"),
    "cbr": lambda r: _get(r, "cbr", "cbr"),
    "f_kl": lambda r: _get(r, "cbr", "f_kl"),
    "kl_map": lambda r: _get(r, "cbr", "kl", "map"),
    **{f"long_cbr_{b // 1024}k": (lambda r, b=b: _bin(r, str(b), "cbr")) for b in (8192, 16384, 32768)},
    **{f"long_dnll_{b // 1024}k": (lambda r, b=b: _bin(r, str(b), "dnll")) for b in (8192, 16384, 32768)},
    "rank_expansion_d95": lambda r: _get(r, "rank", "expansion", "d95"),
    "recv_qk_d95": lambda r: _get(r, "rank", "receiver", "totals", "qk", "d95"),
}
"""Proxy name -> its value in one proxy JSON (None when absent)."""


def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 0-based."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    for v in np.unique(x):
        at = x == v
        if at.sum() > 1:
            r[at] = r[at].mean()
    return r


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rho (Pearson of average ranks); NaN when either side is constant."""
    a, b = ranks(np.asarray(x, dtype=np.float64)), ranks(np.asarray(y, dtype=np.float64))
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def spearman_ci(x: Sequence[float], y: Sequence[float], *, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """rho with the 2.5 / 97.5 percentiles of rho over maps resampled with replacement (degenerate resamples drop)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(x)
    rho = spearman(x, y)
    pick = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    boots = np.array([spearman(x[p], y[p]) for p in pick])
    boots = boots[np.isfinite(boots)]
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) else (float("nan"), float("nan")))
    return {"n": n, "rho": rho, "lo": float(lo), "hi": float(hi), "sig": bool(lo > 0 or hi < 0),
            "boots": len(boots)}


def read_scores(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """(pair, run_key) -> proxy JSON, every ``*.json`` under ``root``."""
    out = {}
    for p in sorted(root.rglob("*.json")):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(r, dict) and r.get("format") == "kvt-proxy-v1":
            out[(r["pair"], r["run_key"])] = r
    return out


def read_outcomes(path: Path) -> list[dict[str, Any]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"set", "pair", "run_key", "era", "eval", *OUTCOMES, "n"}
    if rows and not need <= set(rows[0]):
        raise ValueError(f"{path}: columns {sorted(need - set(rows[0]))} missing")
    for r in rows:
        for k in OUTCOMES:
            r[k] = float(r[k]) if r[k] not in ("", None) else None
    return rows


def analyse(scores: Mapping[tuple[str, str], Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]]
            ) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], list[dict[str, Any]]], list[str]]:
    """(one row per group x proxy x outcome, the joined points per group, notes on maps without proxy JSONs)."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    missing = sorted({f"{o['pair']}/{o['run_key']}" for o in outcomes if (o["pair"], o["run_key"]) not in scores})
    for o in outcomes:
        r = scores.get((o["pair"], o["run_key"]))
        if r is None:
            continue
        pt = {"pair": o["pair"], "run_key": o["run_key"], "map_name": r.get("map_name"), **{k: o[k] for k in OUTCOMES},
              **{name: f(r) for name, f in PROXIES.items()}}
        groups.setdefault((o["set"], o["era"], o["eval"]), []).append(pt)
    table = []
    for (s, era, ev), pts in sorted(groups.items()):
        for name in PROXIES:
            for out in OUTCOMES:
                xy = [(p[name], p[out]) for p in pts if p[name] is not None and p[out] is not None]
                row = {"set": s, "era": era, "eval": ev, "proxy": name, "outcome": out, "n": len(xy)}
                if len(xy) >= MIN_MAPS:
                    row.update(spearman_ci([a for a, _ in xy], [b for _, b in xy]))
                table.append(row)
    return table, groups, missing


def scatter(groups: Mapping[tuple[str, str, str], Sequence[Mapping[str, Any]]], table: Sequence[Mapping[str, Any]],
            out: Path) -> list[Path]:
    """One figure per group: g vs each proxy that has >= MIN_MAPS points (map points purple, rho in the title)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from kvt.analysis.plot import LINE_MAP, LINE_QONLY, LINE_RECEIVER

    rho = {(r["set"], r["era"], r["eval"], r["proxy"]): r for r in table if r["outcome"] == "g" and "rho" in r}
    files = []
    for (s, era, ev), pts in sorted(groups.items()):
        names = [n for n in PROXIES if (s, era, ev, n) in rho]
        if not names:
            continue
        cols = min(4, len(names))
        nrows = math.ceil(len(names) / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.0 * nrows), squeeze=False)
        for ax, name in zip(axes.flat, names, strict=False):
            xy = [(p[name], p["g"]) for p in pts if p[name] is not None and p["g"] is not None]
            x, y = np.array([a for a, _ in xy]), np.array([b for _, b in xy])
            ax.scatter(x, y, s=22, color=LINE_MAP, alpha=0.85, zorder=3)
            for ref, c in ((0.0, LINE_QONLY), (1.0, LINE_RECEIVER)):
                ax.axhline(ref, color=c, ls="--", lw=0.8, zorder=1)
            r = rho[(s, era, ev, name)]
            ax.set_title(f"{name}\nrho {r['rho']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] n={r['n']}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_ylabel("gap closed g", fontsize=7)
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        fig.suptitle(f"{s} / {era} / {ev}: proxy vs gap closed (dashed: no-context 0, receiver native 1)",
                     fontsize=9)
        fig.tight_layout()
        path = out / f"proxy_{s}_{era}_{ev}.png".replace("/", "-")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        files.append(path)
    return files


def markdown(table: Sequence[Mapping[str, Any]]) -> str:
    """The rho table (outcome g only, sorted by |rho| within each group)."""
    lines = ["| set | era | eval | proxy | n | rho | 95% CI | sig |", "|---|---|---|---|---|---|---|---|"]
    rows = [r for r in table if r["outcome"] == "g" and "rho" in r and math.isfinite(r["rho"])]
    rows.sort(key=lambda r: (r["set"], r["era"], r["eval"], -abs(r["rho"])))
    for r in rows:
        lines.append(f"| {r['set']} | {r['era']} | {r['eval']} | {r['proxy']} | {r['n']} | {r['rho']:.2f} | "
                     f"[{r['lo']:.2f}, {r['hi']:.2f}] | {'yes' if r['sig'] else 'no'} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, type=Path, help="dir of proxy JSONs (searched recursively)")
    ap.add_argument("--outcomes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    table, groups, missing = analyse(read_scores(a.scores), read_outcomes(a.outcomes))
    with open(a.out / "proxy_rho.csv", "w", newline="") as f:
        fields = ["set", "era", "eval", "proxy", "outcome", "n", "rho", "lo", "hi", "sig", "boots"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    (a.out / "proxy_points.json").write_text(json.dumps(
        {"/".join(k): v for k, v in groups.items()} | {"missing_maps": missing}, indent=1, default=str))
    files = scatter(groups, table, a.out)
    print(markdown(table))
    if missing:
        print(f"\nno proxy JSON for {len(missing)} maps: {', '.join(missing)}")
    print(f"\nwrote {a.out / 'proxy_rho.csv'}, proxy_points.json and {len(files)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
