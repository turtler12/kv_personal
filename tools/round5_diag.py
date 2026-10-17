"""Round-5 zero-training diagnostics (report 1015_why_long_output.md §10.13 (1) / §10.14), CPU only, from the existing
8k ZebraLogic-50 readouts (tools/why_long_output.py readout --tokens 8192, one npz per item with per-token
<arm>.tf_kl / <arm>.own_kl / <arm>.own_natp) and the maps' merged eval rows (first pass + 8k retry).

(a) drift decomposed: ABSOLUTE own-trajectory KL per token, TF KL per token, their ratio and the native-p<.01 hazard
    per 1k own tokens, by position bin; each map − G2n8 (s0) with the same puzzle-cluster resamples (paired), next to
    the seed gap G2n8s1 − G2n8.
(b) does drift predict failure? per (map, item): correct ~ own hazard (and own KL) with item fixed effects
    (linear probability, within-item demeaned; puzzle-cluster bootstrap) + a discordant-pair sign test.
(c) drift vs context length (Spearman, item level: per-item drift averaged over maps).

    python tools/round5_diag.py --maps G2n8 G2n8s1 G4 G4n16s65 G2n8long G2n8sup1k
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BINS = [(0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (1024, 8192)]
REASON = "/dev/shm/why_long_store/reason/zebralogic/1.7B-to-8B"


def load(maps: list[str], n: int, readout_root: Path) -> tuple[list, dict, dict]:
    from why_long_output import arm_rows
    from why_long_summary import cluster_map

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    items = R.REASON_BENCHES["zebralogic"].load()[:n]
    by_id = {it.id: it for it in items}
    cm = cluster_map("zebralogic")
    data: dict[str, list[dict]] = {}
    for m in maps:
        rows = arm_rows("zebralogic", f"{REASON}/A-_B@file_{m}-*.jsonl", by_id)
        per = []
        for j, it in enumerate(items):
            with np.load(readout_root / f"{m}_8k" / f"{j:03d}.npz") as z:
                a = {k.split(".", 1)[1]: z[k] for k in z.files if k.startswith(f"{m}_8k.")}
            r = rows[it.id]
            per.append({"tf": a["tf_kl"], "own": a.get("own_kl", np.zeros(0)), "natp": a.get("own_natp", np.zeros(0)),
                        "correct": bool(r["correct"]), "ctx": int(r.get("context_tokens") or 0),
                        "gen": int(r.get("gen_tokens") or 0)})
        data[m] = per
    return items, data, cm


def bin_sums(per: list[dict], lo: int, hi: int) -> dict[str, np.ndarray]:
    return {"own_n": np.array([p["own"][lo:hi].sum() for p in per]),
            "own_d": np.array([len(p["own"][lo:hi]) for p in per], float),
            "tf_n": np.array([p["tf"][lo:hi].sum() for p in per]),
            "tf_d": np.array([len(p["tf"][lo:hi]) for p in per], float),
            "hz": np.array([(p["natp"][lo:hi] < 0.01).sum() for p in per], float)}


def stats(s: dict, w: np.ndarray) -> dict[str, float]:
    own = (w * s["own_n"]).sum() / max((w * s["own_d"]).sum(), 1e-9)
    tf = (w * s["tf_n"]).sum() / max((w * s["tf_d"]).sum(), 1e-9)
    return {"own": own, "tf": tf, "ratio": own / tf if tf > 0 else np.nan,
            "hz": 1000 * (w * s["hz"]).sum() / max((w * s["own_d"]).sum(), 1e-9),
            "n_tok": float((w * s["own_d"]).sum())}


def ci(vals: np.ndarray) -> tuple[float, float]:
    v = vals[np.isfinite(vals)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v.size else (np.nan, np.nan)


def part_a(items, data, W, ref: str, seed_alt: str | None) -> None:
    print("\n## (a) drift decomposed (per token; ratio = own/TF; hazard = native p<.01 events per 1k own tokens)")
    print("| map | bin | n items w/ own tokens | own KL | TF KL | ratio | hazard /1k | own KL − ref [95% CI] | "
          "hazard − ref [95% CI] | ratio − ref [95% CI] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lo, hi in BINS:
        sr = bin_sums(data[ref], lo, hi)
        bref = [stats(sr, w) for w in W]
        for m in data:
            s = bin_sums(data[m], lo, hi)
            e = stats(s, np.ones(len(items)))
            cells = [m, f"{lo}–{hi}", str(int((s["own_d"] > 0).sum())), f"{e['own']:.4f}", f"{e['tf']:.4f}",
                     f"{e['ratio']:.2f}", f"{e['hz']:.2f}"]
            if m == ref:
                cells += ["—"] * 3
            else:
                er = stats(sr, np.ones(len(items)))
                bs = [stats(s, w) for w in W]
                for k, p in (("own", 4), ("hz", 2), ("ratio", 2)):
                    d = np.array([b[k] - r[k] for b, r in zip(bs, bref)])
                    lo_, hi_ = ci(d)
                    cells.append(f"{e[k] - er[k]:+.{p}f} [{lo_:+.{p}f}, {hi_:+.{p}f}]")
            print("| " + " | ".join(cells) + " |")
    if seed_alt:
        print(f"\nseed gap = {seed_alt} − {ref} (same recipe, fit seed 1 vs 0); a map's difference 'beyond the seed gap' "
              "must exceed it in size AND have a CI excluding 0.")


def item_hazard(p: dict, lo: int = 0, hi: int = 8192) -> tuple[float, float]:
    o, n = p["own"][lo:hi], p["natp"][lo:hi]
    if len(o) == 0:
        return np.nan, np.nan
    return 1000 * float((n < 0.01).sum()) / len(o), float(o.mean())


def part_b(items, data, cm) -> None:
    print("\n## (b) does drift predict failure? (maps × items, item fixed effects)")
    maps = list(data)
    ids = [it.id for it in items]
    for lab, lo in (("whole trajectory", 0), ("late 1k+ (items reaching 1k)", 1024)):
        for pred in ("hazard", "own KL"):
            k = 0 if pred == "hazard" else 1
            X = np.array([[item_hazard(data[m][j], lo)[k] for m in maps] for j in range(len(items))])  # [items, maps]
            Y = np.array([[float(data[m][j]["correct"]) for m in maps] for j in range(len(items))])
            ok = np.isfinite(X)
            # within-item demeaning over the maps present for that item
            def slope(wt: np.ndarray) -> float:
                num = den = 0.0
                for j in range(len(items)):
                    sel = ok[j]
                    if sel.sum() < 2 or wt[j] == 0:
                        continue
                    x, y = X[j, sel], Y[j, sel]
                    x, y = x - x.mean(), y - y.mean()
                    num += wt[j] * (x * y).sum()
                    den += wt[j] * (x * x).sum()
                return num / den if den > 0 else np.nan
            from why_long_summary import _weights
            Wb = _weights([cm[i] for i in ids])
            est = slope(np.ones(len(items)))
            lo_, hi_ = ci(np.array([slope(w) for w in Wb]))
            sd = np.nanstd(X[ok])
            # discordant pairs: same item, one map right and one wrong -> is the wrong one's drift higher?
            hi_wrong = tot = 0
            for j in range(len(items)):
                for a in range(len(maps)):
                    for b in range(a + 1, len(maps)):
                        if ok[j, a] and ok[j, b] and Y[j, a] != Y[j, b] and X[j, a] != X[j, b]:
                            wrong, right = (a, b) if Y[j, a] == 0 else (b, a)
                            tot += 1
                            hi_wrong += X[j, wrong] > X[j, right]
            from math import comb
            p2 = min(1.0, 2 * sum(comb(tot, i) for i in range(max(hi_wrong, tot - hi_wrong), tot + 1)) / 2 ** tot) if tot else np.nan
            print(f"- {lab}, predictor {pred}: n {int(ok.sum())} (map, item) cells; within-item slope "
                  f"{est:+.4f} [{lo_:+.4f}, {hi_:+.4f}] accuracy per unit (×1 SD = {est * sd:+.3f}); discordant pairs: "
                  f"wrong map has higher {pred} in {hi_wrong}/{tot} (sign test p {p2:.3f})")
    acc = {m: np.mean([p["correct"] for p in data[m]]) for m in maps}
    print("- accuracy on these 50 items: " + ", ".join(f"{m} {v:.2f}" for m, v in acc.items()))


def part_c(items, data) -> None:
    def spearmanr(x: np.ndarray, y: np.ndarray, perms: int = 10000) -> tuple[float, float]:
        """Spearman rho (average ranks for ties) + two-sided permutation p (numpy only; no scipy on the pod)."""
        def rank(v: np.ndarray) -> np.ndarray:
            o = np.argsort(v, kind="mergesort")
            r = np.empty(len(v))
            r[o] = np.arange(len(v), dtype=float)
            for u in np.unique(v):  # average ties
                m = v == u
                r[m] = r[m].mean()
            return r
        rx, ry = rank(x), rank(y)
        rho = float(np.corrcoef(rx, ry)[0, 1])
        rng = np.random.default_rng(0)
        null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(perms)])
        return rho, float((np.abs(null) >= abs(rho)).mean())

    print("\n## (c) drift vs context length (item level; drift averaged over maps)")
    ctx = np.array([data[next(iter(data))][j]["ctx"] for j in range(len(items))], float)
    print(f"- context tokens: median {np.median(ctx):.0f}, range {ctx.min():.0f}–{ctx.max():.0f}")
    for lab, fn in (("own/TF ratio (whole)", lambda p: p["own"].mean() / p["tf"].mean() if len(p["own"]) and p["tf"].mean() > 0 else np.nan),
                    ("own KL (whole)", lambda p: p["own"].mean() if len(p["own"]) else np.nan),
                    ("hazard /1k (whole)", lambda p: item_hazard(p)[0]),
                    ("TF KL (whole)", lambda p: p["tf"].mean())):
        v = np.array([np.nanmean([fn(data[m][j]) for m in data]) for j in range(len(items))])
        ok = np.isfinite(v)
        r, p = spearmanr(ctx[ok], v[ok])
        print(f"- {lab}: Spearman rho {r:+.2f} (p {p:.3f}, n {int(ok.sum())})")
        if lab.startswith("hazard"):
            import re
            cells = np.array([np.prod([int(g) for g in re.search(r"(\d+)x(\d+)", it.id).groups()]) for it in items], float)
            r1, p1 = spearmanr(cells, ctx)
            r2, p2 = spearmanr(cells[ok], v[ok])
            # residualize hazard ranks on puzzle size ranks within the same-size groups: hazard vs ctx within size
            within = [(c, j) for c in np.unique(cells) for j in np.where((cells == c) & ok)[0]]
            xs = np.array([ctx[j] - ctx[(cells == c) & ok].mean() for c, j in within])
            ys = np.array([v[j] - v[(cells == c) & ok].mean() for c, j in within])
            r3, p3 = spearmanr(xs, ys)
            print(f"  puzzle size (houses × attributes): vs context rho {r1:+.2f} (p {p1:.3f}); vs hazard rho {r2:+.2f} "
                  f"(p {p2:.3f}); hazard vs context WITHIN size (demeaned per size) rho {r3:+.2f} (p {p3:.3f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="+", required=True)
    ap.add_argument("--ref", default="G2n8")
    ap.add_argument("--seed-alt", default="G2n8s1")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--readout-root", default="/root/why_long/readout/zebralogic")
    a = ap.parse_args()
    from why_long_summary import _weights

    items, data, cm = load(a.maps, a.n, Path(a.readout_root))
    W = _weights([cm[it.id] for it in items])
    print(f"items {len(items)}, puzzle clusters {len(set(cm[it.id] for it in items))}, resamples {len(W)}")
    part_a(items, data, W, a.ref, a.seed_alt if a.seed_alt in data else None)
    part_b(items, data, cm)
    part_c(items, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
