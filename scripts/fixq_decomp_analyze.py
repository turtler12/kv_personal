"""fixq round 3, STEP A analysis of ``fixq_attn_decomp.py`` JSONL: per-arm attention metrics (mean over items, over
layers 31-55 and all 16), gap closure G vs blend e=.5, the norm audit distributions per layer, and the proxy check
(point-biserial of per-item metrics with gsminf correctness over the calibration arms s2 / e.75 / e.5).

    python scripts/fixq_decomp_analyze.py SHARD.jsonl ... --rows s2=A.jsonl e0.75=B.jsonl,B1.jsonl e0.5=C.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixq_analyze import load  # noqa: E402

MET = ("top32", "top8", "mass8", "ctx_mass", "pearson", "entropy", "std_ratio", "aout_rel_mse")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--rows", nargs="*", default=[])
    a = ap.parse_args()
    items = [json.loads(x) for s in a.shards for x in Path(s).read_text().splitlines()]
    items.sort(key=lambda r: r["rank"])
    layers = sorted(int(i) for i in items[0]["layers"])
    mid = [i for i in layers if 31 <= i <= 55]
    arms = [k for k in items[0]["layers"][str(layers[0])] if k != "native"]
    print(f"items {len(items)} (ctx {min(r['ctx'] for r in items)}-{max(r['ctx'] for r in items)}), layers {layers}, "
          f"max rope rel err {max(r['rope_rel_err'] for r in items):.2e}")

    def per_item(arm: str, met: str, sel: list[int]) -> np.ndarray:
        return np.array([np.mean([r["layers"][str(i)][arm][met] for i in sel]) for r in items])

    for tag, sel in (("layers 31-55", mid), ("all 16 layers", layers)):
        print(f"\n### STEP A, {tag} (mean over {len(items)} items)\n")
        print("| arm | " + " | ".join(MET) + " | G top32 | G mass8 |")
        print("|---|" + "---|" * (len(MET) + 2))
        nat = {m: per_item("native", m, sel).mean() for m in ("entropy", "ctx_mass", "mass8")}
        print("| native | 1 | 1 | " + f"{nat['mass8']:.3f} | {nat['ctx_mass']:.3f} | 1 | {nat['entropy']:.3f} | 1 | 0 | | |")
        base = {m: per_item("s2", m, sel).mean() for m in MET}
        half = {m: per_item("e0.5", m, sel).mean() for m in MET}
        for arm in arms:
            v = {m: per_item(arm, m, sel).mean() for m in MET}
            g = {m: (v[m] - base[m]) / (half[m] - base[m]) for m in ("top32", "mass8")}
            print(f"| {arm} | " + " | ".join(f"{v[m]:.3f}" for m in MET) + f" | {g['top32']:+.2f} | {g['mass8']:+.2f} |")

    print("\n### per-layer top32 / mass8 (mean over items)\n")
    show = [x for x in ("s2", "e0.75", "e0.5", "kv_norm_c", "kv_dir_c", "kv_norm", "kv_dir", "k_dir_c", "tau1.5")
            if x in arms]
    print("| layer | " + " | ".join(show) + " |")
    print("|---|" + "---|" * len(show))
    for i in layers:
        print(f"| {i} | " + " | ".join(f"{per_item(x, 'top32', [i]).mean():.2f} / {per_item(x, 'mass8', [i]).mean():.2f}"
                                       for x in show) + " |")

    print("\n### norm audit, s2 vs native (mapped rows): p10 / p50 / p90 over items x 4 KV heads of the per-(item, head)"
          " aggregate; tok = median over items x heads of the per-token p50\n")
    for slot in ("k", "v"):
        print(f"\n{slot.upper()}:\n")
        print("| layer | NRMSE | NRMSE centered | RMS ratio | centered RMS ratio | cos | centered cos | tok ratio p50 |"
              " tok centered ratio p10/p50/p90 | mean share |mu|^2/E|x|^2 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for i in [*layers, "all"]:
            sel = layers if i == "all" else [i]
            hs = [h for r in items for j in sel for h in r["audit"][str(j)][slot]["heads"]]
            nr = [r["audit"][str(j)][slot]["nrmse"] for r in items for j in sel]
            nrc = [r["audit"][str(j)][slot]["nrmse_c"] for r in items for j in sel]
            f = lambda key: "/".join(f"{x:.2f}" for x in np.percentile([h[key] for h in hs], [10, 50, 90]))  # noqa: E731
            tq = [np.median([h["ratio_c_q"][k] for h in hs]) for k in range(3)]
            print(f"| {i} | {np.median(nr):.3f} | {np.median(nrc):.3f} | {f('rms')} | {f('rms_c')} | {f('cos')} | "
                  f"{f('cos_c')} | {np.median([h['ratio_q'][1] for h in hs]):.2f} | "
                  + "/".join(f"{x:.2f}" for x in tq) + f" | {np.median([h['mu_share'] for h in hs]):.2f} |")

    if a.rows:
        rows = {k: load([Path(p) for p in v.split(",")]) for k, v in (x.split("=", 1) for x in a.rows)}
        ids = [r["id"] for r in items]
        print("\n### proxy check: point-biserial r of per-item metric (layers 31-55 / all 16) with gsminf correctness, "
              f"pooled over arms {list(rows)} x {len(ids)} items; 'within' = metric centered per item\n")
        print("| metric | pooled r (31-55) | pooled r (all) | within-item r (31-55) | within-item r (all) |")
        print("|---|---|---|---|---|")
        y = np.array([float(rows[k][i]["correct"]) for k in rows for i in ids])
        for m in ("top32", "top8", "mass8", "pearson", "entropy", "aout_rel_mse"):
            out = []
            for sel in (mid, layers):
                x = np.concatenate([per_item(k, m, sel) for k in rows])
                out.append(np.corrcoef(x, y)[0, 1])
            for sel in (mid, layers):
                xs = np.stack([per_item(k, m, sel) for k in rows])
                ys = np.stack([[float(rows[k][i]["correct"]) for i in ids] for k in rows])
                xc, yc = (xs - xs.mean(0)).ravel(), (ys - ys.mean(0)).ravel()
                out.append(float((xc * yc).sum() / np.sqrt((xc ** 2).sum() * (yc ** 2).sum())))
            print(f"| {m} | " + " | ".join(f"{v:+.3f}" for v in out) + " |")
        for k in rows:
            print(f"{k}: acc {np.mean([rows[k][i]['correct'] for i in ids]):.3f} on these {len(ids)} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
