#!/usr/bin/env python3
"""1015 fine-tune vs transfer: analysis (CPU) -- CV selection tables, per-arm scores with k samples per item, paired
repo/meeting-clustered bootstrap CIs (tools/reason_ci.ClusterBoot, 10,000 resamples), gap closed, the pre-registered
non-inferiority margin, latency (tools/ft1015/latency.py measurements x each arm's own output lengths) and the
quality-vs-latency plot.

Spec (JSON): {"bench": "deveval", "pair": "1.7B-8B", "seeds": [1,2,3,4], "latency": "<latency json>",
  "arms": [{"label": "A (1.7B)", "fits": [{"pair": "1.7B-8B", "arm": "A"}], "kind": "native:1.7B"},
           {"label": "F1", "fits": [{"arm": "A@sft:dv_f1_..._s0-ep2"}, ...], "kind": "native:1.7B", "seeds": [...]}, ...],
  "ref": "A (1.7B)", "top": "B (8B)", "transfer": "T", "cv": [{"family": "F1", "prefix": "dv_f1", "lrs": [...]}, ...]}
A fit = one result set per sampling seed (kvt.reason --seeds); an arm's per-item score = the mean over its fits x seeds.

    python tools/ft1015/report.py tables spec.json --md out.md --json out.json --plot plots/1015_..._deveval.png
    python tools/ft1015/report.py cv --bench deveval --family dv_f1 --lrs 5e-06 1e-05 2e-05 --epochs 3
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import reason_ci as RC  # noqa: E402

NI_MARGIN = 0.03


def fit_rows(bench: str, pair: str, arm: str, seed: int, first_max_new: int) -> dict[str, dict] | None:
    """{item id: merged row with 'score'} of one result set (arm, seed), or None when it is not there / not scored."""
    found = RC.discover(bench, pair, first_max_new=first_max_new, seed=seed)
    f = found.get(arm)
    if f is None or f.first is None:
        return None
    fn = importlib.import_module(f"kvt.gen_{bench.split('_')[0]}").arm_scores
    try:
        rows = fn(f.first, f.retry)
    except KeyError:
        return None
    return {i: {**r, "score": float(r["score"]) if r.get("score") is not None else float(bool(r["pass"]))}
            for i, r in rows.items()}


def arm_matrix(spec_arm: dict, bench: str, pair: str, seeds: list[int], ids: list[str], first_max_new: int
               ) -> dict[str, Any]:
    """Per arm: scores [fits, seeds, items], gen tokens likewise, plus what is missing."""
    fits = spec_arm["fits"]
    sds = spec_arm.get("seeds", seeds)
    sc = np.full((len(fits), len(sds), len(ids)), np.nan)
    gt = np.full_like(sc, np.nan)
    missing = []
    for fi, f in enumerate(fits):
        for si, s in enumerate(sds):
            rows = fit_rows(bench, f.get("pair", pair), f["arm"], s, first_max_new)
            if rows is None or any(i not in rows for i in ids):
                missing.append(f"{f['arm']} seed {s}")
                continue
            sc[fi, si] = [rows[i]["score"] for i in ids]
            gt[fi, si] = [rows[i]["gen_tokens"] for i in ids]
    return {"scores": sc, "gen_tokens": gt, "missing": missing, "seeds": sds}


def stat_str(s: Any, pct: bool = False) -> str:
    return f"{s.point:+.3f} [{s.lo:+.3f}, {s.hi:+.3f}]" if not pct else f"{s.point:.0%} [{s.lo:.0%}, {s.hi:.0%}]"


def latency_table(lat: dict, kind: str, ids: list[str], gen_tokens: np.ndarray) -> dict[str, float] | None:
    """Per item: TTFT(kind) + mean gen tokens x step ms at the item's cache length (linear interpolation on the
    batch-1 grid of the decoding model). Returns medians / p90s (ms)."""
    if lat is None or kind not in lat["kinds"]:
        return None
    k = lat["kinds"][kind]
    dec_kind = "native:" + k["decode_model"]
    grid = lat["kinds"].get(dec_kind, {}).get("decode_step_ms_batch1") or {}
    if not grid:
        return None
    xs = np.array(sorted(int(x) for x in grid))
    ys = np.array([grid[str(x)] for x in xs])
    ttft = np.array([k["ttft"][i]["ms"] for i in ids])
    plen = np.array([k["ttft"][i]["prompt_tokens"] for i in ids])
    g = np.nanmean(gen_tokens.reshape(-1, len(ids)), axis=0)
    step = np.interp(plen + g, xs, ys)
    dec = g * step
    tot = ttft + dec
    return {"ttft_med": float(np.median(ttft)), "ttft_p90": float(np.percentile(ttft, 90)),
            "dec_med": float(np.median(dec)), "dec_p90": float(np.percentile(dec, 90)),
            "tot_med": float(np.median(tot)), "tot_p90": float(np.percentile(tot, 90)),
            "tot_mean": float(np.mean(tot)), "gen_mean": float(np.mean(g)), "per_item_total": tot.tolist()}


def tables(a: argparse.Namespace) -> int:
    spec = json.loads(Path(a.spec).read_text())
    bench, pair, seeds = spec["bench"], spec["pair"], spec["seeds"]
    b = RC.load_bench(bench)
    items = b.load()
    ids = [it.id for it in items]
    clusters = [RC.item_cluster(bench, it) for it in items]
    boot = RC.ClusterBoot(clusters)
    lat = json.loads(Path(spec["latency"]).read_text()) if spec.get("latency") and Path(spec["latency"]).exists() \
        else None
    arms: dict[str, dict] = {}
    for sa in spec["arms"]:
        m = arm_matrix(sa, bench, pair, seeds, ids, b.max_new)
        sc = m["scores"]
        complete = not m["missing"]
        per_item = np.nanmean(sc.reshape(-1, len(ids)), axis=0) if np.isfinite(sc).any() else None
        arms[sa["label"]] = {**sa, **m, "complete": complete, "per_item": per_item}
    ref, top, tr = spec.get("ref"), spec.get("top"), spec.get("transfer")
    out_rows = []
    md = [f"### {bench}: score per arm (k = {len(seeds)} samples per item; mean over fits x samples), 95% CIs = "
          f"{RC.N_BOOT:,} cluster-bootstrap resamples of whole {RC.cluster_noun(bench)} ({boot.G})", "",
          "| arm | fits x samples | score [95% CI] | − 1.7B [CI] | − T [CI] | gap closed | per-fit means | mean gen tok |"
          " TTFT med / p90 (ms) | total med / p90 (s) | vs 8B total |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    b_lat = None
    for label, r in arms.items():
        if r["per_item"] is not None and top in arms and label == top:
            b_lat = latency_table(lat, r.get("kind", ""), ids, r["gen_tokens"])
    for label, r in arms.items():
        pi = r["per_item"]
        if pi is None or not np.isfinite(pi).all():
            md.append(f"| {label} | pending ({', '.join(r['missing'][:3])}{'…' if len(r['missing']) > 3 else ''}) |"
                      + " |" * 9)
            continue
        s = boot.mean(pi)
        row: dict[str, Any] = {"label": label, "score": s.point, "lo": s.lo, "hi": s.hi,
                               "n_fits": r["scores"].shape[0], "n_samples": r["scores"].shape[1],
                               "complete": r["complete"]}
        cells = [label + ("" if r["complete"] else " (incomplete)"),
                 f"{r['scores'].shape[0]} x {r['scores'].shape[1]}", f"{s.point:.3f} [{s.lo:.3f}, {s.hi:.3f}]"]
        for other in (ref, tr):
            o = arms.get(other)
            if o is None or o["per_item"] is None or other == label or not np.isfinite(o["per_item"]).all():
                cells.append("—")
                continue
            d = boot.mean(pi - o["per_item"])
            row[f"d_{other}"] = (d.point, d.lo, d.hi)
            cells.append(stat_str(d))
        if ref in arms and top in arms and arms[ref]["per_item"] is not None and arms[top]["per_item"] is not None \
                and label not in (ref,):
            g = boot.ratio(pi - arms[ref]["per_item"], arms[top]["per_item"] - arms[ref]["per_item"])
            row["gap_closed"] = (g.point, g.lo, g.hi)
            cells.append(f"{g.point:.0%} [{g.lo:.0%}, {g.hi:.0%}]")
        else:
            cells.append("—")
        fm = np.nanmean(r["scores"], axis=(1, 2))
        row["fit_means"] = fm.tolist()
        cells.append(", ".join(f"{x:.3f}" for x in fm) if len(fm) > 1 else "—")
        gtk = float(np.nanmean(r["gen_tokens"]))
        row["gen_tokens"] = gtk
        cells.append(f"{gtk:.0f}")
        lt = latency_table(lat, r.get("kind", ""), ids, r["gen_tokens"])
        if lt:
            row["latency"] = {k: v for k, v in lt.items() if k != "per_item_total"}
            cells.append(f"{lt['ttft_med']:.0f} / {lt['ttft_p90']:.0f}")
            cells.append(f"{lt['tot_med'] / 1000:.2f} / {lt['tot_p90'] / 1000:.2f}")
            cells.append(f"{lt['tot_mean'] / b_lat['tot_mean']:.2f}x" if b_lat else "—")
        else:
            cells += ["—", "—", "—"]
        md.append("| " + " | ".join(cells) + " |")
        out_rows.append(row)
    # pre-registered non-inferiority: FT arm - transfer arm, margin NI_MARGIN
    ni = []
    for p in spec.get("ni_pairs", []):
        x, y = arms.get(p[0]), arms.get(p[1])
        if not x or not y or x["per_item"] is None or y["per_item"] is None:
            continue
        if not (np.isfinite(x["per_item"]).all() and np.isfinite(y["per_item"]).all()):
            continue
        d = boot.mean(x["per_item"] - y["per_item"])
        verdict = ("FT better (CI > 0)" if d.lo > 0 else "FT non-inferior (CI lower bound > −margin)" if d.lo > -NI_MARGIN
                   else "transfer better (CI < 0)" if d.hi < 0 else "inconclusive (CI crosses −margin)")
        ni.append({"ft": p[0], "transfer": p[1], "d": (d.point, d.lo, d.hi), "verdict": verdict})
    if ni:
        md += ["", f"Pre-registered non-inferiority (margin ±{NI_MARGIN}): FT − transfer, paired, clustered", "",
               "| FT arm | transfer arm | FT − transfer [95% CI] | verdict |", "|---|---|---|---|"]
        md += [f"| {n['ft']} | {n['transfer']} | {n['d'][0]:+.3f} [{n['d'][1]:+.3f}, {n['d'][2]:+.3f}] | {n['verdict']} |"
               for n in ni]
    if lat:
        md += ["", f"Measured on {lat['gpu']} ({lat['date']}): decode ms/token at batch 1 (static cache length) and "
               "batch-16 throughput", "", "| decode kind | resident weights GB | ms/token @1k / 4k / 16k / 32k | "
               "batch 16 tok/s | batch 16 peak GB |", "|---|---|---|---|---|"]
        for kind, k in lat["kinds"].items():
            gr = k.get("decode_step_ms_batch1") or {}
            cells = " / ".join(f"{gr[str(x)]:.1f}" if str(x) in gr else "—" for x in (1024, 4096, 16384, 32768))
            b16 = k.get("decode_batch16") or {}
            md.append(f"| {kind} | {k['resident_weights_gb']:.1f} | {cells} | {b16.get('tokens_per_s', float('nan')):.0f}"
                      f" | {b16.get('peak_gb', float('nan')):.1f} |")
    Path(a.md).write_text("\n".join(md) + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": out_rows, "ni": ni}, indent=1, default=float))
    if a.plot:
        plot(out_rows, a.plot, f"{bench}: quality vs latency (H200, batch 1)", spec.get("plot_style", {}))
    print("\n".join(md))
    return 0


def plot(rows: list[dict], path: str, title: str, style: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5))
    groups = {"native": "#6b7280", "ft": "#2563eb", "transfer": "#dc2626", "lora": "#93c5fd"}
    for r in rows:
        if "latency" not in r:
            continue
        g = style.get(r["label"], "ft")
        x = r["latency"]["tot_med"] / 1000
        ax.errorbar([x], [r["score"]], yerr=[[r["score"] - r["lo"]], [r["hi"] - r["score"]]], fmt="o",
                    color=groups.get(g, "#111827"), capsize=3, ms=6)
        ax.annotate(r["label"], (x, r["score"]), textcoords="offset points", xytext=(6, 4), fontsize=8,
                    color=groups.get(g, "#111827"))
    ax.set_xlabel("median end-to-end latency per item (s): TTFT + own output length x decode ms/token")
    ax.set_ylabel("score (mean of k samples per item), 95% cluster CI")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in
               (("native", groups["native"]), ("fine-tuned 1.7B", groups["ft"]), ("KV transfer 1.7B→8B",
                                                                               groups["transfer"]),
                ("LoRA r3/r32 (1013, H100, 1 sample)", groups["lora"]))]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def cv(a: argparse.Namespace) -> int:
    """CV selection table: pass@1 per (lr, epoch) pooled over the folds' held-out items x seeds."""
    res = {}
    for lr in a.lrs:
        for ep in range(1, a.epochs + 1):
            vals, missing, per_fold = [], [], []
            for f in range(a.folds):
                bench = f"{a.bench}_cv{f}"
                arm = f"A@sft:{a.family}_lr{lr}_f{f}-ep{ep}"
                fv = []
                for s in a.seeds:
                    rows = fit_rows(bench, a.pair, arm, s, a.first_max_new)
                    if rows is None:
                        missing.append(f"f{f}s{s}")
                        continue
                    fv += [r["score"] for r in rows.values()]
                vals += fv
                per_fold.append(float(np.mean(fv)) if fv else float("nan"))
            res[(lr, ep)] = (float(np.mean(vals)) if vals else float("nan"), len(vals), missing, per_fold)
    best = max((k for k, v in res.items() if not v[2]), key=lambda k: res[k][0], default=None)
    refs = {}  # the same held-out items: native A (deveval_cv<f>) and the 8B's samples (task train / val benches)
    b8 = {}
    for split in ("train", "val"):
        for s in a.seeds:
            rows = fit_rows(f"{a.bench}_task_{split}", a.pair, "B", s, a.first_max_new) or {}
            for i, r in rows.items():
                b8.setdefault(i, []).append(r["score"])
    for label in ("A", "B"):
        vals, per_fold = [], []
        for f in range(a.folds):
            fv = []
            if label == "A":
                for s in a.seeds:
                    rows = fit_rows(f"{a.bench}_cv{f}", a.pair, "A", s, a.first_max_new)
                    fv += [r["score"] for r in rows.values()] if rows else []
            else:
                from kvt.sft_small import cv_items

                fv = [x for it in cv_items(a.bench, f) for x in b8.get(it.id, [])]
            vals += fv
            per_fold.append(float(np.mean(fv)) if fv else float("nan"))
        refs[label] = (float(np.mean(vals)) if vals else float("nan"), len(vals), per_fold)
    print(f"CV {a.family} ({a.bench}, {a.folds} repo-grouped folds, seeds {a.seeds}):")
    print("| lr | epoch | CV score | n | per fold | missing |")
    print("|---|---|---|---|---|---|")
    for (lr, ep), (m, n, miss, pf) in res.items():
        mark = " **(selected)**" if (lr, ep) == best else ""
        print(f"| {lr} | {ep} | {m:.3f}{mark} | {n} | {', '.join(f'{x:.3f}' for x in pf)} | {len(miss)} |")
    for label, (m, n, pf) in refs.items():
        print(f"| ({'native 1.7B' if label == 'A' else 'native 8B'}) | — | {m:.3f} | {n} | {', '.join(f'{x:.3f}' for x in pf)} | |")
    if a.json:
        Path(a.json).write_text(json.dumps({"family": a.family, "best": best, "refs": refs, "table": {f"{k[0]}|{k[1]}": v for k, v
                                                                                       in res.items()}}, indent=1))
    return 0


def files(a: argparse.Namespace) -> int:
    """Result files (first pass + retry) of every arm matching a prefix on the benches, for the given seeds: one path
    per line (the input of the scorers)."""
    out = []
    for bench in a.benches:
        fm = RC.load_bench(bench).max_new
        for s in a.seeds:
            for arm, f in RC.discover(bench, a.pair, first_max_new=fm, seed=s).items():
                if any(arm == p or (p.endswith("*") and arm.startswith(p[:-1])) for p in a.arms):
                    out += [str(x) for x in (f.first, f.retry) if x is not None]
    print("\n".join(sorted(set(out))))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/ft1015/report.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fl = sub.add_parser("files")
    fl.add_argument("--benches", nargs="+", required=True)
    fl.add_argument("--pair", default="1.7B-8B")
    fl.add_argument("--arms", nargs="+", required=True, help="arm labels (exact) or prefixes ending in * (e.g. 'A@sft:dv_f1*')")
    fl.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    t = sub.add_parser("tables")
    t.add_argument("spec")
    t.add_argument("--md", required=True)
    t.add_argument("--json", default=None)
    t.add_argument("--plot", default=None)
    c = sub.add_parser("cv")
    c.add_argument("--bench", default="deveval")
    c.add_argument("--pair", default="1.7B-8B")
    c.add_argument("--family", required=True)
    c.add_argument("--lrs", nargs="+", required=True)
    c.add_argument("--epochs", type=int, default=3)
    c.add_argument("--folds", type=int, default=4)
    c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    c.add_argument("--first-max-new", type=int, default=1024)
    c.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    return {"tables": tables, "cv": cv, "files": files}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
