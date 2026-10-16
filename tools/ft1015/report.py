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


def think_scores(first: Path, retry: Path | None, bench: str) -> dict[str, dict]:
    """Thinking-on (letters / answer-key) benches: kvt.reason's merged first pass + retry; score = correct (outcome)."""
    from kvt.reason import merge_retry, read_results

    b = RC.load_bench(bench)
    by_id = {it.id: it for it in b.load()}
    a = {i: r for i, r in read_results(first, b, by_id).items() if i in by_id}
    r = {i: x for i, x in read_results(retry, b, by_id).items() if i in by_id} if retry else {}
    return {i: {**x, "score": float(x["correct"])} for i, x in merge_retry(a, r).items()}


def fit_rows(bench: str, pair: str, arm: str, seed: int, first_max_new: int) -> dict[str, dict] | None:
    """{item id: merged row with 'score'} of one result set (arm, seed), or None when it is not there / not scored.
    Generation benches score through kvt.gen_<bench>.arm_scores; any other (thinking-on) bench = answer-key correctness."""
    found = RC.discover(bench, pair, first_max_new=first_max_new, seed=seed)
    f = found.get(arm)
    if f is None or f.first is None:
        return None
    try:
        fn = importlib.import_module(f"kvt.gen_{bench.split('_')[0]}").arm_scores
    except ModuleNotFoundError:
        return think_scores(f.first, f.retry, bench)
    try:
        rows = fn(f.first, f.retry, bench=bench) if bench.startswith("qmsum") else fn(f.first, f.retry)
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
    timeouts = 0
    missing = []
    for fi, f in enumerate(fits):
        for si, s in enumerate(sds):
            rows = fit_rows(bench, f.get("pair", pair), f["arm"], s, first_max_new)
            if rows is None or any(i not in rows for i in ids):
                missing.append(f"{f['arm']} seed {s}")
                continue
            sc[fi, si] = [rows[i]["score"] for i in ids]
            gt[fi, si] = [rows[i]["gen_tokens"] for i in ids]
            timeouts += sum(rows[i].get("result") == "TimeOut" for i in ids)
    return {"scores": sc, "gen_tokens": gt, "missing": missing, "seeds": sds, "timeouts": timeouts}


def stratum_stat(boot: Any, v: np.ndarray, mask: np.ndarray) -> Any:
    """Mean of v over the items in mask, with the SAME cluster resamples (W) as every other statistic."""
    sv = np.bincount(boot.idx, weights=np.where(mask, v, 0.0), minlength=boot.G)
    sc = np.bincount(boot.idx, weights=mask.astype(float), minlength=boot.G)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = (boot.W @ sv) / (boot.W @ sc)
        point = sv.sum() / sc.sum() if sc.sum() else float("nan")
    return boot._stat(point, boots)


def interaction_stat(boot: Any, v: np.ndarray, hi: np.ndarray) -> Any:
    """mean(v | hi) - mean(v | not hi), joint resamples."""
    def parts(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.bincount(boot.idx, weights=np.where(m, v, 0.0), minlength=boot.G),
                np.bincount(boot.idx, weights=m.astype(float), minlength=boot.G))
    (s1, c1), (s0, c0) = parts(hi), parts(~hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = (boot.W @ s1) / (boot.W @ c1) - (boot.W @ s0) / (boot.W @ c0)
        point = s1.sum() / c1.sum() - s0.sum() / c0.sum()
    return boot._stat(point, boots)


def out_of_context_share(bench: str, items: list) -> np.ndarray:
    """Per eval item: share of the reference body's identifiers (Python names, keywords / builtins excluded) that do NOT
    occur as a name in the shown context (H3). Reference bodies from the pinned Source_Code tar, cached locally."""
    import builtins
    import keyword
    import re

    cache = Path("/root/ft1015/eval_ref_bodies.json")
    if cache.exists():
        bodies = json.loads(cache.read_text())
    else:
        from kvt.deveval_aug import _rows, source_files

        rows = _rows()
        files = source_files({rows[it.id]["project_path"] for it in items})
        bodies = {}
        for it in items:
            r = rows[it.id]
            lines = files[r["completion_path"]].splitlines(keepends=True)
            s0, e0 = r["body_position"]
            bodies[it.id] = "".join(lines[s0 - 1:e0])
        cache.write_text(json.dumps(bodies))
    skip = set(keyword.kwlist) | set(dir(builtins)) | {"self", "cls"}
    name = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    out = []
    for it in items:
        ids = {x for x in name.findall(bodies[it.id]) if x not in skip}
        ctx = set(name.findall(it.context)) | set(name.findall(it.question))
        out.append(len(ids - ctx) / len(ids) if ids else 0.0)
    return np.array(out)


def stat_str(s: Any, pct: bool = False) -> str:
    return f"{s.est:+.3f} [{s.lo:+.3f}, {s.hi:+.3f}]" if not pct else f"{s.est:.0%} [{s.lo:.0%}, {s.hi:.0%}]"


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
    for fam, labels in spec.get("families", {}).items():  # oracle row = the best config ON EVAL (labelled)
        sel = spec.get("oracle_seeds", [1, 2])  # every config compared on the same k (= 2) samples

        def sel_score(r: dict) -> float:
            idx = [k for k, sd in enumerate(r["seeds"]) if sd in sel]
            v = r["scores"][:, idx, :]
            return float(np.nanmean(v)) if idx and np.isfinite(v).all() else float("nan")

        cands = [(sel_score(arms[l]), l) for l in labels if l in arms and arms[l]["per_item"] is not None
                 and np.isfinite(arms[l]["per_item"]).all()]
        cands = [c for c in cands if np.isfinite(c[0])]
        if cands:
            best = max(cands)[1]
            arms[f"{fam} (oracle best on eval: {best})"] = {**arms[best], "label": f"{fam} oracle"}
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
        row: dict[str, Any] = {"label": label, "score": s.est, "lo": s.lo, "hi": s.hi,
                               "n_fits": r["scores"].shape[0], "n_samples": r["scores"].shape[1],
                               "complete": r["complete"]}
        cells = [label + ("" if r["complete"] else " (incomplete)"),
                 f"{r['scores'].shape[0]} x {r['scores'].shape[1]}", f"{s.est:.3f} [{s.lo:.3f}, {s.hi:.3f}]"]
        for other in (ref, tr):
            o = arms.get(other)
            if o is None or o["per_item"] is None or other == label or not np.isfinite(o["per_item"]).all():
                cells.append("—")
                continue
            d = boot.mean(pi - o["per_item"])
            row[f"d_{other}"] = (d.est, d.lo, d.hi)
            cells.append(stat_str(d))
        if ref in arms and top in arms and arms[ref]["per_item"] is not None and arms[top]["per_item"] is not None \
                and label not in (ref,):
            g = boot.ratio(pi - arms[ref]["per_item"], arms[top]["per_item"] - arms[ref]["per_item"])
            row["gap_closed"] = (g.est, g.lo, g.hi)
            cells.append(f"{g.est:.0%} [{g.lo:.0%}, {g.hi:.0%}]")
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
        look = lambda k: arms.get(k) or next((v for lab, v in arms.items() if lab.startswith(f"{k} (oracle")), None)  # noqa: E731
        x, y = look(p[0]), look(p[1])
        if not x or not y or x["per_item"] is None or y["per_item"] is None:
            continue
        if not (np.isfinite(x["per_item"]).all() and np.isfinite(y["per_item"]).all()):
            continue
        d = boot.mean(x["per_item"] - y["per_item"])
        verdict = ("FT better (CI > 0)" if d.lo > 0 else "FT non-inferior (CI lower bound > −margin)" if d.lo > -NI_MARGIN
                   else "transfer better (CI < 0)" if d.hi < 0 else "inconclusive (CI crosses −margin)")
        ni.append({"ft": p[0], "transfer": p[1], "d": (d.est, d.lo, d.hi), "verdict": verdict})
    md += ["", "TimeOut rate per arm (share of scored samples whose harness result is TimeOut)", "",
           "| arm | TimeOut / samples |", "|---|---|"]
    for label, r in arms.items():
        if r["per_item"] is not None and np.isfinite(r["per_item"]).all() and "oracle" not in label:
            n_s = int(np.isfinite(r["scores"]).sum())
            md.append(f"| {label} | {r['timeouts']} / {n_s} = {r['timeouts'] / max(1, n_s):.2%} |")
    st = spec.get("strata")
    res = lambda k: arms.get(k) or next((v for lab, v in arms.items() if lab.startswith(f"{k} (oracle")), None)  # noqa: E731
    ok = lambda r: r is not None and r["per_item"] is not None and np.isfinite(r["per_item"]).all()  # noqa: E731
    if st and all(ok(res(st[k])) for k in ("ft", "t", "a", "b")):
        def seed_mean(r: dict, want: list[int]) -> np.ndarray:
            idx = [k for k, sd in enumerate(r["seeds"]) if sd in want]
            return np.nanmean(r["scores"][:, idx, :].reshape(-1, len(ids)), axis=0)

        ra, rb, rt, rf = res(st["a"]), res(st["b"]), res(st["t"]), res(st["ft"])
        split_seeds, rep_seeds = st.get("split_seeds", [1, 2]), st.get("report_seeds", [3, 4])
        a_p, b_p = seed_mean(ra, split_seeds) >= 0.5, seed_mean(rb, split_seeds) >= 0.5
        a_r, b_r = seed_mean(ra, rep_seeds), seed_mean(rb, rep_seeds)
        t_v, f_v = rt["per_item"], rf["per_item"]
        d = f_v - t_v
        md += ["", f"H1 (whose decoder): strata from native A / B on sampling seeds {split_seeds} (pass = mean >= .5); "
               f"A and B REPORTED on the disjoint seeds {rep_seeds} (no regression to the mean); T and {st['ft']} on all "
               f"their own samples (independent of the split)", "",
               "| stratum | items | A | B | T | FT | FT − T [95% CI] | gap closed by T (T−A)/(B−A) |",
               "|---|---|---|---|---|---|---|---|"]
        b_only = b_p & ~a_p
        for nm, m in (("B-only (8B passes, 1.7B fails)", b_only), ("A-only", a_p & ~b_p), ("both", a_p & b_p),
                      ("neither", ~a_p & ~b_p)):
            mm = lambda v: float(v[m].mean()) if m.any() else float("nan")  # noqa: E731
            if nm == "A-only":
                md.append(f"| {nm} | {int(m.sum())} | {mm(a_r):.3f} | {mm(b_r):.3f} | {mm(t_v):.3f} | {mm(f_v):.3f} | "
                          f"{mm(d):+.3f} (not interpretable: n={int(m.sum())}) | — |")
                continue
            sres = stratum_stat(boot, d, m)
            gap = boot.ratio(np.where(m, t_v - a_r, 0.0), np.where(m, b_r - a_r, 0.0)) if m.any() else None
            gtxt = f"{gap.est:.0%} [{gap.lo:.0%}, {gap.hi:.0%}]" if gap is not None and np.isfinite(gap.est) else "—"
            md.append(f"| {nm} | {int(m.sum())} | {mm(a_r):.3f} | {mm(b_r):.3f} | {mm(t_v):.3f} | {mm(f_v):.3f} | "
                      f"{stat_str(sres)} | {gtxt} |")
        md.append(f"| interaction: B-only − rest (FT − T) | {len(ids)} | | | | | {stat_str(interaction_stat(boot, d, b_only))}"
                  " | (secondary) |")
        share = out_of_context_share(bench, items)
        hi = share > np.median(share)
        md += ["", f"H3 (knowledge vs copying): items split at the median share of reference-body identifiers NOT in the "
               f"shown context (median {np.median(share):.2f}); T − FT per half and the interaction", "",
               "| half | items | T − FT [95% CI] |", "|---|---|---|"]
        for nm, m in (("high out-of-context", hi), ("low out-of-context", ~hi)):
            md.append(f"| {nm} | {int(m.sum())} | {stat_str(stratum_stat(boot, -d, m))} |")
        md.append(f"| interaction (high − low) | {len(items)} | {stat_str(interaction_stat(boot, -d, hi))} |")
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
    """CV selection table: pass@1 per (lr, epoch) pooled over the folds' held-out items x seeds (every fold's held-out
    items must all be scored, else the point counts as missing). Rule: argmax of the pooled score; exact ties -> lower
    lr, then earlier epoch."""
    from kvt.sft_small import cv_items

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
                    want = [it.id for it in cv_items(a.bench, f)]
                    if rows is None or any(i not in rows for i in want):
                        missing.append(f"f{f}s{s}")
                        continue
                    fv += [rows[i]["score"] for i in want]
                vals += fv
                per_fold.append(float(np.mean(fv)) if fv else float("nan"))
            res[(lr, ep)] = (float(np.mean(vals)) if vals else float("nan"), len(vals), missing, per_fold)
    best = max((k for k, v in res.items() if not v[2]), key=lambda k: (res[k][0], -float(k[0]), -k[1]), default=None)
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


def val(a: argparse.Namespace) -> int:
    """Val-selection table: mean score (QMSum: key-fact recall; thinking-on: answer-key accuracy) per arm over the given
    seeds, with mean words / gen tokens and the out-of-budget-after-retry rate. Every arm must have every val item at
    every seed (else: exit 1, nothing selected). Rule: argmax; exact ties -> the EARLIER arm in --arms order (pass the
    epochs in increasing order). ``--base`` (e.g. A): its OOB rate is printed for the +10-point OOB guard."""
    items = [it.id for it in RC.load_bench(a.bench).load()]
    print(f"| arm ({a.bench}, seeds {a.seeds}, n items {len(items)}) | n | mean score | mean words | mean gen tokens | "
          "OOB after retry |")
    print("|---|---|---|---|---|---|")
    res, missing = [], []
    for k, arm in enumerate(a.arms + ([a.base] if a.base else [])):
        vals, wds, gts, oob = [], [], [], []
        for sd in a.seeds:
            rows = fit_rows(a.bench, a.pair, arm, sd, a.first_max_new)
            miss = [i for i in items if rows is None or i not in rows]
            if miss:
                missing.append(f"{arm} seed {sd}: {len(miss)} items")
                continue
            vals += [rows[i]["score"] for i in items]
            wds += [rows[i].get("words") or 0 for i in items]
            gts += [rows[i]["gen_tokens"] for i in items]
            oob += [rows[i].get("outcome") == "out_of_budget" for i in items]
        if not vals:
            print(f"| {arm} | MISSING | | | | |")
            continue
        m = float(np.mean(vals))
        if k < len(a.arms):
            res.append((m, -k, arm))
        print(f"| {arm} | {len(vals)} | {m:.4f} | {np.mean(wds):.1f} | {np.mean(gts):.1f} | {np.mean(oob):.3f} |")
    if missing:
        print("MISSING (no selection): " + "; ".join(missing))
        return 1
    best = max(res)
    print(f"selected: {best[2]} ({best[0]:.4f})")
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
    v = sub.add_parser("val")
    v.add_argument("--bench", default="qmsum_task_val")
    v.add_argument("--pair", default="1.7B-8B")
    v.add_argument("--arms", nargs="+", required=True)
    v.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    v.add_argument("--first-max-new", type=int, default=512)
    v.add_argument("--base", default=None, help="reference arm (e.g. A) printed for the OOB guard")
    a = ap.parse_args(argv)
    return {"tables": tables, "cv": cv, "files": files, "val": val}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
