"""P0 of the 1015 baseline review (scratchpads/1015_why_baselines_plan.md §2): CPU-only re-analysis of the
tools/why_long_output.py data with proper normalizations. Every CI: 95% bootstrap over CLUSTERS (ZebraLogic puzzle,
DevEval repository, QMSum meeting, QuALITY article; why_long_summary.cluster_map), paired where a contrast is made.

  C1  fraction of the context information lost  F = sum(KL_arm - KL_split) / sum(KL_Bq - KL_split)  by response
      position (8B question-only = context removed), + the same on context-dependent tokens (top Bq-KL tercile within
      the item), + entropy-standardised raw KL curves, + balanced panels; paired early (0-256) minus late difference.
  C4  F on context-copy vs other tokens (paired difference); on-policy event (native p < .01) odds ratio for 8B-INTENT
      classes (8B's argmax would complete a context 4-gram not yet in the output; lookup = preceding 3-gram in the
      context), adjusted for position bin + 8B-entropy decile (grouped logistic regression), generic vs task.
  C2  on-policy KL along the arm's own trajectory vs teacher-forced KL on 8B's responses, same items, by position
      (ratio of token means), all tokens and non-self-copy tokens.
  C3  calibrated divergence: first position whose 64-token window mean NLL under 8B exceeds the 99th percentile of
      8B's OWN trajectories' windows in the same position bin (8B native reference crosses by construction ~rarely).
  C6  H3 difference-in-ratios DiD = (generic resp/web) / (task resp/web), paired; log-gap decomposition
      log(gen/task | response) = log(gen/task | web) + log DiD.
  C3.4 re-anchoring rescue fraction = (acc native-cache - acc mapped-cache) / (acc 8B-from-scratch - acc mapped-cache),
      item difficulty from 8B's own eval rows on the SAME items; pooled over generic maps.
  C5.6 per-token mediation: within-item rank correlation of KL with the (iso) attention-output error after removing
      position-bin x entropy-decile cell means.

    python tools/why_long_p0.py            # on the pod: reads /root/why_long, writes p0.json + p0.md there
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from why_long_output import OUT, maps_for  # noqa: E402
from why_long_summary import (LABEL, MAPS, OP_BINS, POS_BINS, _weights, boot_stat, cats, cluster_map, fmt,  # noqa: E402
                              load_op, load_tf)

LONG = ("zebralogic", "quality_d50q10_think", "deveval", "qmsum")
EARLY_END = 256


def wratio(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> dict[str, float]:
    return boot_stat(lambda w: float((w * num).sum() / (w * den).sum()) if (w * den).sum() > 0 else np.nan, W,
                     len(num))


def _bins(t_len: int) -> np.ndarray:
    pos = np.arange(t_len)
    return np.digitize(pos, [b[1] for b in POS_BINS[:-1]])


# ------------------------------------------------------------------------------------------------ C1 + C4 (TF)
def tf_normalized(bench: str) -> dict[str, Any]:
    recs, arrs = load_tf(bench)
    cm = cluster_map(bench)
    W = _weights([cm[r["id"]] for r in recs])
    n = len(recs)
    nb = len(POS_BINS)
    out: dict[str, Any] = {"n_items": n, "n_clusters": len(set(cm[r["id"]] for r in recs))}
    # pooled entropy deciles
    ent_all = np.concatenate([a["native_entropy"] for a in arrs])
    edges = np.quantile(ent_all, np.linspace(0, 1, 11)[1:-1])
    lens = np.array([len(a["Bq.kl"]) for a in arrs])
    # balanced panel: last bin with >= 10 items reaching it
    last = max(i for i, (lo, _) in enumerate(POS_BINS) if (lens > lo).sum() >= 10)
    panel = lens > POS_BINS[last][0]
    out["balanced"] = {"last_bin": POS_BINS[last], "n_items": int(panel.sum())}
    for arm in MAPS + ["A"]:
        r: dict[str, Any] = {}
        num_b = np.zeros((n, nb))
        den_b = np.zeros((n, nb))
        numc_b = np.zeros((n, nb))
        denc_b = np.zeros((n, nb))
        raw_b = np.zeros((n, nb))
        cnt_b = np.zeros((n, nb))
        ent_sum = np.zeros((n, nb, 10))
        ent_cnt = np.zeros((n, nb, 10))
        cat_num, cat_den = {}, {}
        for i, a in enumerate(arrs):
            d_arm = a[f"{arm}.kl"] - a["native_split.kl"]
            d_q = a["Bq.kl"] - a["native_split.kl"]
            b = _bins(len(d_arm))
            top = a["Bq.kl"] >= np.quantile(a["Bq.kl"], 2 / 3)
            eb = np.digitize(a["native_entropy"], edges)
            for k in range(nb):
                m = b == k
                num_b[i, k], den_b[i, k] = d_arm[m].sum(), d_q[m].sum()
                numc_b[i, k], denc_b[i, k] = d_arm[m & top].sum(), d_q[m & top].sum()
                raw_b[i, k], cnt_b[i, k] = a[f"{arm}.kl"][m].sum(), m.sum()
                ent_sum[i, k] = np.bincount(eb[m], a[f"{arm}.kl"][m], 10)
                ent_cnt[i, k] = np.bincount(eb[m], None, 10)
            for cname, msk in cats(a).items():
                cat_num.setdefault(cname, []).append(d_arm[msk].sum())
                cat_den.setdefault(cname, []).append(d_q[msk].sum())
        bins = [k for k in range(nb) if cnt_b[:, k].sum() > 0]
        r["F_pos"] = {str(POS_BINS[k]): wratio(num_b[:, k], den_b[:, k], W) for k in bins}
        r["F_pos_ctxdep"] = {str(POS_BINS[k]): wratio(numc_b[:, k], denc_b[:, k], W) for k in bins}
        r["F_pos_balanced"] = {str(POS_BINS[k]): wratio(num_b[panel, k], den_b[panel, k], W[:, panel])
                               for k in bins if k <= last}
        # entropy-standardised raw KL: fixed decile weights = pooled decile shares
        share = ent_cnt.sum((0, 1)) / ent_cnt.sum()

        def est(w: np.ndarray, k: int) -> float:
            s_, c_ = (w[:, None] * ent_sum[:, k]).sum(0), (w[:, None] * ent_cnt[:, k]).sum(0)
            ok = c_ > 0
            return float((share[ok] * s_[ok] / c_[ok]).sum() / share[ok].sum()) if ok.any() else np.nan

        r["KL_pos_entstd"] = {str(POS_BINS[k]): boot_stat(lambda w, k=k: est(w, k), W, n) for k in bins}
        r["KL_pos_raw"] = {str(POS_BINS[k]): wratio(raw_b[:, k], cnt_b[:, k], W) for k in bins}
        # paired early (0-256) minus late (last balanced bin) on the balanced panel, F
        early = [k for k in bins if POS_BINS[k][1] <= EARLY_END]
        ne, de = num_b[:, early].sum(1), den_b[:, early].sum(1)
        nl, dl = num_b[:, last], den_b[:, last]

        def eml(w: np.ndarray) -> float:
            w = w * panel
            return float((w * ne).sum() / (w * de).sum() - (w * nl).sum() / (w * dl).sum())

        r["F_early_minus_late_balanced"] = boot_stat(eml, W, n)
        # C4: copy vs other fraction of context information lost
        cn = {c: np.array(v) for c, v in cat_num.items()}
        cd = {c: np.array(v) for c, v in cat_den.items()}
        r["F_cat"] = {c: wratio(cn[c], cd[c], W) for c in ("ctx_copy", "self_copy", "other")}
        r["F_copy_minus_other"] = boot_stat(
            lambda w: float((w * cn["ctx_copy"]).sum() / (w * cd["ctx_copy"]).sum()
                            - (w * cn["other"]).sum() / (w * cd["other"]).sum()), W, n)
        out[arm] = r
    # per-token mediation (C5.6): within-item rank correlation of residualised KL vs residualised iso output error
    med = {}
    for arm in MAPS:
        if f"{arm}.iso_out_err" not in arrs[0]:
            continue
        rhos = []
        for a in arrs:
            kl, err = a[f"{arm}.kl"], a[f"{arm}.iso_out_err"].mean(0)
            if len(kl) < 16:
                rhos.append(np.nan)
                continue
            cell = _bins(len(kl)) * 10 + np.digitize(a["native_entropy"], edges)
            rk, re_ = _resid(_rank(kl), cell), _resid(_rank(err), cell)
            rhos.append(float(np.corrcoef(rk, re_)[0, 1]) if rk.std() > 0 and re_.std() > 0 else np.nan)
        rhos = np.array(rhos)
        ok = np.isfinite(rhos)
        if ok.any():
            Wk = _weights([cm[r_["id"]] for r_, o in zip(recs, ok) if o])
            med[arm] = boot_stat(lambda w, x=rhos[ok]: float((w * x).sum() / w.sum()), Wk, int(ok.sum()))
    out["mediation_kl_vs_iso_out_err"] = med
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def _resid(x: np.ndarray, cell: np.ndarray) -> np.ndarray:
    s = np.bincount(cell, x)
    c = np.bincount(cell)
    return x - (s / np.maximum(c, 1))[cell]


# ------------------------------------------------------------------------------------------------ C6 H3 DiD
def h3_did(bench: str) -> dict[str, Any]:
    recs, arrs = load_tf(bench)
    idx = [i for i, a in enumerate(arrs) if "task.web_out_err" in a]
    if not idx:
        return {}
    cm = cluster_map(bench)
    W = _weights([cm[recs[i]["id"]] for i in idx])
    out = {}
    for g in [m for m in MAPS if m != "task"]:
        r = {}
        for met in ("out_err", "dlogit_wrms", "js"):
            rg = np.array([arrs[i][f"{g}.iso_{met}"].mean() for i in idx])
            wg = np.array([arrs[i][f"{g}.web_{met}"].mean() for i in idx])
            rt = np.array([arrs[i][f"task.iso_{met}"].mean() for i in idx])
            wt = np.array([arrs[i][f"task.web_{met}"].mean() for i in idx])

            def did(w: np.ndarray) -> float:
                return float(((w * rg).sum() / (w * wg).sum()) / ((w * rt).sum() / (w * wt).sum()))

            def share(w: np.ndarray) -> float:
                gap = np.log((w * rg).sum() / (w * rt).sum())
                return float(np.log(did(w)) / gap) if gap > 0 else np.nan

            r[met] = {"DiD": boot_stat(did, W, len(idx)), "share_of_gap": boot_stat(share, W, len(idx)),
                      "gen_over_task_response": float(rg.sum() / rt.sum()),
                      "gen_over_task_web": float(wg.sum() / wt.sum())}
        out[g] = r
    return out


# ------------------------------------------------------------------------------------------------ on-policy
def _grouped_logit(y1: np.ndarray, y0: np.ndarray, X: np.ndarray, iters: int = 50) -> np.ndarray:
    """Binomial logistic regression on grouped rows (successes y1, failures y0, design X); IRLS with a small ridge."""
    beta = np.zeros(X.shape[1])
    n = y1 + y0
    for _ in range(iters):
        eta = X @ beta
        p = 1 / (1 + np.exp(-eta))
        w = n * p * (1 - p) + 1e-9
        z = eta + (y1 - n * p) / w
        A = X.T @ (w[:, None] * X) + 1e-6 * np.eye(X.shape[1])
        new = np.linalg.solve(A, X.T @ (w * z))
        if np.max(np.abs(new - beta)) < 1e-8:
            beta = new
            break
        beta = new
    return beta


def onpolicy_analyses(bench: str, tf_ids: list[str]) -> dict[str, Any]:
    cm = cluster_map(bench)
    out: dict[str, Any] = {}
    data = {lab: load_op(bench, lab) for lab in ["B", "A"] + MAPS + ["null", "oracle"]}
    data = {k: v for k, v in data.items() if v[0]}
    # pooled entropy deciles (all arms' positions) and position bins
    ent = np.concatenate([a["nat_entropy"] for _, arrs in data.values() for a in arrs[:50]])
    edges = np.quantile(ent, np.linspace(0, 1, 11)[1:-1])
    nb_ = len(OP_BINS)
    # --- C4: adjusted odds ratio of an event for 8B-intent classes
    ors = {}
    for lab in ["A"] + MAPS + ["null", "oracle"]:
        if lab not in data:
            continue
        ms, arrs = data[lab]
        ids = [m["id"] for m in ms]
        W = _weights([cm[i] for i in ids])
        res = {}
        for cls in ("alt_ctx", "lookup"):
            # per item cell counts: [pos, ent, class] events / non-events
            ev = np.zeros((len(arrs), nb_, 10, 2))
            ne = np.zeros((len(arrs), nb_, 10, 2))
            for i, a in enumerate(arrs):
                t = np.arange(len(a["nat_logp"]))
                pb = np.minimum(np.digitize(t, [b[1] for b in OP_BINS[:-1]]), nb_ - 1)
                eb = np.digitize(a["nat_entropy"], edges)
                c = a[f"flag_{cls}"].astype(int)
                e = (np.exp(a["nat_logp"]) < 0.01).astype(int)
                flat = (pb * 10 + eb) * 2 + c
                ev[i] = np.bincount(flat, e, nb_ * 20).reshape(nb_, 10, 2)
                ne[i] = np.bincount(flat, 1 - e, nb_ * 20).reshape(nb_, 10, 2)
            # design: intercept + pos dummies + ent dummies + class
            rows = [(p, q, c) for p in range(nb_) for q in range(10) for c in range(2)]
            X = np.zeros((len(rows), 1 + (nb_ - 1) + 9 + 1))
            for j, (p, q, c) in enumerate(rows):
                X[j, 0] = 1
                if p > 0:
                    X[j, p] = 1
                if q > 0:
                    X[j, nb_ - 1 + q] = 1
                X[j, -1] = c
            E, N = ev.reshape(len(arrs), -1), ne.reshape(len(arrs), -1)

            def fit(w: np.ndarray) -> float:
                y1, y0 = w @ E, w @ N
                keep = (y1 + y0) > 0
                return float(np.exp(_grouped_logit(y1[keep], y0[keep], X[keep])[-1]))

            res[cls] = boot_stat(fit, W[:300], len(arrs))
            res[f"{cls}_base_rate"] = float(N.sum(0).reshape(nb_, 10, 2)[..., 1].sum() + E.sum(0).reshape(
                nb_, 10, 2)[..., 1].sum()) / float(N.sum() + E.sum())
        ors[lab] = res
    out["adjusted_OR"] = ors
    # --- C2: on-policy KL (own trajectory) vs TF KL (8B's response), same items, by position
    recs, tfa = load_tf(bench)
    tf_by = {r["id"]: a for r, a in zip(recs, tfa)}
    c2 = {}
    for lab in MAPS + ["null", "oracle"]:
        if lab not in data:
            continue
        ms, arrs = data[lab]
        if f"{lab}.kl" not in tfa[0] or "kl" not in arrs[0]:
            continue
        op_by = {m["id"]: a for m, a in zip(ms, arrs)}
        ids = [i for i in tf_ids if i in op_by and i in tf_by]
        W = _weights([cm[i] for i in ids])
        r = {"n_items": len(ids)}
        for lo, hi in POS_BINS:
            on_n = np.array([op_by[i]["kl"][lo:hi].sum() for i in ids])
            on_d = np.array([len(op_by[i]["kl"][lo:hi]) for i in ids], float)
            tf_n = np.array([tf_by[i][f"{lab}.kl"][lo:hi].sum() for i in ids])
            tf_d = np.array([len(tf_by[i][f"{lab}.kl"][lo:hi]) for i in ids], float)
            both = (on_d > 0) & (tf_d > 0)  # balanced: items whose own and 8B responses reach the bin
            if both.sum() < 5:
                continue
            on_o = np.array([op_by[i]["kl"][lo:hi][~op_by[i]["flag_self"][lo:hi]].sum() for i in ids])
            on_od = np.array([(~op_by[i]["flag_self"][lo:hi]).sum() for i in ids], float)
            tf_o = np.array([tf_by[i][f"{lab}.kl"][lo:hi][~tf_by[i]["flag_self"][lo:hi]].sum() for i in ids])
            tf_od = np.array([(~tf_by[i]["flag_self"][lo:hi]).sum() for i in ids], float)
            Wb = W * both

            def rat(w: np.ndarray, a=on_n, b=on_d, c=tf_n, d=tf_d) -> float:
                return float(((w * a).sum() / (w * b).sum()) / ((w * c).sum() / (w * d).sum()))

            r[f"pos{lo}"] = {"n": int(both.sum()), "on": float(on_n[both].sum() / on_d[both].sum()),
                             "tf": float(tf_n[both].sum() / tf_d[both].sum()),
                             "ratio": boot_stat(rat, Wb, len(ids)),
                             "ratio_nonself": boot_stat(lambda w: rat(w, on_o, on_od, tf_o, tf_od), Wb, len(ids))}
        c2[lab] = r
    out["onpolicy_vs_tf_kl"] = c2
    # --- C3: calibrated divergence vs 8B's own trajectories (64-token window NLL, 99th pct per position bin)
    if "B" in data:
        win = 64

        def windows(a: dict) -> tuple[np.ndarray, np.ndarray]:
            nll = -a["nat_logp"].astype(np.float64)
            if len(nll) < win:
                return np.array([]), np.array([], int)
            cs = np.concatenate([[0], np.cumsum(nll)])
            m = (cs[win:] - cs[:-win]) / win  # window ending at t = win-1 .. len-1
            t = np.arange(win - 1, len(nll))
            return m, np.minimum(np.digitize(t, [b[1] for b in OP_BINS[:-1]]), nb_ - 1)

        bm, bb = zip(*[windows(a) for a in data["B"][1]])
        bm, bb = np.concatenate(bm), np.concatenate(bb)
        thr = np.array([np.quantile(bm[bb == k], 0.99) if (bb == k).sum() > 200 else np.nan for k in range(nb_)])
        # bins without enough native windows inherit the last defined threshold
        for k in range(nb_):
            if not np.isfinite(thr[k]):
                thr[k] = thr[np.isfinite(thr)][-1] if np.isfinite(thr).any() else np.inf
        c3 = {"threshold_per_bin": thr.tolist(), "window": win}
        for lab, (ms, arrs) in data.items():
            first = []
            for a in arrs:
                m, b = windows(a)
                hit = np.nonzero(m > thr[b])[0] if len(m) else np.array([])
                first.append(int(hit[0] + win - 1) if hit.size else -1)
            first = np.array(first)
            has = first >= 0
            cor = np.array([bool(mm["correct"]) for mm in ms])
            W = _weights([cm[mm["id"]] for mm in ms])
            c3[lab] = {"n": len(ms), "frac_diverged": boot_stat(lambda w, h=has: float((w * h).sum() / w.sum()), W,
                                                                 len(ms)),
                       "median_pos": float(np.median(first[has])) if has.any() else None,
                       "q25_q75": [float(np.percentile(first[has], 25)), float(np.percentile(first[has], 75))]
                       if has.any() else None,
                       "correct_if_diverged": float(cor[has].mean()) if has.any() else None,
                       "correct_if_not": float(cor[~has].mean()) if (~has).any() else None}
        out["calibrated_divergence"] = c3
    return out


# ------------------------------------------------------------------------------------------------ re-anchor rescue
def rescue() -> dict[str, Any]:
    from why_long_output import eval_rows
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    bench = "zebralogic"
    d = OUT / "reanchor" / bench
    items = {it.id: it for it in R.REASON_BENCHES[bench].load()}
    brows = eval_rows(bench, "B", items)
    cm = cluster_map(bench)
    rows = []
    for p in sorted(d.glob("*.jsonl")):
        for x in p.read_text().splitlines():
            rows.append(json.loads(x))
    by: dict[tuple, dict] = {}
    for r in rows:
        by.setdefault((r["map"], r.get("point", "onset"), r["id"]), {})[r["cache"]] = r
    out = {}
    groups: dict[str, list] = {}
    for (mp, pt, i), v in by.items():
        if "native" in v and "mapped" in v:
            groups.setdefault(f"{mp}@{pt}", []).append((i, v))
            groups.setdefault(f"pooled_generic@{pt}", []).append((i, v))
    for key, lst in sorted(groups.items()):
        ids = [i for i, _ in lst]
        nat = np.array([v["native"]["correct"] for _, v in lst], float)
        mpd = np.array([v["mapped"]["correct"] for _, v in lst], float)
        b8 = np.array([brows[i]["correct"] for i in ids], float)
        W = _weights([cm[i] for i in ids])

        def resc(w: np.ndarray) -> float:
            num = (w * (nat - mpd)).sum()
            den = (w * (b8 - mpd)).sum()
            return float(num / den) if den > 0 else np.nan

        out[key] = {"n": len(ids), "acc_native_cache": float(nat.mean()), "acc_mapped_cache": float(mpd.mean()),
                    "acc_8B_from_scratch_same_items": float(b8.mean()),
                    "native_minus_mapped": boot_stat(lambda w: float((w * (nat - mpd)).sum() / w.sum()), W, len(ids)),
                    "rescue_fraction": boot_stat(resc, W, len(ids))}
    return out


# ------------------------------------------------------------------------------------------------ report
def tables(P: dict[str, Any]) -> str:
    L = ["## P0 (CPU re-analysis with baselines; 95% CIs over puzzles / repositories / meetings / articles)\n"]
    L.append("### C1 Fraction of the context information lost, F = Σ(KL_arm − KL_split) / Σ(KL_q-only − KL_split), "
             "by response position\n")
    for b, s in P["tf"].items():
        bins = list(s["kvlingo_old"]["F_pos"])
        L.append(f"\n**{b}** (n {s['n_items']} items / {s['n_clusters']} clusters; balanced panel = items reaching "
                 f"{tuple(s['balanced']['last_bin'])}: {s['balanced']['n_items']})\n")
        L.append("| arm | measure | " + " | ".join(bins) + " | early(0–256) − late, balanced |")
        L.append("|---|---|" + "---|" * len(bins) + "---|")
        for a in MAPS + ["A"]:
            r = s[a]
            for meas, name in (("F_pos", "F all tokens"), ("F_pos_ctxdep", "F context-dependent tokens"),
                               ("F_pos_balanced", "F balanced panel"), ("KL_pos_entstd", "raw KL, entropy-standardised")):
                L.append(f"| {LABEL[a]} | {name} | " + " | ".join(fmt(r[meas].get(k)) for k in bins) + " | " +
                         (fmt(r["F_early_minus_late_balanced"]) if meas == "F_pos" else "") + " |")
    L.append("\n### C4 Context-copy vs other tokens, normalised (F per token class; paired copy − other)\n")
    L.append("| bench | arm | F ctx-copy | F self-copy | F other | copy − other |")
    L.append("|---|---|---|---|---|---|")
    for b, s in P["tf"].items():
        for a in MAPS + ["A"]:
            r = s[a]
            L.append(f"| {b} | {LABEL[a]} | {fmt(r['F_cat']['ctx_copy'])} | {fmt(r['F_cat']['self_copy'])} | "
                     f"{fmt(r['F_cat']['other'])} | {fmt(r['F_copy_minus_other'])} |")
    L.append("\n### C4 On-policy event (native p < .01) odds ratio for 8B-intent classes, adjusted for position bin + "
             "8B-entropy decile\n")
    L.append("| bench | arm | OR: 8B's argmax is a context copy (base rate) | OR: lookup position (base rate) |")
    L.append("|---|---|---|---|")
    for b, s in P["onpolicy"].items():
        for a, r in s["adjusted_OR"].items():
            L.append(f"| {b} | {LABEL[a]} | {fmt(r['alt_ctx'], 2)} ({r['alt_ctx_base_rate']:.3f}) | "
                     f"{fmt(r['lookup'], 2)} ({r['lookup_base_rate']:.3f}) |")
    L.append("\n### C2 On-policy KL (arm's own trajectory) ÷ teacher-forced KL (8B's response), same items, by position "
             "(items whose both responses reach the bin)\n")
    L.append("| bench | arm | " + " | ".join(f"{lo}–{hi}: ratio (on / tf) [non-self-copy ratio]" for lo, hi in POS_BINS)
             + " |")
    L.append("|---|---|" + "---|" * len(POS_BINS))
    for b, s in P["onpolicy"].items():
        for a, r in s["onpolicy_vs_tf_kl"].items():
            cells = []
            for lo, _ in POS_BINS:
                x = r.get(f"pos{lo}")
                cells.append("–" if x is None else f"{fmt(x['ratio'], 2)} ({x['on']:.3f}/{x['tf']:.3f}, n {x['n']}) "
                                                   f"[{fmt(x['ratio_nonself'], 2)}]")
            L.append(f"| {b} | {LABEL[a]} | " + " | ".join(cells) + " |")
    L.append("\n### C3 Calibrated divergence: first 64-token window whose mean NLL under 8B exceeds the 99th percentile "
             "of 8B's own trajectories' windows at that position\n")
    L.append("| bench | arm | n | fraction diverged | median / IQR position | correct if diverged / not |")
    L.append("|---|---|---|---|---|---|")
    for b, s in P["onpolicy"].items():
        c3 = s.get("calibrated_divergence", {})
        for a in ["B", "A"] + MAPS + ["null", "oracle"]:
            if a in c3:
                r = c3[a]
                L.append(f"| {b} | {LABEL[a]} | {r['n']} | {fmt(r['frac_diverged'], 2)} | "
                         f"{r['median_pos']} / {r['q25_q75']} | {r['correct_if_diverged']} / {r['correct_if_not']} |")
    L.append("\n### C6 H3 difference-in-ratios: (generic response÷web) / (task response÷web); share of the "
             "generic−task gap under response queries that is query-specific\n")
    L.append("| bench | generic | metric | gen/task under web | gen/task under response | DiD | share of gap |")
    L.append("|---|---|---|---|---|---|---|")
    for b, s in P["h3"].items():
        for g, r in s.items():
            for met, x in r.items():
                L.append(f"| {b} | {LABEL[g]} | {met} | {x['gen_over_task_web']:.2f} | "
                         f"{x['gen_over_task_response']:.2f} | {fmt(x['DiD'], 2)} | {fmt(x['share_of_gap'], 2)} |")
    L.append("\n### C3.4 Re-anchoring rescue (ZebraLogic failed generic trajectories)\n")
    L.append("| map @ hand-over | n | acc native cache | acc mapped cache | 8B from scratch, same items | native − mapped "
             "| rescue fraction of the gap to 8B |")
    L.append("|---|---|---|---|---|---|---|")
    for k, r in P["rescue"].items():
        L.append(f"| {k} | {r['n']} | {r['acc_native_cache']:.3f} | {r['acc_mapped_cache']:.3f} | "
                 f"{r['acc_8B_from_scratch_same_items']:.3f} | {fmt(r['native_minus_mapped'])} | "
                 f"{fmt(r['rescue_fraction'], 2)} |")
    L.append("\n### C5.6 Per-token mediation: within-item rank correlation of KL with the iso attention-output error, "
             "position × entropy cell means removed\n")
    L.append("| bench | " + " | ".join(LABEL[a] for a in MAPS) + " |")
    L.append("|---|" + "---|" * len(MAPS))
    for b, s in P["tf"].items():
        L.append(f"| {b} | " + " | ".join(fmt(s["mediation_kl_vs_iso_out_err"].get(a), 2) for a in MAPS) + " |")
    return "\n".join(L) + "\n"


def plot_f(P: dict[str, Any], out: Path) -> None:
    """F (fraction of the context information lost) by response position, and the on-policy / teacher-forced KL
    ratio by position (ZebraLogic, QuALITY-think, DevEval, QMSum)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from why_long_summary import COLORS

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
    benches = [b for b in LONG if P["tf"].get(b)]
    fig, axes = plt.subplots(2, len(benches), figsize=(3.2 * len(benches), 5.6))
    for j, b in enumerate(benches):
        ax = axes[0, j]
        for a in MAPS + ["A"]:
            r = P["tf"][b][a]["F_pos"]
            ks = list(r)
            x = np.arange(len(ks))
            ax.plot(x, [r[k]["est"] for k in ks], marker="o", ms=4, lw=2, color=COLORS[a],
                    ls="--" if a == "A" else "-", label=LABEL[a])
            ax.fill_between(x, [r[k]["lo"] for k in ks], [r[k]["hi"] for k in ks], color=COLORS[a], alpha=0.12, lw=0)
        ax.set_xticks(range(len(ks)), [k.replace("(", "").replace(")", "").replace(", ", "–") for k in ks], fontsize=7)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{b} (n={P['tf'][b]['n_items']})", fontsize=9)
        if j == 0:
            ax.set_ylabel("F = fraction of context info lost\n(KL_arm / KL_q-only)")
        ax = axes[1, j]
        c2 = P["onpolicy"][b].get("onpolicy_vs_tf_kl", {})
        for a in MAPS:
            if a not in c2:
                continue
            ks = [k for k in c2[a] if k.startswith("pos")]
            x = np.arange(len(ks))
            ax.plot(x, [c2[a][k]["ratio"]["est"] for k in ks], marker="o", ms=4, lw=2, color=COLORS[a], label=LABEL[a])
            ax.fill_between(x, [c2[a][k]["ratio"]["lo"] for k in ks], [c2[a][k]["ratio"]["hi"] for k in ks],
                            color=COLORS[a], alpha=0.12, lw=0)
            ax.set_xticks(range(len(ks)), [f"{POS_BINS[int(i)][0]}–{POS_BINS[int(i)][1]}" for i in
                                           [[lo for lo, _ in POS_BINS].index(int(k[3:])) for k in ks]], fontsize=7)
        ax.axhline(1, color="#a3a29c", lw=1)
        if j == 0:
            ax.set_ylabel("KL on own trajectory ÷\nKL on 8B's response (same items)")
        ax.set_xlabel("response position")
    axes[0, -1].legend(fontsize=6, frameon=False)
    fig.suptitle("Generic maps lose a growing share of the context, and err more on their own prefixes as they go",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    P: dict[str, Any] = {"tf": {}, "onpolicy": {}, "h3": {}}
    for b in LONG:
        P["tf"][b] = tf_normalized(b)
        P["h3"][b] = h3_did(b)
        recs, _ = load_tf(b)
        P["onpolicy"][b] = onpolicy_analyses(b, [r["id"] for r in recs])
        print(f"[p0] {b} done", flush=True)
    P["rescue"] = rescue()
    (OUT / "p0.json").write_text(json.dumps(P, indent=1, default=float))
    md = tables(P)
    (OUT / "p0.md").write_text(md)
    plot_f(P, OUT / "plots" / "1015_why_F_position.png")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
