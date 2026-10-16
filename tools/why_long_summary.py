"""Summaries + plots of tools/why_long_output.py (report 1015). All CIs: 95% bootstrap resampling CLUSTERS (the
document / meeting / repository of an item; ZebraLogic & QuALITY-letters: the item / document), never tokens.
Token-level means are ratio estimators (sum over the resampled items / token count)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from why_long_output import OUT, maps_for, onset

MAPS = ["kvlingo_old", "reason_nat4k", "fineweb1k", "task"]
REFS = ["A", "Bq", "native_split"]
LABEL = {"kvlingo_old": "generic KVLingo (old)", "reason_nat4k": "generic reasoning-chat 4k",
         "fineweb1k": "generic FineWeb 1k", "task": "task map", "A": "1.7B native", "Bq": "8B q-only",
         "native_split": "8B split (floor)", "B": "8B native", "null": "NULL map (cross-doc shuffled)",
         "oracle": "ORACLE (in-sample task recipe)", "shuffled:null": "SHUFFLED null (floor)"}
POS_BINS = [(0, 64), (64, 256), (256, 1024), (1024, 2048)]
OP_BINS = [(0, 64), (64, 256), (256, 1024), (1024, 2048), (2048, 4096), (4096, 8192)]
ENT_BINS = [0.0, 0.1, 0.5, 1.5, np.inf]
B_BOOT = 1000


# ----------------------------------------------------------------------------------------------- bootstrap
def _weights(clusters: list[str], b: int = B_BOOT, seed: int = 0) -> np.ndarray:
    """[b, n_items] resampling weights: clusters drawn with replacement, every item gets its cluster's count."""
    keys = sorted(set(clusters))
    idx = np.array([keys.index(c) for c in clusters])
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=b)
    return counts[:, idx].astype(float)


def ratio(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> dict[str, float]:
    """sum(num)/sum(den) over items with a cluster-bootstrap CI (num/den: per-item arrays)."""
    est = float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (W @ num) / (W @ den)
    bs = bs[np.isfinite(bs)]
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs.size else (np.nan, np.nan))
    return {"est": est, "lo": float(lo), "hi": float(hi)}


def boot_stat(fn: Any, W: np.ndarray, n: int) -> dict[str, float]:
    """fn(weights [n]) -> float; estimate at unit weights + CI over the bootstrap weights."""
    est = float(fn(np.ones(n)))
    bs = np.array([fn(w) for w in W])
    bs = bs[np.isfinite(bs)]
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs.size else (np.nan, np.nan))
    return {"est": est, "lo": float(lo), "hi": float(hi)}


def fmt(d: dict[str, float] | None, p: int = 3) -> str:
    if d is None or not np.isfinite(d["est"]):
        return "–"
    return f"{d['est']:.{p}f} [{d['lo']:.{p}f}, {d['hi']:.{p}f}]"


# ----------------------------------------------------------------------------------------------- clusters
_CMAP: dict[str, dict[str, str]] = {}


def cluster_map(bench: str) -> dict[str, str]:
    """item id -> bootstrap cluster: DevEval = repository (project_path), QMSum = meeting, ZebraLogic = puzzle (the
    id before '#': several questions per puzzle), QuALITY = article (context)."""
    if bench not in _CMAP:
        import hashlib

        from kvt import reason as R
        from kvt import reason_benches  # noqa: F401

        src = "quality_d50q10_think" if bench == "quality_short" else bench
        out = {}
        for it in R.REASON_BENCHES[src].load():
            if bench == "deveval":
                key = it.meta["project_path"]  # repository
            elif bench in ("zebralogic", "qmsum"):
                key = it.id.split("#")[0]  # puzzle (several questions per puzzle) / meeting
            else:
                key = hashlib.sha1(it.context.encode()).hexdigest()  # QuALITY article
            out[it.id] = str(key)
        _CMAP[bench] = out
    return _CMAP[bench]


# ----------------------------------------------------------------------------------------------- teacher-forced
def load_tf(bench: str, sub: str = "tf") -> tuple[list[dict], list[dict]]:
    d = OUT / sub / bench
    recs, arrs = [], []
    for p in sorted(d.glob("[0-9][0-9][0-9].npz")):
        recs.append(json.loads(p.with_suffix(".json").read_text()))
        with np.load(p) as z:
            arrs.append({k: z[k] for k in z.files})
    return recs, arrs


def cats(a: dict) -> dict[str, np.ndarray]:
    ctx = a["flag_ctx"].astype(bool)
    self_ = a["flag_self"].astype(bool)
    return {"all": np.ones_like(ctx), "ctx_copy": ctx, "self_copy": self_ & ~ctx, "other": ~ctx & ~self_}


def tf_summary(bench: str) -> dict[str, Any]:
    recs, arrs = load_tf(bench)
    if not recs:
        return {}
    n = len(recs)
    cmap = cluster_map(bench)
    for r in recs:
        r["doc_id"] = cmap[r["id"]]
    clusters = [r["doc_id"] for r in recs]
    W = _weights(clusters)
    arms = [a for a in MAPS + REFS if f"{a}.kl" in arrs[0]]
    out: dict[str, Any] = {"n_items": n, "n_clusters": len(set(clusters)),
                           "tokens": int(sum(r["t_len"] for r in recs)),
                           "mean_t_len": float(np.mean([r["t_len"] for r in recs])),
                           "recompute_err": float(np.mean([r["recompute_err"] for r in recs]))}
    # overall + by category: KL, top-1, share of KL mass
    tab: dict[str, Any] = {}
    for arm in arms:
        row = {}
        for cname in ("all", "ctx_copy", "self_copy", "other"):
            m = [cats(a)[cname] for a in arrs]
            den = np.array([x.sum() for x in m], float)
            row[f"kl_{cname}"] = ratio(np.array([a[f"{arm}.kl"][x].sum() for a, x in zip(arrs, m)]), den, W)
            row[f"top1_{cname}"] = ratio(np.array([a[f"{arm}.top1"][x].sum() for a, x in zip(arrs, m)], float), den, W)
            row[f"tokshare_{cname}"] = ratio(den, np.array([len(a[f"{arm}.kl"]) for a in arrs], float), W)
            row[f"klshare_{cname}"] = ratio(np.array([a[f"{arm}.kl"][x].sum() for a, x in zip(arrs, m)]),
                                            np.array([a[f"{arm}.kl"].sum() for a in arrs]), W)
        row["kl_item_mean"] = boot_stat(lambda w: float((w * np.array([a[f"{arm}.kl"].mean() for a in arrs])).sum()
                                                          / w.sum()), W, n)
        for lo, hi in POS_BINS:
            m = [(np.arange(len(a[f"{arm}.kl"])) >= lo) & (np.arange(len(a[f"{arm}.kl"])) < hi) for a in arrs]
            den = np.array([x.sum() for x in m], float)
            if den.sum() == 0:
                continue
            row[f"kl_pos{lo}"] = ratio(np.array([a[f"{arm}.kl"][x].sum() for a, x in zip(arrs, m)]), den, W)
            row[f"top1_pos{lo}"] = ratio(np.array([a[f"{arm}.top1"][x].sum() for a, x in zip(arrs, m)], float), den, W)
        # cumulative KL over the first N response tokens (items shorter than N contribute their whole response)
        for N in (1, 64, 256, 1024, 2048):
            row[f"cumkl_{N}"] = boot_stat(lambda w, N=N: float((w * np.array([a[f"{arm}.kl"][:N].sum() for a in arrs]))
                                                               .sum() / w.sum()), W, n)
        row["cumkl_total"] = boot_stat(lambda w: float((w * np.array([a[f"{arm}.kl"].sum() for a in arrs])).sum()
                                                        / w.sum()), W, n)
        tab[arm] = row
    out["arms"] = tab
    # stratified copy effect (cells = position bin x native-entropy bin): ctx copy vs other, per arm
    strat = {}
    for arm in arms:
        cs, cc, os_, oc = [], [], [], []
        for a in arrs:
            c = cats(a)
            pos = np.arange(len(a["native_entropy"]))
            pb = np.digitize(pos, [b[1] for b in POS_BINS[:-1]])
            eb = np.digitize(a["native_entropy"], ENT_BINS[1:-1])
            cell = pb * (len(ENT_BINS) - 1) + eb
            nc = len(POS_BINS) * (len(ENT_BINS) - 1)
            kl = a[f"{arm}.kl"]
            cs.append(np.bincount(cell[c["ctx_copy"]], kl[c["ctx_copy"]], nc))
            cc.append(np.bincount(cell[c["ctx_copy"]], None, nc))
            os_.append(np.bincount(cell[c["other"]], kl[c["other"]], nc))
            oc.append(np.bincount(cell[c["other"]], None, nc))
        cs, cc, os_, oc = map(np.array, (cs, cc, os_, oc))

        def diff(w: np.ndarray, kind: str) -> float:
            s1, n1, s0, n0 = w @ cs, w @ cc, w @ os_, w @ oc
            ok = (n1 > 0) & (n0 > 0)
            if not ok.any():
                return float("nan")
            wt = n1[ok] / n1[ok].sum()
            m1, m0 = s1[ok] / n1[ok], s0[ok] / n0[ok]
            return float((wt * (m1 - m0)).sum()) if kind == "diff" else float((wt * m1).sum() / (wt * m0).sum())

        strat[arm] = {"diff": boot_stat(lambda w: diff(w, "diff"), W, n),
                      "ratio": boot_stat(lambda w: diff(w, "ratio"), W, n)}
    out["copy_stratified"] = strat
    # attention per sampled layer (token means), sys / iso / web; ctx-copy split for js
    layers = json.loads((OUT / "tf" / bench / "info.json").read_text())["layers"]
    att = {}
    for arm in [a for a in ["native_split"] + MAPS if f"{a}.sys_js" in arrs[0]]:
        r = {}
        for met in ("sys_js", "sys_top8", "sys_out_err", "sys_mass_m", "iso_js", "iso_top8", "iso_out_err",
                    "iso_dlogit_wrms", "iso_dlogit_rms", "iso_mass_m", "web_js", "web_out_err", "web_dlogit_wrms",
                    "web_top8", "web_mass_m"):
            key = f"{arm}.{met}"
            have = [a for a in arrs if key in a]
            if not have:
                continue
            Wh = _weights([r_["doc_id"] for r_, a in zip(recs, arrs) if key in a])
            r[met] = {"per_layer": [ratio(np.array([a[key][li].sum() for a in have]),
                                          np.array([a[key].shape[1] for a in have], float), Wh)
                                    for li in range(len(layers))],
                      "mean": ratio(np.array([a[key].mean(0).sum() for a in have]),
                                    np.array([a[key].shape[1] for a in have], float), Wh)}
        for met in ("sys_js", "iso_js", "iso_out_err", "sys_out_err"):
            for cname in ("ctx_copy", "other"):
                m = [cats(a)[cname] for a in arrs]
                r[f"{met}_{cname}"] = ratio(np.array([a[f"{arm}.{met}"].mean(0)[x].sum() for a, x in zip(arrs, m)]),
                                            np.array([x.sum() for x in m], float), W)
        # H3: response-query / web-query attention-output error, items with web queries
        idx = [i for i, a in enumerate(arrs) if f"{arm}.web_out_err" in a]
        if idx:
            Wi = _weights([clusters[i] for i in idx])
            for met in ("out_err", "dlogit_wrms", "js"):
                rb = np.array([arrs[i][f"{arm}.iso_{met}"].mean() for i in idx])
                wb = np.array([arrs[i][f"{arm}.web_{met}"].mean() for i in idx])
                r[f"h3_ratio_{met}"] = boot_stat(lambda w, rb=rb, wb=wb: float((w * rb).sum() / (w * wb).sum()), Wi,
                                                 len(idx))
        # per-token KL vs layer-mean attention JS / output error: mean over items of the within-item rank correlation
        if arm != "native_split":
            for met in ("sys_js", "iso_js", "sys_out_err", "iso_out_err"):
                rho = np.array([_spearman(a[f"{arm}.kl"], a[f"{arm}.{met}"].mean(0)) for a in arrs])
                ok = np.isfinite(rho)
                if not ok.any():
                    continue
                Wk = _weights([c for c, o in zip(clusters, ok) if o])
                r[f"spearman_kl_{met}"] = boot_stat(lambda w, x=rho[ok]: float((w * x).sum() / w.sum()), Wk, int(ok.sum()))
        att[arm] = r
    att["native_mass"] = ratio(np.array([a["native.sys_mass_n"].mean(0).sum() for a in arrs]),
                               np.array([a["native.sys_mass_n"].shape[1] for a in arrs], float), W)
    if "native.web_mass_n" in arrs[0]:
        have = [a for a in arrs if "native.web_mass_n" in a]
        att["native_web_mass"] = ratio(np.array([a["native.web_mass_n"].mean(0).sum() for a in have]),
                                       np.array([a["native.web_mass_n"].shape[1] for a in have], float),
                                       _weights([r_["doc_id"] for r_, a in zip(recs, arrs) if "native.web_mass_n" in a]))
    out["attention"] = att
    out["layers"] = layers
    # query-independent K/V error per layer (mean over items)
    kv = {}
    for arm in ["native_split"] + MAPS:
        if f"{arm}.kv" not in recs[0]:
            continue
        kv[arm] = {k: np.mean([r[f"{arm}.kv"][k] for r in recs], axis=0).tolist() for k in ("k_rel", "k_cos", "v_rel",
                                                                                             "v_cos")}
        kv[arm]["mean"] = {k: float(np.mean(v)) for k, v in kv[arm].items() if k != "mean"}
    out["kv_error"] = kv
    # where does the task map's KL reduction (vs each generic map) sit: share of the reduced KL mass per token
    # category and per position bin
    dec = {}
    for g in [a for a in MAPS if a != "task"]:
        d_: dict[str, Any] = {}
        tot = np.array([(a[f"{g}.kl"] - a["task.kl"]).sum() for a in arrs])
        for cname in ("ctx_copy", "self_copy", "other"):
            m = [cats(a)[cname] for a in arrs]
            d_[cname] = ratio(np.array([(a[f"{g}.kl"] - a["task.kl"])[x].sum() for a, x in zip(arrs, m)]), tot, W)
        for lo, hi in POS_BINS:
            num = np.array([(a[f"{g}.kl"] - a["task.kl"])[lo:hi].sum() for a in arrs])
            if any(len(a["task.kl"]) > lo for a in arrs):
                d_[f"pos{lo}"] = ratio(num, tot, W)
        dec[g] = d_
    out["reduction_decomposition"] = dec
    return out


def tf_base_summary(bench: str) -> dict[str, Any]:
    """Stage-1 bases alone vs the full maps on the same items (the teacher forward is deterministic)."""
    recs, arrs = load_tf(bench, "tf_base")
    if not recs:
        return {}
    full_recs, full = load_tf(bench)
    fid = {r["id"]: a for r, a in zip(full_recs, full)}
    cmap = cluster_map(bench)
    keep = [i for i, r in enumerate(recs) if r["id"] in fid]
    recs, arrs = [recs[i] for i in keep], [arrs[i] for i in keep]
    W = _weights([cmap[r["id"]] for r in recs])
    out: dict[str, Any] = {"n_items": len(recs)}
    for lab, src in (("generic_base", "b"), ("task_base", "b"), ("kvlingo_old", "f"), ("reason_nat4k", "f"),
                     ("task", "f")):
        A = arrs if src == "b" else [fid[r["id"]] for r in recs]
        row = {}
        for cname in ("all", "ctx_copy", "other"):
            m = [cats(a)[cname] for a in A]
            row[f"kl_{cname}"] = ratio(np.array([a[f"{lab}.kl"][x].sum() for a, x in zip(A, m)]),
                                       np.array([x.sum() for x in m], float), W)
        row["top1"] = ratio(np.array([a[f"{lab}.top1"].sum() for a in A], float),
                            np.array([len(a[f"{lab}.top1"]) for a in A], float), W)
        R_ = recs if src == "b" else [r for r in full_recs if r["id"] in {x["id"] for x in recs}]
        if f"{lab}.kv" in R_[0]:
            row["kv"] = {k: float(np.mean([np.mean(r[f"{lab}.kv"][k]) for r in R_])) for k in ("k_rel", "v_rel")}
        if f"{lab}.iso_out_err" in A[0]:
            row["iso_out_err"] = float(np.mean([a[f"{lab}.iso_out_err"].mean() for a in A]))
            row["sys_js"] = float(np.mean([a[f"{lab}.sys_js"].mean() for a in A]))
        # F = sum(KL - KL_split) / sum(KL_q-only - KL_split), q-only and split from the full tf pass (same teacher)
        F_ = [fid[r["id"]] for r in recs]
        row["F"] = ratio(np.array([(a[f"{lab}.kl"] - f["native_split.kl"]).sum() for a, f in zip(A, F_)]),
                         np.array([(f["Bq.kl"] - f["native_split.kl"]).sum() for f in F_]), W)
        out[lab] = row
    # paired decomposition of the task map's TF gain over the generic base: stage 1 (generic base -> task base) vs
    # stage 2 (task base -> task map)
    full = [fid[r["id"]] for r in recs]
    tok = np.array([len(a["task.kl"]) for a in full], float)
    gb = np.array([a["generic_base.kl"].sum() for a in arrs])
    tb = np.array([a["task_base.kl"].sum() for a in arrs])
    tm = np.array([a["task.kl"].sum() for a in full])
    n = len(recs)
    out["stage1_gain"] = boot_stat(lambda w: float((w * (gb - tb)).sum() / (w * tok).sum()), W, n)
    out["stage2_gain"] = boot_stat(lambda w: float((w * (tb - tm)).sum() / (w * tok).sum()), W, n)
    out["stage1_share"] = boot_stat(lambda w: float((w * (gb - tb)).sum() / (w * (gb - tm)).sum()), W, n)
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 8:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c)


# ----------------------------------------------------------------------------------------------- on-policy
def load_op(bench: str, label: str) -> tuple[list[dict], list[dict]]:
    d = OUT / "onpolicy" / bench / label
    if not (d / "meta.jsonl").exists():
        return [], []
    metas = [json.loads(x) for x in (d / "meta.jsonl").read_text().splitlines()]
    seen, ms, arrs = set(), [], []
    for m in metas:
        if m["id"] in seen:
            continue
        seen.add(m["id"])
        with np.load(d / f"{m['file']}.npz") as z:
            arrs.append({k: z[k] for k in z.files})
        ms.append(m)
    return ms, arrs


def op_class(a: dict, j: int) -> str:
    if a["flag_ctx"][j] or a["flag_alt_ctx"][j]:
        return "ctx_copy"
    if a["flag_self"][j] or a["flag_alt_self"][j]:
        return "self_copy"
    return "other"


def op_summary(bench: str) -> dict[str, Any]:
    out = {}
    for label in ["B"] + MAPS:
        ms, arrs = load_op(bench, label)
        if not ms:
            continue
        n = len(ms)
        cmap = cluster_map(bench)
        clusters = [cmap[m["id"]] for m in ms]
        W = _weights(clusters)
        lens = np.array([len(a["nat_logp"]) for a in arrs], float)
        r: dict[str, Any] = {"n": n, "n_clusters": len(set(clusters)), "mean_len": float(lens.mean()),
                             "correct": float(np.mean([bool(m["correct"]) for m in ms])),
                             "pass": (float(np.mean([bool(m["pass"]) for m in ms if m.get("pass") is not None]))
                                      if any(m.get("pass") is not None for m in ms) else None),
                             "n_pass_scored": sum(m.get("pass") is not None for m in ms),
                             "outcomes": {o: sum(m["outcome"] == o for m in ms) for o in
                                          sorted({m["outcome"] for m in ms})}}
        p = [np.exp(a["nat_logp"]) for a in arrs]
        for thr in (0.01, 0.05):
            ev = np.array([(x < thr).sum() for x in p], float)
            r[f"rate_per1k_{thr}"] = ratio(1000 * ev, lens, W)
            for lo, hi in OP_BINS:
                m_ = [(np.arange(len(x)) >= lo) & (np.arange(len(x)) < hi) for x in p]
                den = np.array([mm.sum() for mm in m_], float)
                if den.sum() > 0:
                    r[f"rate_per1k_{thr}_pos{lo}"] = ratio(1000 * np.array([(x[mm] < thr).sum() for x, mm in zip(p, m_)],
                                                                           float), den, W)
            ons = np.array([onset(x, thr) for x in p])
            has = ons >= 0
            r[f"onset_{thr}"] = {"frac_with_onset": float(has.mean()),
                                 "median_pos": float(np.median(ons[has])) if has.any() else None,
                                 "q25": float(np.percentile(ons[has], 25)) if has.any() else None,
                                 "q75": float(np.percentile(ons[has], 75)) if has.any() else None,
                                 "frac_onset_lt_256": float((has & (ons < 256)).mean())}
            # onset token class vs base rates (all positions; all low-p events)
            oc = [op_class(a, j) for a, j in zip(arrs, ons) if j >= 0]
            base_all = {c: 0 for c in ("ctx_copy", "self_copy", "other")}
            base_ev = dict(base_all)
            look_on, look_all = 0, 0
            for a, x in zip(arrs, p):
                ctx = a["flag_ctx"] | a["flag_alt_ctx"]
                sf = (a["flag_self"] | a["flag_alt_self"]) & ~ctx
                base_all["ctx_copy"] += int(ctx.sum())
                base_all["self_copy"] += int(sf.sum())
                base_all["other"] += int((~ctx & ~sf).sum())
                e = x < thr
                base_ev["ctx_copy"] += int((ctx & e).sum())
                base_ev["self_copy"] += int((sf & e).sum())
                base_ev["other"] += int((~ctx & ~sf & e).sum())
                look_all += int(a["flag_lookup"].sum())
            for a, j in zip(arrs, ons):
                if j >= 0:
                    look_on += int(a["flag_lookup"][j])
            tot_all, tot_ev = sum(base_all.values()), max(1, sum(base_ev.values()))
            r[f"onset_class_{thr}"] = {
                "n_onsets": len(oc),
                "onset": {c: oc.count(c) / max(1, len(oc)) for c in base_all},
                "base_all_positions": {c: v / tot_all for c, v in base_all.items()},
                "base_low_p_events": {c: v / tot_ev for c, v in base_ev.items()},
                "lookup_at_onset": look_on / max(1, len(oc)), "lookup_base": look_all / tot_all}
            # outcome by onset
            cor = np.array([bool(m["correct"]) for m in ms])
            r[f"correct_given_onset_{thr}"] = {"with": float(cor[has].mean()) if has.any() else None,
                                               "without": float(cor[~has].mean()) if (~has).any() else None,
                                               "n_with": int(has.sum()), "n_without": int((~has).sum())}
        if "kl" in arrs[0]:
            r["kl"] = ratio(np.array([a["kl"].sum() for a in arrs]), lens, W)
            for lo, hi in OP_BINS:
                m_ = [(np.arange(len(a["kl"])) >= lo) & (np.arange(len(a["kl"])) < hi) for a in arrs]
                den = np.array([mm.sum() for mm in m_], float)
                if den.sum() > 0:
                    r[f"kl_pos{lo}"] = ratio(np.array([a["kl"][mm].sum() for a, mm in zip(arrs, m_)]), den, W)
            for cname in ("ctx_copy", "self_copy", "other"):
                m_ = []
                for a in arrs:
                    ctx = a["flag_ctx"]
                    sf = a["flag_self"] & ~ctx
                    m_.append({"ctx_copy": ctx, "self_copy": sf, "other": ~ctx & ~sf}[cname])
                r[f"kl_{cname}"] = ratio(np.array([a["kl"][mm].sum() for a, mm in zip(arrs, m_)]),
                                         np.array([mm.sum() for mm in m_], float), W)
        out[label] = r
    return out


def reanchor_summary(bench: str) -> dict[str, Any]:
    """Per (map, hand-over point): solved rate continuing with the native vs the mapped cache (paired by item), plus
    8B native's own (from-scratch) accuracy on the same items."""
    d = OUT / "reanchor" / bench
    bmeta = {}
    bp = OUT / "onpolicy" / bench / "B" / "meta.jsonl"
    if bp.exists():
        bmeta = {m["id"]: m for m in map(json.loads, bp.read_text().splitlines())}
    out = {}
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        by: dict[tuple, dict] = {}
        for r in rows:
            by.setdefault((r["id"], r.get("point", "onset")), {})[r["cache"]] = r
        for point in sorted({k[1] for k in by}, key=lambda x: (x != "onset", int(x) if x != "onset" else 0)):
            ids = [k[0] for k, v in by.items() if k[1] == point and "native" in v and "mapped" in v]
            if not ids:
                continue
            g = {i: by[(i, point)] for i in ids}
            nat = np.array([g[i]["native"]["correct"] for i in ids], float)
            mp = np.array([g[i]["mapped"]["correct"] for i in ids], float)
            W = _weights([cluster_map(bench)[i] for i in ids])
            r = {"n": len(ids),
                 "native_cache_solved": boot_stat(lambda w: float((w * nat).sum() / w.sum()), W, len(ids)),
                 "mapped_cache_solved": boot_stat(lambda w: float((w * mp).sum() / w.sum()), W, len(ids)),
                 "diff": boot_stat(lambda w: float((w * (nat - mp)).sum() / w.sum()), W, len(ids)),
                 "median_prefix": float(np.median([g[i]["native"]["prefix_tokens"] for i in ids])),
                 "outcomes_native": _count([g[i]["native"]["outcome"] for i in ids]),
                 "outcomes_mapped": _count([g[i]["mapped"]["outcome"] for i in ids]),
                 "orig_outcomes": _count([g[i]["native"]["orig_outcome"] for i in ids])}
            if bmeta:
                bn = np.array([bool(bmeta[i]["correct"]) for i in ids if i in bmeta], float)
                r["native_from_scratch_solved"] = float(bn.mean()) if bn.size else None
            out[f"{p.stem}@{point}"] = r
    return out


def kvrecon_summary(bench: str, sub: str = "kvrecon") -> dict[str, Any]:
    """Per arm, K and V: mean over items and heads, per layer and overall, of rel err / raw cos / R^2 / centred cos;
    overall with an item-bootstrap CI (items = documents here: one per document in the first 50)."""
    d = OUT / sub / bench
    files = sorted(d.glob("[0-9][0-9][0-9].npz")) if d.exists() else []
    if not files:
        return {}
    arms = json.loads((d / "info.json").read_text())["arms"]
    data = []
    for p in files:
        with np.load(p) as z:
            data.append({k: z[k] for k in z.files})
    n = len(data)
    W = _weights([str(i) for i in range(n)])
    out: dict[str, Any] = {"n_items": n}
    for a in arms:
        r = {}
        for kind in ("k", "v"):
            for met in ("rel", "cos", "r2", "ccos"):
                x = np.array([z[f"{a}.{kind}_{met}"] for z in data])  # [items, layers, heads]
                per_item = x.mean((1, 2))
                r[f"{kind}_{met}"] = boot_stat(lambda w, v=per_item: float((w * v).sum() / w.sum()), W, n)
                r[f"{kind}_{met}_layers"] = x.mean((0, 2)).tolist()
        out[a] = r
    return out


def swap_summary(bench: str) -> dict[str, Any]:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    d = OUT / "swap" / bench
    if not (d / "info.json").exists():
        return {}
    info = json.loads((d / "info.json").read_text())
    b = R.REASON_BENCHES[bench]
    items = {it.id: it for it in b.load()[:info["n"]]}
    res = {}
    for p in sorted(d.glob("*.first.jsonl")):
        cond = p.name.split(".")[0]
        fr = R.read_results(p, b, items)
        rt = d / f"{cond}.retry.jsonl"
        res[cond] = R.merge_retry(fr, R.read_results(rt, b, items)) if rt.exists() else fr
        if bench == "deveval":  # pass@1 from the DevEval harness scores (python -m kvt.gen_deveval score <file>)
            from deveval_score import load_scores

            sc = {**load_scores(p, res[cond]), **(load_scores(rt, res[cond]) if rt.exists() else {})}
            res[cond] = {i: {**r, "correct": bool(sc[i]["score"])} for i, r in res[cond].items() if i in sc}
    ids = sorted(set.intersection(*[set(v) for v in res.values()])) if res else []
    if not ids:
        return {}
    W = _weights([cluster_map(bench)[i] for i in ids])
    out: dict[str, Any] = {"n": len(ids), "generic": info["generic"]}
    base = np.array([res["KgVg"][i]["correct"] for i in ids], float) if "KgVg" in res else None
    for cond, rows in res.items():
        c = np.array([rows[i]["correct"] for i in ids], float)
        r = {"acc": boot_stat(lambda w, c=c: float((w * c).sum() / w.sum()), W, len(ids)),
             "outcomes": _count([rows[i]["outcome"] for i in ids]),
             "mean_gen_tokens": float(np.mean([rows[i]["gen_tokens"] for i in ids]))}
        if base is not None and cond != "KgVg":
            r["diff_vs_KgVg"] = boot_stat(lambda w, c=c: float((w * (c - base)).sum() / w.sum()), W, len(ids))
        out[cond] = r
    # reproduction check: KnVn vs 8B native eval rows, KgVg vs the generic map's eval rows (outcome agreement)
    from why_long_output import eval_rows, maps_for

    for cond, label in (("KnVn", "B"), ("KgVg", maps_for(bench)[info["generic"]])):
        if cond in res:
            ev = eval_rows(bench, label, items)
            if bench == "deveval":
                ev = {i: {**r, "correct": bool(r.get("pass"))} for i, r in ev.items() if r.get("pass") is not None}
            same_text = np.mean([res[cond][i]["text"] == ev[i]["text"] for i in ids if i in ev])
            same_out = np.mean([res[cond][i]["correct"] == ev[i]["correct"] for i in ids if i in ev])
            out[f"repro_{cond}"] = {"eval_acc": float(np.mean([ev[i]["correct"] for i in ids if i in ev])),
                                    "same_text": float(same_text), "same_correct": float(same_out)}
    return out


def _count(xs: list[str]) -> dict[str, int]:
    return {x: xs.count(x) for x in sorted(set(xs))}


# ----------------------------------------------------------------------------------------------- tables
def tables(S: dict[str, Any]) -> str:
    L: list[str] = []
    tf_b = [b for b in ("quality_short", "zebralogic", "quality_d50q10_think", "deveval", "qmsum") if S["tf"].get(b)]
    L.append("## Teacher-forced on 8B's own responses: token-mean KL(8B native || arm) [95% CI, cluster bootstrap]\n")
    L.append("| bench | n items (clusters) | tokens/item | " + " | ".join(LABEL[a] for a in MAPS + REFS) + " |")
    L.append("|---|---|---|" + "---|" * len(MAPS + REFS))
    for b in tf_b:
        s = S["tf"][b]
        L.append(f"| {b} | {s['n_items']} ({s['n_clusters']}) | {s['mean_t_len']:.0f} | " +
                 " | ".join(fmt(s["arms"][a]["kl_all"]) for a in MAPS + REFS) + " |")
    L.append("\n### top-1 agreement with 8B native\n")
    L.append("| bench | " + " | ".join(LABEL[a] for a in MAPS + REFS) + " |")
    L.append("|---|" + "---|" * len(MAPS + REFS))
    for b in tf_b:
        L.append(f"| {b} | " + " | ".join(fmt(S["tf"][b]["arms"][a]["top1_all"]) for a in MAPS + REFS) + " |")
    L.append("\n### KL by response position bin\n")
    for b in tf_b:
        s = S["tf"][b]["arms"]
        bins = [lo for lo, _ in POS_BINS if f"kl_pos{lo}" in s["task"]]
        L.append(f"\n**{b}**\n\n| arm | " + " | ".join(f"pos {lo}–{hi}" for lo, hi in POS_BINS if lo in bins) + " |")
        L.append("|---|" + "---|" * len(bins))
        for a in MAPS + ["A", "Bq"]:
            L.append(f"| {LABEL[a]} | " + " | ".join(fmt(s[a][f"kl_pos{lo}"]) for lo in bins) + " |")
    L.append("\n### Copy tokens (context 4-gram, not earlier in the output) vs self-copy vs other: token-mean KL; "
             "share of tokens / of KL mass on context-copy tokens\n")
    for b in tf_b:
        if b == "quality_short":
            continue
        s = S["tf"][b]["arms"]
        L.append(f"\n**{b}** (context-copy tokens = {s['task']['tokshare_ctx_copy']['est']:.1%} of tokens)\n")
        L.append("| arm | KL ctx-copy | KL self-copy | KL other | KL-mass share on ctx-copy | stratified ctx−other "
                 "(pos×entropy cells) | stratified ratio |")
        L.append("|---|---|---|---|---|---|---|")
        for a in MAPS + ["A", "Bq"]:
            st = S["tf"][b]["copy_stratified"][a]
            L.append(f"| {LABEL[a]} | {fmt(s[a]['kl_ctx_copy'])} | {fmt(s[a]['kl_self_copy'])} | "
                     f"{fmt(s[a]['kl_other'])} | {fmt(s[a]['klshare_ctx_copy'])} | {fmt(st['diff'])} | "
                     f"{fmt(st['ratio'], 2)} |")
    L.append("\n### Cumulative KL (sum over the first N response tokens; mean per item)\n")
    L.append("| bench | arm | N=1 | 64 | 256 | 1024 | 2048 | whole response (≤2048) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for b in tf_b:
        for a in MAPS + ["A"]:
            s = S["tf"][b]["arms"][a]
            L.append(f"| {b} | {LABEL[a]} | " + " | ".join(f"{s[f'cumkl_{N}']['est']:.2f}" for N in (1, 64, 256, 1024,
                                                                                                     2048)) +
                     f" | {fmt(s['cumkl_total'], 2)} |")
    L.append("\n### Attention (mean over the sampled layers): sys = mapped run vs native run; iso = native queries, "
             "only the context K/V mapped\n")
    L.append("| bench | arm | ctx mass native→mapped | JS ctx (sys) | top-8 overlap (sys) | out rel err (sys) | "
             "out rel err (iso) | dlogit wRMS (iso) | JS ctx-copy / other (iso) | ρ(KL, JS sys) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for b in tf_b:
        at = S["tf"][b]["attention"]
        for a in MAPS:
            r = at[a]
            L.append(f"| {b} | {LABEL[a]} | {at['native_mass']['est']:.3f}→{r['sys_mass_m']['mean']['est']:.3f} | "
                     f"{r['sys_js']['mean']['est']:.4f} | {r['sys_top8']['mean']['est']:.3f} | "
                     f"{r['sys_out_err']['mean']['est']:.3f} | {r['iso_out_err']['mean']['est']:.3f} | "
                     f"{r['iso_dlogit_wrms']['mean']['est']:.3f} | {r['iso_js_ctx_copy']['est']:.4f} / "
                     f"{r['iso_js_other']['est']:.4f} | {fmt(r.get('spearman_kl_sys_js'), 2)} |")
    L.append("\n### H3 query swap: iso attention error under response (reasoning/code/summary) queries ÷ under web "
             "(plain continuation of the same context) queries\n")
    L.append("| bench | arm | out err web | out err response | ratio out err | ratio dlogit wRMS | ratio JS |")
    L.append("|---|---|---|---|---|---|---|")
    for b in tf_b:
        at = S["tf"][b]["attention"]
        for a in MAPS:
            r = at[a]
            if "h3_ratio_out_err" not in r:
                continue
            L.append(f"| {b} | {LABEL[a]} | {r['web_out_err']['mean']['est']:.3f} | {r['iso_out_err']['mean']['est']:.3f}"
                     f" | {fmt(r['h3_ratio_out_err'], 2)} | {fmt(r['h3_ratio_dlogit_wrms'], 2)} | "
                     f"{fmt(r['h3_ratio_js'], 2)} |")
    L.append("\n### Query-independent context K/V error (mean over all 36 layers; relative Frobenius error, cosine)\n")
    L.append("| bench | arm | K rel err | K cos | V rel err | V cos |")
    L.append("|---|---|---|---|---|---|")
    for b in tf_b:
        for a in ["native_split"] + MAPS:
            k = S["tf"][b]["kv_error"].get(a)
            if k:
                m = k["mean"]
                L.append(f"| {b} | {LABEL[a]} | {m['k_rel']:.3f} | {m['k_cos']:.3f} | {m['v_rel']:.3f} | "
                         f"{m['v_cos']:.3f} |")
    L.append("\n### Where the task map's KL reduction sits (share of the generic−task KL mass)\n")
    L.append("| bench | vs generic | ctx-copy | self-copy | other | " +
             " | ".join(f"pos {lo}–{hi}" for lo, hi in POS_BINS) + " |")
    L.append("|---|---|---|---|---|" + "---|" * len(POS_BINS))
    for b in tf_b:
        if b == "quality_short":
            continue
        for g, d_ in S["tf"][b]["reduction_decomposition"].items():
            L.append(f"| {b} | {LABEL[g]} | {d_['ctx_copy']['est']:.2f} | {d_['self_copy']['est']:.2f} | "
                     f"{d_['other']['est']:.2f} | " + " | ".join(
                         f"{d_[f'pos{lo}']['est']:.2f}" if f"pos{lo}" in d_ else "–" for lo, _ in POS_BINS) + " |")
    L.append("\n### Per layer: context K / V relative error (layer bands of the 36 8B layers) and attention JS (sys) at "
             "the sampled layers, old generic vs task map\n")
    for b in tf_b:
        kv = S["tf"][b]["kv_error"]
        if "task" not in kv:
            continue
        bands = [(0, 9), (9, 18), (18, 27), (27, 36)]
        L.append(f"\n**{b}**\n\n| arm | " + " | ".join(f"K L{lo}–{hi - 1}" for lo, hi in bands) + " | " +
                 " | ".join(f"V L{lo}–{hi - 1}" for lo, hi in bands) + " | " +
                 " | ".join(f"JS L{l}" for l in S["tf"][b]["layers"]) + " |")
        L.append("|---|" + "---|" * (2 * len(bands) + len(S["tf"][b]["layers"])))
        for a in ("kvlingo_old", "reason_nat4k", "task"):
            js = S["tf"][b]["attention"][a]["sys_js"]["per_layer"]
            L.append(f"| {LABEL[a]} | " + " | ".join(f"{np.mean(kv[a]['k_rel'][lo:hi]):.3f}" for lo, hi in bands) +
                     " | " + " | ".join(f"{np.mean(kv[a]['v_rel'][lo:hi]):.3f}" for lo, hi in bands) + " | " +
                     " | ".join(f"{x['est']:.4f}" for x in js) + " |")
    if S.get("tf_base"):
        L.append("\n### Stage-1 base alone vs full map (same items, same teacher): is the task gain in the base "
                 "(fit on the task's documents) or in the learned stage (8B's traces)?\n")
        L.append("| bench | n | arm | KL all | F | KL ctx-copy | KL other | top-1 | K rel err | V rel err | iso out err |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        names = {"generic_base": "generic base (FineWeb ridge, no distill)", "task_base": "task base (task-doc ridge, "
                 "no trace distill)"}
        for b, s_ in S["tf_base"].items():
            for a in ("generic_base", "kvlingo_old", "reason_nat4k", "task_base", "task"):
                r = s_[a]
                kv = r.get("kv", {})
                L.append(f"| {b} | {s_['n_items']} | {names.get(a, LABEL.get(a, a))} | {fmt(r['kl_all'])} | "
                         f"{fmt(r['F'])} | {fmt(r['kl_ctx_copy'])} | {fmt(r['kl_other'])} | {fmt(r['top1'])} | "
                         f"{kv.get('k_rel', float('nan')):.3f} | {kv.get('v_rel', float('nan')):.3f} | "
                         f"{r.get('iso_out_err', float('nan')):.3f} |")
            L.append(f"| {b} | {s_['n_items']} | **stage-1 gain** (generic base − task base, KL) | "
                     f"{fmt(s_['stage1_gain'])} | | | | | | | |")
            L.append(f"| {b} | {s_['n_items']} | **stage-2 gain** (task base − task map, KL) | "
                     f"{fmt(s_['stage2_gain'])} | | | | | | | |")
            L.append(f"| {b} | {s_['n_items']} | **stage-1 share** of the generic-base → task-map KL gain | "
                     f"{fmt(s_['stage1_share'], 2)} | | | | | | | |")
    if S.get("kvrecon"):
        L.append("\n### Context K/V reconstruction vs 8B native with floors and centred metrics (RoPE-free keys; "
                 "first token excluded; mean over the 36 layers × 8 KV heads; 95% CI over items)\n")
        names = {"mean": "MEAN predictor (floor)", "shuffled:kvlingo_old": "SHUFFLED old generic (floor)",
                 "shuffled:task": "SHUFFLED task map (floor)", "generic_base": "generic base (stage 1 only)",
                 "task_base": "task base (stage 1 only)"}
        for b, s_ in [*S["kvrecon"].items(), *[(f"{k} — null map", v) for k, v in S.get("kvrecon_null", {}).items()]]:
            L.append(f"\n**{b}** (n = {s_['n_items']} documents)\n")
            L.append("| arm | K rel err | K raw cos | K R² | K centred cos | V rel err | V raw cos | V R² | V centred cos |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for a, r in s_.items():
                if a == "n_items":
                    continue
                L.append(f"| {names.get(a, LABEL.get(a, a))} | " + " | ".join(
                    fmt(r[f"{k}_{m}"]) for k in ("k", "v") for m in ("rel", "cos", "r2", "ccos")) + " |")
            bands = [(0, 9), (9, 18), (18, 27), (27, 36)]
            L.append(f"\nper layer band, R² (K / V):\n\n| arm | " + " | ".join(f"L{lo}–{hi - 1}" for lo, hi in bands)
                     + " |")
            L.append("|---|" + "---|" * len(bands))
            for a in [x for x in ("kvlingo_old", "reason_nat4k", "generic_base", "task_base", "task") if x in s_]:
                r = s_[a]
                L.append(f"| {names.get(a, LABEL.get(a, a))} | " + " | ".join(
                    f"{np.mean(r['k_r2_layers'][lo:hi]):.2f} / {np.mean(r['v_r2_layers'][lo:hi]):.2f}"
                    for lo, hi in bands) + " |")
    if S.get("swap"):
        L.append("\n### Causal K/V swap: generation (eval protocol + seeds) with keys and values from different "
                 "sources (n = native 8B, g = generic map, t = task map)\n")
        L.append("| bench | condition | n | accuracy | Δ vs generic (KgVg) | outcomes | mean gen tokens |")
        L.append("|---|---|---|---|---|---|---|")
        for b, s_ in S["swap"].items():
            for cond in ("KnVn", "KgVg", "KgVn", "KnVg", "KtVg", "KgVt"):
                if cond in s_:
                    r = s_[cond]
                    L.append(f"| {b} | {cond} | {s_['n']} | {fmt(r['acc'])} | {fmt(r.get('diff_vs_KgVg'))} | "
                             f"{r['outcomes']} | {r['mean_gen_tokens']:.0f} |")
            for k in ("repro_KnVn", "repro_KgVg"):
                if k in s_:
                    L.append(f"\n{b} {k}: eval-row accuracy on these items {s_[k]['eval_acc']:.3f}; same text "
                             f"{s_[k]['same_text']:.2f}, same correctness {s_[k]['same_correct']:.2f}")
    # on-policy
    L.append("\n## On-policy: each arm's OWN eval trajectories, teacher-forced through native 8B (and the arm's cache)\n")
    L.append("| bench | arm | n traj (clusters) | mean len | correct / pass | low-p (<.01) events per 1k tok | "
             "per 1k (<.05) | onset<.01: frac with / median pos | KL along own traj |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for b, s in S["onpolicy"].items():
        for a, r in s.items():
            o = r["onset_0.01"]
            cp = f"{r['correct']:.3f}" + (f" / {r['pass']:.3f}" if r.get("pass") is not None else "")
            L.append(f"| {b} | {LABEL[a]} | {r['n']} ({r['n_clusters']}) | {r['mean_len']:.0f} | {cp} | "
                     f"{fmt(r['rate_per1k_0.01'], 1)} | {fmt(r['rate_per1k_0.05'], 1)} | {o['frac_with_onset']:.2f} / "
                     f"{o['median_pos'] if o['median_pos'] is None else int(o['median_pos'])} | "
                     f"{fmt(r['kl']) if 'kl' in r else '–'} |")
    L.append("\n### Low-p (<.01) event rate per 1k tokens by trajectory position (native 8B's view)\n")
    for b, s in S["onpolicy"].items():
        bins = [lo for lo, _ in OP_BINS if any(f"rate_per1k_0.01_pos{lo}" in r for r in s.values())]
        L.append(f"\n**{b}**\n\n| arm | " + " | ".join(f"{lo}–{hi}" for lo, hi in OP_BINS if lo in bins) + " |")
        L.append("|---|" + "---|" * len(bins))
        for a, r in s.items():
            L.append(f"| {LABEL[a]} | " + " | ".join(
                f"{r[f'rate_per1k_0.01_pos{lo}']['est']:.1f}" if f"rate_per1k_0.01_pos{lo}" in r else "–" for lo in bins)
                     + " |")
    L.append("\n### Divergence-onset token class (<.01) vs base rates\n")
    L.append("| bench | arm | n onsets | onset: ctx / self / other | all positions: ctx / self / other | all low-p events: "
             "ctx / self / other | lookup pos at onset vs base | correct with onset / without |")
    L.append("|---|---|---|---|---|---|---|---|")
    for b, s in S["onpolicy"].items():
        for a, r in s.items():
            c = r["onset_class_0.01"]
            g = r["correct_given_onset_0.01"]
            f3 = lambda d: " / ".join(f"{d[k]:.2f}" for k in ("ctx_copy", "self_copy", "other"))  # noqa: E731
            L.append(f"| {b} | {LABEL[a]} | {c['n_onsets']} | {f3(c['onset'])} | {f3(c['base_all_positions'])} | "
                     f"{f3(c['base_low_p_events'])} | {c['lookup_at_onset']:.2f} vs {c['lookup_base']:.2f} | "
                     f"{g['with'] if g['with'] is None else round(g['with'], 3)} (n {g['n_with']}) / "
                     f"{g['without'] if g['without'] is None else round(g['without'], 3)} (n {g['n_without']}) |")
    if S.get("reanchor"):
        L.append("\n## Re-anchor (ZebraLogic): a FAILED mapped trajectory up to a hand-over point (its divergence onset, "
                 "or token 1024 / 4096), then continued with the native vs the mapped cache (same seed stream, same "
                 "total budget 8192)\n")
        L.append("| map @ point | n items | median prefix | solved, native cache | solved, mapped cache | difference | "
                 "8B native from scratch | outcomes native-cache | outcomes mapped-cache |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for a, r in S["reanchor"].items():
            m_, pt = a.split("@")
            ns = r.get("native_from_scratch_solved")
            L.append(f"| {LABEL.get(m_, m_)} @ {pt} | {r['n']} | {r['median_prefix']:.0f} | "
                     f"{fmt(r['native_cache_solved'])} | {fmt(r['mapped_cache_solved'])} | {fmt(r['diff'])} | "
                     f"{'–' if ns is None else f'{ns:.3f}'} | {r['outcomes_native']} | {r['outcomes_mapped']} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------- plots
COLORS = {"kvlingo_old": "#2a78d6", "reason_nat4k": "#eb6834", "fineweb1k": "#1baf7a", "task": "#6250d6",
          "A": "#52514e", "Bq": "#a3a29c", "B": "#0b0b0b", "native_split": "#c3c2b7"}


def plots(S: dict[str, Any], out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    # 1. KL by position bin
    benches = [b for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum") if S["tf"].get(b)]
    fig, axes = plt.subplots(1, len(benches), figsize=(3.2 * len(benches), 3.0), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), benches):
        s = S["tf"][b]["arms"]
        for a in MAPS + ["A", "Bq"]:
            bins = [lo for lo, _ in POS_BINS if f"kl_pos{lo}" in s[a]]
            y = [s[a][f"kl_pos{lo}"]["est"] for lo in bins]
            lo_ = [s[a][f"kl_pos{lo}"]["lo"] for lo in bins]
            hi_ = [s[a][f"kl_pos{lo}"]["hi"] for lo in bins]
            x = np.arange(len(bins))
            ax.plot(x, y, marker="o", ms=4, lw=2, color=COLORS[a], ls="--" if a in ("A", "Bq") else "-",
                    label=LABEL[a])
            ax.fill_between(x, lo_, hi_, color=COLORS[a], alpha=0.12, lw=0)
        ax.set_xticks(range(len(POS_BINS)), [f"{lo}–{hi}" for lo, hi in POS_BINS], fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"{b} (n={S['tf'][b]['n_items']})", fontsize=9)
        ax.set_xlabel("response position")
    np.atleast_1d(axes)[0].set_ylabel("token-mean KL(8B native ‖ arm), nats")
    np.atleast_1d(axes)[-1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Raw per-token KL by response position (teacher-forced on 8B's own responses)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "1015_why_kl_position.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))
    # 2. copy vs other KL
    fig, axes = plt.subplots(1, len(benches), figsize=(3.2 * len(benches), 3.0))
    for ax, b in zip(np.atleast_1d(axes), benches):
        s = S["tf"][b]["arms"]
        arms = MAPS + ["A", "Bq"]
        w = 0.26
        for k, (cname, hatch) in enumerate((("ctx_copy", None), ("self_copy", "//"), ("other", ".."))):
            y = [s[a][f"kl_{cname}"]["est"] for a in arms]
            err = np.array([[s[a][f"kl_{cname}"]["est"] - s[a][f"kl_{cname}"]["lo"],
                             s[a][f"kl_{cname}"]["hi"] - s[a][f"kl_{cname}"]["est"]] for a in arms]).T
            ax.bar(np.arange(len(arms)) + (k - 1) * w, y, w * 0.92, color=[COLORS[a] for a in arms],
                   alpha=[1.0, 0.65, 0.35][k], hatch=hatch, edgecolor="white", linewidth=0.5,
                   yerr=err, error_kw={"lw": 0.8, "ecolor": "#52514e"},
                   label={"ctx_copy": "context copy", "self_copy": "self copy", "other": "other"}[cname])
        ax.set_xticks(range(len(arms)), ["old gen", "reas gen", "fw1k gen", "task", "1.7B", "q-only"], fontsize=7,
                      rotation=30)
        ax.set_yscale("log")
        ax.set_title(f"{b}", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("token-mean KL, nats")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("KL by token type (bars: context copy | self copy | other)", fontsize=10)
    fig.tight_layout()
    p = out_dir / "1015_why_copy.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))
    # 3. on-policy low-p event rate by position
    ob = [b for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum") if S["onpolicy"].get(b)]
    if ob:
        fig, axes = plt.subplots(1, len(ob), figsize=(3.2 * len(ob), 3.0), sharey=True)
        for ax, b in zip(np.atleast_1d(axes), ob):
            s = S["onpolicy"][b]
            for a, r in s.items():
                bins = [lo for lo, _ in OP_BINS if f"rate_per1k_0.01_pos{lo}" in r]
                x = [OP_BINS.index(next(bb for bb in OP_BINS if bb[0] == lo)) for lo in bins]
                ax.plot(x, [r[f"rate_per1k_0.01_pos{lo}"]["est"] for lo in bins], marker="o", ms=4, lw=2,
                        color=COLORS[a], label=f"{LABEL[a]} (n={r['n']})")
            ax.set_xticks(range(len(OP_BINS)), [f"{lo}–{hi}" for lo, hi in OP_BINS], fontsize=6, rotation=30)
            ax.set_title(b, fontsize=9)
            ax.set_xlabel("own-trajectory position")
        np.atleast_1d(axes)[0].set_ylabel("tokens with native p < .01, per 1k")
        for ax in np.atleast_1d(axes):
            ax.legend(fontsize=6, frameon=False)
        fig.suptitle("On-policy: how often 8B native finds the arm's sampled token implausible", fontsize=10)
        fig.tight_layout()
        p = out_dir / "1015_why_onpolicy.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(str(p))
    return paths


def summarize(args: Any) -> None:
    S: dict[str, Any] = {"tf": {}, "onpolicy": {}, "reanchor": {}}
    for b in ("quality_short", "zebralogic", "quality_d50q10_think", "deveval", "qmsum"):
        s = tf_summary(b)
        if s:
            S["tf"][b] = s
            print(f"[summary] tf {b}: {s['n_items']} items", flush=True)
    for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum"):
        s = op_summary(b)
        if s:
            S["onpolicy"][b] = s
            print(f"[summary] onpolicy {b}: {[(k, v['n']) for k, v in s.items()]}", flush=True)
    S["reanchor"] = reanchor_summary("zebralogic")
    S["kvrecon"] = {b: s for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum", "fineweb_heldout")
                    if (s := kvrecon_summary(b))}
    S["kvrecon_null"] = {b: s for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum", "fineweb_heldout")
                         if (s := kvrecon_summary(b, "kvrecon_null"))}
    S["swap"] = {b: s for b in ("zebralogic", "deveval") if (s := swap_summary(b))}
    S["tf_base"] = {}
    for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum"):
        s = tf_base_summary(b)
        if s:
            S["tf_base"][b] = s
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    md = tables(S)
    (OUT / "tables.md").write_text(md)
    paths = plots(S, Path(args.plots))
    print(md)
    print("plots:", paths)
