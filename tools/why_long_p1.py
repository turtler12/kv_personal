"""P1 of the 1015 baseline review: analyses of the teacher-forced CONTROL pass (tools/why_long_output.py tf2) and of
the 1015 control maps. CPU only; 95% CIs over puzzles / repositories / meetings / articles; paired contrasts.

  K/V factorial   teacher-forced KL with hybrid context caches (keys from one source, values from another; n = 8B,
                  g = generic reasoning-chat map, t = task map): K effect KgVn - KnVn, V effect KnVg - KnVn, interaction;
                  task K / V swapped into the generic cache (KtVg, KgVt) vs KgVg.
  perturbations   native cache + the generic map's residual token-shuffled (Kres, Vres) / isotropic noise at the residual's
                  norm (Kiso, Viso) / cross-matched relative magnitude (Kiso@V, Viso@K) / both (KViso).
  H3 (ctx-only)   response / web ratio of the CONTEXT-renormalised attention-output error; generic / task DiD; the
                  query-agnostic noise arm (KViso) and the null map as mechanical references.
  hazard          h_tf = probability that the arm's eval sampler emits a token 8B gives p < .01, on 8B's response, vs the
                  observed on-policy event rate h_on on the arm's own trajectory, same items, by position.
  controls        null map / oracle rows next to the generic / task / 1.7B / q-only rows (KL, F).

    python tools/why_long_p1.py            # on the pod: reads /root/why_long, writes p1.json + p1.md there
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from why_long_output import OUT  # noqa: E402
from why_long_summary import LABEL, MAPS, POS_BINS, _weights, boot_stat, cluster_map, fmt, load_op  # noqa: E402

FACT = ["native_split", "reason_nat4k", "KgVn", "KnVg", "KtVg", "KgVt", "task"]
PERT = ["Kres", "Vres", "Kiso", "Viso", "Kiso@V", "Viso@K", "KViso"]
NAMES = {"native_split": "KnVn (8B)", "reason_nat4k": "KgVg (generic)", "task": "KtVt (task)", "KgVn": "KgVn",
         "KnVg": "KnVg", "KtVg": "KtVg", "KgVt": "KgVt",
         "Kres": "native + generic K residual, token-shuffled", "Vres": "native + generic V residual, token-shuffled",
         "Kiso": "native K + isotropic noise (|K residual|)", "Viso": "native V + isotropic noise (|V residual|)",
         "Kiso@V": "native K + noise at V's relative error", "Viso@K": "native V + noise at K's relative error",
         "KViso": "K and V isotropic noise (query-agnostic)", "null": "NULL map", "oracle": "ORACLE (in-sample)"}


def load(sub: str, bench: str) -> tuple[list[dict], list[dict]]:
    d = OUT / sub / bench
    recs, arrs = [], []
    for p in sorted(d.glob("[0-9][0-9][0-9].npz")) if d.exists() else []:
        recs.append(json.loads(p.with_suffix(".json").read_text()))
        with np.load(p) as z:
            arrs.append({k: z[k] for k in z.files})
    return recs, arrs


def tf_bq(bench: str) -> dict[str, np.ndarray]:
    """8B question-only KL and the split floor per item id from the first tf pass (same items, same teacher)."""
    out = {}
    d = OUT / "tf" / bench
    for p in sorted(d.glob("[0-9][0-9][0-9].npz")):
        rec = json.loads(p.with_suffix(".json").read_text())
        with np.load(p) as z:
            out[rec["id"]] = {"Bq": z["Bq.kl"], "split": z["native_split.kl"]}
    return out


def kl_table(bench: str, sub: str, arms: list[str]) -> dict[str, Any]:
    recs, arrs = load(sub, bench)
    if not recs:
        return {}
    cm = cluster_map(bench)
    W = _weights([cm[r["id"]] for r in recs])
    n = len(recs)
    bq = tf_bq(bench)
    out: dict[str, Any] = {"n_items": n, "n_clusters": len({cm[r["id"]] for r in recs})}
    tok = np.array([len(a["native_split.kl"]) for a in arrs], float)
    base = np.array([a["native_split.kl"].sum() for a in arrs])
    den_q = np.array([(bq[r["id"]]["Bq"] - bq[r["id"]]["split"]).sum() if r["id"] in bq else np.nan
                      for r in recs])
    for arm in arms:
        if f"{arm}.kl" not in arrs[0]:
            continue
        s = np.array([a[f"{arm}.kl"].sum() for a in arrs])
        r = {"kl": boot_stat(lambda w, s=s: float((w * s).sum() / (w * tok).sum()), W, n),
             "h_tf": boot_stat(lambda w, x=np.array([a[f"{arm}.h_tf"].sum() for a in arrs]):
                               float(1000 * (w * x).sum() / (w * tok).sum()), W, n),
             "tail1": float(np.sum([a[f"{arm}.tail1"].sum() for a in arrs]) / tok.sum())}
        ok = np.isfinite(den_q)
        if ok.any():
            r["F"] = boot_stat(lambda w, s=s: float((w * ok * (s - base)).sum() / (w * ok * np.nan_to_num(den_q)).sum()),
                               W, n)
        out[arm] = r
    # factorial contrasts (paired)
    have = all(f"{a}.kl" in arrs[0] for a in ("native_split", "reason_nat4k", "KgVn", "KnVg"))
    if have:
        m = {a: np.array([x[f"{a}.kl"].sum() for x in arrs]) for a in FACT if f"{a}.kl" in arrs[0]}

        def eff(w: np.ndarray, plus: list[str], minus: list[str]) -> float:
            return float((w * (sum(m[p] for p in plus) - sum(m[q] for q in minus))).sum() / (w * tok).sum())

        out["K_effect"] = boot_stat(lambda w: eff(w, ["KgVn"], ["native_split"]), W, n)
        out["V_effect"] = boot_stat(lambda w: eff(w, ["KnVg"], ["native_split"]), W, n)
        out["interaction"] = boot_stat(lambda w: eff(w, ["reason_nat4k", "native_split"], ["KgVn", "KnVg"]), W, n)
        out["K_minus_V_effect"] = boot_stat(lambda w: eff(w, ["KgVn"], ["KnVg"]), W, n)
        if "KtVg" in m:
            out["task_K_into_generic"] = boot_stat(lambda w: eff(w, ["KtVg"], ["reason_nat4k"]), W, n)
            out["task_V_into_generic"] = boot_stat(lambda w: eff(w, ["KgVt"], ["reason_nat4k"]), W, n)
    return out


def h3_ctx(bench: str, sub: str, arms: list[str]) -> dict[str, Any]:
    """response / web ratio of the context-renormalised and the full attention-output error; DiD vs the task map."""
    recs, arrs = load(sub, bench)
    if not recs:
        return {}
    cm = cluster_map(bench)
    W = _weights([cm[r["id"]] for r in recs])
    n = len(recs)
    out: dict[str, Any] = {}
    task = load("tf2", bench)[1] if sub != "tf2" else arrs
    for arm in arms:
        if f"{arm}.resp_ctx_err" not in arrs[0]:
            continue
        r = {}
        for met in ("ctx_err", "out_err", "dlogit_wrms", "mass_m"):
            rs = np.array([a[f"{arm}.resp_{met}"].mean() for a in arrs])
            ws = np.array([a[f"{arm}.web_{met}"].mean() for a in arrs])
            r[f"{met}_resp"], r[f"{met}_web"] = float(rs.mean()), float(ws.mean())
            r[f"{met}_ratio"] = boot_stat(lambda w, a=rs, b=ws: float((w * a).sum() / (w * b).sum()), W, n)
            if task and "task.resp_ctx_err" in task[0] and len(task) == n and arm != "task":
                tr = np.array([a[f"task.resp_{met}"].mean() for a in task])
                tw = np.array([a[f"task.web_{met}"].mean() for a in task])
                r[f"{met}_DiD"] = boot_stat(lambda w, a=rs, b=ws, c=tr, d=tw: float(
                    ((w * a).sum() / (w * b).sum()) / ((w * c).sum() / (w * d).sum())), W, n)
        out[arm] = r
    return out


def hazard_vs_onpolicy(bench: str) -> dict[str, Any]:
    """h_tf (sampler hazard on 8B's response) vs h_on (observed event rate on the arm's own trajectory), per 1k tokens,
    same items, by position bin (items whose both responses reach the bin)."""
    recs, arrs = load("tf2", bench)
    if not recs:
        return {}
    cm = cluster_map(bench)
    tf_by = {r["id"]: a for r, a in zip(recs, arrs)}
    out = {}
    for lab in MAPS + ["A"]:
        ms, oarrs = load_op(bench, lab)
        if not ms or f"{lab}.h_tf" not in arrs[0]:
            continue
        op_by = {m["id"]: a for m, a in zip(ms, oarrs)}
        ids = [i for i in tf_by if i in op_by]
        W = _weights([cm[i] for i in ids])
        r = {"n_items": len(ids)}
        for lo, hi in POS_BINS:
            h_n = np.array([tf_by[i][f"{lab}.h_tf"][lo:hi].sum() for i in ids])
            h_d = np.array([len(tf_by[i][f"{lab}.h_tf"][lo:hi]) for i in ids], float)
            o_n = np.array([(np.exp(op_by[i]["nat_logp"][lo:hi]) < 0.01).sum() for i in ids], float)
            o_d = np.array([len(op_by[i]["nat_logp"][lo:hi]) for i in ids], float)
            both = (h_d > 0) & (o_d > 0)
            if both.sum() < 5:
                continue
            Wb = W * both
            r[f"pos{lo}"] = {"n": int(both.sum()), "h_tf_per1k": float(1000 * h_n[both].sum() / h_d[both].sum()),
                             "h_on_per1k": float(1000 * o_n[both].sum() / o_d[both].sum()),
                             "ratio_on_over_tf": boot_stat(lambda w: float(((w * o_n).sum() / (w * o_d).sum())
                                                                           / max(1e-12, (w * h_n).sum() / (w * h_d).sum())),
                                                           Wb, len(ids))}
        out[lab] = r
    return out


def tables(P: dict[str, Any]) -> str:
    L = ["## P1 (teacher-forced controls on 8B's own responses; 95% CIs over clusters)\n"]
    L.append("### K/V factorial and matched-magnitude perturbations: token-mean KL(8B ‖ arm), sampler hazard h_tf "
             "(per 1k tokens: chance the eval sampler emits a token 8B gives p < .01) and F (fraction of the context "
             "information lost, ÷ q-only)\n")
    for b, s in P["kl"].items():
        if not s:
            continue
        L.append(f"\n**{b}** (n {s['n_items']} items / {s['n_clusters']} clusters)\n")
        L.append("| arm | KL | h_tf per 1k | F |")
        L.append("|---|---|---|---|")
        for arm in ["native_split", *MAPS, "KgVn", "KnVg", "KtVg", "KgVt", *PERT, "A"]:
            if arm in s:
                r = s[arm]
                L.append(f"| {NAMES.get(arm, LABEL.get(arm, arm))} | {fmt(r['kl'])} | {fmt(r['h_tf'], 2)} | "
                         f"{fmt(r.get('F'))} |")
        for k in ("K_effect", "V_effect", "interaction", "K_minus_V_effect", "task_K_into_generic",
                  "task_V_into_generic"):
            if k in s:
                L.append(f"| **{k}** (paired, KL units) | {fmt(s[k])} | | |")
    for key, title in (("kl_null", "NULL map / ORACLE rows (same items, same teacher)"),):
        if P.get(key):
            L.append(f"\n### {title}\n")
            L.append("| bench | arm | KL | h_tf per 1k | F |")
            L.append("|---|---|---|---|---|")
            for b, s in P[key].items():
                for arm, r in s.items():
                    if isinstance(r, dict) and "kl" in r:
                        L.append(f"| {b} | {NAMES.get(arm, arm)} | {fmt(r['kl'])} | {fmt(r['h_tf'], 2)} | "
                                 f"{fmt(r.get('F'))} |")
    L.append("\n### H3 with the CONTEXT-renormalised attention-output error (sum_ctx p v / sum_ctx p): response ÷ web "
             "queries; DiD = arm ratio ÷ task-map ratio\n")
    L.append("| bench | arm | ctx err web → response | ratio | DiD vs task | full out err ratio | dlogit wRMS ratio | "
             "ctx mass (mapped) web → response |")
    L.append("|---|---|---|---|---|---|---|---|")
    for b, s in P["h3"].items():
        for arm, r in s.items():
            L.append(f"| {b} | {NAMES.get(arm, LABEL.get(arm, arm))} | {r['ctx_err_web']:.3f} → {r['ctx_err_resp']:.3f} | "
                     f"{fmt(r['ctx_err_ratio'], 2)} | {fmt(r.get('ctx_err_DiD'), 2)} | {fmt(r['out_err_ratio'], 2)} | "
                     f"{fmt(r['dlogit_wrms_ratio'], 2)} | {r['mass_m_web']:.3f} → {r['mass_m_resp']:.3f} |")
    L.append("\n### Hazard: on-policy event rate (own trajectory) vs the teacher-forced sampler hazard (8B's response), "
             "same items, per 1k tokens\n")
    L.append("| bench | arm | " + " | ".join(f"{lo}–{hi}: h_tf → h_on (ratio)" for lo, hi in POS_BINS) + " |")
    L.append("|---|---|" + "---|" * len(POS_BINS))
    for b, s in P["hazard"].items():
        for arm, r in s.items():
            cells = []
            for lo, _ in POS_BINS:
                x = r.get(f"pos{lo}")
                cells.append("–" if x is None else f"{x['h_tf_per1k']:.1f} → {x['h_on_per1k']:.1f} "
                                                   f"({fmt(x['ratio_on_over_tf'], 2)}, n {x['n']})")
            L.append(f"| {b} | {LABEL.get(arm, arm)} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main() -> int:
    P: dict[str, Any] = {"kl": {}, "kl_null": {}, "h3": {}, "hazard": {}}
    arms = ["native_split", *MAPS, "KgVn", "KnVg", "KtVg", "KgVt", *PERT, "A"]
    for b in ("zebralogic", "deveval", "quality_d50q10_think", "qmsum"):
        P["kl"][b] = kl_table(b, "tf2", arms)
        P["h3"][b] = h3_ctx(b, "tf2", [*MAPS, "KViso", "Kiso", "Viso"])
        P["hazard"][b] = hazard_vs_onpolicy(b)
        for sub in ("tf2_null", "tf2_null_oracle", "tf2_oracle"):
            s = kl_table(b, sub, ["null", "oracle"])
            if s:
                P["kl_null"][f"{b} ({sub})"] = s
                h = h3_ctx(b, sub, ["null", "oracle"])
                if h:
                    P["h3"][f"{b} ({sub})"] = h
        print(f"[p1] {b} done", flush=True)
    (OUT / "p1.json").write_text(json.dumps(P, indent=1, default=float))
    md = tables(P)
    (OUT / "p1.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
