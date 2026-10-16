"""1015 round 2, Tier 0 CPU checks on existing data (scratchpads/1015_long_output_robustness_plan.md):

  attention   context attention mass by response position (teacher-forced on 8B's responses, sampled layers):
              native 8B vs each map's own run (sys) -- does attention to the mapped context decay with output position
              faster than native's (the key-scale / flat-attention hypothesis)?
  reflection  per-1k-token rate of reflection markers ("wait", "hmm", re-check / double-check / verify) in each arm's
              own eval trajectories, </think> position, closed-think share, by outcome
  stopping    along each arm's own ZebraLogic trajectory: positions where native 8B's ARGMAX is </think> (8B wanted to
              close the thinking) but the arm kept going -- per 1k thinking tokens, and the first such position

    python tools/why_long_tier0.py         # on the pod: writes /root/why_long/tier0.{json,md}
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from why_long_output import OUT, eval_rows, maps_for  # noqa: E402
from why_long_summary import LABEL, MAPS, POS_BINS, _weights, boot_stat, cluster_map, fmt, load_op, load_tf  # noqa: E402

MARKERS = {"wait": r"\bwait\b", "hmm": r"\bhmm+\b",
           "recheck": r"\b(re-?check|double[- ]check|verify|re-?examine|re-?evaluate|let me check)\w*"}


def attention(bench: str) -> dict[str, Any]:
    recs, arrs = load_tf(bench)
    cm = cluster_map(bench)
    W = _weights([cm[r["id"]] for r in recs])
    n = len(recs)
    out: dict[str, Any] = {}
    for lab, key in [("native", "native.sys_mass_n"), *[(m, f"{m}.sys_mass_m") for m in MAPS]]:
        if key not in arrs[0]:
            continue
        r = {}
        for lo, hi in POS_BINS:
            num = np.array([a[key].mean(0)[lo:hi].sum() for a in arrs])
            den = np.array([len(a[key].mean(0)[lo:hi]) for a in arrs], float)
            if den.sum() == 0:
                continue
            r[f"pos{lo}"] = boot_stat(lambda w, x=num, d=den: float((w * x).sum() / (w * d).sum()), W, n)
        out[lab] = r
    # mapped / native ratio by bin (paired)
    for m in MAPS:
        if f"{m}.sys_mass_m" not in arrs[0]:
            continue
        rr = {}
        for lo, hi in POS_BINS:
            a_ = np.array([a[f"{m}.sys_mass_m"].mean(0)[lo:hi].sum() for a in arrs])
            b_ = np.array([a["native.sys_mass_n"].mean(0)[lo:hi].sum() for a in arrs])
            if b_.sum() == 0:
                continue
            rr[f"pos{lo}"] = boot_stat(lambda w, x=a_, y=b_: float((w * x).sum() / (w * y).sum()), W, n)
        out[f"{m}/native"] = rr
    return out


def reflection(bench: str, labels: dict[str, str | None]) -> dict[str, Any]:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt.registry import load_tokenizer

    tok = load_tokenizer("8B")
    items = {it.id: it for it in R.REASON_BENCHES[bench].load()}
    cm = cluster_map(bench)
    out = {}
    for lab, rc in labels.items():
        p = OUT / "results" / bench / f"{lab if rc is None else rc}.first.jsonl"
        if not p.exists():
            continue
        rows = eval_rows(bench, lab if rc is None else rc, items)
        ids = [i for i in rows if i in items]
        W = _weights([cm[i] for i in ids])
        per = {k: [] for k in MARKERS}
        ntok, think_end, closed, outcome = [], [], [], []
        for i in ids:
            text = rows[i]["text"]
            think = text.split("</think>")[0].lower()
            n_t = max(1, len(tok.encode(think, add_special_tokens=False)))
            ntok.append(n_t)
            for k, rx in MARKERS.items():
                per[k].append(len(re.findall(rx, think)))
            closed.append("</think>" in text)
            think_end.append(n_t if "</think>" in text else np.nan)
            outcome.append(rows[i]["outcome"])
        ntok = np.array(ntok, float)
        r = {"n": len(ids), "closed_think": float(np.mean(closed)),
             "median_think_tokens_if_closed": float(np.nanmedian(think_end)) if np.isfinite(think_end).any() else None,
             "mean_think_tokens": float(ntok.mean())}
        for k in MARKERS:
            x = np.array(per[k], float)
            r[f"{k}_per1k"] = boot_stat(lambda w, x=x: float(1000 * (w * x).sum() / (w * ntok).sum()), W, len(ids))
        tot = sum(np.array(per[k], float) for k in MARKERS)
        r["all_per1k"] = boot_stat(lambda w, x=tot: float(1000 * (w * x).sum() / (w * ntok).sum()), W, len(ids))
        oc = np.array(outcome)
        for o in ("correct", "out_of_budget"):
            m = oc == o
            if m.sum() >= 5:
                r[f"all_per1k_{o}"] = float(1000 * tot[m].sum() / ntok[m].sum())
                r[f"n_{o}"] = int(m.sum())
        out[lab] = r
    return out


def stopping(bench: str) -> dict[str, Any]:
    """Native argmax = </think> while the arm's own trajectory kept thinking (before its own </think>)."""
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt.registry import load_tokenizer

    tok = load_tokenizer("8B")
    end = tok.convert_tokens_to_ids("</think>")
    items = {it.id: it for it in R.REASON_BENCHES[bench].load()}
    cm = cluster_map(bench)
    out = {}
    for lab in ["B"] + MAPS:
        ms, arrs = load_op(bench, lab)
        if not ms:
            continue
        rc = None if lab == "B" else maps_for(bench)[lab]
        rows = eval_rows(bench, lab if rc is None else rc, items)
        want, first, think_len = [], [], []
        for m, a in zip(ms, arrs):
            toks = tok.encode(rows[m["id"]]["text"], add_special_tokens=False)
            t_end = toks.index(end) if end in toks else len(toks)
            top = a["nat_top"][:t_end]
            hits = np.nonzero(top == end)[0]
            want.append(len(hits))
            think_len.append(max(1, t_end))
            first.append(int(hits[0]) if hits.size else -1)
        want, think_len, first = np.array(want, float), np.array(think_len, float), np.array(first)
        W = _weights([cm[m["id"]] for m in ms])
        out[lab] = {"n": len(ms),
                    "native_wants_stop_per1k": boot_stat(lambda w: float(1000 * (w * want).sum() / (w * think_len).sum()),
                                                         W, len(ms)),
                    "frac_with_ignored_stop": float((want > 0).mean()),
                    "median_first_ignored_stop": float(np.median(first[first >= 0])) if (first >= 0).any() else None,
                    "median_think_tokens": float(np.median(think_len))}
    return out


def tables(T: dict[str, Any]) -> str:
    L = ["## Tier 0 (CPU, existing data)\n", "### Context attention mass by response position (mean over the sampled "
         "layers; teacher-forced on 8B's responses; each map's OWN run vs native)\n"]
    for b, s in T["attention"].items():
        bins = [k for k in s.get("native", {})]
        L.append(f"\n**{b}**\n\n| arm | " + " | ".join(k.replace("pos", "from ") for k in bins) + " |")
        L.append("|---|" + "---|" * len(bins))
        for lab, r in s.items():
            L.append(f"| {LABEL.get(lab.split('/')[0], lab)}{' ÷ native' if '/' in lab else ''} | " +
                     " | ".join(fmt(r.get(k)) for k in bins) + " |")
    L.append("\n### Reflection markers in each arm's own eval trajectories (thinking part; per 1k thinking tokens)\n")
    L.append("| bench | arm | n | closed </think> | median think tokens (closed) | wait | hmm | re-check | all | all: correct "
             "/ out-of-budget |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for b, s in T["reflection"].items():
        for lab, r in s.items():
            L.append(f"| {b} | {LABEL.get(lab, lab)} | {r['n']} | {r['closed_think']:.2f} | "
                     f"{r['median_think_tokens_if_closed']} | {fmt(r['wait_per1k'], 1)} | {fmt(r['hmm_per1k'], 1)} | "
                     f"{fmt(r['recheck_per1k'], 1)} | {fmt(r['all_per1k'], 1)} | "
                     f"{r.get('all_per1k_correct', float('nan')):.1f} / {r.get('all_per1k_out_of_budget', float('nan')):.1f} |")
    L.append("\n### Ignored stops: native 8B's argmax is </think> but the arm kept thinking (ZebraLogic own trajectories)\n")
    L.append("| arm | n | per 1k thinking tokens | trajectories with ≥ 1 | median first position | median think tokens |")
    L.append("|---|---|---|---|---|---|")
    for lab, r in T["stopping"].items():
        L.append(f"| {LABEL.get(lab, lab)} | {r['n']} | {fmt(r['native_wants_stop_per1k'], 2)} | "
                 f"{r['frac_with_ignored_stop']:.2f} | {r['median_first_ignored_stop']} | {r['median_think_tokens']:.0f} |")
    return "\n".join(L) + "\n"


def main() -> int:
    T: dict[str, Any] = {"attention": {}, "reflection": {}}
    for b in ("zebralogic", "quality_d50q10_think", "deveval", "qmsum"):
        T["attention"][b] = attention(b)
    for b in ("zebralogic", "quality_d50q10_think"):
        T["reflection"][b] = reflection(b, {"B": None, "A": None, **maps_for(b)})
    T["stopping"] = stopping("zebralogic")
    (OUT / "tier0.json").write_text(json.dumps(T, indent=1, default=float))
    md = tables(T)
    (OUT / "tier0.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
