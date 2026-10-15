"""W1b anchor saturation analysis (manifold-20261015): paired deltas, per-doc effective
windows, and per-arm added TTFT for the new arms (m2048, m4096, f0.5, f1.0).

Reads the transfer cache (per-item correctness) for whole-document paired bootstrap vs the
ν4 ctx baseline, the latency cache for per-item TTFT (median added ms vs the m=0 arm), and
tokenizes the QuALITY d50q10 contexts to document per-document L and the effective window
each arm actually used (int(L*f) / min(m, L-1) clamping). Run on hannah:

    KVT_ROOT=~/kvt python tools/anchor_saturation_report.py \
        --out ~/results/manifold-20261015/anchor-saturation-analysis.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

BASE = "A->B(ctx)@rc-6bd2e414ba68"
ARMS = {
    "m2048": "A->B(ctx+win2048)@rc-6bd2e414ba68",
    "m4096": "A->B(ctx+win4096)@rc-6bd2e414ba68",
    "f0.5": "A->B(ctx+winf0.5)@rc-6bd2e414ba68",
    "f1.0": "A->B(ctx+winf1)@rc-6bd2e414ba68",
    # earlier points re-timed for the latency curve
    "m1024": "A->B(ctx+win1024)@rc-6bd2e414ba68",
}
GPU = "NVIDIA_H100_80GB_HBM3"


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _by_item(cache: dict, arm: str, field: str) -> dict[str, float]:
    out = {}
    for rec in cache.values():
        comp, val = rec.get("components", rec.get("comp", {})), rec.get("value", rec)
        if comp.get("arm") == arm and field in val:
            out[comp["exact_id"]] = val[field]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(os.environ.get("KVT_ROOT", "~/kvt")).expanduser()
    tcache = _load(root / "cache/transfer/q25-7B-to-q25-72B/quality_d50q10_abcd.json")
    lcache = _load(root / f"cache/latency/{GPU}/q25-7B-to-q25-72B/quality_d50q10_abcd.json")

    report: dict = {"benchmark": "quality_d50q10_abcd", "baseline": BASE}

    # Paired whole-document bootstrap deltas vs baseline.
    base = _by_item(tcache, BASE, "correct")
    rng = np.random.default_rng(0)
    deltas = {}
    for tag, arm in ARMS.items():
        cur = _by_item(tcache, arm, "correct")
        ids = sorted(set(base) & set(cur))
        if not ids:
            continue
        docs: dict[str, list[float]] = {}
        for i in ids:
            docs.setdefault(i.split(":")[3].split("_")[0], []).append(float(cur[i]) - float(base[i]))
        groups = [np.mean(v) for v in docs.values()]
        n_docs = len(groups)
        boots = [np.mean(rng.choice(groups, n_docs, replace=True)) for _ in range(2000)]
        deltas[tag] = {"n": len(ids), "docs": n_docs,
                       "paired_delta": float(np.mean([cur[i] - base[i] for i in ids])),
                       "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    report["paired_deltas_vs_ctx_baseline"] = deltas

    # Per-item TTFT: median added ms vs the baseline arm (paired by exact_id).
    lat_base = _by_item(lcache, BASE, "ttft_ms")
    lats = {}
    for tag, arm in list(ARMS.items()) + [("m0", BASE)]:
        cur = _by_item(lcache, arm, "ttft_ms")
        if not cur:
            continue
        entry = {"n": len(cur), "median_ttft_ms": float(np.median(list(cur.values())))}
        ids = sorted(set(lat_base) & set(cur))
        if ids and arm != BASE:
            entry["median_added_ms_vs_m0"] = float(np.median([cur[i] - lat_base[i] for i in ids]))
            entry["paired_n"] = len(ids)
        lats[tag] = entry
    report["latency_ttft"] = lats

    # Per-document context lengths + effective windows under each arm's clamp.
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.registry import load_tokenizer  # tokenizer only, no model

    spec = get_specs(["quality_d50q10"])[0]
    rows = load_benchmark_rows(spec, examples=150)
    tok = load_tokenizer("q25-72B")
    ls = sorted({r.context: len(tok.encode(r.context, add_special_tokens=False)) for r in rows}.items())
    lengths = [n for _, n in ls]
    report["doc_context_tokens"] = {"docs": len(lengths), "min": min(lengths),
                                    "median": float(np.median(lengths)), "max": max(lengths),
                                    "all": lengths}
    eff = {}
    for tag, m, f in [("m1024", 1024, 0), ("m2048", 2048, 0), ("m4096", 4096, 0),
                      ("f0.5", 0, 0.5), ("f1.0", 0, 1.0)]:
        ws = [min(int(n * f) if f else m, n - 1) for n in lengths]
        eff[tag] = {"min": min(ws), "median": float(np.median(ws)), "max": max(ws),
                    "docs_clamped_to_L_minus_1": int(sum(w == n - 1 for w, n in zip(ws, lengths)))}
    report["effective_windows"] = eff

    Path(a.out).expanduser().write_text(json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps(report["paired_deltas_vs_ctx_baseline"], indent=1))
    print(json.dumps(report["latency_ttft"], indent=1))
    print(json.dumps({k: v for k, v in report.items() if k in ("doc_context_tokens", "effective_windows")},
                     indent=1, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
