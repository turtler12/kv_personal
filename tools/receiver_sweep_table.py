#!/usr/bin/env python3
"""1017 receiver-size study: per bench, the natives 1.7B / 4B / 8B / 14B / 32B and (Phase 3) one generic 1.7B -> M map
per receiver M, with paired, cluster-resampled 95% CIs on ONE common item list per bench.

Per-item results are read exactly as tools/plot_1013_p1.py reads them (``arm_items``: thinking off = native / transfer
cache rows, letters + ctx split; thinking on = first pass + out-of-budget retry, kvt.reason.merge_retry; generation =
the bench's scorer, DevEval under $KVT_DEVEVAL_SCORER_VERSION, QMSum judge recall). Clusters: long QA = documents
(kvt.analysis.doc_clusters), thinking on / generation = reason_ci.item_cluster (ZebraLogic puzzles, DevEval repos,
QMSum meetings). Bootstrap = reason_ci.ClusterBoot (10,000 resamples, seed 0; every statistic of a bench uses the same
resamples). Items: thinking off = the intersection of every included arm's rows; ZebraLogic = the first 200 items of
the canonical order; generation = every eval item. An arm that lacks any common item is listed as pending, not used.

Headline per receiver M (Phase 3): gap recovered = (map − 1.7B) / (M − 1.7B) (ratio of paired sums on the same
resamples; shown only when M − 1.7B's CI excludes 0), map − 1.7B and map − M.

    python tools/receiver_sweep_table.py --models 1.7B 4B 8B 14B 32B \\
        [--map 4B=rc-xxxx --map 8B=rc-8660e1807241 ...] [--benches ...] [--json out.json] [--md out.md]

``--map M=CFG`` / ``--map SRC>M=CFG`` (another source, e.g. ``4B>32B=rc-...``: gap recovered is then relative to the
SRC native, (map − SRC) / (M − SRC), and the map is also compared with the 1.7B-source map of the same receiver) (CFG = rc-<hash>: evaluate-benchmark rows for thinking off, the kvt.reason arm A->B@CFG for thinking on /
generation; ``M=OFFCFG|ONCFG`` when the two differ, e.g. a file: map). Thinking-off BOS-variant rows
(``kvt evaluate-benchmark --bos``, Mistral 3 pair): ``--benches off/quality_d50q10_bos off/hellaswag_bos ...`` (cache
names ``<bench>_abcd_bos`` / ``<bench>_bos``; items and document clusters of the base bench).

First-n evals (1018): ``--examples N`` scores every thinking-on bench on the first N items of its canonical order (the
common prefix of all arms; an arm lacking any of them is pending), ``--bench-n BENCH=N`` the same per bench (thinking
on or generation, e.g. ``--bench-n math500=200``; overrides --examples). Default: unchanged (every eval item; ZebraLogic /
zebralogic_cot the first 200). ``--wide``: one markdown row per eval with, per map, map − SRC, map − RECV, RECV − SRC
and gap recovered as columns (the JSON is the same).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CORE = (("off", "quality_d50q10"), ("off", "longbench2_28k"), ("on", "zebralogic"), ("gen", "deveval"),
        ("gen", "qmsum"))
REST = (("off", "hellaswag"), ("off", "piqa"), ("off", "arc_challenge"), ("off", "contractnli_d50q10"),
        ("off", "bamboo_paperqa_16k"), ("off", "longhealth_test"), ("on", "quality_d50q10_think"),
        ("on", "contractnli_d50q10_think"), ("on", "bamboo_paperqa_16k_think"), ("on", "longhealth_test_think"),
        ("on", "longbench2_28k_think"), ("gen", "math500"), ("gen", "bcb"))
SOURCE = "1.7B"
NOBODY = "none"  # pseudo decode model of the native pseudo pairs (a == b would label the native "B")


def _src_recv(key: str) -> tuple[str, str]:
    """map key "M" (source = SOURCE) or "SRC>M" (e.g. 4B>32B: a 4B-source map into 32B)."""
    return tuple(key.split(">", 1)) if ">" in key else (SOURCE, key)  # type: ignore[return-value]


def _parse_maps(vals: list[str]) -> dict[str, tuple[str, str]]:
    out = {}
    for v in vals:
        m, _, cfg = v.partition("=")
        off, _, on = cfg.partition("|")
        out[m] = (off, on or off)
    return out


def bench_items(regime: str, bench: str, n: int | None = None) -> tuple[list[str] | None, dict[str, str]]:
    """(canonical item order or None = from the rows, cluster per item id); ``n``: thinking on / generation, the first
    n items only."""
    import reason_ci as RC

    if regime == "off":
        from kvt.analysis import base_bench, doc_clusters

        if base_bench(bench) in ("hellaswag", "piqa", "arc_challenge"):  # (<bench>_bos: same items as <bench>)
            return None, {}
        cl = doc_clusters([bench])
        return list(cl), cl
    bm = RC.load_bench(bench)
    items = bm.load()
    items = items[: RC.FULL_N.get(bench, len(items))]
    if n:
        items = items[:n]
    return [it.id for it in items], {it.id: RC.item_cluster(bench, it) for it in items}


def collect(regime: str, bench: str, models: list[str], maps: dict[str, tuple[str, str]],
            ids: list[str] | None = None) -> dict:
    """Per-item results of every arm; ``ids`` (generation): score only these items (unscored rows elsewhere ignored)."""
    from plot_1013_p1 import arm_items

    arms: dict[str, dict] = {}
    notes: dict[str, str] = {}
    for m in models:
        r = arm_items(bench, regime, f"{m}-to-{NOBODY}", "A", ids=ids)  # natives are model-keyed: arm A of a pseudo pair
        if r.get("error") or not r["vals"]:
            notes[m] = r.get("error") or "no rows"
        else:
            arms[m] = r["vals"]
            if r.get("oob_ids"):
                notes[m] = f"{len(r['oob_ids'])} out-of-budget first passes without a retry row"
    for m, (off, on) in maps.items():
        lab = f"map:{m}"
        src, recv = _src_recv(m)
        cfg = off if regime == "off" else on
        r = arm_items(bench, regime, f"{src}-to-{recv}", "A->B@" + cfg, cfg=off, ids=ids)
        if r.get("error") or not r["vals"]:
            notes[lab] = r.get("error") or "no rows"
        else:
            arms[lab] = r["vals"]
    return {"arms": arms, "notes": notes}


def analyze(regime: str, bench: str, models: list[str], maps: dict[str, tuple[str, str]], n: int | None = None
            ) -> dict:
    import reason_ci as RC

    order, cl = bench_items(regime, bench, n if regime != "off" else None)
    got = collect(regime, bench, models, maps, ids=list(order) if regime == "gen" and n else None)
    arms, notes = got["arms"], got["notes"]
    if order is None:
        order = sorted(set().union(*[set(v) for v in arms.values()])) if arms else []
    # the common item list: required = every eval item for on / gen; for off the natives' intersection
    if regime == "off":
        nat = [arms[m] for m in models if m in arms]
        ref = set.intersection(*[set(v) for v in nat]) if nat else set()
        ids = [i for i in order if i in ref]
    else:
        ids = list(order)
    inc = {k: v for k, v in arms.items() if ids and all(i in v for i in ids)}
    for k, v in arms.items():
        if k not in inc:
            notes[k] = f"pending ({sum(1 for i in ids if i in v)}/{len(ids)} items)" + (
                f"; {notes[k]}" if k in notes else "")
    out = {"regime": regime, "bench": bench, "n": len(ids), "notes": notes, "acc": {}, "diff": {}, "gap": {}}
    if not ids or not inc:
        return out
    clusters = [cl.get(i, i) for i in ids]
    boot = RC.ClusterBoot(clusters)
    out["clusters"] = boot.G
    vec = {k: np.array([float(v[i]) for i in ids]) for k, v in inc.items()}
    for k in vec:
        out["acc"][k] = boot.mean(vec[k]).to_dict()
    present = [m for m in models if m in vec]
    for x, y in zip(present[1:], present[:-1]):  # adjacent sizes
        out["diff"][f"{x} − {y}"] = boot.mean(vec[x] - vec[y]).to_dict()
    for m in present:
        if m != SOURCE and SOURCE in vec:
            out["diff"][f"{m} − {SOURCE}"] = boot.mean(vec[m] - vec[SOURCE]).to_dict()
    if "32B" in vec and "8B" in vec:
        out["diff"]["32B − 8B"] = boot.mean(vec["32B"] - vec["8B"]).to_dict()
    for m in maps:
        lab = f"map:{m}"
        if lab not in vec:
            continue
        src, recv = _src_recv(m)
        if SOURCE in vec:
            out["diff"][f"{lab} − {SOURCE}"] = boot.mean(vec[lab] - vec[SOURCE]).to_dict()
        if src != SOURCE and src in vec:
            out["diff"][f"{lab} − {src}"] = boot.mean(vec[lab] - vec[src]).to_dict()
        for other in maps:  # same receiver, other source: map vs map
            if other != m and _src_recv(other)[1] == recv and _src_recv(other)[0] < src and f"map:{other}" in vec:
                out["diff"][f"{lab} − map:{other}"] = boot.mean(vec[lab] - vec[f"map:{other}"]).to_dict()
        if recv in vec and src in vec:
            out["diff"][f"{lab} − {recv}"] = boot.mean(vec[lab] - vec[recv]).to_dict()
            gap = boot.mean(vec[recv] - vec[src])
            if gap.sig and gap.est > 0:  # gap recovered relative to the map's OWN source native
                out["gap"][m] = boot.ratio(vec[lab] - vec[src], vec[recv] - vec[src]).to_dict()
            else:
                out["gap"][m] = {"note": f"{recv} − {src} not significant ({gap.fmt()}): gap recovered undefined"}
    return out


def _f(d: dict | None, signed: bool = True) -> str:
    if not d or "est" not in d:
        return "—"
    import reason_ci as RC

    return RC.Stat(d["est"], d["lo"], d["hi"]).fmt(signed=signed)


def render(res: list[dict], models: list[str], maps: dict) -> str:
    lines = ["| eval | n (clusters) | " + " | ".join([*models, *(f"map→{m}" for m in maps)]) + " |",
             "|---|---|" + "---|" * (len(models) + len(maps))]
    for r in res:
        cells = [_f(r["acc"].get(m), signed=False) if m in r["acc"] else
                 ("pending" if m in r["notes"] else "—") for m in models]
        cells += [_f(r["acc"].get(f"map:{m}"), signed=False) if f"map:{m}" in r["acc"] else "pending" for m in maps]
        lines.append(f"| {r['bench']} ({r['regime']}) | {r['n']} ({r.get('clusters', 0)}) | " + " | ".join(cells) + " |")
    lines += ["", "Paired differences (same items, same cluster resamples; * = 95% CI excludes 0):", ""]
    for r in res:
        if r["diff"]:
            lines.append(f"- **{r['bench']} ({r['regime']})**: " + "; ".join(f"{k} {_f(v)}" for k, v in r["diff"].items()))
        for m, g in r["gap"].items():
            lines.append(f"  - gap recovered {_src_recv(m)[0]}→{_src_recv(m)[1]} (vs the {_src_recv(m)[0]} native): " + (g["note"] if "note" in g else _f(g, signed=False)))
        if r["notes"]:
            if not r["diff"]:
                lines.append(f"- **{r['bench']} ({r['regime']})**: no paired differences")
            lines.append("  - notes: " + "; ".join(f"{k}: {v}" for k, v in r["notes"].items()))
    return "\n".join(lines)


def render_wide(res: list[dict], models: list[str], maps: dict) -> str:
    """One row per eval: accuracy [CI] per arm, then per map: map − SRC, map − RECV, RECV − SRC (paired; * = CI excludes
    0) and gap recovered (map − SRC) / (RECV − SRC), n (clusters)."""
    head = ["eval", "n (clusters)", *models, *(f"map→{m}" for m in maps)]
    for m in maps:
        src, recv = _src_recv(m)
        head += [f"map→{recv} − {src}", f"map→{recv} − {recv}", f"{recv} − {src}", f"gap recovered ({src}→{recv})"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in res:
        cells = [f"{r['bench']} ({r['regime']})", f"{r['n']} ({r.get('clusters', 0)})"]
        cells += [_f(r["acc"].get(k), signed=False) if k in r["acc"] else ("pending" if k in r["notes"] else "—")
                  for k in [*models, *(f"map:{m}" for m in maps)]]
        for m in maps:
            src, recv = _src_recv(m)
            g = r["gap"].get(m)
            d_rs = r["diff"].get(f"{recv} − {src}")
            cells += [_f(r["diff"].get(f"map:{m} − {src}")), _f(r["diff"].get(f"map:{m} − {recv}")), _f(d_rs),
                      ("n.s. gap" if g and "note" in g else _f(g, signed=False))]
        lines.append("| " + " | ".join(cells) + " |")
    pend = [f"- {r['bench']} ({r['regime']}): " + "; ".join(f"{k}: {v}" for k, v in r["notes"].items())
            for r in res if r["notes"]]
    return "\n".join(lines + ([""] + ["Notes (pending arms / readers):"] + pend if pend else []))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["1.7B", "4B", "8B", "14B", "32B"])
    ap.add_argument("--source", default="1.7B", help="the source model (1018: ernie-0.3B, ministral-3B)")
    ap.add_argument("--map", action="append", default=[], help="M=CFG or M=OFFCFG|ONCFG")
    ap.add_argument("--benches", nargs="*", default=None, help="regime/bench (default: the 5 core benches)")
    ap.add_argument("--rest", action="store_true", help="the remaining plot evals instead of the core 5")
    ap.add_argument("--examples", type=int, default=None, help="thinking on: the first N items of every bench")
    ap.add_argument("--bench-n", action="append", default=[], help="BENCH=N: first N items (on / gen; repeat)")
    ap.add_argument("--wide", action="store_true", help="markdown: paired differences + gap recovered as columns")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    global SOURCE
    SOURCE = a.source
    maps = _parse_maps(a.map)
    todo = [tuple(b.split("/", 1)) for b in a.benches] if a.benches else list(REST if a.rest else CORE)
    res = []
    bench_n = {k: int(v) for k, v in (x.split("=", 1) for x in a.bench_n)}
    for regime, bench in todo:
        r = analyze(regime, bench, a.models, maps,
                    bench_n.get(bench, a.examples if regime == "on" else None) if regime != "off" else None)
        res.append(r)
        print(f"[table] {bench} ({regime}): n {r['n']}; " + ", ".join(f"{k} {_f(v, False)}" for k, v in r["acc"].items())
              + (f"; notes {r['notes']}" if r["notes"] else ""), flush=True)
    md = render_wide(res, a.models, maps) if a.wide else render(res, a.models, maps)
    print(md)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    if a.md:
        Path(a.md).write_text(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
