"""Paired dominance statistics: transfer arm vs a (smaller) native model on the SAME rows.

The round-3 dominance claim is "transfer arm X strictly dominates native model N":
quality strictly higher (per-document paired bootstrap CI of (X − N) > 0, and
P(X > N) from the same bootstrap) AND measured TTFT strictly lower (timing is
handled elsewhere; this tool is the quality half).

Reads kvt result-cache JSONs directly (no models, no GPU):
  <root>/transfer/<prefill>-to-<decode>/<bench>_abcd.json   (arm = exact label)
  <root>/native/<model>/<bench>_abcd.json                   (arm = "native")
Multiple --root flags are unioned (first root wins on duplicate exact_ids).

Clustering: the bootstrap resamples whole DOCUMENTS (the independent unit for
long-context QA). exact_id -> document comes from a clusters JSON produced by
`--dump-clusters` (run on a machine with the HF datasets; CPU only):
  python tools/dominance_stats.py --dump-clusters quality_d50q10 contractnli_d50q10 \
      bamboo_paperqa_16k longhealth_test --out clusters.json
IDs are shared across arms by construction (seed 0, deterministic selection) but
pairing is ALWAYS on the exact_id intersection — never assumed.

Example (n=150 verdicts from existing caches):
  python tools/dominance_stats.py --root /tmp/nipun --root /tmp/deepseek \
    --clusters clusters.json --out dominance.json \
    --pair "7B nu4+sink1+anc1k::q25-7B-to-q25-72B::A->B(ctx+sink1+win1024)@rc-6bd2e414ba68::q25-14B" \
    --benches quality_d50q10 contractnli_d50q10

Self-test (no data needed): python tools/dominance_stats.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 10_000
SEED = 0


# ---------------- row loading ----------------

def _load_cache_rows(path: Path, arm: str, bench_key: str, digest: str | None = None) -> dict[str, float]:
    """exact_id -> correct (0/1) for one cache file + exact arm label (+ mapper digest prefix)."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    out: dict[str, float] = {}
    for row in data.values():
        c = row.get("components", {})
        v = row.get("value", {})
        if c.get("arm") != arm or c.get("benchmark") != bench_key:
            continue
        if digest and not str(c.get("mapper_digest", "")).startswith(digest):
            continue
        if v.get("correct") is None:
            continue
        if c["exact_id"] in out:
            raise SystemExit(f"DUPLICATE exact_id {c['exact_id']} for arm {arm!r} in {path} "
                             f"(multiple mapper digests under one run-config label? pass ARM#digest)")
        out[c["exact_id"]] = float(bool(v["correct"]))
    return out


def load_rows(roots: list[Path], rel: str, bench: str, arm: str) -> dict[str, float]:
    """Union across roots (first root wins), letters cache file `<bench>_abcd.json`.
    `arm` may carry a `#<digest-prefix>` suffix to disambiguate multiple mappers that
    were (wrongly) registered under one run-config label."""
    digest = None
    if "#" in arm:
        arm, digest = arm.split("#", 1)
    bench_key = f"{bench}_abcd"
    out: dict[str, float] = {}
    for root in roots:
        rows = _load_cache_rows(root / rel / f"{bench_key}.json", arm, bench_key, digest)
        for k, v in rows.items():
            out.setdefault(k, v)
    return out


# ---------------- clustering ----------------

def fallback_cluster(exact_id: str) -> str:
    """Best-effort doc id straight from the exact_id, used only when no clusters JSON
    covers the row. QuALITY: example_id = <article>_<key>_<q>; longhealth:
    patient_<n>-q<k>; bamboo paperqa: content hash spans the doc+question (no doc id
    -> each row its own cluster, which only WIDENS the CI: conservative)."""
    parts = exact_id.split(":")
    ex = parts[3] if len(parts) >= 5 else exact_id
    if "_" in ex and ex.split("_")[0].isdigit():  # QuALITY article id
        return f"qa-{ex.split('_')[0]}"
    if ex.startswith("patient_"):  # longhealth patient
        return ex.split("-q")[0]
    return exact_id  # own cluster (conservative)


def dump_clusters(benches: list[str], out: Path) -> None:
    """exact_id -> sha1(document) for the letters variants, examples=500 (superset of
    any n<=500 eval). Needs the HF datasets; run on a node, CPU only."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import hashlib

    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options

    mapping: dict[str, str] = {}
    for name in benches:
        spec = with_letter_options(get_specs([name])[0])
        rows = load_benchmark_rows(spec, examples=500)
        for r in rows:
            mapping[r.exact_id] = hashlib.sha1((r.context or r.prompt).encode()).hexdigest()[:12]
        print(f"{name}: {len(rows)} rows, {len(set(hashlib.sha1((r.context or r.prompt).encode()).hexdigest()[:12] for r in rows))} docs")
    out.write_text(json.dumps(mapping))
    print(f"wrote {out} ({len(mapping)} ids)")


# ---------------- statistics ----------------

def paired_dominance(xa: dict[str, float], xb: dict[str, float], clusters: dict[str, str],
                     n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Per-document paired bootstrap of mean(xa − xb) over the exact_id intersection.

    Returns delta, 95% CI, P(delta > 0) (fraction of bootstrap replicates > 0, ties
    split), n rows, n docs, and both arm accuracies on the common rows."""
    common = sorted(k for k in xa if k in xb)
    if not common:
        return {"n": 0}
    groups: dict[str, list[float]] = {}
    for k in common:
        groups.setdefault(clusters.get(k) or fallback_cluster(k), []).append(xa[k] - xb[k])
    keys = list(groups)
    sums = np.array([sum(groups[g]) for g in keys], dtype=float)
    cnts = np.array([len(groups[g]) for g in keys], dtype=float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(keys), (n_boot, len(keys)))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    return {
        "delta": float(sums.sum() / cnts.sum()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "p_gt": float(((boots > 0).sum() + 0.5 * (boots == 0).sum()) / n_boot),
        "n": len(common), "n_docs": len(keys),
        "acc_a": float(np.mean([xa[k] for k in common])),
        "acc_b": float(np.mean([xb[k] for k in common])),
    }


def pooled_dominance(per_bench: list[tuple[dict[str, float], dict[str, float]]],
                     clusters: dict[str, str], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Row-weighted pooled delta; bootstrap resamples documents WITHIN each benchmark
    (stratified), so no benchmark's docs substitute for another's."""
    strata = []
    for xa, xb in per_bench:
        groups: dict[str, tuple[float, int]] = {}
        for k in xa:
            if k in xb:
                g = clusters.get(k) or fallback_cluster(k)
                s, n = groups.get(g, (0.0, 0))
                groups[g] = (s + xa[k] - xb[k], n + 1)
        if groups:
            strata.append(np.array(list(groups.values()), dtype=float))
    if not strata:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    num = np.zeros(n_boot); den = np.zeros(n_boot)
    for st in strata:
        pick = rng.integers(0, len(st), (n_boot, len(st)))
        num += st[pick, 0].sum(1); den += st[pick, 1].sum(1)
    boots = num / den
    tot_s = sum(st[:, 0].sum() for st in strata); tot_n = sum(st[:, 1].sum() for st in strata)
    return {
        "delta": float(tot_s / tot_n),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "p_gt": float(((boots > 0).sum() + 0.5 * (boots == 0).sum()) / n_boot),
        "n": int(tot_n), "n_docs": int(sum(len(st) for st in strata)),
        "n_benches": len(strata),
    }


# ---------------- self-test ----------------

def self_test() -> None:
    rng = np.random.default_rng(42)
    # 50 docs x 10 questions; transfer is +0.08 better, errors correlated within doc.
    clusters = {}
    xa, xb = {}, {}
    for d in range(50):
        doc_bias = rng.normal(0, 0.15)
        for q in range(10):
            eid = f"ds:test:{d*10+q}:{d}_{q}:hash{d}_{q}"
            clusters[eid] = f"doc{d}"
            pa = np.clip(0.70 + 0.08 + doc_bias, 0, 1)
            pb = np.clip(0.70 + doc_bias, 0, 1)
            xa[eid] = float(rng.random() < pa)
            xb[eid] = float(rng.random() < pb)
    r = paired_dominance(xa, xb, clusters, n_boot=5000)
    assert r["n"] == 500 and r["n_docs"] == 50, r
    assert abs(r["delta"] - (r["acc_a"] - r["acc_b"])) < 1e-12, "delta must equal paired acc diff"
    assert r["ci95"][0] < r["delta"] < r["ci95"][1], r
    # clustered CI must be at least as wide as the unclustered one (correlated docs)
    r_flat = paired_dominance(xa, xb, {k: k for k in xa}, n_boot=5000)
    assert (r["ci95"][1] - r["ci95"][0]) >= 0.8 * (r_flat["ci95"][1] - r_flat["ci95"][0]), (r, r_flat)
    # known positive effect: P(delta>0) should be high
    assert r["p_gt"] > 0.9, r
    # zero-effect sanity: p_gt near .5, CI straddles 0
    xc = {k: float(rng.random() < 0.7) for k in xa}
    xd = {k: float(rng.random() < 0.7) for k in xa}
    r0 = paired_dominance(xc, xd, clusters, n_boot=5000)
    assert r0["ci95"][0] < 0 < r0["ci95"][1], r0
    # pairing is on intersection only
    xa2 = dict(list(xa.items())[:300])
    r2 = paired_dominance(xa2, xb, clusters, n_boot=1000)
    assert r2["n"] == 300, r2
    # pooled = single-bench when one stratum; delta identical
    rp = pooled_dominance([(xa, xb)], clusters, n_boot=5000)
    assert abs(rp["delta"] - r["delta"]) < 1e-12, (rp, r)
    # pooled across 2 benches is row-weighted
    rp2 = pooled_dominance([(xa, xb), (xc, xd)], clusters, n_boot=5000)
    assert rp2["n"] == 1000 and rp2["n_benches"] == 2
    # fallback clustering: QuALITY article grouping from exact_id
    assert fallback_cluster("tasksource/QuALITY:validation:365:63150_2I9H6MLD_5:abc") == "qa-63150"
    assert fallback_cluster("HaimingW/ptb-longhealth:test:89:patient_11-q09:abc") == "patient_11"
    print("self-test OK:",
          f"delta={r['delta']:+.3f} ci=[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] p_gt={r['p_gt']:.3f}",
          f"(flat ci width {r_flat['ci95'][1]-r_flat['ci95'][0]:.3f} vs clustered {r['ci95'][1]-r['ci95'][0]:.3f})")


# ---------------- CLI ----------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", default=[], help="kvt cache root (repeatable)")
    ap.add_argument("--clusters", help="exact_id -> doc JSON from --dump-clusters")
    ap.add_argument("--pair", action="append", default=[],
                    help="LABEL::TRANSFER_REL::ARM::NATIVE_MODEL (:: separated). TRANSFER_REL may "
                         "also be 'native/<model>' to compare two natives (ARM then ignored -> 'native').")
    ap.add_argument("--benches", nargs="+", default=["quality_d50q10", "contractnli_d50q10"])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", help="write results JSON here")
    ap.add_argument("--dump-clusters", nargs="+", help="dump exact_id->doc for these benchmarks and exit")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if args.dump_clusters:
        dump_clusters(args.dump_clusters, Path(args.out or "clusters.json"))
        return

    roots = [Path(r) for r in args.root]
    clusters: dict[str, str] = {}
    if args.clusters:
        clusters = json.loads(Path(args.clusters).read_text())
    results: dict = {"n_boot": args.n_boot, "seed": SEED, "roots": [str(r) for r in roots],
                     "clusters_file": args.clusters, "pairs": {}}
    for spec in args.pair:
        label, rel, arm, native = spec.split("::")
        if rel.startswith("native/"):
            arm = "native"
        per_bench_rows = []
        per_bench_out = {}
        for bench in args.benches:
            xa = load_rows(roots, rel, bench, arm)
            xb = load_rows(roots, f"native/{native}", bench, "native")
            r = paired_dominance(xa, xb, clusters, n_boot=args.n_boot)
            if r.get("n"):
                uncovered = sum(1 for k in xa if k in xb and k not in clusters)
                r["rows_without_cluster_map"] = uncovered
                per_bench_rows.append((xa, xb))
            per_bench_out[bench] = r
        pooled = pooled_dominance(per_bench_rows, clusters, n_boot=args.n_boot) if per_bench_rows else {"n": 0}
        results["pairs"][label] = {"transfer": rel, "arm": arm, "native": native,
                                   "per_bench": per_bench_out, "pooled": pooled}
        # human table
        print(f"\n== {label}  (vs native {native}) ==")
        for bench, r in per_bench_out.items():
            if not r.get("n"):
                print(f"  {bench:28s}  NO PAIRED ROWS")
                continue
            print(f"  {bench:28s} n={r['n']:4d} docs={r['n_docs']:3d}  arm={r['acc_a']:.3f} native={r['acc_b']:.3f} "
                  f"delta={r['delta']:+.3f} ci=[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] P(>)={r['p_gt']:.3f}"
                  + (f"  [unmapped rows: {r['rows_without_cluster_map']}]" if r.get("rows_without_cluster_map") else ""))
        if pooled.get("n"):
            print(f"  {'POOLED':28s} n={pooled['n']:4d} docs={pooled['n_docs']:3d}  "
                  f"delta={pooled['delta']:+.3f} ci=[{pooled['ci95'][0]:+.3f},{pooled['ci95'][1]:+.3f}] "
                  f"P(>)={pooled['p_gt']:.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
