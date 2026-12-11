"""Shared analysis primitives: read cached eval rows and compute paired, cluster-bootstrapped differences.

Moved out of tools/bench_plot.py and tools/sweep1006.py (which re-export these names), so every analysis tool uses
ONE implementation of: which cache rows belong to a config (the CURRENTLY SELECTED mapper digest + arm label),
per-question correctness / log p, paired deltas with 95% bootstrap CIs resampling whole clusters (needle: haystack
variations; long QA: documents), stratified pooling across benchmarks, and Holm correction.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from kvt import cache as C
from kvt import store
from kvt.calibration import CALIBRATIONS
from kvt.legacy_ids import parse as _legacy_parse
from kvt.registry import resolve

DTYPE = "bfloat16"
B = 4000
RNG = np.random.default_rng(0)
def parse(cfg: str) -> dict:
    """{'method', 'calib', ...} of a config name: a typed run config "rc-<run_hash>" (kvt/runconfig.py registry) or
    a legacy campaign id (kvt/legacy_ids.py)."""
    if cfg.startswith("rc-"):
        from kvt.runconfig import load_registered

        return {"method": load_registered(cfg).method, "calib": cfg}
    return _legacy_parse(cfg)


def correct(path: Path, want: dict) -> dict:
    """exact_id -> 0/1 for rows whose components match every key in `want` (needle_plot pattern)."""
    rows = json.loads(path.read_text()).values() if path.exists() else []
    out = {}
    for r in rows:
        if all(r["components"].get(k) == v for k, v in want.items()):
            v = r["value"].get("correct")
            if v is not None:
                out[r["components"]["exact_id"]] = float(v)
    return out


def ci(vals: np.ndarray) -> tuple[float, float]:
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    boots = vals[RNG.integers(0, len(vals), (B, len(vals)))].mean(1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def sel_digest(prefill: str, decode: str, method: str, calib: str) -> str | None:
    spec = CALIBRATIONS[calib]
    path = store.selection_path(prefill, decode, lam=0.01, stride=spec.capture_stride,
                                standardize=False, calib_key=spec.key(), method=method)
    return json.loads(path.read_text()).get("selected_digest") if path.exists() else None


def arm_label(base: str, calib: str) -> str:
    return base if calib == "fineweb-1k" else f"{base}@{calib}"


def native_vals(model: str, bench_key: str, split: bool) -> np.ndarray:
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": "native", "model_id": resolve(model).model_id}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    return np.array(list(correct(C.native_cache(model, bench_key).path, want).values()))


def transfer_vals(prefill, decode, method, calib, bench_key, base_arm, split) -> np.ndarray:
    digest = sel_digest(prefill, decode, method, calib)
    if digest is None:
        return np.array([])
    want = {"benchmark": bench_key, "dtype": DTYPE, "arm": arm_label(base_arm, calib),
            "mapper_digest": digest}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    return np.array(list(correct(C.transfer_cache(prefill, decode, bench_key).path, want).values()))


def _rowvals(path: Path, want: dict) -> dict:
    """exact_id -> (correct 0/1, log p(correct digit | renormalised over the options) or nan)."""
    import json
    import math

    rows = json.loads(path.read_text()).values() if path.exists() else []
    out = {}
    for r in rows:
        if not all(r["components"].get(k) == v for k, v in want.items()):
            continue
        val = r["value"]
        if val.get("correct") is None:
            continue
        lp = float("nan")
        nll, lab = val.get("choice_nll"), val.get("label")
        if nll is not None and lab is not None:
            neg = [-float(x) for x in nll]
            mx = max(neg)
            lp = neg[lab] - (mx + math.log(sum(math.exp(x - mx) for x in neg)))
        out[r["components"]["exact_id"]] = (float(val["correct"]), lp)
    return out


def _want(bench_key: str, split: bool, **extra) -> dict:
    w = {"benchmark": bench_key, "dtype": "bfloat16", **extra}
    if split:
        w["prefill"] = "amortized-ctx-v1"
    return w


def rows_transfer(cfg: str, a: str, b: str, bench: str) -> dict:
    from bench_plot import arm_label
    from kvt import cache as C

    c = parse(cfg)
    digest = sel_digest(a, b, c["method"], c["calib"])
    if digest is None:
        return {}
    return _rowvals(C.transfer_cache(a, b, bench).path,
                    _want(bench, True, arm=arm_label("A->B(ctx)", c["calib"]), mapper_digest=digest))


def rows_native(model: str, bench: str) -> dict:
    from kvt import cache as C
    from kvt.registry import resolve

    return _rowvals(C.native_cache(model, bench).path,
                    _want(bench, True, arm="native", model_id=resolve(model).model_id))


def _cluster(eid: str) -> str:
    """Bootstrap cluster of a row: needle -> its variation (one haystack shared across lengths).
    exact_id looks like 'kvt/needle-v2s:test:26:needle-v2-32768-26:<hash>'."""
    m = re.search(r"needle-v\d+-\d+-(\d+)", str(eid))
    return f"v{m.group(1)}" if m else str(eid)


def paired_delta(xa: dict, xb: dict, idx: int, n_boot: int = 4000, cluster_of: dict | None = None
                 ) -> tuple[float, float, float, int]:
    """Mean(xa - xb) over common rows (idx 0 = accuracy, 1 = log p) with a 95% bootstrap CI that
    resamples whole clusters (needle: variations, i.e. haystacks shared across lengths; long QA:
    documents via `cluster_of`, exact_id -> document hash)."""
    common = [k for k in xa if k in xb and xa[k][idx] == xa[k][idx] and xb[k][idx] == xb[k][idx]]
    if not common:
        return float("nan"), float("nan"), float("nan"), 0
    groups: dict[str, list[float]] = {}
    for k in common:
        eid = k[1] if isinstance(k, tuple) else k
        key = cluster_of.get(eid, _cluster(eid)) if cluster_of else _cluster(eid)
        groups.setdefault(key, []).append(xa[k][idx] - xb[k][idx])
    keys = list(groups)
    sums = np.array([sum(groups[g]) for g in keys]); cnts = np.array([len(groups[g]) for g in keys])
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(keys), (n_boot, len(keys)))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(common)


def _pool(per: list[dict]) -> dict:
    out = {}
    for d in per:
        out.update(d)
    return out


_DOC_CLUSTERS: dict = {}
BOS_SUFFIX = "_bos"  # `kvt evaluate-benchmark --bos` rows (kvt.benchmarks.spec.with_bos): <bench>[_abcd]_bos


def base_bench(bench: str) -> str:
    """The benchmark a BOS-variant name was derived from (``quality_d50q10_bos`` -> ``quality_d50q10``; same rows,
    exact ids and documents), else ``bench``."""
    return bench[: -len(BOS_SUFFIX)] if bench.endswith(BOS_SUFFIX) else bench


def doc_clusters(benches: list[str]) -> dict:
    """exact_id -> hash of the row's context (its document), for the long-context benchmarks
    (letters format, 500 examples, exactly as evaluated). A ``_bos`` name clusters as its base benchmark."""
    import hashlib

    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options

    out = {}
    for name in map(base_bench, benches):
        if name not in _DOC_CLUSTERS:
            spec = with_letter_options(get_specs([name])[0])
            _DOC_CLUSTERS[name] = {r.exact_id: hashlib.sha1((r.context or r.prompt).encode()).hexdigest()[:12]
                                   for r in load_benchmark_rows(spec, examples=500)}
        out.update(_DOC_CLUSTERS[name])
    return out


def qa_rows(who: str, a: str, b: str, bench: str, split: bool) -> dict:
    """QA rows (exact_id -> (correct, log p)) for a transfer cfg or for 'A'/'B' natives.

    `<cfg>@evalmatched-longhealth` (no fold) = the 2-fold patient-split union: the f1 mapper's rows on f1's
    held-out patients plus the f2 mapper's rows on f2's held-out patients (never a mapper's own patients).
    `<bench>_bos` = the BOS-variant rows (`evaluate-benchmark --bos`): cache name `<bench>_abcd_bos` (split, letters)
    or `<bench>_bos` (short QA, option text)."""
    if "@evalmatched-longhealth" in who and "@evalmatched-longhealth_f" not in who:
        from kvt.evalmatched import longhealth_test_patients

        out = {}
        for fold in ("longhealth_f1", "longhealth_f2"):
            r = qa_rows(who.replace("@evalmatched-longhealth", f"@evalmatched-{fold}"), a, b, bench, split)
            if not r:
                return {}
            test = longhealth_test_patients(fold)
            out.update({k: v for k, v in r.items() if re.search(r"(patient_\d+)-q", k)[1] in test})
        return out
    from bench_plot import arm_label
    from kvt import cache as C
    from kvt.registry import resolve

    base = base_bench(bench)
    key = (f"{base}_abcd" if split else base) + (BOS_SUFFIX if base != bench else "")
    if who.startswith("A@lora:"):  # 1.7B + LoRA control scored alone (kvt/lora_native.py)
        from kvt.lora_native import lora_cache_model

        lora = who.split(":", 1)[1]
        return _rowvals(C.native_cache(lora_cache_model(a, lora), key).path,
                        _want(key, split, arm="native", model_id=resolve(a).model_id, lora=lora))
    if who in ("A", "B"):
        model = a if who == "A" else b
        return _rowvals(C.native_cache(model, key).path,
                        _want(key, split, arm="native", model_id=resolve(model).model_id))
    if who.startswith("file:"):  # a reasoning-store mapper (`kvt evaluate-benchmark --mapper-file <name>`)
        from kvt.mapper import load_mapper_artifact
        from kvt.reason import reason_mapper_path

        name = who[len("file:"):]
        path = reason_mapper_path(name)
        rec = path.with_suffix(".json")  # the record carries the digest (no 0.6-2 GB load); else load the map
        digest = (json.loads(rec.read_text()).get("digest") if rec.exists() else None) \
            or load_mapper_artifact(str(path), device="cpu").digest()
        return _rowvals(C.transfer_cache(a, b, key).path,
                        _want(key, split, arm=("A->B(ctx)" if split else "A->B") + f"@file:{name}", mapper_digest=digest))
    c = parse(who)
    digest = sel_digest(a, b, c["method"], c["calib"])
    if digest is None:
        return {}
    return _rowvals(C.transfer_cache(a, b, key).path,
                    _want(key, split, arm=arm_label("A->B(ctx)" if split else "A->B", c["calib"]), mapper_digest=digest))


def _boot_groups(rows_c: dict, rows_r: dict, cluster_of: dict | None) -> list[tuple[float, int]]:
    """[(sum of deltas, count)] per cluster over common rows."""
    groups: dict = {}
    for k in rows_c:
        if k in rows_r:
            eid = k[1] if isinstance(k, tuple) else k
            g = cluster_of.get(eid, _cluster(eid)) if cluster_of else _cluster(eid)
            s_, n_ = groups.get(g, (0.0, 0))
            groups[g] = (s_ + rows_c[k][0] - rows_r[k][0], n_ + 1)
    return list(groups.values())


def stratified_delta(per_bench: list[tuple[dict, dict, dict | None]], n_boot: int = 4000):
    """Pooled Δacc (row-weighted) with a bootstrap that resamples clusters WITHIN each benchmark
    (stratified). Returns (mean, lo, hi, n, two-sided p)."""
    rng = np.random.default_rng(0)
    strata = [np.array(_boot_groups(rc, rr, cl)) for rc, rr, cl in per_bench]
    strata = [st for st in strata if len(st)]
    if not strata:
        return (np.nan,) * 4 + (np.nan,)
    tot_s = sum(st[:, 0].sum() for st in strata); tot_n = sum(st[:, 1].sum() for st in strata)
    boots = np.zeros(n_boot)
    num = np.zeros(n_boot); den = np.zeros(n_boot)
    for st in strata:
        pick = rng.integers(0, len(st), (n_boot, len(st)))
        num += st[pick, 0].sum(1); den += st[pick, 1].sum(1)
    boots = num / den
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(tot_s / tot_n), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), int(tot_n), float(min(p, 1.0))


def _holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out
