#!/usr/bin/env python3
"""1006 overnight HeteroFold / KVLingo sweep helper (see scratchpads/1006_scratchpad.md).

Config ids parse to (method, calibration preset, learn flags) -- adding a sweep point needs no edit:
  ridge          canonical ridge (k-selected on held-out FineWeb), fineweb-1k
  hf_d<N>        HeteroFold-1k, attention-calibration docs N (N=50 -> plain fineweb-1k)
  hf4k_d50       HeteroFold-4k (fineweb-4k preset, 50 docs)
  kv_r<R>_d<D>   KVLingo-1k: low-rank residual rank R, self-distillation docs D
                 (R=16, D=200 -> plain fineweb-1k; else preset fineweb-1k-kv-r<R>-d<D>)
All training is FineWeb-only; base fits always use the standard fineweb-1k 50 docs.

Subcommands (run on the node, from ~/kv_cache, inside the kvt venv):
  jobs <cfg..> --pair 1.7B-4B --what fit,needle,short,long   print runner lines (id<TAB>timeout<TAB>cmd)
  require <cfg> --pair 1.7B-4B                               exit 1 unless the cfg's mapper is selected
  summary [--pair 1.7B-4B] [--cfgs ..]                       markdown tables from the caches + fit logs
  plots   [--pair 1.7B-4B] [--cfgs ..]                       needle-vs-length + sweep panels -> plots dir
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_plot import ci, native_vals, sel_digest, transfer_vals  # noqa: E402

Q = Path("/lambda/nfs/OT/kvt/q1006")
PLOTS = Path(os.environ.get("KVT_PLOT_ROOT", "/lambda/nfs/OT/kvt/plots"))
BASELINES = ["ridge", "hf_d50", "hf4k_d50"]
NEEDLE = ["needle_1k", "needle_8k", "needle_32k"]  # screening lengths
NEEDLE_ALL = ["needle_1k", "needle_2k", "needle_4k", "needle_8k", "needle_16k", "needle_32k"]
# needle v2 (kvt/benchmarks/needle2.py): 40 screening rows/length (configs are chosen on these) and
# 20 frozen confirmation rows/length (scored only for finalists). 1k kept as a ceiling sanity check.
NEEDLE2 = ["needle2s_1k", "needle2s_8k", "needle2s_16k", "needle2s_32k"]
NEEDLE2C = ["needle2c_1k", "needle2c_2k", "needle2c_4k", "needle2c_8k", "needle2c_16k", "needle2c_32k"]
REF = "hf_d50"  # reference config for paired deltas in the summary
SHORT = ["hellaswag", "piqa", "arc_challenge"]
LONG = ["quality", "contractnli", "bamboo_paperqa_16k"]
KV = "uv run -q --project research/kv-transfer python -m kvt"
PY = "uv run -q --project research/kv-transfer python"


def parse(cfg: str) -> dict:
    # generic "<cfg>@<preset>": the same method/learned-stage knobs on another BASE preset.
    if "@" in cfg:
        inner, preset = cfg.split("@", 1)
        c = dict(parse(inner))
        c["calib"] = preset if c["method"] in ("ridge", "rwridge") else f"{preset}-{inner.replace('_', '-')}"
        c["preset"] = preset
        return c
    if cfg == "ridge":
        return dict(method="ridge", calib="fineweb-1k", learn=[], family="ridge", docs=50)
    if cfg == "rwridge":
        return dict(method="rwridge", calib="fineweb-16k-s16", learn=[], family="ridge", docs=50, L=16)
    # closed-form ridge on fineweb-<L>k docs [stride S]; rwridge = retrieval-weighted ridge (kvt/rwridge.py)
    m = re.fullmatch(r"(rw)?ridge(\d+)k(?:_s(\d+))?", cfg)
    if m:
        calib = f"fineweb-{m[2]}k" + (f"-s{m[3]}" if m[3] else "")
        return dict(method="rwridge" if m[1] else "ridge", calib=calib, learn=[], family="ridge", docs=50, L=int(m[2]))
    if cfg == "hf4k_d50":
        return dict(method="heterofold", calib="fineweb-4k", learn=[], family="hf4k", docs=50, L=4)
    # HeteroFold: hf_d<N> (1k calibration) or hf<L>k_d<N>, optional _t<T> attention-calibration tail
    # optional _nocal: Recolor base only (--no-calibrate) -- isolates the learned attention calibration
    # optional _e<E>: calibration passes over the docs (default 4) -> steps = E x N docs
    # optional _v<N>: store-key version tag (forces a fresh fit under the current doc-selection code)
    m = re.fullmatch(r"hf(?:(\d+)k)?_d(\d+)(?:_t(\d+))?(?:_h(\d+))?(?:_cs(\d+)k)?(?:_e(\d+))?(?:_v(\d+))?(_nocal)?", cfg)
    if m:
        L, n, t = int(m[1] or 1), int(m[2]), int(m[3]) if m[3] else None
        h, cs = (int(m[4]) if m[4] else None), (int(m[5]) if m[5] else None)
        ep = int(m[6]) if m[6] else None
        hver = m[7]
        m = [*m.groups()[:5], m[8]]
        m = [None, *m]
        base = "fineweb-1k" if L == 1 else f"fineweb-{L}k"
        nocal = bool(m[6])
        plain = t is None and h is None and cs is None and ep is None and not nocal and not hver
        if n == 50 and plain:
            calib = base
        elif L == 1 and plain:
            calib = f"fineweb-1k-docs{n}"  # (historical name; same as the generic tag scheme)
        else:
            calib = f"{base}-hf-d{n}" + (f"-t{t}" if t else "") + (f"-h{h}" if h else "") + (f"-cs{cs}k" if cs else "") \
                + (f"-e{ep}" if ep else "") + (f"-v{hver}" if hver else "") + ("-nocal" if nocal else "")
        learn = ([] if n == 50 else ["--attn-cal-train", str(n)]) + (["--attn-tail", str(t)] if t else []) \
            + (["--attn-cal-heldout", str(h)] if h else []) + (["--attn-cal-seq-len", str(cs * 1024)] if cs else []) \
            + (["--attn-cal-epochs", str(ep)] if ep else []) \
            + (["--no-calibrate"] if nocal else [])
        return dict(method="heterofold", calib=calib, learn=learn, family="hf" if L == 1 else "hf4k",
                    docs=n, L=L, tail=t or 64)
    # KVLingo: kv_r<R>_d<D>, optional _L<L>k (distill doc length), _c<C> (continuation), _s<S> (steps)
    # optional _B<L>k: relative-depth ridge BASE fit on fineweb-<L>k (default 1k) -- covers more positions
    # optional _nod: base only (no Stage-2 distillation, --no-calibrate) -- isolates what distillation adds
    # optional _ctr: centered ridge base (--center-ridge; the paper's map is uncentered/no-bias)
    # optional _D<k>k: pick distill docs among those reaching <k>k tokens, then truncate (same docs across _L)
    # optional _v<N>: store-key version tag (forces a fresh fit under the current doc-selection code)
    # optional loss tokens (new methods; weights use p for a decimal point, e.g. ao0p5):
    #   _k<w> final-logit KL weight (default 1), _ao<w> per-layer attention-output MSE, _am<w> per-layer
    #   attention-map KL, _hs<w> per-layer hidden-state MSE, _e<N> per-layer terms on every N-th layer
    lossm = re.search(r"((?:_(?:k|ao|am|hs|e)\d+(?:p\d+)?)+)$", cfg)
    loss_toks = re.findall(r"_(k|ao|am|hs|e)(\d+(?:p\d+)?)", lossm.group(1)) if lossm and cfg.startswith("kv_") else []
    if loss_toks:
        cfg = cfg[: lossm.start()]
    m = re.fullmatch(r"kv_r(\d+)_d(\d+)(?:_B(\d+)k)?(?:_L(\d+)k)?(?:_D(\d+)k)?(?:_c(\d+))?(?:_s(\d+))?(_ctr)?(_nod)?"
                     r"(?:_v(\d+))?", cfg)
    if m:
        r, d = int(m[1]), int(m[2])
        B, L, c, st = int(m[3] or 1), int(m[4] or 1), int(m[6] or 128), int(m[7] or 400)
        Dk = int(m[5] or 0)
        ctr, nod, ver = bool(m[8]), bool(m[9]), m[10]
        extra = (f"-L{L}k" if L != 1 else "") + (f"-D{Dk}k" if Dk else "") + (f"-c{c}" if c != 128 else "") \
            + (f"-s{st}" if st != 400 else "") + ("-ctr" if ctr else "") + ("-nod" if nod else "") \
            + (f"-v{ver}" if ver else "") + "".join(f"-{k}{v}" for k, v in loss_toks)
        default = (r, d) == (16, 200) and not extra and B == 1
        learn = [] if default else ["--distill-rank", str(r), "--distill-docs", str(d)]
        learn += (["--distill-seq-len", str(L * 1024)] if L != 1 else []) + \
                 (["--distill-cont", str(c)] if c != 128 else []) + (["--distill-steps", str(st)] if st != 400 else []) + \
                 (["--distill-draw-len", str(Dk * 1024)] if Dk else []) + \
                 [x for k, v in loss_toks for x in ({"k": "--distill-loss-kl", "ao": "--distill-loss-attn-out",
                  "am": "--distill-loss-attn-map", "hs": "--distill-loss-hidden", "e": "--distill-loss-every"}[k],
                  v.replace("p", "."))]
        if ctr:
            learn = learn + ["--center-ridge"]
        if nod:
            learn = learn + ["--no-calibrate"]
        if default:
            learn = []
        base = "fineweb-1k" if B == 1 else f"fineweb-{B}k"
        return dict(method="ridge_distill", family="kv", rank=r, docs=d, B=B, L=L, cont=c, steps=st,
                    calib="fineweb-1k" if default else f"{base}-kv-r{r}-d{d}{extra}", learn=learn)
    raise SystemExit(f"unknown cfg id {cfg!r}")


def job_lines(cfg: str, a: str, b: str, what: list[str]) -> list[str]:
    c = parse(cfg)
    base = f"--prefill {a} --decode {b} --map-method {c['method']} --calibration {c['calib']}"
    guard = f"{PY} tools/sweep1006.py require {cfg} --pair {a}-{b} && "
    out = []
    for w in what:
        jid = f"{cfg}__{w}__{a}-{b}"
        if w == "fit":
            cmd, t = f"{KV} learn {base} {' '.join(c['learn'])}".rstrip(), 4800
            if c["method"] == "ridge_distill" and c.get("L", 1) >= 16:  # 16k/32k distill ctx: ~3 h / ~7 h on an H100
                t = 1500 * c["L"]
            if "--attn-cal-seq-len" in c["learn"]:  # 16k/32k HeteroFold calibration ctx: ~1-2 h incl. the base fit
                t = max(t, int(c["learn"][c["learn"].index("--attn-cal-seq-len") + 1]) // 2)
        elif w == "needle":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(NEEDLE)} --transfer-split ctx --gpus all", 3600
        elif w == "needleall":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(NEEDLE_ALL)} --transfer-split ctx --gpus all", 5400
        elif w == "n2":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(NEEDLE2)} --transfer-split ctx --gpus all", 3600
        elif w == "n2c":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(NEEDLE2C)} --transfer-split ctx --gpus all", 5400
        elif w == "qa2":  # QA screen on the two benchmarks below A->A (ARC-C full arm, QuALITY ctx arm)
            cmd = (guard + f"{KV} evaluate-benchmark {base} --benchmarks arc_challenge --option-format text --examples 500 --gpus all && "
                   f"{KV} evaluate-benchmark {base} --benchmarks quality --option-format letters --transfer-split ctx --examples 500 --gpus all")
            t = 5400
        elif w == "short":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(SHORT)} --option-format text --examples 500 --gpus all", 5400
        elif w.startswith("short_"):  # one short-QA benchmark only (full arm, option text)
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {w[6:]} --option-format text --examples 500 --gpus all", 3600
        elif w.startswith("long_"):  # one long-QA benchmark only (per-benchmark eval-matched mappers)
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {w[5:]} --option-format letters --transfer-split ctx --examples 500 --gpus all", 3600
        elif w == "long":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(LONG)} --option-format letters --transfer-split ctx --examples 500 --gpus all", 7200
        else:
            raise SystemExit(f"unknown job kind {w!r}")
        out.append(f"{jid}\t{t}\t{cmd}")
    return out


def _vals(cfg, a, b, bench, split):
    c = parse(cfg)
    key = f"{bench}_abcd" if (split and not bench.startswith("needle")) else bench
    return transfer_vals(a, b, c["method"], c["calib"], key, "A->B(ctx)" if split else "A->B", split)


def _nat(model, bench, split):
    key = f"{bench}_abcd" if (split and not bench.startswith("needle")) else bench
    return native_vals(model, key, split)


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


def needle2_table(a: str, b: str, cfgs: list[str], benches: list[str] = NEEDLE2) -> list[str]:
    hdr = ("| config | " + " | ".join(x.split("_")[1] for x in benches)
           + " | pooled acc | pooled log p | Δlog p vs %s [95%% CI] | Δacc vs %s [95%% CI] | fit |" % (REF, REF))
    out = [f"### needle v2 screening ({benches[0].split('_')[0]}, ctx arm, {'40' if benches[0].startswith('needle2s') else '20'} rows/length; acc, and log p of the correct digit)",
           "", hdr, "|" + "---|" * (len(benches) + 6)]
    ref = _pool([rows_transfer(REF, a, b, x) for x in benches])
    for tag, model in (("S→S native " + a, a), ("G→G native " + b, b)):
        per = [rows_native(model, x) for x in benches]
        pooled = _pool(per)
        accs = [f"{np.mean([v[0] for v in d.values()]):.2f}" if d else "—" for d in per]
        if pooled:
            out.append(f"| {tag} | " + " | ".join(accs) + f" | {np.mean([v[0] for v in pooled.values()]):.3f} | "
                       f"{np.nanmean([v[1] for v in pooled.values()]):.3f} | | | |")
    for cfg in cfgs:
        per = [rows_transfer(cfg, a, b, x) for x in benches]
        pooled = _pool(per)
        if not pooled:
            continue
        accs = [f"{np.mean([v[0] for v in d.values()]):.2f}" if d else "—" for d in per]
        dl = paired_delta(pooled, ref, 1) if cfg != REF and ref else (np.nan,) * 4
        da = paired_delta(pooled, ref, 0) if cfg != REF and ref else (np.nan,) * 4
        fdl = f"{dl[0]:+.3f} [{dl[1]:+.2f},{dl[2]:+.2f}]" if dl[0] == dl[0] else "ref" if cfg == REF else "—"
        fda = f"{da[0]:+.3f} [{da[1]:+.2f},{da[2]:+.2f}]" if da[0] == da[0] else "ref" if cfg == REF else "—"
        out.append(f"| {cfg} | " + " | ".join(accs) + f" | {np.mean([v[0] for v in pooled.values()]):.3f} | "
                   f"{np.nanmean([v[1] for v in pooled.values()]):.3f} | {fdl} | {fda} | {fit_info(cfg, a, b)} |")
    return out


def delta_cmd(c1: str, c2: str, a: str, b: str, benches: list[str]) -> None:
    for x in benches + ["POOLED"]:
        if x == "POOLED":
            r1 = _pool([rows_transfer(c1, a, b, y) for y in benches]); r2 = _pool([rows_transfer(c2, a, b, y) for y in benches])
        else:
            r1, r2 = rows_transfer(c1, a, b, x), rows_transfer(c2, a, b, x)
        dl, da = paired_delta(r1, r2, 1), paired_delta(r1, r2, 0)
        print(f"{c1} - {c2} {x:14s} n={dl[3]:3d}  Δlog p {dl[0]:+.3f} [{dl[1]:+.3f},{dl[2]:+.3f}]   "
              f"Δacc {da[0]:+.3f} [{da[1]:+.3f},{da[2]:+.3f}]")


def qa_rows(who: str, a: str, b: str, bench: str, split: bool) -> dict:
    """QA rows (exact_id -> (correct, log p)) for a transfer cfg or for 'A'/'B' natives.

    `<cfg>@evalmatched-longhealth` (no fold) = the 2-fold patient-split union: the f1 mapper's rows on f1's
    held-out patients plus the f2 mapper's rows on f2's held-out patients (never a mapper's own patients)."""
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

    key = f"{bench}_abcd" if split else bench
    if who in ("A", "B"):
        model = a if who == "A" else b
        return _rowvals(C.native_cache(model, key).path,
                        _want(key, split, arm="native", model_id=resolve(model).model_id))
    c = parse(who)
    digest = sel_digest(a, b, c["method"], c["calib"])
    if digest is None:
        return {}
    return _rowvals(C.transfer_cache(a, b, key).path,
                    _want(key, split, arm=arm_label("A->B(ctx)" if split else "A->B", c["calib"]), mapper_digest=digest))


def qonly_cmd(cfgs: list[str], a: str, b: str) -> None:
    """Long-QA accuracy with the document (natives, cfgs) vs the question-only floors (document omitted)."""
    for bench in LONG:
        cols = []
        for who in ["A", "B"] + list(cfgs):
            r = qa_rows(who, a, b, bench, True)
            cols.append(f"{who}={np.mean([v[0] for v in r.values()]):.3f}" if r else f"{who}=—")
        for who in ("A", "B"):
            r = qa_rows(who, a, b, f"{bench}_qonly", True)
            cols.append(f"{who}_qonly={np.mean([v[0] for v in r.values()]):.3f}(n={len(r)})" if r else f"{who}_qonly=—")
        print(f"{bench:20s} " + "  ".join(cols))


_DOC_CLUSTERS: dict = {}


def doc_clusters(benches: list[str]) -> dict:
    """exact_id -> hash of the row's context (its document), for the long-context benchmarks
    (letters format, 500 examples, exactly as evaluated)."""
    import hashlib

    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options

    out = {}
    for name in benches:
        if name not in _DOC_CLUSTERS:
            spec = with_letter_options(get_specs([name])[0])
            _DOC_CLUSTERS[name] = {r.exact_id: hashlib.sha1((r.context or r.prompt).encode()).hexdigest()[:12]
                                   for r in load_benchmark_rows(spec, examples=500)}
        out.update(_DOC_CLUSTERS[name])
    return out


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


def qadelta_cmd(cfgs: list[str], a: str, b: str, ref: str = "A") -> None:
    """Paired QA Δacc of each cfg vs `ref` (default: native A->A), 95% bootstrap CI over questions
    (short QA) / over whole DOCUMENTS (long-context QA: questions sharing an article/contract/paper)."""
    clusters = doc_clusters(LONG)
    # coverage check: every evaluated long-QA row must map to a document cluster
    for x in LONG:
        rr = qa_rows(ref, a, b, x, True)
        miss = sum(1 for k in rr if k not in clusters)
        ndoc = len({clusters[k] for k in rr if k in clusters})
        print(f"[clusters] {x}: rows={len(rr)} documents={ndoc} rows-without-document={miss}")
    for cfg in cfgs:
        line = [f"{cfg:24s}"]
        for group, benches, split in (("short", SHORT, False), ("long", LONG, True)):
            pooled_c, pooled_r = {}, {}
            for x in benches:
                rc, rr = qa_rows(cfg, a, b, x, split), qa_rows(ref, a, b, x, split)
                if not rc:
                    continue
                d = paired_delta(rc, rr, 0, cluster_of=clusters if split else None)
                line.append(f"{x[:9]} {d[0]:+.3f}[{d[1]:+.2f},{d[2]:+.2f}]")
                pooled_c.update({(x, k): v for k, v in rc.items()}); pooled_r.update({(x, k): v for k, v in rr.items()})
            if pooled_c:
                d = paired_delta(pooled_c, pooled_r, 0, cluster_of=clusters if split else None)
                line.append(f"| {group.upper()} {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}] n={d[3]} |")
        print("  ".join(line))
        per, pv = {}, {}
        for x, split in [(x, False) for x in SHORT] + [(x, True) for x in LONG]:
            rc, rr = qa_rows(cfg, a, b, x, split), qa_rows(ref, a, b, x, split)
            if rc:
                per[x] = (rc, rr, clusters if split else None)
                pv[x] = stratified_delta([per[x]])[4]
        if per:
            hp = _holm(pv)
            print("    Holm-adjusted p (6 per-benchmark tests): " + "  ".join(f"{x[:9]} {hp[x]:.3f}" for x in pv))
            for tag, keys in (("SHORT stratified", SHORT), ("LONG stratified", LONG),
                              ("LONG w/o contractnli", [x for x in LONG if x != "contractnli"])):
                d = stratified_delta([per[x] for x in keys if x in per])
                print(f"    {tag:22s} {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}] n={d[3]} p={d[4]:.3f}")


def abspos_cmd(cfgs: list[str], a: str, b: str, benches: list[str] = NEEDLE2) -> None:
    """Needle accuracy by CONTEXT LENGTH (rows) x ABSOLUTE needle position (cols): separates
    'fails past the fitted position range' from 'fails when the context is long'."""
    import json

    from kvt.benchmarks.needle2 import _path as n2path

    meta = {f"needle-v2-{r['length']}-{r['variation']}": r for r in json.loads(n2path().read_text())["rows"]}
    edges = [0, 1024, 2048, 4096, 8192, 16384, 32768]
    labels = ["<1k", "1-2k", "2-4k", "4-8k", "8-16k", "16-32k"]
    for cfg in cfgs:
        cells: dict = {}
        for x in benches:
            for eid, (c, _lp) in rows_transfer(cfg, a, b, x).items():
                m = re.search(r"(needle-v2-\d+-\d+)", str(eid))
                r = meta[m.group(1)]
                pos = r["depth"] * r["tokens"]
                bi = max(i for i in range(len(edges) - 1) if pos >= edges[i])
                cells.setdefault((r["length"], bi), []).append(c)
        print(f"\n#### {cfg}: needle acc by context length × absolute needle position (n per cell)\n")
        print("| context | " + " | ".join(labels) + " |"); print("|" + "---|" * (len(labels) + 1))
        for L in sorted({k[0] for k in cells}):
            print(f"| {L // 1024}k | " + " | ".join(
                f"{np.mean(cells[(L, i)]):.2f} ({len(cells[(L, i)])})" if (L, i) in cells else "" for i in range(len(labels))) + " |")


def fit_info(cfg: str, a: str, b: str) -> str:
    log = Q / "logs" / f"{cfg}__fit__{a}-{b}.log"
    if not log.exists():
        return ""
    txt = log.read_text(errors="ignore")
    base = re.findall(r"base \(step -1\) heldout KL=([0-9.]+)", txt)
    best = re.findall(r"best heldout KL=([0-9.]+) @ step (-?\d+)", txt)
    if base or best:
        s = f"KL base {base[-1]}" if base else ""
        if best:
            s += f" → best {best[-1][0]} @ step {best[-1][1]}"
        return s
    layers = re.findall(r"layer \d+/\d+ best heldout loss=[0-9.]+ @ epoch (-?\d+)", txt)
    if layers:
        imp = sum(int(e) >= 0 for e in layers)
        return f"{imp}/{len(layers)} layers beat base"
    return ""


def fmt(v: np.ndarray) -> str:
    return f"{v.mean():.3f}" if len(v) else "—"


def summary(a: str, b: str, cfgs: list[str]) -> str:
    rows = ["## %s→%s" % (a, b), ""]
    rows += needle2_table(a, b, cfgs) + [""]
    # needle (v1, 10 rows/length -- kept for continuity with the earlier plots)
    hdr = "| config | " + " | ".join(n.split("_")[1] for n in NEEDLE) + " | pooled [95% CI] | fit |"
    rows += ["### needle v1 (ctx, 10/length; too noisy for decisions)", "", hdr, "|" + "---|" * (len(NEEDLE) + 3)]
    for tag, model in (("S→S native " + a, a), ("G→G native " + b, b)):
        per = [_nat(model, n, True) for n in NEEDLE]
        pooled = np.concatenate([v for v in per if len(v)]) if any(len(v) for v in per) else np.array([])
        rows.append(f"| {tag} | " + " | ".join(fmt(v) for v in per) + f" | {fmt(pooled)} | |")
    for cfg in cfgs:
        per = [_vals(cfg, a, b, n, True) for n in NEEDLE]
        if not any(len(v) for v in per):
            continue
        pooled = np.concatenate([v for v in per if len(v)])
        lo, hi = ci(pooled)
        rows.append(f"| {cfg} | " + " | ".join(fmt(v) for v in per)
                    + f" | {pooled.mean():.3f} [{lo:.2f},{hi:.2f}] | {fit_info(cfg, a, b)} |")
    # QA
    for title, benches, split in (("short QA (full arm, 500)", SHORT, False),
                                  ("long QA (ctx arm, letters, 500/84)", LONG, True)):
        rows += ["", f"### {title}", "",
                 "| config | " + " | ".join(benches) + " | mean | mean Δ vs A→A |",
                 "|" + "---|" * (len(benches) + 3)]
        nat_a = [_nat(a, x, split) for x in benches]
        nat_b = [_nat(b, x, split) for x in benches]
        aa = np.mean([v.mean() for v in nat_a]) if all(len(v) for v in nat_a) else np.nan
        for tag, nat in (("A→A native " + a, nat_a), ("B→B native " + b, nat_b)):
            if all(len(v) for v in nat):
                m = np.mean([v.mean() for v in nat])
                rows.append(f"| {tag} | " + " | ".join(fmt(v) for v in nat) + f" | {m:.3f} | {m - aa:+.3f} |")
        for cfg in cfgs:
            vs = [_vals(cfg, a, b, x, split) for x in benches]
            if not any(len(v) for v in vs):
                continue
            m = np.mean([v.mean() for v in vs]) if all(len(v) for v in vs) else np.nan
            rows.append(f"| {cfg} | " + " | ".join(fmt(v) for v in vs)
                        + f" | {m:.3f} | {m - aa:+.3f} |")
    return "\n".join(rows)


FINAL_LABELS = {
    "ridge": ("ridge-50x1k", "#eb6834", ":"), "hf_d50": ("heterofold-recolor-50x1k-calib-50x1k", "#b5179e", ":"),
    "kv_r16_d200": ("kvlingo-ridge-50x1k-distill-200x1k", "#1b9e77", ":"), "ridge16k_s16": ("ridge-50x16k", "#f4a261", "-"),
    "hf_d50_nocal@fineweb-16k-s16": ("heterofold-recolor-50x16k", "#7209b7", "-"),
    "hf_d50_cs4k@fineweb-16k-s16": ("heterofold-recolor-50x16k-calib-50x4k", "#118ab2", "-"),
    "kv_r16_d500@fineweb-16k-s16": ("kvlingo-ridge-50x16k-distill-500x1k", "#06d6a0", "-"),
    # 32k-token base fits (same 50 docs x 32k, every 16th token): one knob vs the 50x16k lines above
    "hf_d50_nocal@fineweb-32k-s16-x": ("heterofold-recolor-50x32k", "#3a0ca3", "--"),
    "kv_r16_d500_v2@fineweb-32k-s16-x": ("kvlingo-ridge-50x32k-distill-500x1k", "#2a9d8f", "--"),
    # 32k ceilings: every stage at 32k context (calibration / distillation context = base tokens per doc)
    "hf_d50_cs32k@fineweb-32k-s16-x": ("heterofold-recolor-50x32k-calib-50x32k", "#d00000", "-"),
    "kv_r16_d500_L32k_D32k_v2@fineweb-32k-s16-x": ("kvlingo-ridge-50x32k-distill-500x32k", "#000000", "-."),
}
FINAL_4B = list(FINAL_LABELS)
FINAL_8B = ["ridge16k_s16", "hf_d50_nocal@fineweb-16k-s16", "hf_d50_nocal@fineweb-32k-s16-x", "kv_r16_d500_v2@fineweb-16k-s16",
            "kv_r16_d500_v2@fineweb-32k-s16-x", "kv_r16_d500_D8k_v2@fineweb-16k-s16",
            "hf_d50_cs32k@fineweb-32k-s16-x", "kv_r16_d500_L32k_D32k_v2@fineweb-32k-s16-x"]
FINAL_LABELS.update({"kv_r16_d500_v2@fineweb-16k-s16": ("kvlingo-ridge-50x16k-distill-500x1k", "#06d6a0", "-"),
                     "kv_r16_d500_D8k_v2@fineweb-16k-s16": ("kvlingo-ridge-50x16k-distill-500x8k", "#ef476f", "-")})


def final_needle(a: str, b: str, cfgs: list[str]) -> None:
    """needle_<A>-to-<B>.png on the frozen CONFIRMATION set (needle2c, 20 variations x 6 lengths):
    accuracy and mean log p(correct digit) vs context length, 95% variation-clustered CIs on accuracy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    lens = [int(x.split("_")[1][:-1]) for x in NEEDLE2C]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6))
    for tag, model, shade in (("S→S native", a, "0.6"), ("G→G native", b, "0.1")):
        per = [rows_native(model, x) for x in NEEDLE2C]
        for ax, idx in ((ax1, 0), (ax2, 1)):
            ax.plot(lens, [np.nanmean([v[idx] for v in d.values()]) if d else np.nan for d in per], "-",
                    color=shade, lw=2.6, label=f"{tag} {model}")
    for cfg in cfgs or (FINAL_8B if b == "8B" else FINAL_4B):
        per = [rows_transfer(cfg, a, b, x) for x in NEEDLE2C]
        if not any(per):
            print(f"[skip] {cfg}: no needle2c rows"); continue
        label, color, ls = FINAL_LABELS.get(cfg, (cfg, None, "-"))
        pooled = _pool(per)
        label = f"{label}  (pooled {np.mean([v[0] for v in pooled.values()]):.2f})"
        accs = [np.mean([v[0] for v in d.values()]) if d else np.nan for d in per]
        cis = [ci(np.array([v[0] for v in d.values()])) if len(d) > 1 else (np.nan, np.nan) for d in per]
        ax1.errorbar(lens, accs, yerr=[[m - l for m, (l, h) in zip(accs, cis)], [h - m for m, (l, h) in zip(accs, cis)]],
                     fmt=ls + "o", color=color, lw=1.8, ms=5, capsize=2, label=label, alpha=0.9)
        ax2.plot(lens, [np.nanmean([v[1] for v in d.values()]) if d else np.nan for d in per], ls + "o",
                 color=color, lw=1.8, ms=5, label=label)
    for ax, yl in ((ax1, "needle accuracy (ctx arm)"), (ax2, "mean log p(correct digit)")):
        ax.set_xscale("log", base=2); ax.set_xticks(lens); ax.set_xticklabels([f"{l}k" for l in lens])
        ax.set_xlabel("context length (tokens)"); ax.set_ylabel(yl); ax.grid(True, alpha=0.25)
    ax1.axhline(0.1, ls=":", color="0.6", lw=1); ax1.set_ylim(-0.03, 1.05)
    ax1.set_title(f"needle {a}→{b} (frozen confirmation set: 20 variations per length, depths 10/50/90%)")
    ax2.set_title("same, continuous metric")
    ax2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, title_fontsize=8,
               title="stage-<docs>x<tokens per doc>, all FineWeb\n16k fits use every 16th token, 1k every 4th")
    out = PLOTS / f"needle_{a}-to-{b}.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


MATCHED = {  # equal total samples per panel (docs × tokens/doc ÷ stride 16), 6 held-out selection docs; only the split changes
    51200: [("25 docs × 32k", "fineweb-32k-s16-n25-x"), ("50 × 16k", "fineweb-16k-s16"), ("100 × 8k", "fineweb-8k-s16-n100"),
            ("200 × 4k", "fineweb-4k-n200"), ("800 × 1k", "fineweb-1k-s16-n800-sel6")],
    102400: [("50 docs × 32k", "fineweb-32k-s16-x"), ("100 × 16k", "fineweb-16k-s16-n100"), ("200 × 8k", "fineweb-8k-s16-n200"),
             ("400 × 4k", "fineweb-4k-n400"), ("1600 × 1k", "fineweb-1k-s16-n1600-sel6")],
}
MATCHED_METHODS = {"recolor": ("Recolor", "hf_d50_nocal@"), "ridge": ("ridge", "ridge@")}  # closed-form base maps


def matched_plot(a: str, b: str, method: str = "recolor") -> None:
    """needle_matched_<method>_<A>-<B>.png: is it context length or just data? Closed-form fits (Recolor or ridge) with
    the SAME total samples (docs × tokens/doc ÷ stride 16) split as few long docs vs many short docs; frozen needle
    confirmation set."""
    mname, prefix = MATCHED_METHODS[method]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    benches = ["needle2c_1k", "needle2c_8k", "needle2c_32k"]  # matched runs are scored at 3 lengths only
    lens = [int(x.split("_")[1][:-1]) for x in benches]
    cols = ["#03045e", "#0077b6", "#00b4d8", "#f4a261", "#e76f51"]  # long docs = dark blue ... short docs = orange
    fig, axes = plt.subplots(2, len(MATCHED), figsize=(7 * len(MATCHED), 9), squeeze=False)
    for ci_, (samples, lines) in enumerate(MATCHED.items()):
        top, bot = axes[0][ci_], axes[1][ci_]
        for model, shade in ((a, "0.6"), (b, "0.1")):
            per = [rows_native(model, x) for x in benches]
            for ax, idx in ((top, 0), (bot, 1)):
                ax.plot(lens, [np.nanmean([v[idx] for v in d.values()]) if d else np.nan for d in per], "-",
                        color=shade, lw=2.2, label=f"native {model}")
        for (label, preset), color in zip(lines, cols):
            cfg = prefix + preset
            per = [rows_transfer(cfg, a, b, x) for x in benches]
            if not any(per):
                print(f"[skip] {cfg}: no needle2c rows"); continue
            pooled = _pool(per)
            lab = f"{label}  (pooled {np.mean([v[0] for v in pooled.values()]):.3f})"
            accs = [np.mean([v[0] for v in d.values()]) if d else np.nan for d in per]
            cis = [ci(np.array([v[0] for v in d.values()])) if len(d) > 1 else (np.nan, np.nan) for d in per]
            top.errorbar(lens, accs, yerr=[[m - l for m, (l, h) in zip(accs, cis)], [h - m for m, (l, h) in zip(accs, cis)]],
                         fmt="-o", color=color, lw=1.8, ms=5, capsize=2, label=lab, alpha=0.9)
            bot.plot(lens, [np.nanmean([v[1] for v in d.values()]) if d else np.nan for d in per], "-o",
                     color=color, lw=1.8, ms=5, label=lab)
        top.set_title(f"{samples / 1000:.1f}k fit samples (docs × tokens ÷ 16), {mname} {a}→{b}")
        for ax, yl in ((top, "needle accuracy (ctx arm)"), (bot, "mean log p(correct digit)")):
            ax.set_xscale("log", base=2); ax.set_xticks(lens); ax.set_xticklabels([f"{l}k" for l in lens])
            ax.set_xlabel("needle context length (tokens)"); ax.set_ylabel(yl); ax.grid(True, alpha=0.25)
        top.set_ylim(-0.03, 1.05); top.legend(fontsize=8, loc="lower left")
    fig.suptitle("Context length or data? Same samples, stride 16, 6 selection docs; only docs × tokens-per-doc changes "
                 "(frozen confirmation set, 20 variations per length)", fontsize=11)
    out = PLOTS / f"needle_matched_{method}_{a}-{b}.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


def scaling_plot(a: str, b: str) -> None:
    """scaling_<A>-<B>.png: does more data help? (needle2 SCREEN, pooled 1k/8k/16k/32k)
    Left column: heterofold-recolor (no calib) vs TOTAL fit samples (docs x tokens / stride), stride 16 fixed,
    ONE knob per line. Right column: kvlingo distillation docs at fixed 6.4 passes/doc, plus distill context.
    Top row: paired delta log p(correct digit) vs the reference config (95% CI over needle variations).
    Bottom row: accuracy (same points)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    D = "@fineweb-16k-s16"
    def pooled(cfg):
        return _pool([rows_transfer(cfg, a, b, x) for x in NEEDLE2])
    rec_ref, kv_ref = f"hf_d50_nocal{D}", f"kv_r16_d500_v2{D}"
    rec_lines = [
        ("more docs, 16k each", "#7209b7", "o", [(51.2, f"hf_d50_nocal{D}"), (102.4, f"hf_d50_nocal{D}-n100"),
                                                 (204.8, f"hf_d50_nocal{D}-n200")]),
        ("more docs, 4k each", "#f77f00", "s", [(12.8, "hf_d50_nocal@fineweb-4k"), (51.2, "hf_d50_nocal@fineweb-4k-n200"),
                                               (204.8, "hf_d50_nocal@fineweb-4k-n800")]),
        ("longer docs, same 50 docs (4k→8k→16k)", "#2a9d8f", "^",
         [(12.8, f"hf_d50_nocal{D}-t4"), (25.6, f"hf_d50_nocal{D}-t8"), (51.2, f"hf_d50_nocal{D}")]),
    ]
    rec_points = [("denser: same 50×16k docs, every 8th token", "#555555", "x", 102.4, "hf_d50_nocal@fineweb-16k-s8")]
    kv_lines = [
        ("same 6.4 passes/doc (canonical), more docs", "#06d6a0", "D",
         [(200, f"kv_r16_d200_s160{D}"), (500, kv_ref), (1000, f"kv_r16_d1000_s800{D}"), (2000, f"kv_r16_d2000_s1600{D}")]),
        ("(old: fixed 400 steps, so passes/doc shrink as docs grow)", "#bbbbbb", ".",
         [(50, f"kv_r16_d50{D}"), (200, f"kv_r16_d200{D}"), (500, f"kv_r16_d500{D}"), (1000, f"kv_r16_d1000{D}")]),
    ]
    kv_points = [("same 500 docs (≥4k tok): 1k context", "#118ab2", "v", 500, f"kv_r16_d500_D4k{D}"),
                 ("same 500 docs (≥4k tok): 4k context", "#e63946", "^", 500, f"kv_r16_d500_L4k_v2{D}")]
    # HeteroFold attention calibration on the Recolor 50x16k base, calibration docs 2k tokens; delta vs NO calibration
    cal_ref = rec_ref
    cal_lines = [
        ("same 4 epochs (canonical), more docs (1k tokens each)", "#118ab2", "o",
         [(50, f"hf_d50_cs1k{D}"), (200, f"hf_d200_cs1k{D}"), (500, f"hf_d500_cs1k{D}")]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(21, 9.5))
    nat = _pool([rows_native(b, x) for x in NEEDLE2])
    for col, (lines, points, ref, xlab) in enumerate((
            (rec_lines, rec_points, rec_ref, "total fit samples (thousands) = docs × tokens / 16  [stride 16 fixed]"),
            (cal_lines, [], cal_ref, "calibration docs (1k tokens each; base = Recolor 50×16k, stride 16)"),
            (kv_lines, kv_points, kv_ref, "distillation docs (1k tokens each; base = 50×16k, stride 16)"))):
        ref_rows = pooled(ref)
        for row, idx in ((0, 1), (1, 0)):
            ax = axes[row][col]
            for item in [(lbl, c, m, pts) for lbl, c, m, pts in lines] + [(lbl, c, m, [(x, cfg)]) for lbl, c, m, x, cfg in points]:
                lbl, color, mk, pts = item
                xs, ys, lo, hi = [], [], [], []
                for x, cfg in pts:
                    r = pooled(cfg)
                    if not r:
                        continue
                    if row == 0:
                        if not ref_rows:
                            continue
                        dm, dl, dh, n = paired_delta(r, ref_rows, 1)
                        if dm != dm:
                            continue
                        xs.append(x); ys.append(dm); lo.append(dm - dl); hi.append(dh - dm)
                    else:
                        v = np.array([q[0] for q in r.values()], dtype=float)
                        m = float(v.mean()); l, h = ci(v)
                        xs.append(x); ys.append(m); lo.append(m - l); hi.append(h - m)
                if xs:
                    ax.errorbar(xs, ys, yerr=[lo, hi], fmt=("-" if len(xs) > 1 else "") + mk, color=color, ms=8,
                                capsize=3, lw=1.8, label=lbl, alpha=0.95 if color != "#bbbbbb" else 0.7)
                    for x_, y_ in zip(xs, ys):
                        ax.annotate(f"{y_:+.2f}" if row == 0 else f"{y_:.3f}", (x_, y_), textcoords="offset points",
                                    xytext=(6, 5), fontsize=7, color=color)
            ax.set_xscale("log"); ax.grid(True, alpha=0.25); ax.set_xlabel(xlab)
            if row == 0:
                ax.axhline(0, color="0.3", lw=1)
                ax.set_ylabel("Δ log p(correct digit) vs " + ("heterofold-recolor-50x16k" if col == 0 else
                              "NO calibration (Recolor 50x16k)" if col == 1 else "kvlingo d500 (6.4 passes)"))
            else:
                if nat:
                    ax.axhline(np.mean([q[0] for q in nat.values()]), color="0.1", lw=1.2, ls="--", label=f"{b} native")
                ax.set_ylabel("needle accuracy (screen, pooled 1k–32k)")
            ax.legend(fontsize=7.5, loc="lower right")
    axes[0][0].set_title(f"Recolor base, {a}→{b}: does MORE DATA help? (one knob per line)")
    axes[0][1].set_title(f"HeteroFold calibration, {a}→{b}: more docs, same 4 epochs")
    axes[0][2].set_title(f"KVLingo distillation, {a}→{b}: more docs, same 6.4 passes/doc")
    if axes[0][0].get_xscale() == "log":
        for ax in (axes[0][0], axes[1][0]):
            ax.set_xticks([12.8, 25.6, 51.2, 102.4, 204.8]); ax.set_xticklabels(["12.8k", "25.6k", "51k", "102k", "205k"])
        for ax in (axes[0][1], axes[1][1]):
            ax.set_xticks([50, 200, 500]); ax.set_xticklabels(["50", "200", "500"])
        for ax in (axes[0][2], axes[1][2]):
            ax.set_xticks([50, 200, 500, 1000, 2000]); ax.set_xticklabels(["50", "200", "500", "1000", "2000"])
    out = PLOTS / f"scaling_{a}-{b}.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


def scaling_evals_plot(a: str, b: str) -> None:
    """scaling_evals_<A>-<B>.png: do MORE DOCS help the EVALS? The same scaling-sweep mappers as scaling_plot,
    scored on HellaSwag (short QA, full arm) and ContractNLI (long QA, ctx arm). Rows = benchmark, cols = stage:
    Recolor base (total fit samples, stride 16) | HeteroFold calibration (docs, 4 epochs) | KVLingo distillation
    (docs, 6.4 passes/doc). Accuracy with 95% CI (ContractNLI: document-clustered); grey = native A->A / B->B."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    D = "@fineweb-16k-s16"
    cols = [
        ("Recolor base: more docs (stride 16)", "total fit samples (thousands)", [
            ("more docs, 16k each", "#7209b7", "o", [(51.2, f"hf_d50_nocal{D}"), (102.4, f"hf_d50_nocal{D}-n100"),
                                                     (204.8, f"hf_d50_nocal{D}-n200")]),
            ("more docs, 4k each", "#f77f00", "s", [(12.8, "hf_d50_nocal@fineweb-4k"), (51.2, "hf_d50_nocal@fineweb-4k-n200")]),
        ], [12.8, 51.2, 102.4, 204.8], ["12.8k", "51k", "102k", "205k"]),
        ("HeteroFold calibration: more docs, same 4 epochs", "calibration docs (1k tokens; base Recolor 50x16k)", [
            ("calibration docs", "#118ab2", "o", [(50, f"hf_d50_cs1k{D}"), (200, f"hf_d200_cs1k{D}"), (500, f"hf_d500_cs1k{D}")]),
        ], [50, 200, 500], ["50", "200", "500"]),
        ("KVLingo distillation: more docs, same 6.4 passes/doc", "distillation docs (1k tokens; base 50x16k)", [
            ("distillation docs", "#06d6a0", "D", [(200, f"kv_r16_d200_s160{D}"), (500, f"kv_r16_d500_v2{D}"),
                                                   (1000, f"kv_r16_d1000_s800{D}"), (2000, f"kv_r16_d2000_s1600{D}")]),
        ], [200, 500, 1000, 2000], ["200", "500", "1000", "2000"]),
    ]
    benches = [("hellaswag", False, "HellaSwag (short QA)"), ("contractnli", True, "ContractNLI (long QA)")]
    if (a, b) == ("1.7B", "8B"):  # Phase A grid (scratchpad iter 19): needle + 3 QA rows; R / C / K(+KB) columns
        cols = [
            ("Base map: more docs (16k each, stride 16)", "base docs (16k tokens each)", [
                ("Recolor base docs", "#7209b7", "o", [(50, f"hf_d50_nocal{D}"), (100, f"hf_d50_nocal{D}-n100"),
                                                       (200, f"hf_d50_nocal{D}-n200"), (300, f"hf_d50_nocal{D}-n300")]),
                ("KVLingo base docs (distill 500)", "#e63946", "^", [(50, f"kv_r16_d500_v2{D}"),
                                                                     (100, f"kv_r16_d500_v2{D}-n100"),
                                                                     (200, f"kv_r16_d500_v2{D}-n200"),
                                                                     (300, f"kv_r16_d500_v2{D}-n300")]),
            ], [50, 100, 200, 300], ["50", "100", "200", "300"]),
            ("HeteroFold calibration: more docs, same 4 epochs", "calibration docs (1k tokens; base Recolor 50x16k)", [
                ("calibration docs", "#118ab2", "o", [(50, f"hf_d50_cs1k_v2{D}"), (200, f"hf_d200_cs1k_v2{D}"),
                                                      (500, f"hf_d500_cs1k_v2{D}")]),
                ("Recolor only (no calibration)", "#7209b7", "x", [(50, f"hf_d50_nocal{D}")]),
            ], [50, 200, 500], ["50", "200", "500"]),
            ("KVLingo distillation: more docs, same 6.4 passes/doc", "distillation docs (1k tokens)", [
                ("distill docs (base 50x16k)", "#06d6a0", "D", [(200, f"kv_r16_d200_s160{D}"), (500, f"kv_r16_d500_v2{D}"),
                                                                (1000, f"kv_r16_d1000_s800{D}"),
                                                                (2000, f"kv_r16_d2000_s1600{D}")]),
            ], [200, 500, 1000, 2000], ["200", "500", "1000", "2000"]),
        ]
        benches = [("needle", False, "Needle (screen, 1k-32k pooled)"), ("longhealth", True, "LongHealth (long QA)"),
                   ("contractnli", True, "ContractNLI (long QA)"), ("hellaswag", False, "HellaSwag (short QA)")]
    fig, axes = plt.subplots(len(benches), len(cols), figsize=(6.7 * len(cols), 4.75 * len(benches)), squeeze=False)
    for r, (bench, split, btitle) in enumerate(benches):
        def _rows(who: str) -> dict:
            if bench == "needle":
                if who in ("A", "B"):
                    return _pool([rows_native(a if who == "A" else b, x) for x in NEEDLE2])
                return _pool([rows_transfer(who, a, b, x) for x in NEEDLE2])
            return qa_rows(who, a, b, bench, split)

        clusters = (doc_clusters([bench]) if bench in LONG else
                    {k: re.search(r"(patient_\d+)-q", k)[1] for k in qa_rows("A", a, b, bench, split)}) if split else None
        nat = {w: _rows(w) for w in ("A", "B")}
        need = int(0.98 * max(1, len(nat["A"]) or len(nat["B"])))
        for c, (title, xlab, lines, ticks, tlabels) in enumerate(cols):
            ax = axes[r][c]
            for w, shade in (("A", "0.55"), ("B", "0.15")):
                if nat[w]:
                    ax.axhline(np.mean([v[0] for v in nat[w].values()]), color=shade, ls="--", lw=1.3,
                               label=f"{a if w == 'A' else b} native")
            for lbl, color, mk, pts in lines:
                xs, ys, lo, hi = [], [], [], []
                for x, cfg in pts:
                    rows = _rows(cfg)
                    if len(rows) < need:  # only fully-scored points
                        continue
                    v = np.array([q[0] for q in rows.values()], dtype=float)
                    if clusters:  # document-clustered bootstrap
                        groups = {}
                        for k, q in rows.items():
                            groups.setdefault(clusters.get(k, k), []).append(q[0])
                        g = list(groups.values()); rng = np.random.default_rng(0)
                        boots = [np.mean(sum((g[i] for i in rng.integers(0, len(g), len(g))), [])) for _ in range(2000)]
                        l, h = np.percentile(boots, [2.5, 97.5])
                    else:
                        l, h = ci(v)
                    m = float(v.mean())
                    xs.append(x); ys.append(m); lo.append(m - l); hi.append(h - m)
                if xs:
                    ax.errorbar(xs, ys, yerr=[lo, hi], fmt=("-" if len(xs) > 1 else "") + mk, color=color, ms=8,
                                capsize=3, lw=1.8, label=lbl)
                    for x_, y_ in zip(xs, ys):
                        ax.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(6, 5), fontsize=7,
                                    color=color)
            ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels(tlabels); ax.grid(True, alpha=0.25)
            ax.set_xlabel(xlab); ax.set_ylabel(f"{btitle} accuracy")
            if r == 0:
                ax.set_title(title, fontsize=10)
            ax.legend(fontsize=7.5, loc="best")
    sub = f"same mappers as scaling_{a}-{b}.png" if (a, b) == ("1.7B", "4B") else "one knob per line"
    fig.suptitle(f"Do more docs help the evals? {a}→{b} ({sub})", fontsize=12, y=1.01)
    for row in axes:
        for ax, col in zip(row, cols):
            ax.set_xlim(col[3][0] / 1.6, col[3][-1] * 1.6)
    out = PLOTS / f"scaling_evals_{a}-{b}.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


METHODS_1_7_8 = [  # (label, cfg, colour); baselines first. Same base/adapters/docs/steps within the KVLingo family.
    ("heterofold-recolor-50x16k", "hf_d50_nocal@fineweb-16k-s16", "#7209b7"),
    ("kvlingo (final-logit KL) [baseline]", "kv_r16_d500_v2@fineweb-16k-s16", "#06d6a0"),
    ("+ attn-output, all layers", "kv_r16_d500_v2_ao1@fineweb-16k-s16", "#ef476f"),
    ("attn-output only (no KL)", "kv_r16_d500_v2_k0_ao1@fineweb-16k-s16", "#ffd166"),
    ("+ attn-output, every 4 layers", "kv_r16_d500_v2_ao1_e4@fineweb-16k-s16", "#f78c6b"),
    ("+ attn-map KL, every 4", "kv_r16_d500_v2_am1_e4@fineweb-16k-s16", "#118ab2"),
    ("+ hidden-state, every 4", "kv_r16_d500_v2_hs10_e4@fineweb-16k-s16", "#073b4c"),
    ("attn-output only, every 4 (no KL)", "kv_r16_d500_v2_k0_ao1_e4@fineweb-16k-s16", "#e9c46a"),
    ("attn-map only, every 4 (no KL)", "kv_r16_d500_v2_k0_am1_e4@fineweb-16k-s16", "#264653"),
    ("hidden-state only, every 4 (no KL)", "kv_r16_d500_v2_k0_hs10_e4@fineweb-16k-s16", "#6d597a"),
    ("kvlingo, 1k ctx (>=4k doc pool)", "kv_r16_d500_D4k_v2@fineweb-16k-s16", "#8ecae6"),
    ("kvlingo, 4k ctx (same docs)", "kv_r16_d500_L4k_D4k_v2@fineweb-16k-s16", "#219ebc"),
    ("kvlingo, 1k ctx (>=8k doc pool)", "kv_r16_d500_D8k_v2@fineweb-16k-s16", "#adb5bd"),
    ("kvlingo, 8k ctx (same docs)", "kv_r16_d500_L8k_D8k_v2@fineweb-16k-s16", "#023047"),
    ("kvlingo 200-doc base, 1k ctx (>=4k pool)", "kv_r16_d500_D4k_v2@fineweb-16k-s16-n200", "#ffb4a2"),
    ("kvlingo 200-doc base, 4k ctx (same docs)", "kv_r16_d500_L4k_D4k_v2@fineweb-16k-s16-n200", "#d00000"),
    ("ridge-50x16k", "ridge16k_s16", "#f4a261"),
    ("retrieval-weighted ridge-50x16k", "rwridge16k_s16", "#e76f51"),
]


def methods_plot(a: str, b: str) -> None:
    """methods_<A>-<B>.png: new methods vs baselines. Left: needle accuracy by context length (screen set);
    right: QA accuracy (LongHealth, ContractNLI, HellaSwag) with 95% CIs, natives as dashed lines.
    Only fully-scored methods are drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    lens = [int(x.split("_")[1][:-1]) for x in NEEDLE2]
    benches = [("longhealth", True, "LongHealth"), ("contractnli", True, "ContractNLI"), ("hellaswag", False, "HellaSwag")]
    fig, axes = plt.subplots(1, 1 + len(benches), figsize=(6.5 + 4.2 * len(benches), 5.8),
                             gridspec_kw={"width_ratios": [1.6] + [1] * len(benches)})
    ax = axes[0]
    for tag, model, shade in (("1.7B native", a, "0.6"), ("8B native", b, "0.1")):
        per = [rows_native(model, x) for x in NEEDLE2]
        ax.plot(lens, [np.mean([v[0] for v in d.values()]) if d else np.nan for d in per], "--", color=shade, lw=2, label=tag)
    drawn = []
    for label, cfg, color in METHODS_1_7_8:
        try:
            per = [rows_transfer(cfg, a, b, x) for x in NEEDLE2]
        except SystemExit:
            continue
        if not all(len(d) >= 38 for d in per):
            continue
        drawn.append(label)
        pooled = _pool(per)
        ax.plot(lens, [np.mean([v[0] for v in d.values()]) for d in per], "-o", color=color, lw=1.8, ms=5,
                label=f"{label} ({np.mean([v[0] for v in pooled.values()]):.2f})")
    ax.set_xscale("log", base=2); ax.set_xticks(lens); ax.set_xticklabels([f"{l}k" for l in lens])
    ax.set_ylim(-0.03, 1.05); ax.grid(True, alpha=0.25); ax.set_xlabel("context length")
    ax.set_ylabel("needle accuracy (screen set, 40/length)"); ax.set_title(f"needle {a}→{b}")
    ax.legend(fontsize=7, loc="lower left")
    for j, (bench, split, title) in enumerate(benches, start=1):
        ax = axes[j]
        nat = {w: qa_rows(w, a, b, bench, split) for w in ("A", "B")}
        for w, shade in (("A", "0.6"), ("B", "0.1")):
            if nat[w]:
                ax.axhline(np.mean([v[0] for v in nat[w].values()]), color=shade, ls="--", lw=1.5)
        need = int(0.98 * max(1, len(nat["A"])))
        xs = 0
        for label, cfg, color in METHODS_1_7_8:
            try:
                rows = qa_rows(cfg, a, b, bench, split)
            except SystemExit:
                continue
            if len(rows) < need:
                continue
            v = np.array([q[0] for q in rows.values()], dtype=float)
            m = float(v.mean()); lo, hi = ci(v)
            ax.errorbar([xs], [m], yerr=[[m - lo], [hi - m]], fmt="o", color=color, ms=7, capsize=3)
            ax.annotate(f"{m:.3f}", (xs, m), textcoords="offset points", xytext=(6, -3), fontsize=7, color=color)
            xs += 1
        ax.set_xticks([]); ax.set_title(f"{title} (dashed: {a} / {b} native)", fontsize=10)
        ax.set_ylabel("accuracy"); ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"New methods vs baselines, {a}→{b}: KVLingo family = same base, adapters, 500 docs, 400 steps; "
                 f"only the training target differs", fontsize=11, y=1.02)
    out = PLOTS / f"methods_{a}-{b}.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}  methods drawn: {drawn}")


def docs_plot(a: str, b: str) -> None:
    """needle_<A>-<B>_ntrain_sweep.png: learned-stage n_docs sweeps on the dense 16k base (screen set,
    pooled over 1k/8k/16k/32k). KVLingo: distillation docs (rank 16, 400 steps). HeteroFold: attention-
    calibration docs (1k-token docs); its base-only map (0 calibration docs) is the dashed line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = "@fineweb-16k-s16"
    series = [("kvlingo-ridge-50x16k-distill-Nx1k", "#06d6a0", "D", {n: f"kv_r16_d{n}{D}" for n in (50, 200, 500, 1000)}),
              ("heterofold-recolor-50x16k-calib-Nx1k", "#118ab2", "o", {n: f"hf_d{n}_cs1k{D}" for n in (50, 200, 500)})]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, idx, yl in ((axes[0], 0, "needle accuracy (screen, pooled 1k–32k)"), (axes[1], 1, "mean log p(correct digit)")):
        ax.axhline(np.mean([v[idx] for v in _pool([rows_native(b, x) for x in NEEDLE2]).values()]), color="0.1",
                   lw=1.5, ls="-", label=f"G→G native {b}")
        base = _pool([rows_transfer(f"hf_d50_nocal{D}", a, b, x) for x in NEEDLE2])
        if base:
            ax.axhline(np.mean([v[idx] for v in base.values()]), color="#7209b7", ls="--", lw=1.5,
                       label="heterofold-recolor-50x16k (no calib, N=0)")
        rl = _pool([rows_transfer("ridge16k_s16", a, b, x) for x in NEEDLE2])
        if rl:
            ax.axhline(np.mean([v[idx] for v in rl.values()]), color="#f4a261", ls=":", lw=1.5,
                       label="ridge-50x16k (no learned stage)")
        for label, color, marker, pts in series:
            xs, ys, err = [], [], [[], []]
            for n, cfg in pts.items():
                r = _pool([rows_transfer(cfg, a, b, x) for x in NEEDLE2])
                if not r:
                    continue
                vals = np.array([v[idx] for v in r.values()], dtype=float)
                m = float(np.nanmean(vals)); lo, hi = ci(vals[~np.isnan(vals)])
                xs.append(n); ys.append(m); err[0].append(m - lo); err[1].append(hi - m)
            if xs:
                ax.errorbar(xs, ys, yerr=err, fmt="-" + marker, color=color, capsize=3, ms=7, label=label)
                for x_, y_ in zip(xs, ys):
                    ax.annotate(f"{y_:.3f}" if idx == 0 else f"{y_:.2f}", (x_, y_), textcoords="offset points",
                                xytext=(6, 5), fontsize=7, color=color)
        ax.set_xscale("log"); ax.set_xticks([50, 200, 500, 1000]); ax.set_xticklabels(["50", "200", "500", "1000"])
        ax.set_xlabel("N = documents in the learned stage (FineWeb, 1k tokens each)"); ax.set_ylabel(yl); ax.grid(True, alpha=0.25)
    axes[0].set_title(f"needle {a}→{b}: learned-stage docs sweep (dense 16k base, 50 base docs)")
    axes[1].legend(loc="lower left", fontsize=8)
    out = PLOTS / f"needle_{a}-{b}_ntrain_sweep.png"
    fig.tight_layout(); fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


def plots(a: str, b: str, cfgs: list[str]) -> None:
    """needle v2 screening: accuracy (top) and log p(correct digit) (bottom) vs context length, one
    column per family (HeteroFold variants | KVLingo variants), natives in grey, ridge for reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    lens = [int(x.split("_")[1][:-1]) for x in NEEDLE2]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    cols = (("ridge", "hf", "hf4k"), ("ridge", "kv"))
    for col, fam_set in enumerate(cols):
        chosen = [c for c in cfgs if parse(c)["family"] in fam_set]
        for row, idx in enumerate((0, 1)):
            ax = axes[row][col]
            for tag, model, shade in (("S→S", a, "0.6"), ("G→G", b, "0.1")):
                per = [rows_native(model, x) for x in NEEDLE2]
                ys = [np.nanmean([v[idx] for v in d.values()]) if d else np.nan for d in per]
                ax.plot(lens, ys, "-", color=shade, lw=2.4, label=f"{tag} native {model}")
            for i, cfg in enumerate(chosen):
                per = [rows_transfer(cfg, a, b, x) for x in NEEDLE2]
                if not any(per):
                    continue
                fam = parse(cfg)["family"]
                color = {"ridge": "#eb6834", "hf4k": "#118ab2"}.get(fam) or \
                    (plt.cm.RdPu if fam == "hf" else plt.cm.Greens)(0.35 + 0.6 * (i + 1) / (len(chosen) + 1))
                ys = [np.nanmean([v[idx] for v in d.values()]) if d else np.nan for d in per]
                ax.plot(lens, ys, "-o", color=color, lw=1.7, ms=5, label=cfg)
            ax.set_xscale("log", base=2); ax.set_xticks(lens); ax.set_xticklabels([f"{l}k" for l in lens])
            ax.grid(True, alpha=0.25)
            if idx == 0:
                ax.axhline(0.1, ls=":", color="0.6"); ax.set_ylim(-0.03, 1.05)
                ax.set_title(f"needle v2 {a}→{b}: " + ("HeteroFold sweep" if col == 0 else "KVLingo sweep"))
            else:
                ax.axhline(np.log(0.1), ls=":", color="0.6"); ax.set_xlabel("context length")
            ax.legend(fontsize=7, loc="lower left")
    axes[0][0].set_ylabel("accuracy (40 rows/length)"); axes[1][0].set_ylabel("mean log p(correct digit)")
    fig.tight_layout(); out = PLOTS / f"needle2_{a}-{b}_sweep1006.png"
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig); print(f"wrote {out}")


def require(cfg: str, a: str, b: str) -> None:
    c = parse(cfg)
    digest = sel_digest(a, b, c["method"], c["calib"])
    if digest is None:
        print(f"REQUIRE FAILED: no selected {c['method']} mapper for {cfg} ({c['calib']}) {a}->{b}", flush=True)
        raise SystemExit(1)
    # the selection file alone is not enough: the eval must FIND that mapper (file present, sha256 ok, same
    # digest), otherwise evaluate-benchmark silently refits it (happened after the Lambda->RunPod move)
    from kvt import store
    from kvt.calibration import CALIBRATIONS

    spec = CALIBRATIONS[c["calib"]]
    rec = store.find(a, b, lam=0.01, stride=spec.capture_stride, standardize=False, calib_key=spec.key(),
                     method=c["method"])
    if rec is None or rec.digest != digest:
        print(f"REQUIRE FAILED: selected mapper for {cfg} {a}->{b} not loadable from the store "
              f"({'missing/stale' if rec is None else 'digest ' + rec.digest[:12] + ' != ' + digest[:12]})", flush=True)
        raise SystemExit(1)


def default_cfgs() -> list[str]:
    seen = list(BASELINES)
    jobs = Q / "jobs.txt"
    if jobs.exists():
        for line in jobs.read_text().splitlines():
            if line and not line.startswith("#"):
                cfg = line.split("\t", 1)[0].split("__", 1)[0]
                try:
                    parse(cfg)
                except SystemExit:  # non-config jobs (e.g. posdrift diagnostics)
                    continue
                if cfg not in seen:
                    seen.append(cfg)
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "require", "summary", "plots", "delta", "abspos", "qadelta", "n2", "n2c", "qonly", "final_needle", "docs_plot", "scaling_plot", "methods_plot", "scaling_evals_plot", "matched_plot"])
    ap.add_argument("cfgs", nargs="*")
    ap.add_argument("--pair", default="1.7B-4B")
    ap.add_argument("--what", default="fit,needle")
    ap.add_argument("--ref", default="A", help="qadelta reference: A, B or a cfg id")
    ap.add_argument("--long", default="", help="qadelta: comma-separated long-QA benchmarks (default: the original 3)")
    ap.add_argument("--set", default="n2", choices=["n2", "n2c"], help="needle set for delta")
    args = ap.parse_args()
    if args.long:
        global LONG
        LONG = args.long.split(",")
    a, b = args.pair.split("-")
    if args.cmd == "jobs":
        for cfg in args.cfgs:
            for line in job_lines(cfg, a, b, args.what.split(",")):
                print(line)
    elif args.cmd == "require":
        require(args.cfgs[0], a, b)
    elif args.cmd == "qadelta":
        qadelta_cmd(args.cfgs, a, b, ref=args.ref)
    elif args.cmd == "abspos":
        abspos_cmd(args.cfgs, a, b)
    elif args.cmd == "delta":
        delta_cmd(args.cfgs[0], args.cfgs[1], a, b, NEEDLE2 if args.set == "n2" else NEEDLE2C)
    elif args.cmd in ("n2", "n2c"):
        print("\n".join(needle2_table(a, b, args.cfgs, NEEDLE2 if args.cmd == "n2" else NEEDLE2C)))
    elif args.cmd == "matched_plot":
        for method in MATCHED_METHODS:
            matched_plot(a, b, method)
    elif args.cmd == "methods_plot":
        methods_plot(a, b)
    elif args.cmd == "scaling_evals_plot":
        scaling_evals_plot(a, b)
    elif args.cmd == "scaling_plot":
        scaling_plot(a, b)
    elif args.cmd == "docs_plot":
        docs_plot(a, b)
    elif args.cmd == "final_needle":
        final_needle(a, b, args.cfgs)
    elif args.cmd == "qonly":
        qonly_cmd(args.cfgs, a, b)
    elif args.cmd == "summary":
        print(summary(a, b, args.cfgs or default_cfgs()))
    else:
        plots(a, b, args.cfgs or default_cfgs())


if __name__ == "__main__":
    main()
