"""Improve round 5: write map ``sup1k_s1_tok_attnh`` = ``sup1k_s1_tok`` with its attention k / v re-solved on the source
DeltaNet feature h (``stage1.route``). One partial stats pass (h+tok x receiver k / v only, the same train docs and
stride as the s1 moments), a G-block check against the stored s1 moments, the k / v ridge, the DeltaNet slots copied
bit-identical from s1, then held-out k / v NRMSE of s1 and attnh on the same select docs.

    python scripts/improve_r5_fit.py [--docs N] [--heldout M] [--skip-stats]   (--docs: dry run, never writes the map)
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

PAIR = "qwen3.5-4b__qwen3.8-27b"
BASE, NEW = "sup1k_s1_tok", "sup1k_s1_tok_attnh"
S1_STATS = "c2192dbc41db1a5c"
OUT = Path("/root/kvt/improve/r5")
SLOTS = ("k", "v")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stored_rows(path: Path, name: str, lo: int, hi: int) -> np.ndarray:
    """Rows [lo, hi) of float64 tensor ``name`` of a safetensors file, read through a memory map."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    info = head[name]
    assert info["dtype"] == "F64"
    shape = info["shape"]
    a, _b = info["data_offsets"]
    mm = np.memmap(path, dtype=np.float64, mode="r", offset=8 + n + a, shape=tuple(shape))
    return np.array(mm[lo:hi])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=None, help="dry run: first N train docs only, map not written")
    ap.add_argument("--heldout", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    from kvt import paths
    from kvt.config.keys import plain
    from kvt.config.schema import SpeedConfig
    from kvt.data.base import DocSet
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotLayerMap, SlotMap
    from kvt.methods import attn_refine as ar
    from kvt.methods.reldepth_ridge import reldepth_bands
    from kvt.methods.ridge import fit_layers, insample_sse, ridge_from_moments, stage1_rules
    from kvt.models import registry
    from kvt.models.base import CacheSpec, Placement
    from kvt.stats.capture import capture_moments, free_device_memory, join_writes
    from kvt.stats.gather import full_cache
    from kvt.store import atomic
    from kvt.store.checkpoint import Checkpoint

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ctx = config_context((PAIR,), (BASE, NEW))
    pair = ctx.pairs[PAIR]
    fb, fn = fit_inputs(ctx, PAIR, BASE), fit_inputs(ctx, PAIR, NEW)
    s1cfg, cfg = fb.method.stage1, fn.method.stage1
    assert fb.stats_key == S1_STATS, fb.stats_key
    assert fb.docs.sha == fn.docs.sha and s1cfg.docs == cfg.docs
    route = {s: fn.route[s] for s in SLOTS}
    assert route == {"k": ("h",), "v": ("h",)}, route
    assert all(fn.route[s] == fb.route[s] for s in fn.route if s not in SLOTS)
    (grp,) = fn.groups
    old_grp = next(g for g in fb.groups if g.name == grp.name)
    assert grp == old_grp, (grp, old_grp)
    ref = map_ref(pair, fb.run_key)
    assert ref is not None, f"{BASE} ({fb.run_key}) not on hot"
    rkey = fn.run_key
    log(f"base {BASE} run key {fb.run_key} digest {ref[1]} stats {fb.stats_key}; new {NEW} run key {rkey}; "
        f"group {grp.name} ({grp.n_features} features, layers {grp.layers})")
    dry = a.docs is not None
    out_rec = paths.hot(paths.map_record_rel(PAIR, rkey))
    if out_rec.exists() and not dry:
        log(f"{out_rec} exists: nothing to do")
        return 0

    stride = cfg.docs.stride
    train = fn.docs.train if a.docs is None else fn.docs.train[:a.docs]
    docs = DocSet(spec=fn.docs.spec, train=tuple(train), select=fn.docs.select, sha=fn.docs.sha)
    speed = SpeedConfig(prefill_chunk=8192, moments_device="cpu", moments_batch_docs=8, moments_checkpoint_docs=100)
    t0 = time.time()
    dev = a.device
    src = registry.load(ctx.models[pair.source], Placement((dev,)), speed=speed)
    tokfeat.enable(src, str(cfg.token_features))
    tgt = registry.load(ctx.models[pair.receiver], Placement((dev,)), speed=speed)
    log(f"models loaded in {time.time() - t0:.0f}s; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    tgt_cache = fn.tgt_cache
    if full_cache(tgt) != tgt_cache:
        log("note: the loaded receiver's full cache spec differs from the planned one (capture uses the loaded one)")

    # ---- partial stats pass: h+tok x {k, v}
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ck = Checkpoint(f"r5stats{len(train)}", {"docs": docs.sha, "stride": stride}, root=OUT / "resume")
    m = capture_moments(src, tgt, docs, route, (grp,), stride=stride, target_cov=False, ckpt=ck, speed=speed,
                        log=log, keep=True)
    join_writes()
    free_device_memory()
    assert m is not None
    gm = m.groups[grp.name]
    stats_s = time.time() - t0
    log(f"partial stats: {len(train)} docs, n = {gm.n} rows, {stats_s:.0f}s; C {[tuple(c.shape) for c in gm.C.values()]}")

    # ---- consistency: one band's G block (+ xs) vs the stored s1 moments
    check: dict[str, object] = {}
    if not dry:
        sp = paths.hot(paths.stats_moments_rel(PAIR, S1_STATS))
        lo, hi = grp.offset("h", grp.layers[6]), grp.offset("h", grp.layers[12])      # 6 h layers (source blocks 2-3)
        old = torch.from_numpy(stored_rows(sp, f"{grp.name}.G", lo, hi))
        new = gm.G[lo:hi].to("cpu", torch.float64)
        rel_g = float((new - old).norm() / old.norm())
        tok = grp.offset("tok", 0)
        rel_gt = float((new[:, tok:] - old[:, tok:]).norm() / old[:, tok:].norm())
        old_xs = torch.from_numpy(stored_rows(sp, f"{grp.name}.xs", 0, grp.n_features))
        rel_xs = float((gm.xs.cpu().double() - old_xs).norm() / old_xs.norm())
        check = {"rows": [lo, hi], "rel_G_block": rel_g, "rel_G_tok_cols": rel_gt, "rel_xs": rel_xs, "n": gm.n,
                 "bar": 1e-3}
        del old, new
        log(f"CHECK vs stored {S1_STATS}: G rows [{lo}, {hi}) rel {rel_g:.2e} (tok cols {rel_gt:.2e}), "
            f"xs rel {rel_xs:.2e}, n {gm.n}")
        if not (rel_g < 1e-3 and rel_xs < 1e-3 and gm.n == 409600):
            log("CHECK FAIL: not the same rows; stop")
            json.dump(check, open(OUT / "check.json", "w"), indent=1)
            return 3
        log("CHECK PASS")

    # ---- k / v ridge on h band + tok
    t0 = time.time()
    kv = CacheSpec(tgt_cache.n_layers, tuple(tgt_cache.slot(s) for s in SLOTS))
    bands = reldepth_bands(fn.src_cache, kv, route, (grp,), cfg.nu, cfg.nu_slot)
    dtype = stage1_rules().fit.solve_dtype
    sse: dict[tuple[str, int], tuple[float, float]] = {}

    def solve(g, idx, slot, pos, **kw):  # noqa: ANN001, ANN202
        W, xm, ym = ridge_from_moments(g, idx, slot, pos, **kw)
        sse[(slot, kv.slot(slot).layers[pos])] = insample_sse(g, idx, slot, pos, W=W, x_mean=xm, y_mean=ym)
        return W.cpu(), xm, ym

    new_layers: dict[tuple[int, str], SlotLayerMap] = {}
    for slot in kv.mapped_slots:
        for lm in fit_layers(m, route, (grp,), CacheSpec(kv.n_layers, (slot,)), bands[slot.name].__getitem__, solve,
                             lambda s: {"lam": cfg.lam, "center": cfg.center, "intercept": False,
                                        "solve_dtype": dtype}):
            new_layers[(lm.target_layer, lm.target_slot)] = lm
    train_nrmse: dict[str, object] = {}
    for slot in SLOTS:
        e = sum(v[0] for (s, _), v in sse.items() if s == slot)
        r = sum(v[1] for (s, _), v in sse.items() if s == slot)
        train_nrmse[slot] = math.sqrt(max(e, 0.0) / r)
        train_nrmse[f"{slot}_layers"] = {str(l): math.sqrt(max(v[0], 0.0) / v[1]) for (s, l), v in sorted(sse.items())
                                         if s == slot}
    solve_s = time.time() - t0
    log(f"solve {solve_s:.0f}s; train NRMSE k {train_nrmse['k']:.4f} v {train_nrmse['v']:.4f}")
    band_rec = {f"{s}{t}": [grp.layers[i] for i in b] for s in SLOTS for t, b in sorted(bands[s].items())}
    del m, gm
    free_device_memory()

    base = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, fb.run_key)))
    assert base.digest() == ref[1]
    out_layers = []
    for lm in base.layers:
        key = (lm.target_layer, lm.target_slot)
        out_layers.append(new_layers.pop(key) if lm.target_slot in SLOTS else lm)
    assert not new_layers
    from dataclasses import replace

    final = replace(base, layers=tuple(out_layers))
    for x, y in zip(base.layers, final.layers, strict=True):
        if x.target_slot not in SLOTS:
            assert x is y and torch.equal(x.W, y.W)
        else:
            assert y.inputs[0][1] == "h" and y.inputs[-1][1] == tokfeat.TOK

    # ---- held-out k / v NRMSE, s1 and attnh on the same select docs (R4 path)
    t0 = time.time()
    held = [tuple(d.ids) for d in list(fn.docs.select)[:a.heldout]]
    s1_layers, new_attn = ar.attention_layers(base), ar.attention_layers(final)
    src_inputs = sorted({i for ls in (s1_layers, new_attn) for lm in ls for i in (*lm.k.inputs, *lm.v.inputs)})
    geo = ar.receiver_geometry(tgt)
    emb = tokfeat.table(src).detach().to(dev)
    sums = {"s1": {}, "attnh": {}}
    for i, ids in enumerate(held):
        doc, _ = ar.capture_doc(src, tgt, ids, src_inputs=src_inputs, layers=[lm.layer for lm in s1_layers],
                                qpos=torch.tensor([len(ids) - 1]), chunk=8192, geo=geo, keep_native=True)
        for name, ls in (("s1", s1_layers), ("attnh", new_attn)):
            r = ar.nrmse([doc], ls, None, emb, torch.device(dev))
            for slot in SLOTS:
                for l, v in r[f"{slot}_layers"].items():
                    sums[name].setdefault(f"{slot}{l}", []).append(v)
            sums[name].setdefault("_pooled", []).append((r["k"], r["v"]))
        log(f"held-out doc {i}: s1 k {sums['s1']['_pooled'][-1][0]:.4f} v {sums['s1']['_pooled'][-1][1]:.4f} | "
            f"attnh k {sums['attnh']['_pooled'][-1][0]:.4f} v {sums['attnh']['_pooled'][-1][1]:.4f}")
        del doc
        free_device_memory()
    heldout: dict[str, object] = {}
    for name, ls in (("s1", s1_layers), ("attnh", new_attn)):
        # pooled over docs and layers: per-doc squared errors are not kept by nrmse(); report the doc-mean of the
        # per-doc pooled NRMSE and per-layer doc means
        pk = [p[0] for p in sums[name]["_pooled"]]
        pv = [p[1] for p in sums[name]["_pooled"]]
        heldout[name] = {"k": sum(pk) / len(pk), "v": sum(pv) / len(pv), "per_doc": sums[name]["_pooled"],
                         "layers": {k: sum(v) / len(v) for k, v in sums[name].items() if k != "_pooled"}}
    heldout_s = time.time() - t0
    log(f"held-out ({len(held)} docs, {heldout_s:.0f}s): s1 k {heldout['s1']['k']:.4f} v {heldout['s1']['v']:.4f} | "
        f"attnh k {heldout['attnh']['k']:.4f} v {heldout['attnh']['v']:.4f}")
    summary = {"train_nrmse": train_nrmse, "heldout_nrmse": heldout, "check": check, "bands": band_rec,
               "seconds": {"stats": stats_s, "solve": solve_s, "heldout": heldout_s}, "n_train_docs": len(train)}
    (OUT / ("summary.json" if not dry else f"summary_dry{len(train)}.json")).write_text(
        json.dumps(summary, indent=1, default=str))
    if dry:
        log("dry run: map not written")
        return 0
    del src, tgt
    free_device_memory()

    s1rec = json.loads(paths.hot(paths.map_record_rel(PAIR, fb.run_key)).read_text())
    method = plain(fn.method)
    final = final.with_meta(run_key=rkey, map_name=NEW, method=method)
    digest = final.digest()
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    record = dict(s1rec)
    record.update({"run_key": rkey, "map_name": NEW, "override": plain(pair.maps[NEW].override), "method": method,
                   "digest": digest,
                   "stage1": {**s1rec["stage1"], "route": {"k": ["h"], "v": ["h"]},
                              "attn_slots": {"bands": band_rec, "intercept": "none", "nrmse_train": train_nrmse,
                                             "nrmse_heldout": heldout, "stats_check": check,
                                             "stats": f"partial h+tok x k/v pass over the {len(train)} train docs of "
                                                      f"{S1_STATS} (stride {stride}); not kept as a stats key"},
                              "attn_base": {"map": BASE, "run_key": fb.run_key, "digest": ref[1],
                                            "note": "every DeltaNet slot copied bit-identical; k / v re-solved"}},
                   "provenance": {**s1rec.get("provenance", {}), "started": started,
                                  "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                  "script": "scripts/improve_r5_fit.py", "commit": commit}})
    t0 = time.time()
    final.save(paths.hot(paths.map_file_rel(PAIR, rkey)))
    atomic.write_json_atomic(out_rec, record)
    log(f"wrote {NEW} map {rkey} digest {digest} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
