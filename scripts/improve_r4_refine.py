"""Improve round 4: write map ``sup1k_s1_tok_aout`` = the canonical stage-1 map ``sup1k_s1_tok`` with its attention
k / v refined for attention output (``stage1.attn_refine``, :mod:`kvt.methods.attn_refine`). W0 = the s1 map on hot disk
(no stats pass, no ridge re-solve); every other slot is copied bit-identical. Writes ``maps/<pair>/<run_key>/`` under
the new recipe's run key, so the pipeline's map step is done and only its eval runs.

    python scripts/improve_r4_refine.py [--sanity-only] [--docs N --heldout M]   (smaller: dry runs only)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

PAIR = "qwen3.5-4b__qwen3.8-27b"
BASE, NEW = "sup1k_s1_tok", "sup1k_s1_tok_aout"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity-only", action="store_true", help="capture doc 0 with the sanity check, print L, exit")
    ap.add_argument("--docs", type=int, default=None, help="dry run: fewer train docs (never writes the map)")
    ap.add_argument("--heldout", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    from kvt import paths
    from kvt.config.keys import plain
    from kvt.config.schema import SpeedConfig
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.methods import attn_refine as ar
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.store import atomic

    ctx = config_context((PAIR,), (BASE, NEW))
    pair = ctx.pairs[PAIR]
    fb, fn = fit_inputs(ctx, PAIR, BASE), fit_inputs(ctx, PAIR, NEW)
    cfg = fn.method.stage1.attn_refine
    assert cfg is not None
    ref = map_ref(pair, fb.run_key)
    assert ref is not None, f"{BASE} ({fb.run_key}) not on hot"
    rkey = fn.run_key
    log(f"base {BASE} run key {fb.run_key} digest {ref[1]}; new {NEW} run key {rkey}; cfg {cfg}")
    assert fb.docs.sha == fn.docs.sha
    out_rec = paths.hot(paths.map_record_rel(PAIR, rkey))
    dry = a.docs is not None or a.heldout is not None or a.sanity_only
    if out_rec.exists() and not dry:
        log(f"{out_rec} exists: nothing to do")
        return 0
    n_tr = cfg.n_docs if a.docs is None else a.docs
    n_ho = cfg.n_heldout if a.heldout is None else a.heldout
    train = [tuple(d.ids) for d in list(fn.docs.train)[:n_tr]]
    held = [tuple(d.ids) for d in list(fn.docs.select)[:n_ho]]
    log(f"docs: {len(train)} train ({sum(map(len, train))} tokens), {len(held)} held-out "
        f"({sum(map(len, held))} tokens)")

    t0 = time.time()
    base = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, fb.run_key)))
    assert base.digest() == ref[1]
    log(f"base map loaded in {time.time() - t0:.0f}s")
    dev = a.device
    speed = SpeedConfig(prefill_chunk=8192)
    t0 = time.time()
    src = registry.load(ctx.models[pair.source], Placement((dev,)), speed=speed)
    tokfeat.enable(src, "embed_t_tm1")
    tgt = registry.load(ctx.models[pair.receiver], Placement((dev,)), speed=speed)
    log(f"models loaded in {time.time() - t0:.0f}s; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    if a.sanity_only:
        geo = ar.receiver_geometry(tgt)
        layers = ar.attention_layers(base)
        src_inputs = sorted({i for lm in layers for i in (*lm.k.inputs, *lm.v.inputs)})
        ids = train[0]
        qpos = ar.query_positions(len(ids), cfg.queries_per_doc, cfg.query_min, cfg.seed * 100003)
        doc, errs = ar.capture_doc(src, tgt, ids, src_inputs=src_inputs, layers=[lm.layer for lm in layers],
                                   qpos=qpos, chunk=8192, geo=geo, check=True)
        assert errs is not None
        log(f"geometry {geo.hq}q/{geo.hkv}kv x {geo.d}, scale {geo.scale}; sanity rel err max {max(errs.values()):.2e}: "
            + " ".join(f"L{l}={e:.1e}" for l, e in errs.items()))
        emb = tokfeat.table(src).detach().to(dev)
        tok = ar.token_block(doc, emb, torch.device(dev))
        with torch.no_grad():
            for lm in layers:
                Xk = ar.doc_features(doc, lm.k, tok, torch.device(dev))
                Xv = ar.doc_features(doc, lm.v, tok, torch.device(dev))
                L = float(ar.layer_loss(doc, lm.layer, Xk, Xv, (lm.k.W.to(dev), None), (lm.v.W.to(dev), None), geo,
                                        torch.device(dev)))
                log(f"ridge init L{lm.layer} attention-output L = {L:.4f}")
        log("SANITY " + ("PASS" if max(errs.values()) < 1e-2 else "FAIL"))
        return 0

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    final, rec = ar.run(base, cfg, src, tgt, train, held, chunk=8192, log=log)
    if dry:
        log("dry run: map not written")
        print(json.dumps({k: v for k, v in rec.items() if k != "epochs"}, indent=1, default=str))
        return 0
    del src, tgt
    torch.cuda.empty_cache()
    # DeltaNet slots bit-identical to s1
    by = {(m.target_layer, m.target_slot): m for m in base.layers}
    for m in final.layers:
        if m.target_slot not in ar.SLOTS:
            assert m is by[(m.target_layer, m.target_slot)]
    s1rec = json.loads(paths.hot(paths.map_record_rel(PAIR, fb.run_key)).read_text())
    method = plain(fn.method)
    final = final.with_meta(run_key=rkey, map_name=NEW, method=method)
    digest = final.digest()
    record = dict(s1rec)
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    record.update({"run_key": rkey, "map_name": NEW, "override": plain(pair.maps[NEW].override), "method": method,
                   "digest": digest,
                   "stage1": {**s1rec["stage1"], "attn_refine": rec, "attn_refine_base": {
                       "map": BASE, "run_key": fb.run_key, "digest": ref[1],
                       "note": "W0 = this map's k / v; every other slot copied bit-identical (no stats, no re-solve)"}},
                   "provenance": {**s1rec.get("provenance", {}), "started": started,
                                  "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                  "script": "scripts/improve_r4_refine.py", "commit": commit}})
    t0 = time.time()
    final.save(paths.hot(paths.map_file_rel(PAIR, rkey)))
    atomic.write_json_atomic(out_rec, record)
    log(f"wrote {NEW} map {rkey} digest {digest} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
