"""Time ONE held-out doc of the stage-1 nu sweep (kvt.methods.nrmse._run, the same code path as the running sweep:
6 candidate maps nu 1..6, NRMSE + boundary NLL) in a fresh process (fused causal-conv1d kernel), plus its pieces:
both captures, the host->device staging of the 6 maps, and the per-map mapped-cache + decode. Compares the doc's
boundary NLL per map with the sweep's own held-out checkpoint (torch-fallback conv). Writes <out>/timing.json."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import torch

from kvt.config.keys import h16, job_key
from kvt.config.schema import SpeedConfig
from kvt.fit import BASE_MAP, NU_SWEEP_FORMAT, Models, _stage1_context, config_context, fit_inputs, stage1_key

from kvt.maps.artifact import SlotMap
from kvt.methods import nrmse
from kvt.stats.capture import doc_slots
from kvt.store.checkpoint import Checkpoint

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k"


def sync() -> None:
    torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nus", default="1,2,3,4,5,6")
    ap.add_argument("--doc", type=int, default=0)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="scratchpads/qwen35/results")
    a = ap.parse_args()
    nus = tuple(int(x) for x in a.nus.split(","))
    fi = fit_inputs(config_context((PAIR,)), PAIR, MAP)
    s1 = fi.method.stage1
    keys = {nu: stage1_key(fi.ctx, replace(s1, nu=nu), fi.src, fi.tgt, fi.schemes, fi.docs.sha, fi.stats_key)
            for nu in nus}
    t = time.time()
    maps = {f"nu{nu}:none": SlotMap.load(Checkpoint(job_key("stage1", keys[nu], {}), {"docs": fi.docs.sha},
                                                    owner=keys[nu]).root / BASE_MAP) for nu in nus}
    t_load = time.time() - t
    gib = sum(lm.W.numel() * lm.W.element_size() for m in maps.values() for lm in m.layers) / 2**30
    # the sweep's own per-doc NLLs (its held-out checkpoint)
    owner = h16({"format": NU_SWEEP_FORMAT, "stage1": [keys[nu] for nu in nus]})
    got = Checkpoint(job_key("stage1", owner, {}), {"docs": fi.docs.sha}, owner=owner).load("heldout-nu-sweep")
    sweep_nll = {}
    if got is not None:
        for k, st in got[1]["maps"].items():
            sweep_nll[k] = nrmse.Heldout.of_state(st).nlls[a.doc]
    models = Models(fi, SpeedConfig().over(fi.pair.speed), train=False, devices=None)
    src, tgt = models()
    one = replace(fi.docs, select=(fi.docs.select[a.doc],))
    fi1 = replace(fi, docs=one)
    tkey = h16({"timing": a.label, "t": time.time()})
    ck = Checkpoint(job_key("stage1", tkey, {}), {"docs": one.sha}, owner=tkey)
    ctx, _ = _stage1_context(fi1, models, ck, speed=SpeedConfig().over(fi.pair.speed), log=print)
    ids = torch.tensor([list(one.select[0].ids)], dtype=torch.long)
    res: dict[str, object] = {"label": a.label, "doc": a.doc, "doc_tokens": ids.shape[1], "maps_gib": gib,
                              "map_load_s": t_load}
    # warm-up (kernels / allocator), then the pieces
    with torch.no_grad():
        doc_slots(src, ids[:, :4096], stride=1)
        doc_slots(tgt, ids[:, :4096], stride=1)
        sync()
        for nm, m in (("capture_src_s", src), ("capture_tgt_s", tgt)):
            t = time.time()
            x = doc_slots(m, ids, stride=1)
            sync()
            res[nm] = time.time() - t
            del x
        t = time.time()
        for m in maps.values():
            d = m.to(src.input_device)
            sync()
            del d
        res["stage_all_maps_h2d_s"] = time.time() - t
    torch.cuda.empty_cache()
    done: Future[dict[str, str]] = Future()
    done.set_result({k: "" for k in maps})
    out = {k: nrmse.Heldout() for k in maps}
    sync()
    t = time.time()
    nrmse._run(maps, ctx, out, done, range(0, 1), name=f"heldout-timing-{a.label}", tag=f"timing-{a.label}",
               nll=True, stride=1)
    sync()
    res["heldout_doc_s"] = time.time() - t
    res["nll"] = {k: h.nlls[0] for k, h in out.items()}
    res["nrmse"] = {k: h.nrmse() for k, h in out.items()}
    res["sweep_nll_same_doc"] = sweep_nll
    res["nll_minus_sweep"] = {k: res["nll"][k] - sweep_nll[k] for k in sweep_nll if k in res["nll"]}  # type: ignore[index]
    print(json.dumps(res, indent=1))
    p = Path(a.out)
    p.mkdir(parents=True, exist_ok=True)
    (p / f"timing_{a.label}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
