"""fixq J1: held-out per-layer NRMSE of a map's attention k / v on the stage-1 SELECT docs (generic, held out of the
moments), uncentered |x - n| / |n| and centered |x - n| / |n - mu| (mu = per-head native mean over each doc's rows).
Sums pooled over docs per layer. Rows from the oracle build path (``MappedPrefix(native=("k", "v"))``), as
fixq_slot_gate.py; no chat head.

    CUDA_VISIBLE_DEVICES=1 python scripts/fixq_s1_heldout.py --arm-map sup1k_s2_tok --label s1 \\
        --map-file /root/kvt/resume/.../stage1_map.safetensors --out /root/kvt/fixq/j1/heldout_s1.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

PAIR = "qwen3.5-4b__qwen3.8-27b"
BANDS = {"3-31": range(3, 32), "35-63": range(35, 64)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-map", required=True, help="fitted recipe whose arm loads source + receiver (+ its taps)")
    ap.add_argument("--map-file", default="", help="evaluate this SlotMap file instead of the arm's map")
    ap.add_argument("--docs-of", default="sup1k_s1_tok", help="recipe whose stage-1 select docs are scored")
    ap.add_argument("--n-docs", type=int, default=0, help="first N select docs (0 = all)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.run import MAP_DTYPES, load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import bridge
    from kvt.maps.artifact import SlotMap

    pieces: list[dict] = []
    orig = bridge._put_native

    def spy(mapped, native, *args, **kw):  # noqa: ANN001, ANN202
        pieces.append({k: {i: (x.detach().clone(), native[k][i][:, -int(x.shape[1]):].to(x.device).clone())
                           for i, x in enumerate(mapped[k]) if x is not None} for k in native if k in mapped})
        orig(mapped, native, *args, **kw)

    bridge._put_native = spy

    ctx = config_context((PAIR,), tuple(dict.fromkeys((a.arm_map, a.docs_of))))
    pair = ctx.pairs[PAIR]
    spec = ctx.evals.evals["gsminf@on"]
    docs = fit_inputs(ctx, PAIR, a.docs_of).docs
    select = list(docs.select[:a.n_docs] if a.n_docs else docs.select)
    ref = map_ref(pair, fit_inputs(ctx, PAIR, a.arm_map).run_key)
    assert ref is not None, f"{a.arm_map} not fitted"
    arm = ArmId(kind="mapped", label=f"map:{a.arm_map}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=ref[1], map_dtype=spec.map_dtype, map_run_key=ref[0])
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      tokens=70_000)
    rec = loaded.decoder
    slot_map, map_name = loaded.slot_map, f"{a.arm_map} ({ref[0]})"
    if a.map_file:
        src = loaded.source
        slot_map = SlotMap.load(Path(a.map_file)).shard(getattr(rec, "tp", None))
        slot_map = slot_map.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[arm.map_dtype])
        map_name = a.map_file
        del loaded.slot_map
    layers, nkv = tuple(rec.attn_layers), rec.n_kv
    print(f"{a.label}: map {map_name}; {len(select)} select docs of {docs.spec} (sha {docs.sha}); layers {layers}",
          flush=True)
    sums = {i: {s: [0.0, 0.0, 0.0] for s in ("k", "v")} for i in layers}   # err^2, ref^2, centered ref^2
    t0 = time.time()
    for j, d in enumerate(select):
        ids = tuple(d.ids)
        pieces.clear()
        with torch.inference_mode():
            mp = MappedPrefix(key=f"select{j}|heldout", ids=ids, source=loaded.source, slot_map=slot_map,
                              map_dtype=arm.map_dtype, head=None, native=("k", "v"))
            mp.build(rec, 8192)
            for i in layers:
                for s in ("k", "v"):
                    x = torch.cat([pc[s][i][0] for pc in pieces], 1)[0].double()
                    n = torch.cat([pc[s][i][1].to(x.device) for pc in pieces], 1)[0].double()
                    assert x.shape[0] == len(ids), (x.shape, len(ids))
                    t, w = x.shape
                    nh = n.reshape(t, nkv, w // nkv)
                    acc = sums[i][s]
                    acc[0] += float(((x - n) ** 2).sum())
                    acc[1] += float((n ** 2).sum())
                    acc[2] += float(((nh - nh.mean(0, keepdim=True)) ** 2).sum())
        pieces.clear()
        torch.cuda.empty_cache()
        if j % 8 == 7 or j == len(select) - 1:
            print(f"{a.label}: {j + 1}/{len(select)} docs ({time.time() - t0:.0f}s)", flush=True)
    per = {i: {s: {"nrmse": (v[0] / v[1]) ** .5, "nrmse_c": (v[0] / v[2]) ** .5} for s, v in sl.items()}
           for i, sl in sums.items()}
    band = {b: {f"{s}{suf}": (sum(sums[i][s][0] for i in layers if i in r)
                              / sum(sums[i][s][1 if suf == "" else 2] for i in layers if i in r)) ** .5
                for s in ("k", "v") for suf in ("", "_c")} for b, r in BANDS.items()}
    for i in layers:
        print(f"{a.label} L{i}: k {per[i]['k']['nrmse']:.3f}/{per[i]['k']['nrmse_c']:.3f} "
              f"v {per[i]['v']['nrmse']:.3f}/{per[i]['v']['nrmse_c']:.3f}", flush=True)
    print(f"{a.label} pooled: " + "; ".join(f"{b} " + " ".join(f"{m} {x:.3f}" for m, x in v.items())
                                          for b, v in band.items()), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"label": a.label, "map": map_name, "docs": docs.spec, "docs_sha": docs.sha,
                                       "n_docs": len(select), "layers": per, "bands": band, "sums": sums},
                                      indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
