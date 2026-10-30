"""fixmaps-gemma round 6 GPU smoke: the R5g generic overlay (kvt.maps.overlay) THEN per-layer map-side gains
(``ArmId.map_gain_layers``, ``kvt.maps.bridge._apply_gain``) on the canonical Gemma-4-E4B -> Gemma-4-31B map's k_g.

Per item (the shortest and one 64k+ id of ``--ids``), builds the receiver's prefix cache as the eval does
(``MappedPrefix.build``) for: overlay alone; overlay + per-layer gains (one-shot, the HF path); the same streamed in
8192-token ranges (the vLLM export's path); canonical x1.25 (the R4 control, overlay detached); natg (native k_g, the
reference). A one-token question forward on each cache captures every layer's cached post-RoPE keys / values. Reports
per global layer: RMS(arm) / RMS(overlay) on the mapped rows (expect g_l), head rows vs overlay and vs native (expect
0), sliding layers vs overlay (expect equal but the question row), streamed vs one-shot key rel diff, and the
realised mapped-key RMS ratio of arm / canonical x1.25 / overlay vs native.

    CUDA_VISIBLE_DEVICES=2 python scripts/fixg_r6_smoke.py --ids /root/kvt/fixg/screen20_docmath_ids.txt \
        --gains /root/kvt/fixg/r6/gains.json --out /root/kvt/fixg/r6/smoke.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

PAIR = "gemma-4-e4b__gemma-4-31b"
MAP = "sup1k_tad_nu4_p128_tok"
EVAL = "docmath@on"
OVERLAY = "/root/kvt/overlays/gemma-4-e4b__gemma-4-31b/kgmlp_generic.safetensors"
OVERLAY_SHA = "71ede71e79751c4a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-min", type=int, default=64000)
    ap.add_argument("--gains", required=True)
    a = ap.parse_args()

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from kvt import paths
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench as get_bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context
    from kvt.maps.artifact import SlotMap
    from kvt.models.gemma4 import GEMMA_IMPL

    ctx = config_context((PAIR,), (MAP,))
    spec, pair = ctx.evals.evals[EVAL], ctx.pairs[PAIR]
    key = "b8437603d47f1de5"
    sm0 = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, key)))
    arm = ArmId(kind="mapped", label=f"map:{MAP}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=sm0.digest(), map_dtype=spec.map_dtype, map_run_key=key,
                map_overlay=OVERLAY_SHA, map_overlay_path=OVERLAY)
    del sm0
    t0 = time.time()
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      devices=("cuda:0",))
    src, dec = loaded.source, loaded.decoder
    from dataclasses import replace

    ovl_map = loaded.slot_map
    canon_map = replace(ovl_map, layers=tuple(replace(m, mlp=None) for m in ovl_map.layers))   # overlay detached
    gains = {int(k): round(float(v), 4) for k, v in json.loads(Path(a.gains).read_text())["gains"].items()}
    glay = tuple(sorted(gains.items()))
    full = sorted(dec.lay.full)
    out = open(a.out, "a")

    def emit(rec: dict) -> None:
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec)[:600], flush=True)

    emit({"kind": "loaded", "secs": round(time.time() - t0), "global_layers": full, "gains": gains,
          "overlay_layers": sorted(m.target_layer for m in ovl_map.layers if m.mlp is not None)})
    assert sorted(gains) == full
    orig = ALL_ATTENTION_FUNCTIONS[GEMMA_IMPL]
    st: dict = {"on": False, "kv": {}}

    def wrapper(module, query, key, value, attention_mask, *args, **kw):
        if st["on"]:
            st["kv"][module.layer_idx] = (key[0].detach().to("cpu"), value[0].detach().to("cpu"))
        return orig(module, query, key, value, attention_mask, *args, **kw)

    ALL_ATTENTION_FUNCTIONS.register(GEMMA_IMPL, wrapper)

    want = Path(a.ids).read_text().split()
    bench = get_bench(spec.bench)
    items = [it for it in eval_items(spec, bench, "eval", rules=ctx.rules) if it.id in set(want)]
    prompts = [(it, build_prompt(spec, it, loaded.model, loaded.tok, qonly=False)) for it in items]
    prompts.sort(key=lambda x: x[1].context_len)
    longs = [x for x in prompts if x[1].context_len >= a.long_min]
    pick = [prompts[0], longs[len(longs) // 2] if longs else prompts[-1]]
    dev = dec.input_device
    variants = [("overlay", ovl_map, dict(), None),
                ("arm", ovl_map, dict(gain_slots=("k_g",), gain_layers=glay), None),
                ("arm_stream", ovl_map, dict(gain_slots=("k_g",), gain_layers=glay), 8192),
                ("canon_x1.25", canon_map, dict(gain=1.25, gain_slots=("k_g",)), None),
                ("natg", ovl_map, dict(native=("k_g",)), None)]
    for it, p in pick:
        ctx_ids, q = list(p.ids[:p.context_len]), list(p.ids[p.context_len:])
        head = head_ids(spec, loaded.model, loaded.tok, p.thinking)
        T, hd = len(ctx_ids), len(head)
        qids = torch.tensor([q[:1]], dtype=torch.long, device=dev)
        qpos = torch.tensor([[T]], device=dev)
        kv = {}
        with torch.inference_mode():
            for lab, smap, kw, chunk in variants:
                t1 = time.time()
                pre = MappedPrefix(key="x", ids=tuple(ctx_ids), source=src, slot_map=smap,
                                   map_dtype=spec.map_dtype, head=tuple(head), **kw)
                cache = pre.build(dec, chunk)
                st["on"], st["kv"] = True, {}
                dec.forward(qids, cache, position_ids=qpos)
                st["on"] = False
                kv[lab] = st["kv"]
                del cache
                torch.cuda.empty_cache()
                emit({"kind": "built", "item": it.id, "T": T, "arm": lab, "secs": round(time.time() - t1, 1)})
        base, nat = kv["overlay"], kv["natg"]

        def rms(x):
            return float(x.float().pow(2).mean().sqrt())

        per = {}
        for li in full:
            m = slice(hd, T)
            ko, ka, ks, kc, kn = (kv[v][li][0][:, :T] for v in ("overlay", "arm", "arm_stream", "canon_x1.25", "natg"))
            per[li] = {"g": gains[li], "arm_over_overlay": round(rms(ka[:, m]) / rms(ko[:, m]), 5),
                       "stream_over_overlay": round(rms(ks[:, m]) / rms(ko[:, m]), 5),
                       "arm_over_native": round(rms(ka[:, m]) / rms(kn[:, m]), 4),
                       "x125_over_native": round(rms(kc[:, m]) / rms(kn[:, m]), 4),
                       "overlay_over_native": round(rms(ko[:, m]) / rms(kn[:, m]), 4),
                       "arm_over_x125": round(rms(ka[:, m]) / rms(kc[:, m]), 4),
                       "head_vs_overlay": float((ka[:, :hd].float() - ko[:, :hd].float()).abs().max()),
                       "head_vs_native": float((ka[:, :hd].float() - kn[:, :hd].float()).abs().max()),
                       "stream_k_rel": round(float((ks.float() - ka.float()).norm() / ka.float().norm()), 5),
                       "v_rel_vs_overlay": round(float((kv["arm"][li][1][:, :T].float() - base[li][1][:, :T].float())
                                                       .norm() / base[li][1][:, :T].float().norm()), 6)}
        sw = {}
        for li in sorted(base):
            if li in full:
                continue
            kp, vp, kg, vg = (x.float() for x in (*base[li], *kv["arm"][li]))
            sw[li] = {"k_rel_all": float((kg - kp).norm() / kp.norm()),
                      "k_rel_noq": float((kg[:, :-1] - kp[:, :-1]).norm() / kp[:, :-1].norm()),
                      "v_rel_noq": float((vg[:, :-1] - vp[:, :-1]).norm() / vp[:, :-1].norm())}
        g = list(per.values())
        summ = {"ratio_err_max": max(abs(x["arm_over_overlay"] - x["g"]) / x["g"] for x in g),
                "stream_ratio_err_max": max(abs(x["stream_over_overlay"] - x["g"]) / x["g"] for x in g),
                "head_vs_overlay_max": max(x["head_vs_overlay"] for x in g),
                "head_vs_native_max": max(x["head_vs_native"] for x in g),
                "stream_k_rel_max": max(x["stream_k_rel"] for x in g),
                "v_rel_vs_overlay_max": max(x["v_rel_vs_overlay"] for x in g),
                "sliding_k_rel_noq_max": max(x["k_rel_noq"] for x in sw.values()),
                "sliding_v_rel_noq_max": max(x["v_rel_noq"] for x in sw.values()),
                "sliding_k_rel_all_max": max(x["k_rel_all"] for x in sw.values()),
                "mean_arm_over_native": round(sum(x["arm_over_native"] for x in g) / len(g), 4),
                "mean_x125_over_native": round(sum(x["x125_over_native"] for x in g) / len(g), 4),
                "mean_overlay_over_native": round(sum(x["overlay_over_native"] for x in g) / len(g), 4)}
        emit({"kind": "check", "item": it.id, "T": T, "head": hd, "summary": summ, "global": per})
        del kv, base, nat
    emit({"kind": "done", "secs": round(time.time() - t0)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
