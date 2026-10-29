"""fixmaps-gemma round 4 GPU smoke: the map-side gain (``ArmId.map_gain``, ``kvt.maps.bridge._apply_gain``) on the
canonical Gemma-4-E4B -> Gemma-4-31B map's mapped k_g rows, vs R3's oracle op scale (``native_op="scale"``).

Per item (the shortest and one 64k+ id of ``--ids``), builds the receiver's prefix cache as the eval does
(``MappedPrefix.build``) for: plain map; gain 1.5 (one-shot build, the HF eval path); gain 1.5 streamed in 8192-token
ranges (the vLLM export's path); R3's oracle scale 1.5. A one-token question forward on each cache captures every
layer's cached post-RoPE keys / values (the registered ``kvt_gemma4`` attention function, wrapped). Reports per
global layer: RMS(k_gain) / RMS(k_plain) on the mapped rows (expect = gain), max |diff| on the native head rows
(expect 0), value rel diff vs plain (expect ~0: v = v_norm(k_g / w) is scale-invariant), gain vs oracle-scale key rel
diff (expect bf16 noise), and the sliding layers' keys / values vs plain (expect equal).

    CUDA_VISIBLE_DEVICES=2 python scripts/fixg_r4_smoke.py --ids /root/kvt/fixg/screen20_docmath_ids.txt \\
        --out /root/kvt/fixg/r4/smoke.jsonl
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
GAIN = 1.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-min", type=int, default=64000)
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
                source=pair.source, pair=PAIR, map_digest=sm0.digest(), map_dtype=spec.map_dtype, map_run_key=key)
    del sm0
    t0 = time.time()
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      devices=("cuda:0",))
    src, dec = loaded.source, loaded.decoder
    full = sorted(dec.lay.full)
    out = open(a.out, "a")

    def emit(rec: dict) -> None:
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec)[:600], flush=True)

    emit({"kind": "loaded", "secs": round(time.time() - t0), "global_layers": full})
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
    variants = [("plain", dict(), None), ("gain", dict(gain=GAIN, gain_slots=("k_g",)), None),
                ("gain_stream", dict(gain=GAIN, gain_slots=("k_g",)), 8192),
                ("oracle_x1.5", dict(native=("k_g",), op="scale", tau=GAIN), None)]
    for it, p in pick:
        ctx_ids, q = list(p.ids[:p.context_len]), list(p.ids[p.context_len:])
        head = head_ids(spec, loaded.model, loaded.tok, p.thinking)
        T, hd = len(ctx_ids), len(head)
        qids = torch.tensor([q[:1]], dtype=torch.long, device=dev)
        qpos = torch.tensor([[T]], device=dev)
        kv = {}
        with torch.inference_mode():
            for lab, kw, chunk in variants:
                t1 = time.time()
                pre = MappedPrefix(key="x", ids=tuple(ctx_ids), source=src, slot_map=loaded.slot_map,
                                   map_dtype=spec.map_dtype, head=tuple(head), **kw)
                cache = pre.build(dec, chunk)
                st["on"], st["kv"] = True, {}
                dec.forward(qids, cache, position_ids=qpos)
                st["on"] = False
                kv[lab] = st["kv"]
                del cache
                torch.cuda.empty_cache()
                emit({"kind": "built", "item": it.id, "T": T, "arm": lab, "secs": round(time.time() - t1, 1)})
        base = kv["plain"]
        for lab in ("gain", "gain_stream", "oracle_x1.5"):
            per = {}
            for li in sorted(base):
                kp, vp = base[li][0].float(), base[li][1].float()
                kg, vg = kv[lab][li][0].float(), kv[lab][li][1].float()
                n = kp.shape[1]
                if li in full:   # rows [0, T) cached context (head rows first), row T = the question token
                    m = slice(hd, T)
                    per[li] = {"rms_ratio": round(float(kg[:, m].pow(2).mean().sqrt() / kp[:, m].pow(2).mean().sqrt()), 5),
                               "head_k_maxdiff": float((kg[:, :hd] - kp[:, :hd]).abs().max()),
                               "v_rel": round(float((vg[:, :T] - vp[:, :T]).norm() / vp[:, :T].norm()), 6)}
                else:            # sliding layers: windowed cache, must be untouched
                    per[li] = {"k_rel": round(float((kg - kp).norm() / kp.norm()), 6),
                               "v_rel": round(float((vg - vp).norm() / vp.norm()), 6), "rows": n}
            if lab != "gain":
                ref = kv["gain"]
                for li in full:
                    kr, ko = ref[li][0][:, :T].float(), kv[lab][li][0][:, :T].float()
                    per[li]["vs_gain_k_rel"] = round(float((ko - kr).norm() / kr.norm()), 6)
                    per[li]["vs_gain_head_maxdiff"] = float((ko[:, :hd] - kr[:, :hd]).abs().max())
            g = [per[li] for li in full]
            sw = [per[li] for li in per if li not in full]
            summ = {"rms_ratio_min": min(x["rms_ratio"] for x in g), "rms_ratio_max": max(x["rms_ratio"] for x in g),
                    "head_k_maxdiff": max(x["head_k_maxdiff"] for x in g), "v_rel_max": max(x["v_rel"] for x in g),
                    "sliding_k_rel_max": max(x["k_rel"] for x in sw), "sliding_v_rel_max": max(x["v_rel"] for x in sw)}
            if lab != "gain":
                summ["vs_gain_k_rel_max"] = max(x["vs_gain_k_rel"] for x in g)
                summ["vs_gain_head_maxdiff"] = max(x["vs_gain_head_maxdiff"] for x in g)
            emit({"kind": "check", "item": it.id, "T": T, "head": hd, "arm": lab, "summary": summ,
                  "global": {li: per[li] for li in full}})
        del kv, base
    emit({"kind": "done", "secs": round(time.time() - t0)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
