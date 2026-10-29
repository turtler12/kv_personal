"""fixmaps-gemma round 2 (optional diagnostic): global-layer attention-output error on docmath items per oracle blend.

For the first ``--n`` docmath@on eval items (eval order) of ``--ids``, builds the receiver's prefix cache of the
context as the eval does (``MappedPrefix.build``: native head, the map, the k_g oracle splice / blend), forwards the
prompt's question rows on it, and scores the self-attention output of the 31B's 10 global layers against the same
forward on the receiver's own (native) prefill of the context: per layer ``sum (a - a_nat)^2 / sum a_nat^2`` over the
question rows (the stage-2 ``attn_out`` term's rel MSE), then the mean over layers. Variants: ``--maps`` name=run key
(mix 0 = the map as is) and, on the first map, ``--mixes`` (k_g = mapped + mix * (native - mapped); 1 = natg).
Prints one JSON line per (item, variant) and a summary line per variant.

    CUDA_VISIBLE_DEVICES=2 python scripts/fixg_r2_aout.py --ids /root/kvt/fixg/screen20_docmath_ids.txt \\
        --maps canonical=b8437603d47f1de5,aoutg=fb05ef1ec2790b7b --mixes 0.5,0.75,1.0 --n 6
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--maps", required=True, help="comma list of name=run_key (the first carries the --mixes)")
    ap.add_argument("--mixes", default="0.5,0.75,1.0")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    from kvt import paths
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MAP_DTYPES, MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench as get_bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap

    ctx = config_context((PAIR,), (MAP,))
    spec, pair = ctx.evals.evals[EVAL], ctx.pairs[PAIR]
    maps = [tuple(s.split("=", 1)) for s in a.maps.split(",")]
    mixes = [float(x) for x in a.mixes.split(",") if x]

    def digest(key: str) -> str:
        return SlotMap.load(paths.hot(paths.map_file_rel(PAIR, key))).digest()

    first_key = maps[0][1]
    arm = ArmId(kind="mapped", label=f"map:{MAP}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=digest(first_key), map_dtype=spec.map_dtype,
                map_run_key=first_key)
    t0 = time.time()
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      devices=("cuda:0",))
    src, dec = loaded.source, loaded.decoder
    assert src is not None and dec is not None
    slot_maps = {maps[0][0]: loaded.slot_map}
    for name, key in maps[1:]:
        sm = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, key)))
        assert tokfeat.map_kind(sm) == tokfeat.map_kind(loaded.slot_map)
        slot_maps[name] = sm.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[spec.map_dtype])
    full = sorted(dec.lay.full)
    print(json.dumps({"loaded_s": round(time.time() - t0), "global_layers": full}), flush=True)

    want = Path(a.ids).read_text().split()
    keep = set(want)
    bench = get_bench(spec.bench)
    items = [it for it in eval_items(spec, bench, "eval", rules=ctx.rules) if it.id in keep][:a.n]
    dev = dec.input_device

    def question_aout(cache, ctx_len: int, q: list[int]) -> dict[int, torch.Tensor]:
        ids = torch.tensor([q], dtype=torch.long, device=dev)
        pos = torch.arange(ctx_len, ctx_len + len(q), device=dev)[None]
        with dec.per_layer_capture(full, attn_out=True, attn_probs=False, hidden=False) as tr:
            dec.forward(ids, cache, position_ids=pos)
        return {i: tr.attn_out[i].detach().float()[0] for i in full}

    variants = [(name, None) for name in slot_maps] + [(maps[0][0], m) for m in mixes]
    agg: dict[str, list[float]] = {}
    per_layer_agg: dict[str, list[list[float]]] = {}
    for it in items:
        p = build_prompt(spec, it, loaded.model, loaded.tok, qonly=False)
        ctx_ids, q = list(p.ids[:p.context_len]), list(p.ids[p.context_len:])
        head = head_ids(spec, loaded.model, loaded.tok, p.thinking)
        with torch.inference_mode():
            nat_cache = dec.prefill(torch.tensor([ctx_ids], dtype=torch.long, device=dev)).cache
            ref = question_aout(nat_cache, len(ctx_ids), q)
            del nat_cache
            torch.cuda.empty_cache()
            for name, mix in variants:
                native = ("k_g",) if mix is not None else None
                pre = MappedPrefix(key="x", ids=tuple(ctx_ids), source=src, slot_map=slot_maps[name],
                                   map_dtype=spec.map_dtype, head=tuple(head), native=native,
                                   mix=None if mix in (None, 1.0) else mix)
                cache = pre.build(dec)
                got = question_aout(cache, len(ctx_ids), q)
                del cache
                torch.cuda.empty_cache()
                per = [float(((got[i] - ref[i]) ** 2).sum() / (ref[i] ** 2).sum()) for i in full]
                label = name if mix is None else f"{name}+natk_g@{mix:g}"
                agg.setdefault(label, []).append(sum(per) / len(per))
                per_layer_agg.setdefault(label, []).append(per)
                print(json.dumps({"item": it.id, "ctx": len(ctx_ids), "q": len(q), "variant": label,
                                  "attn_out": round(sum(per) / len(per), 4),
                                  "per_layer": [round(x, 3) for x in per]}), flush=True)
    for label, vals in agg.items():
        rows = per_layer_agg[label]
        print(json.dumps({"summary": label, "items": len(vals), "attn_out_mean": round(sum(vals) / len(vals), 4),
                          "per_layer_mean": [round(sum(r[j] for r in rows) / len(rows), 3)
                                             for j in range(len(full))]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
