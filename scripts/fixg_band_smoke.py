"""fixmaps-gemma R10 GPU smoke of the band oracle (``ArmId.native_layers``) on the vLLM export path: the rows a vLLM
step ships (``receiver.cache_rows(MappedPrefix.build(...))``, real HF receiver on this GPU) for the shortest ``--ids``
item. Inside the band every slot's rows equal the all-globals natg build's, outside it the plain map's (expect max |diff|
0 or build noise).

    CUDA_VISIBLE_DEVICES=0 python scripts/fixg_band_smoke.py --ids /root/kvt/fixg/screen20_docmath_ids.txt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import torch

PAIR = "gemma-4-e4b__gemma-4-31b"
MAP = "sup1k_tad_nu4_p128_tok"
BANDS = {"A": (5, 11, 17, 23, 29), "B": (35, 41, 47, 53, 59)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    a = ap.parse_args()

    from kvt import paths
    from kvt.config.load import load_vllm_servers
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId, oracle_label
    from kvt.evals.benches import bench as get_bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context
    from kvt.maps.artifact import SlotMap

    ctx = config_context((PAIR,), (MAP,))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[PAIR]
    key = "b8437603d47f1de5"
    dig = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, key))).digest()
    plain = ArmId(kind="mapped", label=f"map:{MAP}", model=pair.receiver,
                  backend=BackendId(kind="vllm", server=load_vllm_servers()["gemma-4-31b-b300g1"]), source=pair.source, pair=PAIR,
                  map_digest=dig, map_dtype=spec.map_dtype, map_run_key=key)
    band = replace(plain, label=oracle_label(plain.label, ("k_g",), layers=BANDS["B"]), native_slots=("k_g",),
                   native_layers=BANDS["B"])
    loaded = load_arm(spec, band, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules)
    rec, tok = loaded.decoder, loaded.tok
    print("receiver", type(rec).__name__, "weightless", getattr(rec, "weightless", False), rec.input_device)
    want = set(open(a.ids).read().split())
    items = [it for it in eval_items(spec, get_bench(spec.bench), "eval", rules=ctx.rules) if it.id in want]
    prompts = [build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False) for it in items]
    p = min(prompts, key=lambda q: q.context_len)
    ids = tuple(p.ids[:p.context_len])
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    print("item T", len(ids), "slots", [(s.name, s.layers[:3], len(s.layers)) for s in rec.cache.slots])

    def rows(native, layers):  # noqa: ANN001, ANN202
        mp = MappedPrefix(key="smoke", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                          map_dtype=plain.map_dtype, head=head, native=native, layers=layers)
        with torch.inference_mode():
            return rec.cache_rows(mp.build(rec, 8192), len(ids))

    base, nat = rows(None, None), rows(("k_g",), None)
    ok = True
    for tag, lay in BANDS.items():
        got = rows(("k_g",), lay)
        res = {}
        for name, per in got.items():
            for i, x in enumerate(per):
                if x is None:
                    continue
                ref_in, ref_out = nat[name][i], base[name][i]
                d_nat = float((x.float() - ref_in.float()).abs().max())
                d_map = float((x.float() - ref_out.float()).abs().max())
                rel = float((ref_out.float() - ref_in.float()).norm() / ref_in.float().norm())
                res[f"{name}L{i}"] = (round(d_nat, 4), round(d_map, 4), round(rel, 3))
                if name.endswith("_g") or "g" == name[-1]:
                    good = (d_nat == 0) if i in lay else (d_map == 0)
                    ok &= good
        print(tag, json.dumps(res), flush=True)
    print("SMOKE PASS" if ok else "SMOKE CHECK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
