"""Round-6 GPU smoke of sup1k_s2_tok_kcg16 through the eval build path (HF one-shot prefix build) on gsminf@on items.

Per item it builds the plain s2 cache and the kcg16 cache and checks: attention keys at the head rows bit-identical;
on mapped rows k_kcg - gamma_h k_s2 = (1 - gamma_h) RoPE(m_hat_h), so its per-row norm equals |1 - gamma_h| |m_hat_h|
(RoPE keeps norms); attention values and every DeltaNet tensor bit-identical to s2.

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_kcg_smoke.py --pos 0,1 --out O
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixq_tau_smoke import layer_tensors  # noqa: E402

PAIR = "qwen3.5-4b__qwen3.8-27b"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sup1k_s2_tok")
    ap.add_argument("--map", default="sup1k_s2_tok_kcg16")
    ap.add_argument("--pos", default="0,1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from kvt import paths
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import MAP_DTYPES, load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps.artifact import SlotMap
    from kvt.pipeline.steps import pair_items_of

    ctx = config_context((PAIR,), (a.base, a.map))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    ref = map_ref(pair, fit_inputs(ctx, PAIR, a.base).run_key)
    kref = map_ref(pair, fit_inputs(ctx, PAIR, a.map).run_key)
    assert ref is not None and kref is not None
    rec_k = json.loads(paths.hot(paths.map_record_rel(PAIR, kref[0])).read_text())["slot_gain"]
    arm = ArmId(kind="mapped", label=f"map:{a.base}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=ref[1], map_dtype=spec.map_dtype, map_run_key=ref[0])
    keep = set(pair_items_of(ctx, spec, PAIR, 20)[0])
    items = [it for it in eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules) if it.id in keep]
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      tokens=140_000)
    rec, tok, src = loaded.decoder, loaded.tok, loaded.source
    kmap = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, kref[0])))
    assert kmap.digest() == kref[1]
    kmap = kmap.shard(getattr(rec, "tp", None)).to(lambda m: src.layer_devices[m.inputs[0][0]],
                                                    MAP_DTYPES[arm.map_dtype])
    attn = set(rec.attn_layers)
    prompts = {it.id: build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False) for it in items}
    by = sorted(prompts, key=lambda i: prompts[i].context_len)
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    nhead = len(head)
    rows = []
    for pos in (int(x) for x in a.pos.split(",")):
        iid = by[pos]
        p = prompts[iid]
        ids = tuple(p.ids[:p.context_len])
        t = time.time()
        row: dict = {"id": iid, "pos": pos, "ctx": len(ids), "head_rows": nhead}
        with torch.inference_mode():
            plain = MappedPrefix(key=f"{iid}|map", ids=ids, source=src, slot_map=loaded.slot_map,
                                 map_dtype=arm.map_dtype, head=head).build(rec, 8192)
            base = {k: v.clone() for k, v in layer_tensors(plain).items()}
            del plain
            torch.cuda.empty_cache()
            cache = MappedPrefix(key=f"{iid}|kcg", ids=ids, source=src, slot_map=kmap,
                                 map_dtype=arm.map_dtype, head=head).build(rec, 8192)
            got = layer_tensors(cache)
            assert set(got) == set(base)
            head_eq, other_eq, other_bad, worst, val = True, 0, [], 0.0, 0.0
            for (i, name), b in base.items():
                g = got[(i, name)]
                if i in attn and name == "keys":   # [B, H, T, D]
                    head_eq &= bool(torch.equal(g[:, :, :nhead], b[:, :, :nhead]))
                    gam = torch.tensor(rec_k["gamma"][str(i)], device=g.device)[None, :, None, None]
                    mh = torch.tensor(rec_k["m_hat"][str(i)], device=g.device)            # [H, D]
                    d = g[:, :, nhead:].float() - gam * b[:, :, nhead:].float()
                    want = ((1 - gam[0, :, 0, 0]).abs() * mh.norm(dim=-1))[None, :, None]
                    err = (d.norm(dim=-1) - want).abs()
                    worst = max(worst, float(err.max()))
                    val = max(val, float(g[:, :, nhead:].float().norm(dim=-1).max()))
                elif torch.equal(g, b):
                    other_eq += 1
                else:
                    other_bad.append(f"L{i}.{name}:{float((g.float() - b.float()).abs().max()):.3g}")
            row.update({"head_keys_bit_equal": head_eq, "offset_norm_max_abs_err": worst, "key_row_norm_max": val,
                        "other_tensors_bit_equal": other_eq, "other_tensors_differ": other_bad})
            del cache, got, base
            torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps(row) + f"  ({time.time() - t:.0f}s)", flush=True)
    Path(a.out).write_text(json.dumps({"map": a.map, "rows": rows}, indent=1))
    ok = all(r["head_keys_bit_equal"] and not r["other_tensors_differ"] for r in rows)
    print(f"SMOKE {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
