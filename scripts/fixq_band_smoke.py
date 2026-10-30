"""Round-7 GPU smoke of the band oracle (``ArmId.native_layers``) on gsminf@on screen items: inside the band the
spliced k / v rows equal the native rows, outside it they stay mapped (checked on the rows ``_put_native`` writes);
next-token KL vs the receiver's native prefill on a 64-token continuation for s2, each band, and all 16 layers.

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_band_smoke.py --map sup1k_s2_tok --ref REF.jsonl --pos 0,1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proxy_score as ps  # noqa: E402
from fixq_aout_probe import PAIR, kl  # noqa: E402

BANDS = {"L3_31": tuple(range(3, 32, 4)), "L35_63": tuple(range(35, 64, 4)), "all": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pos", default="0,1")
    ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import bridge
    from kvt.pipeline.steps import pair_items_of

    seen = {"native": set(), "mapped": set(), "bad": []}   # spliced layers, untouched layers, mismatches
    orig = bridge._put_native

    def spy(mapped, native, *args, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        before = {k: list(mapped[k]) for k in native if k in mapped}
        orig(mapped, native, *args, **kw)
        layers = args[4] if len(args) > 4 else kw.get("layers")   # (blend, swap, heads, tau, layers)
        for k, per in before.items():
            for i, x in enumerate(per):
                if x is None:
                    continue
                got = mapped[k][i]
                if layers is None or i in layers:
                    want = native[k][i][:, -int(x.shape[1]):].to(x.device, x.dtype)
                    seen["native"].add(i)
                else:
                    want = x
                    seen["mapped"].add(i)
                if not torch.equal(got, want):
                    seen["bad"].append((k, i))

    bridge._put_native = spy
    ctx = config_context((PAIR,), (a.map,))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    ref = map_ref(pair, fit_inputs(ctx, PAIR, a.map).run_key)
    assert ref is not None, f"{a.map} not fitted"
    arm = ArmId(kind="mapped", label=f"map:{a.map}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=ref[1], map_dtype=spec.map_dtype, map_run_key=ref[0])
    keep = set(pair_items_of(ctx, spec, PAIR, 20)[0])
    items = [it for it in eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules) if it.id in keep]
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      tokens=140_000)
    rec, tok = loaded.decoder, loaded.tok
    answers = {json.loads(x)["id"]: json.loads(x).get("text") or "" for x in Path(a.ref).read_text().splitlines()[1:]}
    prompts = {it.id: build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False) for it in items}
    by = sorted(prompts, key=lambda i: prompts[i].context_len)
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    rows, ok = [], True
    for pos in (int(x) for x in a.pos.split(",")):
        iid = by[pos]
        p = prompts[iid]
        ids = tuple(p.ids[:p.context_len])
        n = len(ids)
        cont = list(p.ids[p.context_len:])[:a.cont]
        cont += tok(answers.get(iid, ""), add_special_tokens=False)["input_ids"][:a.cont - len(cont)]
        t = time.time()
        row: dict = {"id": iid, "pos": pos, "ctx": n}
        with torch.inference_mode():
            nat = rec.prefill(ps._ids(ids, rec.input_device), chunk=8192).cache
            ln = ps.cont_logits(rec, nat, n, cont).float().cpu()
            del nat
            for tag, native, layers in (("s2", None, None), *((b, ("k", "v"), ls) for b, ls in BANDS.items())):
                for v in seen.values():
                    v.clear()
                torch.cuda.empty_cache()
                mp = MappedPrefix(key=f"{iid}|{tag}", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                  map_dtype=arm.map_dtype, head=head, native=native, layers=layers)
                cache = mp.build(rec, 8192)
                lq = ps.cont_logits(rec, cache, n, cont).float().cpu()
                del cache
                row[f"kl_{tag}"] = kl(ln, lq)
                row[f"top1_{tag}"] = float((lq.argmax(-1) == ln.argmax(-1)).float().mean())
                if native is not None:
                    want = set(layers) if layers is not None else set(range(3, 64, 4))
                    good = seen["native"] == want and not seen["bad"] and \
                        (layers is None or seen["mapped"] == set(range(3, 64, 4)) - want)
                    row[f"splice_{tag}"] = {"native": sorted(seen["native"]), "mapped": sorted(seen["mapped"]),
                                            "bad": seen["bad"][:4], "ok": good}
                    ok &= good
        rows.append(row)
        print(json.dumps(row) + f"  ({time.time() - t:.0f}s)", flush=True)
    Path(a.out).write_text(json.dumps({"map": a.map, "rows": rows}, indent=1))
    print("SMOKE PASS" if ok else "SMOKE FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
