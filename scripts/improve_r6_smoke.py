"""Round-6 GPU smoke (Gemma E4B -> 31B, docmath@on), adapted from improve_r1_smoke.py: the native-slot splice
(``ArmId.native_slots``) on docmath@on items, eval-time objects
(``load_arm``): next-token logits of a fixed continuation (the prompt tail after the context, topped up to 64 tokens
with the receiver-native row's answer) on the receiver's native prefill vs MappedPrefix builds with native = None /
(k, v) / every mapped slot. Pass: all-native KL(native || splice) < 1e-3 or within 2x the item's bf16 floor (native
prefill re-chunked; swap arm A path); None equal to a second None build.

    python scripts/improve_r6_smoke.py --ref /root/kvt/improve/ref_gemma/26b07726d542926f.jsonl [--ids a,b]

Splices: none, k_g (natg), sw = k_sw + v_sw (natsw), all = k_g + k_sw + v_sw; floor = native prefill in 4096-token
chunks. Default items: the 0-16k screen item closest to 8k receiver tokens and the longest screen item (<= cap).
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

PAIR = "gemma-4-e4b__gemma-4-31b"
EVAL = "docmath@on"


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    lp, lq = p_logits.float().log_softmax(-1), q_logits.float().log_softmax(-1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="receiver-native gsminf@on rows (continuation top-up)")
    ap.add_argument("--ids", default="", help="item ids (default: the shortest 0-16k and the shortest 64k+ item)")
    ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--map", default="sup1k_tad_nu4_p128_tok")
    ap.add_argument("--plain", action="store_true", help="only the plain mapped build (no native splices, no floors)")
    ap.add_argument("--splices", default="", help="round 3: only these builds, comma list of none / k / v / kv / all "
                    "(native slots spliced into the mapped cache); no floors, no rebuild check")
    a = ap.parse_args()

    from kvt.config.schema import BackendId
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.pipeline.steps import pair_items_of

    ctx = config_context((PAIR,), (a.map,))
    spec, pair = ctx.evals.evals[EVAL], ctx.pairs[PAIR]
    ref = map_ref(pair, fit_inputs(ctx, PAIR, a.map).run_key)
    assert ref is not None, f"{a.map} not fitted"
    arm = ArmId(kind="mapped", label=f"map:{a.map}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=ref[1], map_dtype=spec.map_dtype, map_run_key=ref[0])
    keep = set(pair_items_of(ctx, spec, PAIR, 20)[0])
    items = [it for it in eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules) if it.id in keep]
    t0 = time.time()
    from kvt.config.schema import SpeedConfig

    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      tokens=70_000)
    rec, tok = loaded.decoder, loaded.tok
    print(f"loaded in {time.time() - t0:.0f}s; record_inputs={getattr(rec, 'record_inputs', None)}", flush=True)
    answers = {}
    for line in Path(a.ref).read_text().splitlines()[1:]:
        r = json.loads(line)
        answers[r["id"]] = r.get("text") or ""
    prompts = {it.id: build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False) for it in items}
    if a.ids:
        pick = a.ids.split(",")
    else:
        by = sorted(prompts, key=lambda i: prompts[i].context_len)
        short = min((i for i in by if prompts[i].context_len < 16384), key=lambda i: abs(prompts[i].context_len - 8192))
        pick = [short, by[-1]]
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    every = tuple(s.name for s in rec.cache.mapped_slots)
    print(f"mapped receiver slots: {every}", flush=True)
    ok = True
    for iid in pick:
        p = prompts[iid]
        ids = tuple(p.ids[:p.context_len])
        n = len(ids)
        cont = list(p.ids[p.context_len:])[:a.cont]
        cont += tok(answers.get(iid, ""), add_special_tokens=False)["input_ids"][:a.cont - len(cont)]
        with torch.inference_mode():
            t = time.time()
            nat = rec.prefill(ps._ids(ids, rec.input_device), chunk=8192).cache
            ln = ps.cont_logits(rec, nat, n, cont).float().cpu()
            del nat
            torch.cuda.empty_cache()
            out = {}
            if a.splices:
                names = {"none": None, "k": ("k",), "v": ("v",), "kv": ("k", "v"), "all": every}
                for name in a.splices.split(","):
                    mp = MappedPrefix(key=f"{iid}|{name}", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                      map_dtype=arm.map_dtype, head=head, native=names[name])
                    cache = mp.build(rec, 8192)
                    lq = ps.cont_logits(rec, cache, n, cont).float().cpu()
                    del cache
                    torch.cuda.empty_cache()
                    print(f"{iid} ctx {n} cont {len(cont)} ({time.time() - t:.0f}s): splice {name} "
                          f"KL(native||arm)={kl(ln, lq):.5f} top1 agree "
                          f"{float((lq.argmax(-1) == ln.argmax(-1)).float().mean()):.2f}", flush=True)
                continue
            if a.plain:
                mp = MappedPrefix(key=f"{iid}|plain", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                  map_dtype=arm.map_dtype, head=head)
                cache = mp.build(rec, 8192)
                lq = ps.cont_logits(rec, cache, n, cont).float().cpu()
                del cache
                torch.cuda.empty_cache()
                print(f"{iid} ctx {n} cont {len(cont)} ({time.time() - t:.0f}s): {a.map} KL(native||map)="
                      f"{kl(ln, lq):.5f} top1 agree {float((lq.argmax(-1) == ln.argmax(-1)).float().mean()):.2f}",
                      flush=True)
                continue
            nat2 = rec.prefill(ps._ids(ids, rec.input_device), chunk=4096).cache
            out["floor_nat4096"] = ps.cont_logits(rec, nat2, n, cont).float().cpu()
            del nat2
            torch.cuda.empty_cache()
            if n <= 16384:   # the slot round trip (to_slots -> identity map -> from_slots; swap arm A path)
                out["floor_armA"] = ps.roundtrip_logits(rec, list(ids), len(head), cont).float().cpu()
                torch.cuda.empty_cache()
            for name, native in (("none", None), ("none2", None), ("k_g", ("k_g",)), ("sw", ("k_sw", "v_sw")),
                                 ("all", every)):
                mp = MappedPrefix(key=f"{iid}|{name}", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                  map_dtype=arm.map_dtype, head=head, native=native)
                cache = mp.build(rec, 8192)
                out[name] = ps.cont_logits(rec, cache, n, cont).float().cpu()
                del cache
                torch.cuda.empty_cache()
        res = {k: kl(ln, v) for k, v in out.items()}
        same = float((out["none"] - out["none2"]).abs().max())
        top1 = {k: float((v.argmax(-1) == ln.argmax(-1)).float().mean()) for k, v in out.items()}
        floor = max(v for k, v in res.items() if k.startswith("floor"))
        good = (res["all"] < 1e-3 or res["all"] <= 2 * floor) and same < 1e-2
        ok &= good
        print(f"{iid} ctx {n} cont {len(cont)} ({time.time() - t:.0f}s): KL(native||arm) "
              + " ".join(f"{k}={v:.5f}" for k, v in res.items())
              + f" | none vs none2 max|dlogit| {same:.2e} | top1 agree " + " ".join(f"{k}={v:.2f}" for k, v in top1.items())
              + f" -> {'PASS' if good else 'FAIL'}", flush=True)
    if a.plain or a.splices:
        return 0
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
