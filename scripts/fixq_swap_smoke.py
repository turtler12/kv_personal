"""Round-3 GPU smoke of the oracle swap (``ArmId.native_swap``) on gsminf@on screen items: the spliced k / v rows
equal the swap formula (an independent per-head reimplementation, checked on the rows ``_put_native`` writes), and
the next-token KL vs the receiver's native prefill on a 64-token continuation for the plain map, the swap and natkv.

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_swap_smoke.py --map sup1k_s2_tok --ref REF.jsonl --pos 0,1 --swap norm_c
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pos", default="0,1")
    ap.add_argument("--swap", default="norm_c")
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

    seen: list[tuple[float, float, int]] = []   # (max |got - want|, max |want|, rows) per spliced k / v layer
    orig = bridge._put_native

    def want_of(x, nat, mode):  # noqa: ANN001, ANN202
        out = torch.empty_like(nat)
        for h in range(4):
            a, b = x[0, :, h * 256:(h + 1) * 256].double(), nat[0, :, h * 256:(h + 1) * 256].double()
            mu = b.mean(0) if mode.endswith("_c") else torch.zeros_like(b[0])
            a, b = a - mu, b - mu
            na, nb = a.norm(dim=1, keepdim=True), b.norm(dim=1, keepdim=True)
            out[0, :, h * 256:(h + 1) * 256] = (((a / na * nb) if mode.startswith("norm") else (b / nb * na)) + mu).float()
        return out

    def spy(mapped, native, blend=None, swap=None, heads=None):  # noqa: ANN001, ANN202
        before = {k: list(mapped[k]) for k in native if k in mapped}
        orig(mapped, native, blend, swap, heads)
        if swap is None:
            return
        for k, per in before.items():
            for i, x in enumerate(per):
                if x is None:
                    continue
                nat = native[k][i][:, -int(x.shape[1]):].to(x.device, torch.float32)
                want = want_of(x.float(), nat, swap)
                got = mapped[k][i].float()
                seen.append((float((got - want).abs().max()), float(want.abs().max()), int(x.shape[1])))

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
    rows = []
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
            for tag, native, swap in (("map", None, None), (a.swap, ("k", "v"), a.swap), ("natkv", ("k", "v"), None)):
                seen.clear()
                torch.cuda.empty_cache()
                mp = MappedPrefix(key=f"{iid}|{tag}", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                  map_dtype=arm.map_dtype, head=head, native=native, swap=swap)
                cache = mp.build(rec, 8192)
                lq = ps.cont_logits(rec, cache, n, cont).float().cpu()
                del cache
                row[f"kl_{tag}"] = kl(ln, lq)
                row[f"top1_{tag}"] = float((lq.argmax(-1) == ln.argmax(-1)).float().mean())
                if swap is not None:
                    row["swap_blocks"] = len(seen)
                    row["swap_max_abs_err"] = max(s[0] for s in seen)
                    row["swap_max_abs_val"] = max(s[1] for s in seen)
        rows.append(row)
        print(json.dumps(row) + f"  ({time.time() - t:.0f}s)", flush=True)
    Path(a.out).write_text(json.dumps({"map": a.map, "swap": a.swap, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
