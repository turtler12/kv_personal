"""Eval-time attention-output probe on gsminf@on screen items: for one map, the 16 full-attention layers' gated
attention output on a 64-token continuation (prompt tail + receiver-native answer) under the mapped cache vs the
receiver's native prefill: relative MSE per layer (mean over layers; the stage-2 attn_out term) and next-token KL.

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_aout_probe.py --map sup1k_s2_tok --ref REF.jsonl --pos 0,1,20,21,40,41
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

PAIR = "qwen3.5-4b__qwen3.8-27b"


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    lp, lq = p_logits.float().log_softmax(-1), q_logits.float().log_softmax(-1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def capture(rec, cache, n: int, cont: list[int], layers: tuple[int, ...]):  # noqa: ANN001, ANN202
    with rec.per_layer_capture(layers, attn_out=True, attn_probs=False, hidden=False) as tr:
        lg = ps.cont_logits(rec, cache, n, cont).float().cpu()
    return lg, {i: tr.attn_out[i].float().reshape(-1, tr.attn_out[i].shape[-1]).cpu() for i in layers}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--ref", required=True, help="receiver-native gsminf@on rows (continuation top-up)")
    ap.add_argument("--pos", default="0,1,20,21,40,41", help="positions in the 60 screen items sorted by context")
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
    from kvt.pipeline.steps import pair_items_of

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
    layers = tuple(rec.attn_layers)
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
        with torch.inference_mode():
            nat = rec.prefill(ps._ids(ids, rec.input_device), chunk=8192).cache
            ln, an = capture(rec, nat, n, cont, layers)
            del nat
            torch.cuda.empty_cache()
            mp = MappedPrefix(key=f"{iid}|plain", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                              map_dtype=arm.map_dtype, head=head)
            cache = mp.build(rec, 8192)
            lq, aq = capture(rec, cache, n, cont, layers)
            del cache
            torch.cuda.empty_cache()
        rel = {i: float(((aq[i] - an[i]) ** 2).sum() / (an[i] ** 2).sum()) for i in layers}
        row = {"id": iid, "pos": pos, "ctx": n, "cont": len(cont), "kl": kl(ln, lq),
               "top1": float((lq.argmax(-1) == ln.argmax(-1)).float().mean()),
               "aout_rel_mse_mean": sum(rel.values()) / len(rel), "aout_rel_mse": rel}
        rows.append(row)
        print(f"{a.map} {iid} ctx {n} ({time.time() - t:.0f}s): KL {row['kl']:.4f} top1 {row['top1']:.2f} "
              f"attn_out rel-MSE mean {row['aout_rel_mse_mean']:.4f}", flush=True)
    Path(a.out).write_text(json.dumps({"map": a.map, "run_key": ref[0], "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
