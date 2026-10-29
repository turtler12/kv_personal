"""Round-4 GPU smoke of the oracle key gain (``ArmId.native_swap = "scale"``, ``native_tau``) on gsminf@on screen
items. Per item it builds the plain s2 map's cache and the tau caches (``native=("k",)``, swap scale) and checks:

- the k rows ``_put_native`` writes equal ``(tau * mapped).to(dtype)`` exactly (spy on the spliced rows);
- the final caches: attention keys at the native head positions are bit-identical to the plain map's; the other
  keys equal tau x the plain keys up to bf16 rounding (max |err| vs max |value| reported); attention values and
  every DeltaNet tensor (conv / recurrent state) bit-identical to the plain map;
- side column: next-token KL vs the receiver's native prefill on a 64-token continuation for tau 1 / 1.25 / 1.5.

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_tau_smoke.py --map sup1k_s2_tok --ref REF.jsonl --pos 0,1 --out O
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


def layer_tensors(cache) -> dict[tuple[int, str], torch.Tensor]:  # noqa: ANN001
    """Every tensor attribute of every cache layer (keys / values / conv / recurrent states)."""
    out = {}
    for i, layer in enumerate(cache.layers):
        for name, val in vars(layer).items():
            if isinstance(val, torch.Tensor):
                out[(i, name)] = val
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pos", default="0,1")
    ap.add_argument("--taus", default="1.25,1.5")
    ap.add_argument("--cont", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    taus = [float(x) for x in a.taus.split(",")]

    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import bridge
    from kvt.pipeline.steps import pair_items_of

    seen: list[tuple[str, int, float, int]] = []   # (slot, layer, max |got - want|, rows) per spliced block
    orig = bridge._put_native

    def spy(mapped, native, blend=None, swap=None, heads=None, tau=None):  # noqa: ANN001, ANN202
        before = {k: list(mapped[k]) for k in native if k in mapped}
        orig(mapped, native, blend, swap, heads, tau)
        for k, per in before.items():
            for i, x in enumerate(per):
                if x is None:
                    continue
                want = (float(tau) * x.float()).to(x.dtype)
                seen.append((k, i, float((mapped[k][i].float() - want.float()).abs().max()), int(x.shape[1])))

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
    attn = set(rec.attn_layers)
    answers = {json.loads(x)["id"]: json.loads(x).get("text") or "" for x in Path(a.ref).read_text().splitlines()[1:]}
    prompts = {it.id: build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False) for it in items}
    by = sorted(prompts, key=lambda i: prompts[i].context_len)
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    nhead = len(head)
    rows = []
    for pos in (int(x) for x in a.pos.split(",")):
        iid = by[pos]
        p = prompts[iid]
        ids = tuple(p.ids[:p.context_len])
        n = len(ids)
        cont = list(p.ids[p.context_len:])[:a.cont]
        cont += tok(answers.get(iid, ""), add_special_tokens=False)["input_ids"][:a.cont - len(cont)]
        t = time.time()
        row: dict = {"id": iid, "pos": pos, "ctx": n, "head_rows": nhead, "attn_layers": sorted(attn)}
        with torch.inference_mode():
            nat = rec.prefill(ps._ids(ids, rec.input_device), chunk=8192).cache
            ln = ps.cont_logits(rec, nat, n, cont).float().cpu()
            del nat
            torch.cuda.empty_cache()
            plain = MappedPrefix(key=f"{iid}|map", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                 map_dtype=arm.map_dtype, head=head).build(rec, 8192)
            base = {k: v.clone() for k, v in layer_tensors(plain).items()}
            row["kl_tau1"] = kl(ln, ps.cont_logits(rec, plain, n, cont).float().cpu())
            del plain
            for tau in taus:
                seen.clear()
                torch.cuda.empty_cache()
                cache = MappedPrefix(key=f"{iid}|x{tau:g}", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                                     map_dtype=arm.map_dtype, head=head, native=("k",), swap="scale",
                                     tau=tau).build(rec, 8192)
                got = layer_tensors(cache)
                assert set(got) == set(base), "cache layout differs"
                key_err, key_val, head_eq, other_eq, other_bad = 0.0, 0.0, True, 0, []
                for (i, name), b in base.items():
                    g = got[(i, name)]
                    if i in attn and name == "keys":   # [B, H, T, D]
                        head_eq &= bool(torch.equal(g[:, :, :nhead], b[:, :, :nhead]))
                        want = (tau * b[:, :, nhead:].float())
                        key_err = max(key_err, float((g[:, :, nhead:].float() - want).abs().max()))
                        key_val = max(key_val, float(want.abs().max()))
                    elif torch.equal(g, b):
                        other_eq += 1
                    else:
                        other_bad.append(f"L{i}.{name}:{float((g.float() - b.float()).abs().max()):.3g}")
                tag = f"x{tau:g}"
                row[f"spliced_{tag}"] = {"blocks": len(seen), "slots": sorted({s[0] for s in seen}),
                                         "layers": sorted({s[1] for s in seen if s[3] > 0}),
                                         "max_abs_err_vs_tau_x": max(s[2] for s in seen)}
                row[f"cache_{tag}"] = {"head_keys_bit_equal": head_eq, "key_max_abs_err": key_err,
                                       "key_max_abs_val": key_val, "other_tensors_bit_equal": other_eq,
                                       "other_tensors_differ": other_bad}
                row[f"kl_{tag}"] = kl(ln, ps.cont_logits(rec, cache, n, cont).float().cpu())
                del cache, got
            del base
        rows.append(row)
        print(json.dumps(row) + f"  ({time.time() - t:.0f}s)", flush=True)
    Path(a.out).write_text(json.dumps({"map": a.map, "taus": taus, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
