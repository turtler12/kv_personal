"""fixq R5 gate: realised attention-slot NRMSE of a map on LONG gsminf@on prompts that are NOT screen items (P11).

For each prompt the oracle build path (``MappedPrefix(native=("k", "v"))``, 4096-row pieces) yields the map's own k / v
rows and the receiver's native ones (RoPE-free, the slot space); a spy on ``bridge._put_native`` keeps both before the
splice. Per full-attention layer, over the mapped rows (chat-head rows excluded):
  nrmse   = |x - n|_F / |n|_F
  nrmse_c = |x - n|_F / |n - mu|_F   (mu = per-head native mean over the prompt's rows)
Bands: 3-27, 31-55, 59-63. Prompts: seeded shuffle of the eval split minus the 60 screen items, streamed until 2 per
context band (8-16k, 16-32k, 32-50k).

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_slot_gate.py --arm-map sup1k_s2_tok --label s1 \\
        --map-file /root/kvt/resume/.../stage1_map.safetensors --out /root/kvt/fixq/r5/gate_s1.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

PAIR = "qwen3.5-4b__qwen3.8-27b"
CTX_BANDS = ((8192, 16384), (16384, 32768), (32768, 50000))
LAYER_BANDS = {"3-27": range(3, 28), "31-55": range(31, 56), "59-63": range(59, 64)}


def pick_prompts(spec, items, keep, model, tok, build_prompt, per: int = 2, seed: int = 0):  # noqa: ANN001, ANN201
    pool = sorted(it.id for it in items if it.id not in keep)
    random.Random(seed).shuffle(pool)
    by_id = {it.id: it for it in items}
    got: dict[int, list] = {b: [] for b in range(len(CTX_BANDS))}
    for iid in pool:
        p = build_prompt(spec, by_id[iid], model, tok, qonly=False)
        for b, (lo, hi) in enumerate(CTX_BANDS):
            if lo <= p.context_len < hi and len(got[b]) < per:
                got[b].append((iid, p))
        if all(len(v) >= per for v in got.values()):
            break
    return [x for b in sorted(got) for x in got[b]]


def spread(x: torch.Tensor, n: torch.Tensor, heads: int) -> float:
    """Centered RMS ratio |x - mean x| / |n - mean n| (per-head means over the prompt's rows)."""
    t, w = x.shape
    xh, nh = x.float().reshape(t, heads, w // heads), n.float().reshape(t, heads, w // heads)
    return float(((xh - xh.mean(0, keepdim=True)) ** 2).sum().sqrt() / ((nh - nh.mean(0, keepdim=True)) ** 2).sum().sqrt())


def nrmse(x: torch.Tensor, n: torch.Tensor, heads: int) -> tuple[float, float]:
    t, w = x.shape
    xh, nh = x.float().reshape(t, heads, w // heads), n.float().reshape(t, heads, w // heads)
    mu = nh.mean(0, keepdim=True)
    err = ((xh - nh) ** 2).sum().sqrt()
    return float(err / (nh ** 2).sum().sqrt()), float(err / ((nh - mu) ** 2).sum().sqrt())


def ref_check(source, slot_map, ids, pieces, layers, h0):  # noqa: ANN001, ANN201
    """fp64 ``x W + MLP(x)`` of every attention slot map from the source's own capture vs the spied mapped rows."""
    import torch.nn.functional as F

    from kvt.maps import tokfeat

    x = torch.tensor([list(ids)], dtype=torch.long)
    maps = [m for m in slot_map.layers if m.target_slot in ("k", "v") and m.target_layer in layers]
    need = {i for m in maps for i in m.inputs if i[1] != tokfeat.TOK}
    rows: dict = {k: [] for k in need}
    with torch.no_grad():
        for part in source.capture_chunks(x.to(source.input_device), stride=1, chunk=4096):
            for layer, slot in need:
                rows[(layer, slot)].append(part[slot][layer][0])
        src = {k: torch.cat(v) for k, v in rows.items()}
        emb = tokfeat.table(source).detach()
        tok = tokfeat.features(emb, x.to(emb.device), torch.arange(len(ids), device=emb.device))[0]
        out = {}
        for m in maps:
            dev = m.W.device
            X = torch.cat([tok.to(dev) if s == tokfeat.TOK else src[(l, s)].to(dev) for l, s in m.inputs], -1)
            X = X[h0:].to(torch.bfloat16).double()
            ref = X @ m.W.double()
            if m.y_mean is not None:
                ref = ref + m.y_mean.double()
            if m.mlp is not None:
                mp = m.mlp
                h = F.gelu(X @ mp.up.double() + mp.b1.double())
                if mp.mid is not None:
                    h = F.gelu(h @ mp.mid.double() + mp.b2.double())
                ref = ref + h @ mp.down.double()
            got = torch.cat([pc[m.target_slot][m.target_layer][0] for pc in pieces], 1)[0][h0:].to(dev).double()
            d = (got - ref).abs()
            out[f"{m.target_layer}.{m.target_slot}"] = {"abs": float(d.max()), "rel": float(d.max() / ref.abs().max()),
                                                        "nrmse": float(d.pow(2).sum().sqrt() / ref.pow(2).sum().sqrt())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-map", default="sup1k_s2_tok", help="fitted recipe whose arm loads source + receiver")
    ap.add_argument("--map-file", default="", help="evaluate this SlotMap file instead of the arm's map")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-check", type=int, default=0, help="first N prompts: the spliced mapped k / v rows must "
                    "equal an independent fp64 apply (x W + MLP(x)) of the map on the source's own capture")
    a = ap.parse_args()

    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import MAP_DTYPES, load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import bridge
    from kvt.maps.artifact import SlotMap
    from kvt.pipeline.steps import pair_items_of

    pieces: list[dict] = []
    orig = bridge._put_native

    def spy(mapped, native, *args, **kw):  # noqa: ANN001, ANN202
        pieces.append({k: {i: (x.detach().clone(), native[k][i][:, -int(x.shape[1]):].to(x.device).clone())
                           for i, x in enumerate(mapped[k]) if x is not None} for k in native if k in mapped})
        orig(mapped, native, *args, **kw)

    bridge._put_native = spy

    ctx = config_context((PAIR,), (a.arm_map,))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    ref = map_ref(pair, fit_inputs(ctx, PAIR, a.arm_map).run_key)
    assert ref is not None, f"{a.arm_map} not fitted"
    arm = ArmId(kind="mapped", label=f"map:{a.arm_map}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=ref[1], map_dtype=spec.map_dtype, map_run_key=ref[0])
    keep = set(pair_items_of(ctx, spec, PAIR, 20)[0])
    items = list(eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules))
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      tokens=140_000)
    rec, tok = loaded.decoder, loaded.tok
    slot_map, map_name = loaded.slot_map, f"{a.arm_map} ({ref[0]})"
    if a.map_file:
        src = loaded.source
        slot_map = SlotMap.load(Path(a.map_file)).shard(getattr(rec, "tp", None))
        slot_map = slot_map.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[arm.map_dtype])
        map_name = a.map_file
        del loaded.slot_map
    layers = tuple(rec.attn_layers)
    nkv = rec.n_kv
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    h0 = len(head)
    prompts = pick_prompts(spec, items, keep, ctx.models[pair.receiver], tok, build_prompt)
    assert not keep & {iid for iid, _ in prompts}
    print(f"{a.label}: map {map_name}; {len(items)} eval items, {len(keep)} screen; prompts "
          f"{[(iid, p.context_len) for iid, p in prompts]}", flush=True)
    rows = []
    for iid, p in prompts:
        ids = tuple(p.ids[:p.context_len])
        n = len(ids)
        t0 = time.time()
        pieces.clear()
        with torch.inference_mode():
            mp = MappedPrefix(key=f"{iid}|gate", ids=ids, source=loaded.source, slot_map=slot_map,
                              map_dtype=arm.map_dtype, head=head, native=("k", "v"))
            mp.build(rec, 8192)
            row: dict = {"id": iid, "ctx": n, "head": h0, "layers": {}}
            for i in layers:
                per = {}
                for s in ("k", "v"):
                    x = torch.cat([pc[s][i][0] for pc in pieces], 1)[0]
                    nat = torch.cat([pc[s][i][1].to(x.device) for pc in pieces], 1)[0]
                    assert x.shape[0] == n, (x.shape, n)
                    per[s], per[f"{s}_c"] = nrmse(x[h0:], nat[h0:], nkv)
                    per[f"{s}_rms_c"] = spread(x[h0:], nat[h0:], nkv)
                row["layers"][i] = per
        if len(rows) < a.ref_check:
            row["ref_check"] = ref_check(loaded.source, slot_map, ids, pieces, layers, h0)
            print(f"{a.label} {iid} ref check: max |mapped - fp64 ref| / max|ref| "
                  f"{max(v['rel'] for v in row['ref_check'].values()):.2e}; max abs "
                  f"{max(v['abs'] for v in row['ref_check'].values()):.3f}", flush=True)
        pieces.clear()
        torch.cuda.empty_cache()
        row["band"] = {b: {m: sum(row["layers"][i][m] for i in layers if i in r) / sum(1 for i in layers if i in r)
                           for m in ("k", "k_c", "v", "v_c", "k_rms_c", "v_rms_c")} for b, r in LAYER_BANDS.items()}
        row["secs"] = time.time() - t0
        rows.append(row)
        print(f"{a.label} {iid} ctx {n} ({row['secs']:.0f}s): " + "; ".join(
            f"{b} k {v['k']:.3f}/{v['k_c']:.3f} v {v['v']:.3f}/{v['v_c']:.3f}" for b, v in row["band"].items()),
              flush=True)
    summ = {b: {m: sum(r["band"][b][m] for r in rows) / len(rows) for m in ("k", "k_c", "v", "v_c", "k_rms_c", "v_rms_c")}
            for b in LAYER_BANDS}
    print(f"{a.label} MEAN over {len(rows)} prompts: " + "; ".join(
        f"{b} k {v['k']:.3f}/{v['k_c']:.3f} v {v['v']:.3f}/{v['v_c']:.3f} rms_c k {v['k_rms_c']:.3f} v {v['v_rms_c']:.3f}"
        for b, v in summ.items()), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"label": a.label, "map": map_name, "rows": rows, "mean": summ}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
