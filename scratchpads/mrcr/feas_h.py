"""Feasibility filter for fix-plan #3 (source hidden-state features in stage 1), branch mrcr-investigate 2026-10-24.

NOT a result of record: a cheap check of whether adding the source's residual stream h (the input of each band layer)
to the stage-1 ridge design lowers the held-out mapping error of the receiver's K / V enough to justify the code.
Same rows, same ridge (uncentered, lam 0.01 x mean diagonal, the KVLingo stage-1 form), same band
(kvt.methods.ridge.relative_depth_band, nu 8); the only difference is the feature set:
  base = the band layers' RoPE-free source K / V (as stage 1 without token features),
  +h   = base + the band layers' h (hidden_states[l], the residual stream entering layer l).
Metric (unit-free, user 2026-10-24): held-out mean over rows of ||pred - native|| / ||native|| and the cosine.
Docs: the pair's stage-1 pool generic-mix-v4-qwen3, every 6th row (all families), first --tokens tokens.

  CUDA_VISIBLE_DEVICES=3 python scratchpads/mrcr/feas_h.py --docs 60 --heldout 12 --tokens 2048
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--docs", type=int, default=60)
    ap.add_argument("--heldout", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--targets", default="6,18,30")
    ap.add_argument("--nu", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--out", default="/root/kvt/logs/mrcr/feas_h.json")
    a = ap.parse_args()
    from kvt.data.sources import read_pin
    from kvt.evals.run import load_arm
    from kvt.maps.bridge import stacked
    from kvt.methods.ridge import relative_depth_band
    from kvt.pipeline.runner import node_speed, planned

    p = planned(Path(a.pipeline), None)
    node = p.node(f"eval-{a.pair}/map:sup1k_tok/mrcr@off/screen")
    body = node.body()
    loaded = load_arm(body.spec, body.arm(), body.pair, models=body.models(),
                      speed=node_speed(p.ctx, node, p.ctx.pipeline), rules=p.ctx.rules, tokens=a.tokens)
    src, rec, tok = loaded.source, loaded.decoder, loaded.tok
    _m, _s, rows = read_pin("generic-mix-v4-qwen3")
    texts = [r["text"] for r in rows[::6]][:a.docs]
    S = len(src.model.model.layers)
    T = len(rec.model.model.layers)
    targets = [int(x) for x in a.targets.split(",")]
    bands = {t: relative_depth_band(t, S, T, a.nu) for t in targets}
    dev = torch.device("cuda")
    acc: dict[tuple, dict[str, torch.Tensor]] = {}
    held: list[tuple] = []

    def feats(ids: torch.Tensor):
        with torch.inference_mode():
            out = src.prefill(ids.to(src.input_device), logits_to_keep=1)
            ss = stacked(src.to_slots(out.cache))
            del out
            hs = src.model(input_ids=ids.to(src.input_device), output_hidden_states=True).hidden_states
            ro = rec.prefill(ids.to(rec.input_device), logits_to_keep=1)
            rs = rec.to_slots(ro.cache)
            del ro
        return ss, hs, rs

    for d, text in enumerate(texts):
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :a.tokens]
        ss, hs, rs = feats(ids)
        for t in targets:
            base = torch.cat([ss[s][l][0].float().to(dev) for l in bands[t] for s in ("k", "v")], dim=-1)
            hx = torch.cat([hs[l][0].float().to(dev) for l in bands[t]], dim=-1)
            for slot in ("k", "v"):
                y = rs[slot][t][0].float().to(dev)
                for kind, x in (("base", base), ("h", torch.cat([base, hx], dim=-1))):
                    key = (t, slot, kind)
                    if d < len(texts) - a.heldout:
                        x64, y64 = x.double(), y.double()
                        c = acc.setdefault(key, {"xx": torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64,
                                                                   device=dev),
                                                 "xy": torch.zeros(x.shape[1], y.shape[1], dtype=torch.float64,
                                                                   device=dev)})
                        c["xx"] += x64.T @ x64
                        c["xy"] += x64.T @ y64
                    else:
                        held.append((key, x.cpu(), y.cpu()))
        del ss, hs, rs
        torch.cuda.empty_cache()
        print(f"doc {d + 1}/{len(texts)}", flush=True)
    res = {}
    for key, c in acc.items():
        xx = c["xx"]
        reg = a.lam * xx.diagonal().mean()
        w = torch.linalg.solve(xx + reg * torch.eye(xx.shape[0], dtype=xx.dtype, device=dev), c["xy"]).float()
        rel, cos, n = 0.0, 0.0, 0
        for k2, x, y in held:
            if k2 != key:
                continue
            pred = x.to(dev) @ w
            y = y.to(dev)
            rel += float(((pred - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)).sum())
            cos += float(torch.nn.functional.cosine_similarity(pred, y, dim=-1).sum())
            n += y.shape[0]
        res["|".join(map(str, key))] = {"rel": rel / n, "cos": cos / n, "dims": xx.shape[0]}
        del w
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("\nheld-out relative error (cosine): base K/V features vs + source h")
    for t in targets:
        for slot in ("k", "v"):
            b, h = res[f"{t}|{slot}|base"], res[f"{t}|{slot}|h"]
            print(f"  layer {t:2d} {slot}: base {b['rel']:.3f} ({b['cos']:.3f})  +h {h['rel']:.3f} ({h['cos']:.3f})  "
                  f"dims {b['dims']} -> {h['dims']}")


if __name__ == "__main__":
    main()
