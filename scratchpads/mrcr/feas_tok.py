"""Feasibility filter for token-identity / ordered-window features in stage 1 (branch mrcr-investigate, 2026-10-24;
brainstorm A #4a / #5a, B's receiver-embedding idea). NOT a result of record: same rows, same ridge (uncentered, lam
0.01 x mean diagonal), same band (relative_depth_band nu 8) as feas_h.py; only the feature set differs:
  src_tok = the band layers' RoPE-free source K / V + E_src[t], E_src[t-1] (the 1.7B's input embeddings: today's
            stage-1 design, token_features = embed_t_tm1)
  rcv_tok = band K / V + E_rcv[t], E_rcv[t-1] (the 8B's OWN input-embedding rows: a lookup, no receiver forward)
  win     = src_tok + the source K / V at t-1 and t-2 of the 4 band layers nearest the target (ordered, not pooled)
Metric: held-out mean over rows of ||pred - native|| / ||native|| (+ cosine), over all rows and over RARE-token rows
(token id seen <= 2 times in the train docs: where exact identity matters for copying).

  CUDA_VISIBLE_DEVICES=3 python scratchpads/mrcr/feas_tok.py --heldout 12 --tokens 4096
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

KINDS = ("src_tok", "rcv_tok", "win")


def shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """Rows shifted down by k (row t holds x[t-k]); the first k rows are zero."""
    return torch.cat([torch.zeros_like(x[:k]), x[:-k]], dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--heldout", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--targets", default="18,30")
    ap.add_argument("--nu", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--out", default="/root/kvt/logs/mrcr/feas_tok.json")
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
    texts = [r["text"] for r in rows[::6]]
    n_train = len(texts) - a.heldout
    S, T = len(src.model.model.layers), len(rec.model.model.layers)
    targets = [int(x) for x in a.targets.split(",")]
    bands = {t: relative_depth_band(t, S, T, a.nu) for t in targets}
    dev = torch.device("cuda")
    e_src = src.model.model.embed_tokens
    e_rcv = rec.model.model.embed_tokens

    def doc(d: int):
        ids = tok(texts[d], add_special_tokens=False, return_tensors="pt")["input_ids"][:, :a.tokens]
        with torch.inference_mode():
            out = src.prefill(ids.to(src.input_device), logits_to_keep=1)
            ss = stacked(src.to_slots(out.cache))
            del out
            ro = rec.prefill(ids.to(rec.input_device), logits_to_keep=1)
            rs = rec.to_slots(ro.cache)
            del ro
            es = e_src(ids.to(src.input_device))[0].float().to(dev)
            er = e_rcv(ids.to(rec.input_device))[0].float().to(dev)
        return ids[0], ss, rs, es, er

    def design(t: int, ss, es, er) -> dict[str, torch.Tensor]:
        kv = [ss[s][l][0].float().to(dev) for l in bands[t] for s in ("k", "v")]
        base = torch.cat(kv, dim=-1)
        st = torch.cat([base, es, shift(es, 1)], dim=-1)
        near = bands[t][:4]
        win = [shift(ss[s][l][0].float().to(dev), k) for k in (1, 2) for l in near for s in ("k", "v")]
        return {"src_tok": st, "rcv_tok": torch.cat([base, er, shift(er, 1)], dim=-1),
                "win": torch.cat([st, *win], dim=-1)}

    xx: dict[tuple, torch.Tensor] = {}
    xy: dict[tuple, torch.Tensor] = {}
    counts: Counter[int] = Counter()
    for d in range(n_train):
        ids, ss, rs, es, er = doc(d)
        counts.update(ids.tolist())
        for t in targets:
            for kind, x in design(t, ss, es, er).items():
                x64 = x.double()
                k = (t, kind)
                xx[k] = xx.get(k, 0) + x64.T @ x64
                for slot in ("k", "v"):
                    xy[(t, kind, slot)] = xy.get((t, kind, slot), 0) + x64.T @ rs[slot][t][0].double().to(dev)
        del ss, rs
        torch.cuda.empty_cache()
        print(f"train doc {d + 1}/{n_train}", flush=True)
    w = {}
    for (t, kind), m in xx.items():
        reg = a.lam * m.diagonal().mean()
        lu = torch.linalg.lu_factor(m + reg * torch.eye(m.shape[0], dtype=m.dtype, device=dev))
        for slot in ("k", "v"):
            w[(t, kind, slot)] = torch.linalg.lu_solve(*lu, xy[(t, kind, slot)]).float()
        del lu
    del xx
    torch.cuda.empty_cache()
    acc: dict[tuple, list[float]] = {}
    for d in range(n_train, len(texts)):
        ids, ss, rs, es, er = doc(d)
        rare = torch.tensor([counts[i] <= 2 for i in ids.tolist()], device=dev)
        for t in targets:
            for kind, x in design(t, ss, es, er).items():
                for slot in ("k", "v"):
                    y = rs[slot][t][0].float().to(dev)
                    pred = x @ w[(t, kind, slot)]
                    rel = (pred - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)
                    cos = torch.nn.functional.cosine_similarity(pred, y, dim=-1)
                    a_ = acc.setdefault((t, slot, kind), [0.0, 0.0, 0, 0.0, 0.0, 0])
                    a_[0] += float(rel.sum()); a_[1] += float(cos.sum()); a_[2] += rel.numel()
                    a_[3] += float(rel[rare].sum()); a_[4] += float(cos[rare].sum()); a_[5] += int(rare.sum())
        print(f"held-out doc {d + 1}/{len(texts)}", flush=True)
    res = {"|".join(map(str, k)): {"rel": v[0] / v[2], "cos": v[1] / v[2], "rel_rare": v[3] / max(1, v[5]),
                                     "cos_rare": v[4] / max(1, v[5]), "rows": v[2], "rare_rows": v[5]}
           for k, v in acc.items()}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("\nheld-out relative error, all rows / rare-token rows (cosine)")
    for t in targets:
        for slot in ("k", "v"):
            print(f"  layer {t:2d} {slot}: " + "   ".join(
                f"{kind} {res[f'{t}|{slot}|{kind}']['rel']:.3f}/{res[f'{t}|{slot}|{kind}']['rel_rare']:.3f} "
                f"({res[f'{t}|{slot}|{kind}']['cos']:.3f})" for kind in KINDS))
    print(f"rare rows: {next(iter(res.values()))['rare_rows']} of {next(iter(res.values()))['rows']}")


if __name__ == "__main__":
    main()
