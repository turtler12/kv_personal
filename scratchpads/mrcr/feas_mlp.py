"""Feasibility filter: does a NONLINEAR per-position map beat ridge on the same features? (branch mrcr-investigate,
2026-10-24; brainstorm C gate 2 / A #5b). NOT a result of record.

Same docs / rows / features as feas_tok.py's src_tok (band K / V of the nu = 8 relative-depth layers + E_src[t],
E_src[t-1]); target = the receiver's RoPE-free K / V at one layer. Arms: ridge (closed form, lam .01 x mean diagonal,
as stage 1) vs a residual MLP on top of the ridge prediction (2 hidden layers of --hidden, GELU, AdamW, trained on the
train rows' ridge residual, early-stopped on 10% of the train docs). Metric: held-out relative error ||pred - y|| /
||y|| (and cosine) over all rows. If the MLP cannot lower the held-out error well below ridge, the 1.7B's per-position
state does not hold more of the 8B's K / V than a linear map already reads, and only cross-position / receiver-side
computation can close the alpha target (NOTES.md section 7).

  CUDA_VISIBLE_DEVICES=3 python scratchpads/mrcr/feas_mlp.py --target 18 --slot v
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def shift(x: torch.Tensor, k: int) -> torch.Tensor:
    return torch.cat([torch.zeros_like(x[:k]), x[:-k]], dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--heldout", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--targets", default="18,30")
    ap.add_argument("--slots", default="v,k")
    ap.add_argument("--nu", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--stride", type=int, default=6, help="pool rows[::stride] (6 -> 48 docs, 3 -> 96)")
    ap.add_argument("--out", default="/root/kvt/logs/mrcr/feas_mlp.json")
    a = ap.parse_args()
    from kvt.data.sources import read_pin
    from kvt.evals.run import load_arm
    from kvt.maps.bridge import stacked
    from kvt.methods.ridge import relative_depth_band
    from kvt.pipeline.runner import node_speed, planned

    torch.manual_seed(0)
    p = planned(Path(a.pipeline), None)
    node = p.node(f"eval-{a.pair}/map:sup1k_tok/mrcr@off/screen")
    body = node.body()
    loaded = load_arm(body.spec, body.arm(), body.pair, models=body.models(),
                      speed=node_speed(p.ctx, node, p.ctx.pipeline), rules=p.ctx.rules, tokens=a.tokens)
    src, rec, tok = loaded.source, loaded.decoder, loaded.tok
    _m, _s, rows = read_pin("generic-mix-v4-qwen3")
    texts = [r["text"] for r in rows[::a.stride]]
    S, T = len(src.model.model.layers), len(rec.model.model.layers)
    targets = [int(x) for x in a.targets.split(",")]
    slots = a.slots.split(",")
    dev = torch.device("cuda")
    e_src = src.model.model.embed_tokens
    xs: dict[int, list[torch.Tensor]] = {t: [] for t in targets}
    ys: dict[tuple, list[torch.Tensor]] = {(t, s): [] for t in targets for s in slots}
    for d, text in enumerate(texts):
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :a.tokens]
        with torch.inference_mode():
            out = src.prefill(ids.to(src.input_device), logits_to_keep=1)
            ss = stacked(src.to_slots(out.cache))
            del out
            ro = rec.prefill(ids.to(rec.input_device), logits_to_keep=1)
            rs = rec.to_slots(ro.cache)
            del ro
            es = e_src(ids.to(src.input_device))[0].float()
        for t in targets:
            band = relative_depth_band(t, S, T, a.nu)
            x = torch.cat([ss[s][l][0].float() for l in band for s in ("k", "v")] + [es, shift(es, 1)], dim=-1)
            xs[t].append(x.to(torch.bfloat16).cpu())
            for s in slots:
                ys[(t, s)].append(rs[s][t][0].float().cpu())
        del ss, rs
        torch.cuda.empty_cache()
        print(f"doc {d + 1}/{len(texts)}", flush=True)
    n_tr = len(texts) - a.heldout
    n_val = max(1, n_tr // 10)
    res = {}
    for t in targets:
        xtr = torch.cat(xs[t][:n_tr - n_val]).to(dev).float()
        xva = torch.cat(xs[t][n_tr - n_val:n_tr]).to(dev).float()
        xte = torch.cat(xs[t][n_tr:]).to(dev).float()
        mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-4)
        xx = torch.zeros(xtr.shape[1], xtr.shape[1], dtype=torch.float64, device=dev)
        for i in range(0, xtr.shape[0], 16384):              # chunked: the fp64 design never exists whole
            c = xtr[i:i + 16384].double()
            xx += c.T @ c
        reg = a.lam * xx.diagonal().mean()
        lu = torch.linalg.lu_factor(xx + reg * torch.eye(xx.shape[0], dtype=xx.dtype, device=dev))
        del xx
        for s in slots:
            ytr = torch.cat(ys[(t, s)][:n_tr - n_val]).to(dev)
            yva = torch.cat(ys[(t, s)][n_tr - n_val:n_tr]).to(dev)
            yte = torch.cat(ys[(t, s)][n_tr:]).to(dev)
            xy = torch.zeros(xtr.shape[1], ytr.shape[1], dtype=torch.float64, device=dev)
            for i in range(0, xtr.shape[0], 16384):
                xy += xtr[i:i + 16384].double().T @ ytr[i:i + 16384].double()
            w = torch.linalg.lu_solve(*lu, xy).float()
            del xy

            def rel(pred: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
                r = ((pred - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)).mean()
                c = torch.nn.functional.cosine_similarity(pred, y, dim=-1).mean()
                return float(r), float(c)

            ridge_te = rel(xte @ w, yte)
            mlp = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], a.hidden), torch.nn.GELU(),
                                      torch.nn.Linear(a.hidden, a.hidden), torch.nn.GELU(),
                                      torch.nn.Linear(a.hidden, ytr.shape[1])).to(dev)
            torch.nn.init.zeros_(mlp[-1].weight)
            torch.nn.init.zeros_(mlp[-1].bias)
            opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=0.01)
            best, best_state = 1e9, None
            for ep in range(a.epochs):
                perm = torch.randperm(xtr.shape[0], device=dev)
                for i in range(0, len(perm), 1024):
                    b = perm[i:i + 1024]
                    xb = xtr[b]
                    pred = xb @ w + mlp((xb - mu) / sd)
                    loss = ((pred - ytr[b]) ** 2).sum(-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    v = rel(xva @ w + mlp((xva - mu) / sd), yva)[0]
                print(f"  L{t} {s} epoch {ep}: val rel {v:.4f} (ridge val {rel(xva @ w, yva)[0]:.4f})", flush=True)
                if v < best:
                    best, best_state = v, {k: x.clone() for k, x in mlp.state_dict().items()}
            mlp.load_state_dict(best_state)
            with torch.no_grad():
                mlp_te = rel(xte @ w + mlp((xte - mu) / sd), yte)
            res[f"{t}|{s}"] = {"ridge": ridge_te, "mlp": mlp_te}
            print(f"RESULT layer {t} {s}: held-out rel (cos) ridge {ridge_te[0]:.3f} ({ridge_te[1]:.3f})  "
                  f"ridge+MLP {mlp_te[0]:.3f} ({mlp_te[1]:.3f})", flush=True)
            del mlp, opt, w
            torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
