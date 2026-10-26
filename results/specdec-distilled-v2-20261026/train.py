#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""v2 residual distillation: frozen ridge base + trainable low-rank residual.

mapped = base(ridge affine, frozen) + residual
  residual rank-r:  dY = ((X - xmean) @ A) @ B   per target layer/kind,
  A: [feat, r], B: [r, heads*dim]; zero-init B so step 0 == ridge.
  mlp: dY = relu((X - xmean) @ A) @ B (bottleneck r).

Loss: forward KL vs 70B top-16 teacher logits over KL_TOKENS teacher-forced steps,
through the frozen 8B. Early stop on held-out val KL (eval every EVAL_EVERY steps,
patience PATIENCE evals). Saves a standard TransferMapArtifact with the residual
baked into per-head weights (W' = W + A@B per head slice) -- only valid for the
linear residual; MLP arm saves its own format and is screen-only.

Args: --arm {r16,r64,r16-vonly,mlp64,r16-ce,r16-lowlr,r16-obqa,r16-k32}
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--base-mapper", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=640)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


ARMS = {
    "r16":      dict(rank=16, lr=3e-4, kl_tokens=16, data="mix", loss="kl", vonly=False, mlp=False),
    "r16-k32":  dict(rank=16, lr=3e-4, kl_tokens=32, data="mix", loss="kl", vonly=False, mlp=False),
    "r64":      dict(rank=64, lr=3e-4, kl_tokens=16, data="mix", loss="kl", vonly=False, mlp=False),
    "r16-obqa": dict(rank=16, lr=3e-4, kl_tokens=16, data="obqa", loss="kl", vonly=False, mlp=False),
    "r16-vonly": dict(rank=16, lr=3e-4, kl_tokens=16, data="mix", loss="kl", vonly=True, mlp=False),
    "mlp64":    dict(rank=64, lr=3e-4, kl_tokens=16, data="mix", loss="kl", vonly=False, mlp=True),
    "r16-ce":   dict(rank=16, lr=3e-4, kl_tokens=16, data="mix", loss="ce", vonly=False, mlp=False),
    "r16-lowlr": dict(rank=16, lr=1e-4, kl_tokens=16, data="mix", loss="kl", vonly=False, mlp=False),
}


def main():
    args = parse_args()
    cfg = ARMS[args.arm]
    torch.manual_seed(20261026)
    random.seed(20261026)
    C = Path.home() / "ultravox_campaign"
    V2 = C / "specdec-v2"
    device = torch.device(args.device)

    from router.research.real_kv_transfer.mapper import (
        LinearHeadMap, TargetLayerMap, TransferMapArtifact,
        load_mapper_artifact, save_mapper_artifact,
    )
    from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
    from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import ModelSpec, _load_wrapper
    from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
        DRAFT_BACKBONE, DRAFT_BACKBONE_REVISION, DRAFT_MODEL, DRAFT_REVISION,
    )
    import transformers
    import transformers.activations as _act
    if not hasattr(_act, "PytorchGELUTanh"):
        _act.PytorchGELUTanh = _act.GELUTanh

    art = load_mapper_artifact(args.base_mapper, device="cpu")

    # ---- datasets: (cache_root, teachers_json, id_offset_namespace)
    def tload(p):
        d = json.loads(Path(p).read_text())
        return {int(k): v for k, v in d["teachers"].items()}

    sources = []
    obqa_T = tload(V2 / "teachers-obqa.json")
    sources.append(("obqa", C / "source-70b-openbookqa-dev", obqa_T,
                    [i for i in range(0, 320) if i in obqa_T]))
    if cfg["data"] == "mix":
        mmsu_T = tload(V2 / "teachers-mmsu.json")
        sdqa_T = tload(V2 / "teachers-sdqa.json")
        sources.append(("mmsu", V2 / "mmsu-src70", mmsu_T,
                        [i for i in range(0, 300) if i in mmsu_T]))
        sources.append(("sdqa", V2 / "sdqa-src70", sdqa_T,
                        [i for i in range(0, 100) if i in sdqa_T]))
    # validation: OBQA 320-383 + MMSU 300-359
    val_items = [("obqa", C / "source-70b-openbookqa-dev", obqa_T, i)
                 for i in range(320, 384) if i in obqa_T]
    if cfg["data"] == "mix":
        val_items += [("mmsu", V2 / "mmsu-src70", mmsu_T, i)
                      for i in range(300, 360) if i in mmsu_T]
    train_items = [(n, r, T, i) for (n, r, T, idxs) in sources for i in idxs]
    print(json.dumps({"train": len(train_items), "val": len(val_items)}), flush=True)

    # ---- frozen 8B
    spec = ModelSpec(DRAFT_MODEL, DRAFT_REVISION, DRAFT_BACKBONE, DRAFT_BACKBONE_REVISION, str(device))
    la = argparse.Namespace(local_files_only=True, attn_implementation="sdpa")
    lm = _load_wrapper(spec, torch=torch, source_quantization=None, args=la).model.language_model
    for p_ in lm.parameters():
        p_.requires_grad_(False)
    lm.eval()
    rope = QwenRotaryAdapter(lm)

    # ---- frozen base params + trainable residual
    rank = cfg["rank"]
    layer_state = []
    trainables = []
    for lmap in sorted(art.layer_maps, key=lambda m: m.target_layer):
        def stk(maps, attr):
            return torch.stack([torch.as_tensor(getattr(m, attr), dtype=torch.float32)
                                for m in maps]).to(device)
        kW, kX, kY = stk(lmap.key_maps, "weights"), stk(lmap.key_maps, "x_mean"), stk(lmap.key_maps, "y_mean")
        vW, vX, vY = stk(lmap.value_maps, "weights"), stk(lmap.value_maps, "x_mean"), stk(lmap.value_maps, "y_mean")
        feat = kW.shape[1]
        heads, dim = kW.shape[0], kW.shape[2]
        def mk_res():
            A = (torch.randn(feat, rank, device=device) * 0.01).requires_grad_(True)
            B = torch.zeros(rank, heads * dim, device=device).requires_grad_(True)
            return A, B
        kA, kB = mk_res() if not cfg["vonly"] else (None, None)
        vA, vB = mk_res()
        st = dict(tl=lmap.target_layer, src=lmap.source_layers, heads=heads, dim=dim,
                  kW=kW, kX=kX, kY=kY, vW=vW, vX=vX, vY=vY, kA=kA, kB=kB, vA=vA, vB=vB)
        layer_state.append(st)
        for t in (kA, kB, vA, vB):
            if t is not None:
                trainables.append(t)
    print(json.dumps({"trainable_params": sum(t.numel() for t in trainables)}), flush=True)
    opt = torch.optim.AdamW(trainables, lr=cfg["lr"], weight_decay=0.0)

    act = torch.relu if cfg["mlp"] else (lambda x: x)

    def map_cache(ks, vs, positions, grad=True):
        s = ks.shape[-2]
        out_layers = []
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            for st in layer_state:
                kf = torch.cat([ks[l].permute(0, 2, 1, 3).reshape(1, s, -1) for l in st["src"]], -1).float()
                vf = torch.cat([vs[l].permute(0, 2, 1, 3).reshape(1, s, -1) for l in st["src"]], -1).float()
                h, d = st["heads"], st["dim"]
                mk = torch.einsum("bhsf,hfd->bhsd", kf.unsqueeze(1) - st["kX"][None, :, None, :], st["kW"]) + st["kY"][None, :, None, :]
                mv = torch.einsum("bhsf,hfd->bhsd", vf.unsqueeze(1) - st["vX"][None, :, None, :], st["vW"]) + st["vY"][None, :, None, :]
                if st["kA"] is not None:
                    dk = act((kf - st["kX"].mean(0)) @ st["kA"]) @ st["kB"]
                    mk = mk + dk.view(1, s, h, d).permute(0, 2, 1, 3)
                dv = act((vf - st["vX"].mean(0)) @ st["vA"]) @ st["vB"]
                mv = mv + dv.view(1, s, h, d).permute(0, 2, 1, 3)
                mk = rope.apply_keys(mk.to(torch.bfloat16), positions, st["tl"])
                out_layers.append((mk, mv.to(torch.bfloat16)))
        return out_layers

    def forward_loss(item, grad=True, kl_tokens=None):
        name, root, T, index = item
        kl_tokens = kl_tokens or cfg["kl_tokens"]
        t = load_file(root / f"sample-{index:03d}.safetensors")
        ks = torch.stack([t[f"layers.{i}.key_content"] for i in range(80)]).to(device)
        vs = torch.stack([t[f"layers.{i}.value"] for i in range(80)]).to(device)
        boundary = int(t["boundary_token_id"].item())
        s = ks.shape[-2]
        positions = torch.arange(s, device=device)
        teach = T[index]
        ids = teach["ids"][:kl_tokens]
        if len(ids) < 2:
            return None
        layers = map_cache(ks, vs, positions, grad=grad)
        cache = transformers.DynamicCache()
        for i, (k, v) in enumerate(layers):
            cache.update(k, v, i)
        input_ids = torch.tensor([[boundary] + ids[:-1]], device=device)
        pos = torch.arange(s, s + input_ids.shape[1], device=device)
        out = lm(input_ids=input_ids, past_key_values=cache,
                 cache_position=pos, position_ids=pos.unsqueeze(0),
                 use_cache=True, return_dict=True)
        logits = out.logits[0].float()
        n = logits.shape[0]
        if cfg["loss"] == "ce" and grad:
            labels = torch.tensor(ids[:n], device=device)
            return torch.nn.functional.cross_entropy(logits, labels)
        # forward KL vs top-16 teacher distribution
        top_ids = torch.tensor(teach["top_ids"][:n], device=device)
        top_lg = torch.tensor(teach["top_logits"][:n], device=device)
        tprob = torch.softmax(top_lg, -1)
        slog = torch.log_softmax(logits, -1)
        sel = torch.gather(slog, 1, top_ids)
        return -(tprob * sel).sum(-1).mean()

    def val_kl():
        tot, n = 0.0, 0
        for it in val_items:
            l = forward_loss(it, grad=False, kl_tokens=16)
            if l is not None:
                tot += float(l.item())
                n += 1
        return tot / max(n, 1)

    best = val_kl()
    print(json.dumps({"step": 0, "val_kl": round(best, 4)}), flush=True)
    best_state = [ {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()} for st in layer_state ]
    bad = 0
    order = list(train_items)
    random.shuffle(order)
    cur = 0
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        if cur >= len(order):
            random.shuffle(order)
            cur = 0
        loss = forward_loss(order[cur], grad=True)
        cur += 1
        if loss is None:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainables, 1.0)
        opt.step()
        if step % args.eval_every == 0:
            vk = val_kl()
            print(json.dumps({"step": step, "loss": round(float(loss.item()), 4),
                              "val_kl": round(vk, 4),
                              "sec_per_step": round((time.time()-t0)/step, 2)}), flush=True)
            if vk < best - 1e-4:
                best = vk
                bad = 0
                best_state = [ {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()} for st in layer_state ]
            else:
                bad += 1
                if bad >= args.patience:
                    print(json.dumps({"early_stop": step, "best_val_kl": round(best, 4)}), flush=True)
                    break

    # ---- bake best into standard artifact (linear arms only)
    if cfg["mlp"]:
        torch.save({"layer_state": [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in st.items()} for st in best_state],
                    "cfg": cfg, "val_kl": best}, args.out.with_suffix(".pt"))
        print(json.dumps({"saved_mlp": str(args.out.with_suffix('.pt')), "best_val_kl": best}), flush=True)
        return
    new_layers = []
    for lmap, st in zip(sorted(art.layer_maps, key=lambda m: m.target_layer), best_state):
        h, d = st["heads"], st["dim"]
        def rebuild(maps, W, X, Y, A, B, kind):
            res = []
            # residual weight: A@B reshaped per head. Note residual centering uses X.mean(0);
            # fold the offset into y_mean per head: dY_h = (x - xbar)@(AB)_h; base uses (x - X_h).
            if A is not None:
                AB = (A @ B).view(-1, h, d)  # [feat, heads, dim]
            for hi, m in enumerate(maps):
                Wn = W[hi].clone()
                Yn = Y[hi].clone()
                if A is not None:
                    Wh = AB[:, hi, :]                      # [feat, dim]
                    Wn = Wn + Wh
                    Yn = Yn + (X[hi] - st["kX"].mean(0) if kind == "key" else X[hi] - st["vX"].mean(0)) @ Wh
                res.append(LinearHeadMap(
                    weights=Wn.cpu(), x_mean=X[hi].cpu(), y_mean=Yn.cpu(),
                    source_layers=m.source_layers, target_layer=m.target_layer,
                    target_head=m.target_head, kind=kind, ridge_lambda=m.ridge_lambda))
            return tuple(res)
        new_layers.append(TargetLayerMap(
            target_layer=lmap.target_layer, source_layers=lmap.source_layers,
            key_maps=rebuild(lmap.key_maps, st["kW"], st["kX"], st["kY"], st["kA"], st["kB"], "key"),
            value_maps=rebuild(lmap.value_maps, st["vW"], st["vX"], st["vY"], st["vA"], st["vB"], "value")))
    new_art = TransferMapArtifact(
        source_model_id=art.source_model_id, source_revision=art.source_revision,
        target_model_id=art.target_model_id, target_revision=art.target_revision,
        layer_maps=tuple(new_layers), source_kv_heads=art.source_kv_heads,
        head_dim=art.head_dim,
        metadata={**art.metadata, "v2_arm": args.arm, "v2_val_kl": f"{best:.4f}"})
    save_mapper_artifact(new_art, args.out)
    print(json.dumps({"saved": str(args.out), "best_val_kl": round(best, 4)}), flush=True)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
