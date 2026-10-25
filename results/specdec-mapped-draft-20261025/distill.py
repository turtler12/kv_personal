#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Distill the 70B->8B cache mapper on verifier token agreement.

Trainable parameters: per-layer K/V head-map weights + y_means (init from the
ridge artifact). Frozen: the 8B decoder. Objective: teacher-forced cross-entropy
on the 70B's greedy continuation tokens, decoded by the 8B from the mapped cache.

For each training sample:
  mapped_cache = mapper(70B content cache)   [differentiable]
  logits_t = frozen8B(teacher tokens, past=mapped_cache)
  loss = CE(logits over first K steps, teacher tokens)

Env/args: see parse_args.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mapper", type=Path, required=True)
    p.add_argument("--teachers", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-start", type=int, default=0)
    p.add_argument("--train-count", type=int, default=320)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--kl-tokens", type=int, default=16, help="teacher steps in the loss")
    p.add_argument("--seed", type=int, default=20261025)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    C = Path.home() / "ultravox_campaign"
    SRC = C / "source-70b-openbookqa-dev"

    from router.research.real_kv_transfer.mapper import (
        LinearHeadMap, TargetLayerMap, TransferMapArtifact,
        load_mapper_artifact, save_mapper_artifact,
    )
    from router.research.real_kv_transfer.modeling import QwenRotaryAdapter, apply_rope
    from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import ModelSpec, _load_wrapper
    from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
        DRAFT_BACKBONE, DRAFT_BACKBONE_REVISION, DRAFT_MODEL, DRAFT_REVISION,
    )
    import transformers
    import transformers.activations as _act
    if not hasattr(_act, "PytorchGELUTanh"):
        _act.PytorchGELUTanh = _act.GELUTanh

    device = torch.device(args.device)
    art = load_mapper_artifact(args.mapper, device="cpu")

    # teachers
    teachers: dict[int, list[int]] = {}
    for tp in args.teachers:
        payload = json.loads(tp.read_text())
        teachers.update({int(k): v for k, v in payload["teachers"].items()})
    train_indices = [i for i in range(args.train_start, args.train_start + args.train_count)
                     if i in teachers]
    print(json.dumps({"train_samples": len(train_indices)}), flush=True)

    # 8B draft model, frozen
    spec = ModelSpec(DRAFT_MODEL, DRAFT_REVISION, DRAFT_BACKBONE, DRAFT_BACKBONE_REVISION,
                     str(device))
    load_args = argparse.Namespace(local_files_only=True, attn_implementation="sdpa")
    loaded = _load_wrapper(spec, torch=torch, source_quantization=None, args=load_args)
    lm = loaded.model.language_model
    for p_ in lm.parameters():
        p_.requires_grad_(False)
    lm.eval()
    rope = QwenRotaryAdapter(lm)

    # trainable parameters from artifact (fp32 masters)
    layer_params = []  # (target_layer, source_layers, kW, kY, kX, vW, vY, vX)
    for lmap in sorted(art.layer_maps, key=lambda m: m.target_layer):
        def stack(maps, attr):
            return torch.stack([torch.as_tensor(getattr(m, attr), dtype=torch.float32)
                                for m in maps]).to(device)
        kW = stack(lmap.key_maps, "weights").requires_grad_(True)
        kY = stack(lmap.key_maps, "y_mean").requires_grad_(True)
        kX = stack(lmap.key_maps, "x_mean")  # frozen centering
        vW = stack(lmap.value_maps, "weights").requires_grad_(True)
        vY = stack(lmap.value_maps, "y_mean").requires_grad_(True)
        vX = stack(lmap.value_maps, "x_mean")
        layer_params.append((lmap.target_layer, lmap.source_layers, kW, kY, kX, vW, vY, vX))
    trainable = [t for lp in layer_params for t in (lp[2], lp[3], lp[5], lp[6])]
    print(json.dumps({"trainable_tensors": len(trainable),
                      "params": sum(t.numel() for t in trainable)}), flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps,
                                                       eta_min=args.lr * 0.1)

    def load_source(index):
        t = load_file(SRC / f"sample-{index:03d}.safetensors")
        ks = torch.stack([t[f"layers.{i}.key_content"] for i in range(80)]).to(device)
        vs = torch.stack([t[f"layers.{i}.value"] for i in range(80)]).to(device)
        boundary = t["boundary_token_id"].to(device)
        return ks, vs, boundary

    def map_cache(ks, vs, positions):
        """Differentiable mapper forward. ks/vs: [80,1,8,S,128] content-space."""
        s = ks.shape[-2]
        cache_layers = []
        for (tl, src_layers, kW, kY, kX, vW, vY, vX) in layer_params:
            # features: concat source layers, flatten heads -> [1, s, k*8*128]
            kf = torch.cat([ks[l].permute(0, 2, 1, 3).reshape(1, s, -1) for l in src_layers], -1)
            vf = torch.cat([vs[l].permute(0, 2, 1, 3).reshape(1, s, -1) for l in src_layers], -1)
            kf = kf.float()
            vf = vf.float()
            mk = torch.einsum("bhsf,hfd->bhsd", (kf.unsqueeze(1) - kX[None, :, None, :]), kW) + kY[None, :, None, :]
            mv = torch.einsum("bhsf,hfd->bhsd", (vf.unsqueeze(1) - vX[None, :, None, :]), vW) + vY[None, :, None, :]
            mk = rope.apply_keys(mk.to(torch.bfloat16), positions, tl)
            cache_layers.append((mk, mv.to(torch.bfloat16)))
        return cache_layers

    def build_cache(cache_layers):
        c = transformers.DynamicCache()
        for i, (k, v) in enumerate(cache_layers):
            c.update(k, v, i)
        return c

    step = 0
    ema = None
    order = list(train_indices)
    random.shuffle(order)
    cursor = 0
    t0 = time.time()
    while step < args.steps:
        if cursor >= len(order):
            random.shuffle(order)
            cursor = 0
        index = order[cursor]
        cursor += 1
        ks, vs, boundary = load_source(index)
        s = ks.shape[-2]
        positions = torch.arange(s, device=device)
        teach = teachers[index][: args.kl_tokens]
        if len(teach) < 2:
            continue
        cache_layers = map_cache(ks, vs, positions)
        cache = build_cache(cache_layers)
        # teacher forcing: input = [boundary, t0..t_{n-2}]; labels = [t0..t_{n-1}]
        input_ids = torch.tensor([[int(boundary.item())] + teach[:-1]], device=device)
        labels = torch.tensor(teach, device=device)
        pos = torch.arange(s, s + input_ids.shape[1], device=device)
        out = lm(input_ids=input_ids, past_key_values=cache,
                 cache_position=pos, position_ids=pos.unsqueeze(0),
                 use_cache=True, return_dict=True)
        loss = torch.nn.functional.cross_entropy(
            out.logits[0].float(), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        step += 1
        lv = float(loss.item())
        ema = lv if ema is None else 0.95 * ema + 0.05 * lv
        del ks, vs, cache, cache_layers, out
        if step % args.log_every == 0:
            print(json.dumps({"step": step, "loss": round(lv, 4),
                              "ema": round(ema, 4),
                              "sec_per_step": round((time.time() - t0) / step, 2)}),
                  flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save(art, layer_params, args.out)
            print(json.dumps({"saved": str(args.out), "step": step}), flush=True)
    print("TRAIN_DONE", flush=True)


def save(art, layer_params, out):
    from router.research.real_kv_transfer.mapper import (
        LinearHeadMap, TargetLayerMap, TransferMapArtifact, save_mapper_artifact,
    )
    new_layers = []
    by_target = {lp[0]: lp for lp in layer_params}
    for lmap in sorted(art.layer_maps, key=lambda m: m.target_layer):
        (_, src_layers, kW, kY, kX, vW, vY, vX) = by_target[lmap.target_layer]
        def rebuild(maps, W, Y, X, kind):
            res = []
            for h, m in enumerate(maps):
                res.append(LinearHeadMap(
                    weights=W[h].detach().cpu(), x_mean=X[h].detach().cpu(),
                    y_mean=Y[h].detach().cpu(), source_layers=m.source_layers,
                    target_layer=m.target_layer, target_head=m.target_head,
                    kind=kind, ridge_lambda=m.ridge_lambda))
            return tuple(res)
        new_layers.append(TargetLayerMap(
            target_layer=lmap.target_layer, source_layers=lmap.source_layers,
            key_maps=rebuild(lmap.key_maps, kW, kY, kX, "key"),
            value_maps=rebuild(lmap.value_maps, vW, vY, vX, "value")))
    new_art = TransferMapArtifact(
        source_model_id=art.source_model_id, source_revision=art.source_revision,
        target_model_id=art.target_model_id, target_revision=art.target_revision,
        layer_maps=tuple(new_layers), source_kv_heads=art.source_kv_heads,
        head_dim=art.head_dim,
        metadata={**art.metadata, "distilled": "verifier-token-agreement"})
    save_mapper_artifact(new_art, out)


if __name__ == "__main__":
    main()
