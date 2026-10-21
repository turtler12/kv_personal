"""Golden values from the OLD stage 2 (``~/kvt_ref/kvt/distill.py`` ``DocObjective``, transformers 4.57.3) for
``tests/stage2/test_golden_parity.py``. Run in a separate process with the old venv, from outside the repo:

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/D-stage2/capture_old.py

A tiny random fp32 Qwen3 pair (source 2 layers, receiver 3 layers, both 2 KV heads x 16) and a centered per-head base
map (target layer t reads source layers ``BANDS[t]``). Writes ``old_distill.safetensors`` next to this file:

* ``src.*`` / ``tgt.*``: the two models' weights (fp32); ``map.L{t}.{k|v}.{W,x_mean,y_mean}``: the base map with
  heads concatenated along out (the new ``SlotLayerMap`` layout);
* ``init.L{t}.{k|v}.{A,B}``: the rank-4 adapter at step 0 (B overwritten with small random values so the low-rank
  path carries gradient to A from the first step);
* ``grad0.*``: the accumulated gradients of optimizer step 0 (before clipping); ``after.*``: the adapter after two
  AdamW steps of the old unbatched loop (``(step * eff_batch + j) % n`` doc order, ``_cosine_lr``, grad clip);
* metadata ``golden`` (JSON): docs, continuation lengths, the configs, per-doc training losses of both steps, the
  held-out pure KLs before / after, and per-doc loss values of the reverse-KL, top-k, per-layer (attn_out + hidden +
  attn_map) and mlp-adapter objectives.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
VOCAB, N_SPECIAL = 97, 16
BANDS = {0: (0,), 1: (0, 1), 2: (1,)}
HD, KV = 16, 2
TRAIN = [(20, 6), (26, 9), (17, 4), (23, 8)]      # (doc length, continuation length)
HELDOUT = [(22, 7), (19, 5)]


def qwen3(layers: int, hidden: int, seed: int) -> torch.nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=KV, head_dim=HD, max_position_embeddings=256,
                      rope_theta=1_000_000.0, tie_word_embeddings=False, initializer_range=0.1, pad_token_id=0,
                      bos_token_id=None, eos_token_id=2)
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(cfg).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def docs_of(spec: list[tuple[int, int]], seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(N_SPECIAL, VOCAB, (n,), generator=g).tolist() for n, _ in spec]


def base_map():
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(7)
    layer_maps, tensors = [], {}
    for t, band in BANDS.items():
        d_in = KV * HD * len(band)
        kinds = {}
        for kind, slot in (("key", "k"), ("value", "v")):
            W = torch.randn(d_in, KV * HD, generator=g) / d_in ** 0.5
            xm = torch.randn(d_in, generator=g) * 0.1
            ym = torch.randn(KV * HD, generator=g) * 0.1
            tensors.update({f"map.L{t}.{slot}.W": W, f"map.L{t}.{slot}.x_mean": xm[None].clone(),
                            f"map.L{t}.{slot}.y_mean": ym})
            kinds[kind] = tuple(LinearHeadMap(weights=W[:, h * HD:(h + 1) * HD].contiguous(), x_mean=xm,
                                              y_mean=ym[h * HD:(h + 1) * HD].contiguous(), source_layers=band,
                                              target_layer=t, target_head=h, kind=kind) for h in range(KV))
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=band, key_maps=kinds["key"],
                                         value_maps=kinds["value"]))
    art = TransferMapArtifact(source_model_id="src", source_revision="r", target_model_id="tgt",
                              target_revision="r", layer_maps=tuple(layer_maps), source_kv_heads=KV, head_dim=HD)
    return art, tensors


def objective(src, tgt, base, cfg, conts, *, b_seed: int | None, teacher=None, plc=None):
    from kvt.distill import DocObjective, init_trainable

    torch.manual_seed(1234)
    params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
    if b_seed is not None:     # a non-zero second factor (B / V) so the first step trains A / U too
        g = torch.Generator().manual_seed(b_seed)
        with torch.no_grad():
            for entry in lora.values():
                entry[-1].copy_(torch.randn(entry[-1].shape, generator=g) * 0.05)
    obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=teacher, plc=plc,
                       train_dev=torch.device("cpu"), rt_dtype=torch.float32)
    obj.doc_conts = conts
    return obj, params, lora


def key(t: int, kind: str) -> str:
    return f"L{t}.{'k' if kind == 'key' else 'v'}"


def main() -> None:
    from kvt.distill import DistillConfig, PerLayerCapture, _cosine_lr, teacher_topk

    src, tgt = qwen3(2, 32, 101), qwen3(3, 48, 202)
    base, map_tensors = base_map()
    train, held = docs_of(TRAIN, 11), docs_of(HELDOUT, 12)
    conts = [c for _, c in TRAIN] + [c for _, c in HELDOUT]
    all_docs, n = train + held, len(train)
    cfg = DistillConfig(distill_rank=4, distill_init_std=0.02, steps=2, lr=1e-2, warmup_frac=0.5,
                        lr_schedule="cosine", weight_decay=0.01, grad_clip=1.0, eff_batch=3, continuation_len=9)
    obj, params, lora = objective(src, tgt, base, cfg, conts, b_seed=5)
    tensors = {f"src.{k}": v.contiguous() for k, v in src.state_dict().items()}
    tensors.update({f"tgt.{k}": v.contiguous() for k, v in tgt.state_dict().items()})
    tensors.update(map_tensors)
    for (t, kind), (a, b) in lora.items():
        tensors[f"init.{key(t, kind)}.A"], tensors[f"init.{key(t, kind)}.B"] = a.detach().clone(), b.detach().clone()

    def heldout() -> list[float]:
        with torch.no_grad():
            return [float(obj.loss(all_docs[n + j], n + j, pure_kl=True)) for j in range(len(held))]

    gold = {"train": train, "heldout": held, "conts": conts, "bands": {str(k): list(v) for k, v in BANDS.items()},
            "cfg": {"rank": 4, "init_std": 0.02, "steps": 2, "lr": 1e-2, "warmup_frac": 0.5, "schedule": "cosine",
                    "weight_decay": 0.01, "grad_clip": 1.0, "eff_batch": 3},
            "heldout_before": heldout(), "train_losses": [], "lr": []}
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = _cosine_lr(step, cfg)
        gold["lr"].append(_cosine_lr(step, cfg))
        opt.zero_grad()
        losses = []
        for j in range(cfg.eff_batch):
            di = (step * cfg.eff_batch + j) % n
            loss = obj.loss(train[di], di) / cfg.eff_batch
            loss.backward()
            losses.append(float(loss) * cfg.eff_batch)
        gold["train_losses"].append(losses)
        if step == 0:
            for (t, kind), (a, b) in lora.items():
                tensors[f"grad0.{key(t, kind)}.A"] = a.grad.detach().clone()
                tensors[f"grad0.{key(t, kind)}.B"] = b.grad.detach().clone()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
    for (t, kind), (a, b) in lora.items():
        tensors[f"after.{key(t, kind)}.A"], tensors[f"after.{key(t, kind)}.B"] = a.detach().clone(), b.detach().clone()
    gold["heldout_after"] = heldout()

    # ---- other objectives: per-doc loss values at the (B-randomised) init ----
    def values(o, idx) -> list[float]:
        return [float(o.loss(all_docs[i], i)) for i in idx]

    from dataclasses import replace

    o_rev, _, _ = objective(src, tgt, base, replace(cfg, divergence="reverse"), conts, b_seed=5)
    with torch.no_grad():
        gold["reverse"] = values(o_rev, [0, 1])
    topk = [teacher_topk(tgt, d, c, 8) for d, c in zip(all_docs, conts, strict=True)]
    o_top, _, _ = objective(src, tgt, base, replace(cfg, teacher_topk=8), conts, b_seed=5, teacher=topk)
    with torch.no_grad():
        gold["topk"] = values(o_top, [0, 1])
    mlp_cfg = replace(cfg, adapter="mlp", distill_rank=3)
    o_mlp, _, mlp_lora = objective(src, tgt, base, mlp_cfg, conts, b_seed=9)
    for (t, kind), (u, b1, v) in mlp_lora.items():
        tensors[f"mlp.{key(t, kind)}.up"], tensors[f"mlp.{key(t, kind)}.b1"] = u.detach().clone(), b1.detach().clone()
        tensors[f"mlp.{key(t, kind)}.down"] = v.detach().clone()
    with torch.no_grad():
        gold["mlp"] = values(o_mlp, [0, 1])
    pl_cfg = replace(cfg, loss_attn_out=0.5, loss_hidden=0.25, loss_attn_map=0.3, loss_every=2)
    plc = PerLayerCapture(tgt, pl_cfg, torch.device("cpu"))
    o_pl, _, _ = objective(src, tgt, base, pl_cfg, conts, b_seed=5, plc=plc)
    with torch.no_grad():
        gold["per_layer"] = values(o_pl, [0, 1])
        gold["per_layer_kl"] = [float(o_pl.loss(all_docs[i], i, pure_kl=True)) for i in (0, 1)]
    gold["per_layer_layers"] = plc.layers
    plc.remove()
    save_file(tensors, str(HERE / "old_distill.safetensors"), metadata={"golden": json.dumps(gold)})
    print(json.dumps({k: v for k, v in gold.items() if k not in ("train", "heldout")}, indent=1))


if __name__ == "__main__":
    main()
