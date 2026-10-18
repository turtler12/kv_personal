"""1018: GPU smoke for the Mistral pair with a MULTI-GPU receiver (ministral-3B on cuda:0, mistral-128B spread over the
visible GPUs by kvt.mistral3.receiver_device_map; the first GPU takes a smaller layer share).

    KVT_RECEIVER_GPUS=0,1,2 python tools/mistral_smoke.py [--prefill ministral-3B] [--decode mistral-128B] \
        [--ctx 4096] [--steps 012345678]

Steps (PASS / FAIL each; exit 1 if any fails):
  0 load + memory        both models load (FP8 receiver dequantized to bf16); layer -> device split; GiB per GPU
  1 logits sanity        next-token NLL of real text (2 examples) for both models: finite and < --max-nll nats
  2 full-length cache    a ctx-token prefill: every layer's cache has ctx positions, 8 KV heads, and sits on that
                         layer's device (kvt.decode.layer_device)
  3 RoPE round trip      per layer, per model: strip(cached key) == k_proj output (no k_norm), apply(strip) == key
                         (bf16 tolerance; the receiver's yarn attention_scaling 1.416 is inverted exactly)
  4 identity bridge      the receiver's own cache through kvt.arm (identity map: strip, per-head map, re-RoPE, per-layer
                         device placement) then a continuation decoded on it == native (KL ~ 0)
  5 ring decode          kvt.reason.generate (greedy) == HF generate greedy (needs the reason agent's multi-GPU decode)
  6 backward             KL through the multi-GPU receiver w.r.t. a trainable cache on cuda:0 moved per layer to the
                         layer devices (as DocObjective does): finite non-zero grads on every layer
  7 chat ids             kvt.reason.build_ids (thinking off) == apply_chat_template with an empty system prompt
  8 mini stage 1+2       capture both models on 2 short docs (stride 4), fit the relative-depth uncentered base (nu 2),
                         one DocObjective loss + backward on a held-out doc: finite loss, finite non-zero adapter grads
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", default="ministral-3B")
    ap.add_argument("--decode", default="mistral-128B")
    ap.add_argument("--device", default="cuda:0", help="source device; the receiver uses KVT_RECEIVER_GPUS / all GPUs")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--max-nll", type=float, default=4.0)
    ap.add_argument("--steps", default="012345678")
    a = ap.parse_args()

    import torch

    from kvt.cache_adapter import to_legacy_cache
    from kvt.decode import layer_devices
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    fails: list[str] = []

    def report(step: int, ok: bool, msg: str) -> None:
        print(f"[smoke {step}] {'PASS' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(f"{step}: {msg}")

    gib = lambda b: b / 2**30  # noqa: E731

    def mem() -> str:
        return ", ".join(f"cuda:{i} {gib(torch.cuda.memory_allocated(i)):.1f}/{gib(torch.cuda.max_memory_allocated(i)):.1f}"
                         for i in range(torch.cuda.device_count()))

    dev = torch.device(a.device)
    torch.manual_seed(0)
    t0 = time.time()
    src = load_model(a.prefill, device=a.device)
    t1 = time.time()
    tgt = load_model(a.decode, device=a.device)
    tok = tgt.tokenizer
    devs = layer_devices(tgt.model)
    split = {str(d): sum(1 for x in devs if x == d) for d in dict.fromkeys(devs)}
    report(0, len(devs) == tgt.model.config.num_hidden_layers,
           f"source {t1 - t0:.0f}s, receiver {time.time() - t1:.0f}s; receiver layers per device {split}; "
           f"GiB allocated/peak per GPU: {mem()}")

    text = Path(__file__).resolve().parents[1].joinpath("CLAUDE.md").read_text()
    ids = tok.encode(text)  # BOS + text (kvt.mistral3.load_tokenizer prepends <s>)
    while len(ids) < a.ctx + 64:
        ids = ids + ids[1:]
    ctx_ids, cont_ids = ids[:a.ctx], ids[a.ctx:a.ctx + 64]

    if "1" in a.steps:
        examples = [ids[:1024], tok.encode(Path(__file__).read_text())[:1024]]
        nll = {}
        for name, m in (("src", src.model), ("tgt", tgt.model)):
            vals = []
            for ex in examples:
                x = torch.tensor([ex], device=dev)
                with torch.no_grad():
                    logits = m(input_ids=x).logits[0, :-1].float()
                vals.append(torch.nn.functional.cross_entropy(logits, x[0, 1:].to(logits.device)).item())
            nll[name] = vals
        ok = all(v == v and v < a.max_nll for vs in nll.values() for v in vs)
        report(1, ok, f"next-token NLL (nats) on 2 real-text examples: {a.prefill} "
               f"{[round(v, 3) for v in nll['src']]}, {a.decode} {[round(v, 3) for v in nll['tgt']]}")

    caches = {}
    for name, m in (("src", src), ("tgt", tgt)):
        if not set("2346") & set(a.steps):
            break
        pre: dict[int, torch.Tensor] = {}
        hooks = []
        for i, layer in enumerate(m.model.model.layers):
            hd = layer.self_attn.head_dim

            def hook(_mod, _inp, out, i=i, hd=hd):
                pre[i] = out.view(out.shape[0], out.shape[1], -1, hd).transpose(1, 2).float()
            hooks.append(layer.self_attn.k_proj.register_forward_hook(hook))
        with torch.no_grad():
            out = m.model(input_ids=torch.tensor([ctx_ids], device=dev), use_cache=True, logits_to_keep=1)
        for h in hooks:
            h.remove()
        legacy = to_legacy_cache(out.past_key_values)
        del out
        caches[name] = (legacy, pre)
        cfg = m.model.config
        ldevs = layer_devices(m.model)
        on_dev = all(k.device == d and v.device == d for (k, v), d in zip(legacy, ldevs))
        ok = (len(legacy) == cfg.num_hidden_layers and on_dev
              and all(tuple(k.shape) == (1, cfg.num_key_value_heads, a.ctx, k.shape[-1]) for k, _ in legacy))
        report(2, ok, f"{name}: {len(legacy)} layers, key {tuple(legacy[0][0].shape)}, on layer devices {on_dev}")
        if "3" in a.steps:
            rope = QwenRotaryAdapter(m.model)
            worst_strip = worst_rt = 0.0
            for i, (k, _v) in enumerate(legacy):
                pos = torch.arange(a.ctx, device=k.device)
                s = rope.strip_keys(k.float(), pos)
                p = pre[i].to(k.device)
                worst_strip = max(worst_strip, ((s - p).norm() / p.norm()).item())
                r = rope.apply_keys(s, pos)
                worst_rt = max(worst_rt, ((r - k.float()).norm() / k.float().norm()).item())
            report(3, worst_strip < 2e-2 and worst_rt < 2e-2,
                   f"{name}: attention_scaling {rope.attention_scaling:.4f}; max rel err strip-vs-k_proj "
                   f"{worst_strip:.2e}, apply(strip) {worst_rt:.2e}")
        pre.clear()

    if "4" in a.steps:
        from kvt import arm as arm_mod
        from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

        cfg = tgt.model.config
        h, hd = cfg.num_key_value_heads, cfg.head_dim
        maps = []
        for t in range(cfg.num_hidden_layers):
            per = {}
            for kind in ("key", "value"):
                hm = []
                for j in range(h):
                    w = torch.zeros(h * hd, hd)
                    w[j * hd:(j + 1) * hd] = torch.eye(hd)
                    hm.append(LinearHeadMap(weights=w, x_mean=torch.zeros(h * hd), y_mean=torch.zeros(hd),
                                            source_layers=(t,), target_layer=t, target_head=j, kind=kind))
                per[kind] = tuple(hm)
            maps.append(TargetLayerMap(target_layer=t, source_layers=(t,), key_maps=per["key"],
                                       value_maps=per["value"]))
        art = TransferMapArtifact(source_model_id="id", source_revision="r", target_model_id="id", target_revision="r",
                                  layer_maps=tuple(maps), source_kv_heads=h, head_dim=hd)
        rope = QwenRotaryAdapter(tgt.model)
        prompt = torch.tensor([ctx_ids + cont_ids])
        native = arm_mod.run_native(tgt.model, prompt).logits.float()
        bridged = arm_mod.bridged_prefix_cache(tgt.model, tgt.model, art, prompt[:, :a.ctx], bridge="mapped",
                                               source_rope=rope, target_rope=rope)
        placed = all(k.device == d for (k, _v), d in zip(bridged, layer_devices(tgt.model)))
        out = arm_mod.run_on_prefix(tgt.model, prompt[:, a.ctx:], bridged).logits.float().to(native.device)
        kl = torch.nn.functional.kl_div(out.log_softmax(-1), native.log_softmax(-1), log_target=True,
                                        reduction="sum").item()
        report(4, kl < 1e-2 and placed, f"identity bridge through kvt.arm: next-token KL {kl:.2e}, argmax "
               f"{int(out.argmax())}/{int(native.argmax())}, bridged layers on layer devices {placed}")
        del bridged, art, maps

    if "5" in a.steps:
        try:
            from kvt import arm as arm_mod
            from kvt.reason import GenJob, cache_len, generate

            prompts = [ids[:n] for n in (37, 211, 600)]
            new = 16
            hf = []
            for p in prompts:
                with torch.no_grad():
                    g = tgt.model.generate(torch.tensor([p], device=dev), max_new_tokens=new, do_sample=False,
                                           pad_token_id=tok.pad_token_id, eos_token_id=None)
                hf.append(g[0, len(p):].tolist())
            got: dict[int, list[int]] = {}

            def start(p):
                c = arm_mod.native_prefix_cache(tgt.model, torch.tensor([p[:-1]], dtype=torch.long))
                res = arm_mod.run_on_prefix(tgt.model, torch.tensor([p[-1:]], dtype=torch.long), c)
                return res.logits[0], res.cache
            jobs = [GenJob(key=i, seed=0, length=len(p), budget=new, start=lambda p=p: start(p))
                    for i, p in enumerate(prompts)]
            generate(tgt.model, iter(jobs), slots=2, cache_len=cache_len(max(map(len, prompts)), new),
                     stop_ids=set(), on_done=lambda j, g, f: got.__setitem__(j.key, list(g)), greedy=True,
                     compiled=False)
            first = [next((t for t, (x, y) in enumerate(zip(got[i], hf[i])) if x != y), None)
                     for i in range(len(prompts))]
            report(5, all(f is None or f >= 8 for f in first), f"ring decode vs HF generate: first divergence {first}")
        except Exception as exc:  # noqa: BLE001 - the reason agent's code path; report, keep going
            report(5, False, f"ring decode raised {type(exc).__name__}: {exc}")

    if "6" in a.steps:
        from kvt.distill import prefix_cache, recompute_layers_in_backward

        legacy, _ = caches["tgt"]
        n = min(1024, a.ctx)
        ldevs = layer_devices(tgt.model)
        for m_ in (src.model, tgt.model):  # frozen models, as in kvt.distill (else backward allocates weight grads)
            for p_ in m_.parameters():
                p_.requires_grad_(False)
        params = [(k[:, :, :n].detach().to(dev).clone().requires_grad_(True),
                   v[:, :, :n].detach().to(dev).clone().requires_grad_(True)) for k, v in legacy]
        with torch.no_grad():
            t_logits = tgt.model(input_ids=torch.tensor([ids[:n + 64]], device=dev)).logits[0, n:].float()
        noise = [0.01 * torch.randn_like(k) for k, _ in params]
        pairs = [((k + e).to(d), (v * 1.0).to(d)) for (k, v), e, d in zip(params, noise, ldevs)]
        cache = prefix_cache(pairs)
        pos = torch.arange(n, n + 64, device=dev)
        with recompute_layers_in_backward(tgt.model):
            s_logits = tgt.model(input_ids=torch.tensor([ids[n:n + 64]], device=dev), past_key_values=cache,
                                 cache_position=pos, position_ids=pos.unsqueeze(0), use_cache=True).logits[0].float()
        loss = torch.nn.functional.kl_div(s_logits.log_softmax(-1), t_logits.to(s_logits.device).log_softmax(-1),
                                          log_target=True, reduction="batchmean")
        loss.backward()
        gn = [p.grad.float().norm().item() for kv in params for p in kv if p.grad is not None]
        ok = len(gn) == 2 * len(params) and all(x == x and x < float("inf") for x in gn) and min(gn) > 0
        report(6, ok, f"backward across {len(set(map(str, ldevs)))} devices: loss {loss.item():.3e}, grads "
               f"{len(gn)}/{2 * len(params)} finite non-zero, norm range [{min(gn) if gn else 0:.2e}, "
               f"{max(gn) if gn else 0:.2e}]; GiB per GPU {mem()}")
        del params, pairs, cache, s_logits, t_logits, loss

    if "7" in a.steps:
        try:
            from kvt.reason import ReasonItem, build_ids

            it = ReasonItem(id="x", context="The meeting was on Tuesday.\nAlice spoke first.",
                            question="Who spoke first?", answer=None)
            mine, sp = build_ids(tok, it, thinking=False)
            # kvt's mistral3 format uses an EMPTY system prompt (the template's default system message is not used)
            ref = tok.apply_chat_template(
                [{"role": "system", "content": ""},
                 {"role": "user", "content": it.context.strip() + "\n\n" + it.question.strip()}], tokenize=True,
                add_generation_prompt=True)
            report(7, list(mine) == list(ref), f"build_ids == apply_chat_template with an empty system prompt "
                   f"({len(mine)} tokens, split {sp})")
        except Exception as exc:  # noqa: BLE001
            report(7, False, f"chat ids raised {type(exc).__name__}: {exc}")
    caches.clear()

    if "8" in a.steps:
        from kvt.calibration import capture_content_cache
        from kvt.distill import DistillConfig, DocObjective, fit_relative_depth_base, init_trainable
        from kvt.layer_selection import relative_depth_scores

        docs = [ids[i * 700:i * 700 + 512] for i in range(3)]
        t2 = time.time()
        sk, sv = capture_content_cache(src.model, docs[:2], stride=4, dtype="bfloat16")
        tk, tv = capture_content_cache(tgt.model, docs[:2], stride=4, dtype="bfloat16")
        ns, nt = sk.shape[0], tk.shape[0]
        base = fit_relative_depth_base(sk.to(dev), sv.to(dev), tk.to(dev), tv.to(dev),
                                       layer_scores=relative_depth_scores(ns, nt), k=2, ridge_lambda=0.01,
                                       standardize=False, center=False, source_model_id=src.spec.model_id,
                                       source_revision=src.spec.revision, target_model_id=tgt.spec.model_id,
                                       target_revision=tgt.spec.revision)
        del sk, sv, tk, tv
        cfg = DistillConfig(distill_rank=4, continuation_len=32)
        params, coefs, lora, means = init_trainable(base, cfg, dev)
        with torch.no_grad():
            for _a, b in lora.values():
                b.normal_(0.0, 0.01)
        obj = DocObjective(src.model, tgt.model, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None,
                           plc=None, train_dev=dev, rt_dtype=torch.bfloat16)
        loss = obj.loss(docs[2], 0)
        loss.backward()
        gn = [p.grad.float().norm().item() for p in params if p.grad is not None]
        ok = (bool(torch.isfinite(loss.detach())) and len(gn) == len(params)
              and all(x == x and x < float("inf") for x in gn) and min(gn) > 0)
        report(8, ok, f"mini stage 1+2 in {time.time() - t2:.0f}s: base {len(base.layer_maps)} target layers, loss "
               f"{loss.item():.3e}, adapter grads {len(gn)}/{len(params)} finite non-zero (min {min(gn) if gn else 0:.2e}), "
               f"cache devices {len(set(map(str, obj.cache_devs or [obj.tgt_dev])))}; GiB per GPU {mem()}")

    print(f"[smoke] {'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails)}; GiB allocated/peak per GPU: {mem()}",
          flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
