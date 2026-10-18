"""1018: the 7-step GPU smoke for a new (source, receiver) pair of a non-Qwen family (one GPU, both models loaded).

    python tools/arch_smoke.py --prefill ernie-0.3B --decode ernie-21B [--device cuda:0] [--ctx 4096]

Steps (each prints PASS / FAIL with its number; exit code 1 if any fails):
  1 load + memory        both models load in bf16 on the device; weights / peak GiB printed
  2 full-length cache    a ctx-token prefill gives a cache of ctx positions on every layer, each model's own kv heads
  3 RoPE round trip      per layer: strip(cached key) == the pre-RoPE key (k_proj output, + k_norm if the model has
                         one) and apply(strip(k)) == k, both to bf16 tolerance (kvt.modeling.QwenRotaryAdapter)
  4 identity bridge      the receiver's own cache, stripped and re-rotated (identity map through the adapter), gives
                         the native next-token distributions over a continuation (KL ~ 0)
  5 ring decode          kvt.reason.generate (greedy, eager) == HF model.generate greedy for a few prompts / lengths
  6 backward             KL through the receiver w.r.t. a perturbed (trainable) bf16 cache: finite, non-zero grads
  7 chat ids             kvt.reason.build_ids (thinking off) == tokenizer.apply_chat_template for one user turn
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--steps", default="1234567")
    a = ap.parse_args()

    import torch

    from kvt.cache_adapter import to_legacy_cache
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    fails: list[str] = []

    def report(step: int, ok: bool, msg: str) -> None:
        print(f"[smoke {step}] {'PASS' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append(f"{step}: {msg}")

    dev = torch.device(a.device)
    torch.manual_seed(0)
    t0 = time.time()
    src = load_model(a.prefill, device=a.device)
    tgt = load_model(a.decode, device=a.device)
    tok = tgt.tokenizer
    gib = lambda b: b / 2**30  # noqa: E731
    wbytes = lambda m: sum(p.numel() * p.element_size() for p in m.parameters())  # noqa: E731
    report(1, True, f"loaded in {time.time() - t0:.0f}s: {a.prefill} {gib(wbytes(src.model)):.1f} GiB, {a.decode} "
           f"{gib(wbytes(tgt.model)):.1f} GiB, allocated {gib(torch.cuda.memory_allocated(dev)):.1f} GiB")

    # a real-text prompt of ctx tokens (repeated README-like text is fine for geometry checks)
    text = Path(__file__).resolve().parents[1].joinpath("CLAUDE.md").read_text()
    ids = tok.encode(text, add_special_tokens=False)
    while len(ids) < a.ctx + 64:
        ids = ids + ids
    ctx_ids, cont_ids = ids[:a.ctx], ids[a.ctx:a.ctx + 64]

    caches = {}
    for name, m in (("src", src), ("tgt", tgt)):
        if "2" not in a.steps and "3" not in a.steps and name == "src":
            continue
        pre: dict[int, torch.Tensor] = {}
        hooks = []
        for i, layer in enumerate(m.model.model.layers):
            attn = layer.self_attn
            norm = getattr(attn, "k_norm", None)
            mod = norm if norm is not None else attn.k_proj
            hd = attn.head_dim

            def hook(_mod, _inp, out, i=i, hd=hd):
                o = out
                if o.shape[-1] != hd:  # k_proj output [B, S, kv*hd] -> [B, kv, S, hd]
                    o = o.view(o.shape[0], o.shape[1], -1, hd)
                pre[i] = o.transpose(1, 2).float() if o.dim() == 4 and o.shape[-1] == hd else o.float()
            hooks.append(mod.register_forward_hook(hook))
        with torch.no_grad():
            out = m.model(input_ids=torch.tensor([ctx_ids], device=dev), use_cache=True, logits_to_keep=1)
        for h in hooks:
            h.remove()
        legacy = to_legacy_cache(out.past_key_values)
        caches[name] = (legacy, pre)
        cfg = m.model.config
        heads = cfg.num_key_value_heads
        ok = (len(legacy) == cfg.num_hidden_layers
              and all(tuple(k.shape) == (1, heads, a.ctx, k.shape[-1]) for k, _ in legacy))
        report(2, ok, f"{name}: {len(legacy)} layers, key shape {tuple(legacy[0][0].shape)} (kv heads {heads})")

        rope = QwenRotaryAdapter(m.model)
        pos = torch.arange(a.ctx, device=dev)
        worst_strip = worst_rt = 0.0
        for i, (k, _v) in enumerate(legacy):
            p = pre[i]
            if p.shape != k.shape:  # norm hook gave [B, S, kv, hd]
                p = p.transpose(1, 2) if p.transpose(1, 2).shape == k.shape else p
            s = rope.strip_keys(k.float(), pos)
            e1 = ((s - p).norm() / p.norm()).item()
            r = rope.apply_keys(s, pos)
            e2 = ((r - k.float()).norm() / k.float().norm()).item()
            worst_strip, worst_rt = max(worst_strip, e1), max(worst_rt, e2)
        report(3, worst_strip < 2e-2 and worst_rt < 2e-2,
               f"{name}: max rel err strip-vs-preRoPE {worst_strip:.2e}, apply(strip) {worst_rt:.2e} over layers")
        del out

    if "4" in a.steps:
        from transformers import DynamicCache

        legacy, _ = caches["tgt"]
        rope = QwenRotaryAdapter(tgt.model)
        pos = torch.arange(a.ctx, device=dev)
        bridged = [(rope.apply_keys(rope.strip_keys(k.float(), pos), pos).to(k.dtype), v) for k, v in legacy]

        def cont_logits(layers):
            c = DynamicCache()
            for li, (k, v) in enumerate(layers):
                c.update(k.clone(), v.clone(), li)
            with torch.no_grad():
                return tgt.model(input_ids=torch.tensor([cont_ids], device=dev), past_key_values=c,
                                 use_cache=True).logits.float()
        ln, lb = cont_logits(legacy), cont_logits(bridged)
        kl = torch.nn.functional.kl_div(lb.log_softmax(-1), ln.log_softmax(-1), log_target=True,
                                        reduction="none").sum(-1).mean().item()
        agree = (ln.argmax(-1) == lb.argmax(-1)).float().mean().item()
        report(4, kl < 1e-2, f"identity bridge: mean KL {kl:.2e} over {len(cont_ids)} tokens, argmax agree {agree:.3f}")

    if "5" in a.steps:
        from kvt import arm as arm_mod
        from kvt.chat import for_tokenizer
        from kvt.reason import GenJob, cache_len, generate

        prompts = [ids[:n] for n in (37, 211, 600)] + [ids[50:50 + 95]]
        new = 24
        hf = []
        for p in prompts:
            with torch.no_grad():
                g = tgt.model.generate(torch.tensor([p], device=dev), max_new_tokens=new, do_sample=False,
                                       pad_token_id=tok.pad_token_id or 0, eos_token_id=None)
            hf.append(g[0, len(p):].tolist())
        got: dict[int, list[int]] = {}

        def start(p):
            c = arm_mod.native_prefix_cache(tgt.model, torch.tensor([p[:-1]], dtype=torch.long))
            res = arm_mod.run_on_prefix(tgt.model, torch.tensor([p[-1:]], dtype=torch.long), c)
            return res.logits[0], res.cache
        jobs = [GenJob(key=i, seed=0, length=len(p), budget=new, start=lambda p=p: start(p))
                for i, p in enumerate(prompts)]
        generate(tgt.model, iter(jobs), slots=2, cache_len=cache_len(max(map(len, prompts)), new), stop_ids=set(),
                 on_done=lambda j, g, f: got.__setitem__(j.key, list(g)), greedy=True, compiled=False)
        same = [got[i] == hf[i] for i in range(len(prompts))]
        # bf16 kernels may flip a near-tie late in a row; report the first divergence
        first = [next((t for t, (x, y) in enumerate(zip(got[i], hf[i])) if x != y), None) for i in range(len(prompts))]
        report(5, sum(same) >= len(prompts) - 1 and all(f is None or f >= 8 for f in first),
               f"ring decode vs HF generate: identical {sum(same)}/{len(prompts)}, first divergence {first}")
        _ = for_tokenizer

    if "6" in a.steps:
        from transformers import DynamicCache

        legacy, _ = caches["tgt"]
        n = min(1024, a.ctx)
        params = [(k[:, :, :n].detach().clone().requires_grad_(True), v[:, :, :n].detach().clone().requires_grad_(True))
                  for k, v in legacy]
        with torch.no_grad():
            t_logits = tgt.model(input_ids=torch.tensor([ids[:n + 64]], device=dev)).logits[0, n:].float()
        c = DynamicCache()
        for li, (k, v) in enumerate(params):
            c.update(k * 1.0 + 0.01 * torch.randn_like(k), v * 1.0, li)
        s_logits = tgt.model(input_ids=torch.tensor([ids[n:n + 64]], device=dev), past_key_values=c,
                             use_cache=True).logits[0].float()
        loss = torch.nn.functional.kl_div(s_logits.log_softmax(-1), t_logits.log_softmax(-1), log_target=True,
                                          reduction="batchmean")
        loss.backward()
        gn = [p.grad.float().norm().item() for kv in params for p in kv if p.grad is not None]
        ok = len(gn) == 2 * len(params) and all(map(lambda x: x == x and x < float("inf"), gn)) and min(gn) > 0
        report(6, ok, f"backward through the receiver: loss {loss.item():.3e}, grads {len(gn)}/{2 * len(params)} "
               f"finite non-zero, norm range [{min(gn) if gn else 0:.2e}, {max(gn) if gn else 0:.2e}], peak "
               f"{gib(torch.cuda.max_memory_allocated(dev)):.1f} GiB")

    if "7" in a.steps:
        from kvt.reason import ReasonItem, build_ids

        it = ReasonItem(id="x", context="The meeting was on Tuesday.\nAlice spoke first.", question="Who spoke first?",
                        answer=None)
        mine, split = build_ids(tok, it, thinking=False)
        ref = tok.apply_chat_template([{"role": "user", "content": it.context.strip() + "\n\n" + it.question.strip()}],
                                      tokenize=True, add_generation_prompt=True)
        report(7, list(mine) == list(ref), f"build_ids == apply_chat_template ({len(mine)} tokens, split {split})")

    print(f"[smoke] {'ALL PASS' if not fails else 'FAILED: ' + '; '.join(fails)} "
          f"(peak {gib(torch.cuda.max_memory_allocated(dev)):.1f} GiB)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
