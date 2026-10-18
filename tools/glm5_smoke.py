"""GPU smoke of the GLM-5 pair (1018): glm4.7-flash (source, bf16, one GPU) -> glm5.3 (receiver, FP8 over GPUs).

Run in the transformers-5 venv, e.g. on an 8 x H200 pod:

    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 python tools/glm5_smoke.py native --source-device cuda:0 [--models glm5.3 glm4.7-flash]
    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 python tools/glm5_smoke.py map --source-device cuda:0 [--doc-len 4096]

``native`` (per model): load (wall, GPUs, peak memory), then on a ZebraLogic prompt in the GLM5 receiver markup:
  1. chunked prefill parity: KVT_PREFILL_CHUNK-sized chunks vs one pass (max |logit diff|, top-1 agreement, every
     cache slot incl. GLM-5.3's indexer keys; DSA top-k ties may flip a few selections -> small, not zero, diffs);
  2. prefix + tail on a RowCache (kvt.arm.native_prefix_cache / run_on_prefix, the eval path) vs the full prompt;
  3. kvt.reason.generate (left-padded continuous batching) of the first 2 ZebraLogic rows, thinking on, greedy,
     ``--max-new`` tokens: the decoded text heads + whether thinking closed;
  4. decode throughput at batch 1 / 8 / 32 (``--tp-steps`` tokens per row on copies of one prompt): ms/step, tok/s;
  5. peak memory per GPU.
One JSON line per model at the end (also written to ``--out``).

``parity`` (per model; ``--models``): chunked prefill vs ONE full forward on 2 real prompts (the ZebraLogic prompt,
~400 tokens, and ~``--long-tokens`` from several ZebraLogic contexts), after a warm-up forward:
  * per position: mean / max KL(full || variant) of the next-token distributions, top-1 agreement over ALL positions;
  * per layer and slot (latent, rope key, indexer key): per-token relative error ||d|| / ||x|| -- median / max /
    fraction > 0.1 per layer, summarised over layers (+ the first layer whose median exceeds 1e-2);
  * variants: kvt.glm5.prefill at ``--chunks`` (each <= the prompt) and at chunk = prompt length (the same single
    forward: must be exact), plus the NOISE FLOOR = the same prompt as row 0 of a left-padded batch of 2 (one full
    forward, another prompt in row 1);
  * wall time per variant (warm).

``map`` (both models resident, the stage-2 layout): on a ZebraLogic prompt + a short greedy continuation,
  1. slot round trip per model: strip -> re-apply of the rope key and (GLM-5.3) the indexer key == the cached
     tensors (max |diff|), latent untouched;
  2. cache-adapter bridge: the receiver's own cache rebuilt from its RoPE-free slots (kvt.glm5_map) + the tail
     == the native logits (max |logit diff|, top-1);
  3. a mini stage 1 (``--base-docs`` docs of ``--doc-len`` tokens from the same prompt family, stride 16, nu 8):
     capture + solve wall time, held-out NRMSE per slot;
  4. the mini map on the prompt: mapped prefix + tail logits vs native (KL, top-1) -- a sanity number only;
  5. a 2-step stage 2 (rank 16, eff_batch 1, held-out 1 doc) through the FP8 receiver (kvt/fp8_grad.py): KL per
     step, step wall time, peak memory per GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _peaks() -> dict[str, float]:
    import torch

    return {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


def _reset_peaks() -> None:
    import torch

    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.reset_peak_memory_stats(i)
        except RuntimeError:  # a device with no allocation yet ("Invalid device argument")
            pass


def _zebra_items(n: int) -> list:
    import importlib

    importlib.import_module("kvt.reason_benches")
    from kvt.reason import REASON_BENCHES

    return REASON_BENCHES["zebralogic"].load()[:n]


def native_one(name: str, device: str, a: argparse.Namespace) -> dict:
    import torch

    from kvt import arm as arm_mod
    from kvt.chat import GLM5
    from kvt.glm5 import RowCache, prefill
    from kvt.reason import GenJob, build_ids, generate
    from kvt.registry import load_model

    out: dict = {"model": name}
    _reset_peaks()
    t0 = time.time()
    b = load_model(name, device=device)
    model, tok = b.model, b.tokenizer
    out["load_s"] = round(time.time() - t0, 1)
    out["devices"] = sorted({str(p.device) for p in model.parameters()})
    out["peak_after_load_gib"] = _peaks()
    items = _zebra_items(2)
    ids, split = build_ids(tok, items[0], thinking=True, chat=GLM5)
    out["prompt_tokens"] = len(ids)
    out["prompt_head"] = tok.decode(ids[:12])

    # 1. chunked prefill parity
    t0 = time.time()
    full_logits, full = prefill(model, ids, chunk=len(ids))
    t_full = time.time() - t0
    t0 = time.time()
    ch_logits, ch = prefill(model, ids, chunk=a.chunk)
    t_ch = time.time() - t0
    diff = lambda x, y: float((x.float() - y.float().to(x.device)).abs().max())  # noqa: E731
    out["chunked"] = {
        "chunk": a.chunk, "full_s": round(t_full, 2), "chunked_s": round(t_ch, 2),
        "logit_maxdiff": diff(full_logits, ch_logits),
        "top1_equal": bool(int(full_logits.argmax()) == int(ch_logits.argmax())),
        "latent_maxdiff": max(diff(x[0], y[0]) for x, y in zip(full, ch)),
        "rope_key_maxdiff": max(diff(x[1], y[1]) for x, y in zip(full, ch)),
        "indexer_maxdiff": max([diff(x, y) for x, y in zip(full.indexer, ch.indexer) if x is not None] or [0.0]),
        "indexer_layers": sum(i is not None for i in full.indexer), "layers": len(full),
        "slot_dims": [int(full[0][0].shape[-1]), int(full[0][1].shape[-1])],
    }
    # 2. prefix + tail (the eval path) vs the full prompt
    pre = arm_mod.native_prefix_cache(model, torch.tensor([ids[:split]]))
    res = arm_mod.run_on_prefix(model, torch.tensor([ids[split:]]), pre)
    out["prefix_tail"] = {"is_rowcache": isinstance(res.cache, RowCache), "length": res.cache.length,
                          "logit_maxdiff_vs_full": diff(full_logits, res.logits),
                          "top1_equal": bool(int(full_logits.argmax()) == int(res.logits.argmax()))}
    del full, ch, pre, res
    torch.cuda.empty_cache()

    stop = GLM5.stop_ids(tok)

    def start(p: list[int]):
        r = arm_mod.run_native(model, torch.tensor([p]))
        return r.logits[0], r.cache

    # 3. two ZebraLogic rows, thinking on, greedy
    texts: dict = {}
    prompts = [build_ids(tok, it, thinking=True, chat=GLM5)[0] for it in items]
    jobs = [GenJob(key=i, seed=i, length=len(p), budget=a.max_new, start=lambda p=p: start(p))
            for i, p in enumerate(prompts)]
    st = generate(model, jobs, slots=2, cache_len=0, stop_ids=stop, greedy=True,
                  on_done=lambda job, g, fin: texts.__setitem__(job.key, (g, fin)))
    out["zebra_decode"] = {
        "stats": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items()},
        "rows": [{"id": items[i].id, "gen_tokens": len(g), "finished": fin,
                  "think_closed": "</think>" in tok.decode(g), "head": tok.decode(g[:80]),
                  "tail": tok.decode(g[-80:])} for i, (g, fin) in sorted(texts.items())]}

    # 4. decode throughput at batch 1 / 8 / 32
    tp = {}
    for bs in a.batches:
        jobs = [GenJob(key=i, seed=i, length=len(prompts[0]), budget=a.tp_steps,
                       start=lambda: start(prompts[0])) for i in range(bs)]
        _reset_peaks()
        st = generate(model, jobs, slots=bs, cache_len=0, stop_ids=set(), greedy=True, on_done=lambda *x: None)
        dec = st["wall_s"] - st["prefill_s"]
        tp[str(bs)] = {"ms_per_step": round(1000 * dec / max(st["steps"], 1), 1),
                       "tok_per_s": round(st["live_row_steps"] / max(dec, 1e-9), 1),
                       "prefill_s_per_row": round(st["prefill_s"] / bs, 2), "peak_gib": _peaks()}
        print(f"[smoke] {name} batch {bs}: {tp[str(bs)]}", flush=True)
    out["throughput"] = {"prompt_tokens": len(prompts[0]), "steps": a.tp_steps, **tp}
    out["peak_gib"] = _peaks()
    del model, b
    torch.cuda.empty_cache()
    return out


def _forward_all(model, ids: list[int], *, chunk: int | None):
    """(logits [T, V] float32, RowCache): one forward (chunk None) or kvt.glm5.prefill's chunking, all positions."""
    import torch
    from transformers import DynamicCache

    from kvt.glm5 import from_dynamic, input_device

    dev = input_device(model)
    t = torch.tensor([ids], device=dev)
    dyn = DynamicCache(config=model.config)
    chunk = chunk or len(ids)
    out = []
    with torch.inference_mode():
        for s in range(0, len(ids), chunk):
            pos = torch.arange(s, min(s + chunk, len(ids)), device=dev).unsqueeze(0)
            o = model(input_ids=t[:, s:s + chunk], past_key_values=dyn, position_ids=pos, use_cache=True)
            out.append(o.logits[0].float())
            dyn = o.past_key_values
    return torch.cat(out), from_dynamic(dyn)


def _forward_batch2(model, ids: list[int], other: list[int], pad: int):
    """Row 0 of a left-padded batch of 2 (``ids`` padded, ``other`` in row 1): (logits [T, V], RowCache of row 0)."""
    import torch
    from transformers import DynamicCache

    from kvt.glm5 import RowCache, input_device

    dev = input_device(model)
    L = max(len(ids) + 7, len(other))
    rows = [[pad] * (L - len(ids)) + ids, [pad] * (L - len(other[:L])) + other[:L]]
    mask = torch.tensor([[0] * (L - len(ids)) + [1] * len(ids), [0] * (L - len(other[:L])) + [1] * len(other[:L])],
                        device=dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        o = model(input_ids=torch.tensor(rows, device=dev), attention_mask=mask, position_ids=pos,
                  past_key_values=DynamicCache(config=model.config), use_cache=True)
    n = len(ids)
    dyn = o.past_key_values
    rc = RowCache([(layer.keys[:1, :, -n:], layer.values[:1, :, -n:]) for layer in dyn.layers],
                  [None if getattr(layer, "indexer_keys", None) is None else layer.indexer_keys[:1, -n:]
                   for layer in dyn.layers])
    return o.logits[0, -n:].float(), rc


def _compare(ref_logits, ref_rc, logits, rc) -> dict:
    import torch

    lp = torch.log_softmax(ref_logits, -1)
    lq = torch.log_softmax(logits.to(ref_logits.device), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top1 = (ref_logits.argmax(-1) == logits.to(ref_logits.device).argmax(-1)).float()
    out = {"kl_mean": float(kl.mean()), "kl_max": float(kl.max()), "kl_last": float(kl[-1]),
           "top1_rate": float(top1.mean()), "top1_last": bool(top1[-1] > 0), "positions": int(kl.numel())}

    def rel(a, b):  # per token
        a, b = a.float().reshape(-1, a.shape[-1]), b.float().to(a.device).reshape(-1, b.shape[-1])
        return (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)

    slots = {"latent": [], "rope_key": [], "indexer": []}
    for li, ((l0, k0), (l1, k1)) in enumerate(zip(ref_rc, rc)):
        slots["latent"].append(rel(l0, l1))
        slots["rope_key"].append(rel(k0, k1))
        if ref_rc.indexer[li] is not None:
            slots["indexer"].append(rel(ref_rc.indexer[li], rc.indexer[li]))
    for name, per_layer in slots.items():
        if not per_layer:
            continue
        med = [float(r.median()) for r in per_layer]
        mx = [float(r.max()) for r in per_layer]
        frac = [float((r > 0.1).float().mean()) for r in per_layer]
        first = next((i for i, m in enumerate(med) if m > 1e-2), None)
        out[name] = {"median_by_layer": [round(m, 5) for m in med], "max_by_layer": [round(m, 4) for m in mx],
                     "frac_gt_0.1_by_layer": [round(f, 4) for f in frac], "worst_median": max(med),
                     "worst_max": max(mx), "mean_frac_gt_0.1": sum(frac) / len(frac),
                     "first_layer_median_gt_1e-2": first}
    return out


def parity_one(name: str, device: str, a: argparse.Namespace) -> dict:
    import torch

    from kvt.chat import GLM5
    from kvt.reason import ReasonItem, build_ids
    from kvt.registry import load_model

    b = load_model(name, device=device)
    model, tok = b.model, b.tokenizer
    items = _zebra_items(12)
    short, _ = build_ids(tok, items[0], thinking=True, chat=GLM5)
    ctx, k = "", 1
    while len(tok.encode(ctx, add_special_tokens=False)) < a.long_tokens and k < len(items):
        ctx += items[k].context.strip() + "\n\n"
        k += 1
    long_, _ = build_ids(tok, ReasonItem(id="long", context=ctx, question=items[0].question, answer=None),
                         thinking=True, chat=GLM5)
    other, _ = build_ids(tok, items[-1], thinking=True, chat=GLM5)
    pad = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    t0 = time.time()
    _forward_all(model, short[:64], chunk=None)  # warm-up (kernel load / JIT)
    out: dict = {"model": name, "warmup_s": round(time.time() - t0, 1), "prompts": {}}
    for label, ids in (("short", short), ("long", long_)):
        torch.cuda.synchronize()
        t0 = time.time()
        ref_logits, ref_rc = _forward_all(model, ids, chunk=None)
        torch.cuda.synchronize()
        res = {"tokens": len(ids), "full_s": round(time.time() - t0, 2), "variants": {}}
        variants = [("chunk=T", len(ids))] + [(f"chunk={c}", c) for c in a.chunks if c < len(ids)]
        for vname, c in variants:
            t0 = time.time()
            lg, rc = _forward_all(model, ids, chunk=c)
            torch.cuda.synchronize()
            res["variants"][vname] = {"wall_s": round(time.time() - t0, 2), **_compare(ref_logits, ref_rc, lg, rc)}
            del lg, rc
            print(f"[parity] {name} {label} {vname}: kl_mean {res['variants'][vname]['kl_mean']:.3g} top1 "
                  f"{res['variants'][vname]['top1_rate']:.4f}", flush=True)
        t0 = time.time()
        try:  # the noise floor needs 2x the activations of the reference; an OOM is recorded, not fatal
            lg, rc = _forward_batch2(model, ids, other if len(other) > len(ids) else long_ + other, pad)
            res["variants"]["noise_floor_batch2_padded"] = {"wall_s": round(time.time() - t0, 2),
                                                            **_compare(ref_logits, ref_rc, lg, rc)}
            print(f"[parity] {name} {label} batch2: kl_mean "
                  f"{res['variants']['noise_floor_batch2_padded']['kl_mean']:.3g} top1 "
                  f"{res['variants']['noise_floor_batch2_padded']['top1_rate']:.4f}", flush=True)
            del lg, rc
        except torch.OutOfMemoryError as e:
            res["variants"]["noise_floor_batch2_padded"] = {"skipped": f"OOM: {str(e)[:160]}"}
            print(f"[parity] {name} {label} batch2: OOM, skipped", flush=True)
        torch.cuda.empty_cache()
        res["peak_gib"] = _peaks()
        del ref_logits, ref_rc
        torch.cuda.empty_cache()
        out["prompts"][label] = res
    del model, b
    torch.cuda.empty_cache()
    return out


def cmd_parity(a: argparse.Namespace) -> int:
    results = []
    for name in a.models:
        dev = a.source_device if name == "glm4.7-flash" else "cuda:0"
        r = parity_one(name, dev, a)
        print(json.dumps(r), flush=True)
        results.append(r)
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r) for r in results) + "\n")
    return 0


def cmd_map(a: argparse.Namespace) -> int:
    import math
    from types import SimpleNamespace

    import torch

    from kvt import arm as arm_mod
    from kvt.chat import GLM5
    from kvt.distill import full_forward_kl
    from kvt.glm5 import RowCache, prefill
    from kvt.glm5_map import _rope, capture_moments, distill, heldout_nrmse, solve_base
    from kvt.reason import build_ids
    from kvt.registry import load_model, resolve

    out: dict = {}
    _reset_peaks()
    t0 = time.time()
    src = load_model("glm4.7-flash", device=a.source_device)
    tgt = load_model("glm5.3", device="cuda:0")
    out["load_s"] = round(time.time() - t0, 1)
    tok = tgt.tokenizer
    smodel, tmodel = src.model, tgt.model
    for p in list(smodel.parameters()) + list(tmodel.parameters()):
        p.requires_grad_(False)
    items = _zebra_items(4)
    ids, split = build_ids(tok, items[0], thinking=True, chat=GLM5)
    diff = lambda x, y: float((x.float() - y.float().to(x.device)).abs().max())  # noqa: E731

    # 0. FP8 sanity on the real weights: kernel vs blockwise dequant (one linear, one expert); the indexer
    #    weights_proj stays bf16 (stored without a scale; kvt.glm5.BF16_IN_CHECKPOINT)
    from kvt.fp8_grad import experts_implementation, fp8_kernel_check

    ix = next(m for m in tmodel.modules() if type(m).__name__.endswith("Indexer"))
    out["fp8_kernel_check"] = fp8_kernel_check(tmodel)
    out["indexer_weights_proj"] = {"type": type(ix.weights_proj).__name__, "dtype": str(ix.weights_proj.weight.dtype)}
    out["experts_implementation_default"] = experts_implementation(tmodel)
    print(f"[smoke] fp8 check {out['fp8_kernel_check']} weights_proj {out['indexer_weights_proj']}", flush=True)

    # 1. slot round trip
    rt = {}
    for name, m in (("glm4.7-flash", smodel), ("glm5.3", tmodel)):
        _, rc = prefill(m, ids)
        rope = _rope(m)
        pos = lambda t: torch.arange(int(t.shape[2]), device=t.device)  # noqa: E731
        key = max(diff(rope.apply_keys(rope.strip_keys(kr.float(), pos(kr)), pos(kr)), kr) for _l, kr in rc)
        idx = [diff(rope.apply_keys(rope.strip_keys(i.float().unsqueeze(1), pos(i.unsqueeze(1))),
                                    pos(i.unsqueeze(1)))[:, 0], i) for i in rc.indexer if i is not None]
        rt[name] = {"rope_key_maxdiff": key, "indexer_maxdiff": max(idx) if idx else None,
                    "slot_dims": [int(rc[0][0].shape[-1]), int(rc[0][1].shape[-1])],
                    "indexer_layers": len(idx), "layers": len(rc)}
    out["slot_roundtrip"] = rt

    # 2. receiver cache rebuilt from its RoPE-free slots + tail == native
    native = arm_mod.run_native(tmodel, torch.tensor([ids])).logits
    _, rc = prefill(tmodel, ids[:split])
    rope = _rope(tmodel)
    pairs, index = [], []
    for (lat, kr), ix in zip(rc, rc.indexer):
        p_ = torch.arange(int(kr.shape[2]), device=kr.device)
        pairs.append((lat, rope.apply_keys(rope.strip_keys(kr.float(), p_), p_).to(kr.dtype)))
        index.append(None if ix is None else
                     rope.apply_keys(rope.strip_keys(ix.float().unsqueeze(1), p_), p_)[:, 0].to(ix.dtype))
    res = arm_mod.run_on_prefix(tmodel, torch.tensor([ids[split:]]), RowCache(pairs, index))
    out["adapter_bridge"] = {"logit_maxdiff": diff(native, res.logits),
                             "top1_equal": bool(int(native.argmax()) == int(res.logits.argmax()))}

    # 3. mini stage 1
    docs = []
    for it in items:
        d, _ = build_ids(tok, it, thinking=True, chat=GLM5)
        docs.append((d * (a.doc_len // max(len(d), 1) + 1))[: a.doc_len])
    t0 = time.time()
    acc = capture_moments(smodel, tmodel, docs[: a.base_docs], stride=16, device=torch.device(a.source_device),
                          label="smoke")
    t_cap = time.time() - t0
    sp, tp = resolve("glm4.7-flash"), resolve("glm5.3")
    t0 = time.time()
    ids_ = (sp.model_id, sp.revision, tp.model_id, tp.revision)
    arts = {"no_intercept": solve_base(acc, a.nu, 0.01, ids=ids_, index_intercept=False),
            "index_intercept": solve_base(acc, a.nu, 0.01, ids=ids_, index_intercept=True)}
    t_solve = time.time() - t0
    n_rows = acc.n
    del acc
    torch.cuda.empty_cache()
    arts = {k: v.to(a.source_device) for k, v in arts.items()}
    per = heldout_nrmse(smodel, tmodel, arts, docs[a.base_docs: a.base_docs + 1], label="smoke")
    base = arts["no_intercept"]
    out["stage1"] = {"docs": a.base_docs, "doc_len": a.doc_len, "rows": n_rows, "capture_s": round(t_cap, 1),
                     "solve_s": round(t_solve, 1), "heldout_nrmse": per,
                     "index_layers": sum(base.has_index(t) for t in range(base.n_target)),
                     "bands_first_last": [base.source_layers[0], base.source_layers[-1]]}
    del arts

    # 4. mini map: mapped prefix + tail vs native
    base = base.to(a.source_device)
    cache = arm_mod.bridged_prefix_cache(smodel, tmodel, base, torch.tensor([ids[:split]]), bridge="mapped",
                                         source_rope=None, target_rope=None)
    mres = arm_mod.run_on_prefix(tmodel, torch.tensor([ids[split:]]), cache)
    out["mini_map"] = {"kl_vs_native": float(full_forward_kl(native.float(), mres.logits.float())),
                       "top1_equal": bool(int(native.argmax()) == int(mres.logits.argmax()))}
    del cache, mres

    # 5. two stage-2 steps through the FP8 receiver
    cont = []
    from kvt.reason import GenJob, generate

    def start(p):
        r = arm_mod.run_native(tmodel, torch.tensor([p]))
        return r.logits[0], r.cache

    generate(tmodel, [GenJob(key=0, seed=0, length=len(ids), budget=a.cont, start=lambda: start(ids))], slots=1,
             cache_len=0, stop_ids=set(), greedy=True, on_done=lambda job, g, f: cont.extend(g))
    doc = ids + cont
    cfg = SimpleNamespace(distill_rank=16, distill_init_std=0.02, lr=3e-4, weight_decay=0.0, steps=2, eff_batch=1,
                          eval_every=1, warmup_frac=0.0, lr_schedule="constant", stopping="early_stop", es_patience=4,
                          es_min_delta=0.0, grad_clip=1.0)
    _reset_peaks()
    t0 = time.time()
    logs: list[str] = []
    _art, summ = distill(smodel, tmodel, base, cfg, ([doc], [len(cont)]), ([doc], [len(cont)]),
                         train_dev=torch.device(a.source_device), log=lambda m: (logs.append(m), print(m, flush=True)))
    out["stage2"] = {"doc_tokens": len(doc), "cont": len(cont), "history": summ["history"],
                     "wall_s": round(time.time() - t0, 1), "finite": all(math.isfinite(k) for _s, k in summ["history"]),
                     "peak_gib": _peaks()}
    if a.stage2_doc:  # 6. stage-2 memory at the recipe's size: a doc of --stage2-doc tokens, the last --stage2-cont supervised
        stream = (ids * (a.stage2_doc // len(ids) + 1))[: a.stage2_doc]
        big = SimpleNamespace(**{**vars(cfg), "steps": 1, "eval_every": 1})
        _reset_peaks()
        t0 = time.time()
        _art, summ = distill(smodel, tmodel, base, big, ([stream], [a.stage2_cont]), ([stream], [a.stage2_cont]),
                             train_dev=torch.device(a.source_device), log=lambda m: print(m, flush=True))
        out["stage2_full_size"] = {"doc_tokens": len(stream), "cont": a.stage2_cont, "history": summ["history"],
                                   "wall_s": round(time.time() - t0, 1), "peak_gib": _peaks()}
        print(f"[smoke] stage-2 at {len(stream)} tokens: {out['stage2_full_size']}", flush=True)
    out["peak_gib"] = _peaks()
    print(json.dumps(out), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out) + "\n")
    return 0


def cmd_native(a: argparse.Namespace) -> int:
    results = []
    for name in a.models:
        dev = a.source_device if name == "glm4.7-flash" else "cuda:0"
        r = native_one(name, dev, a)
        print(json.dumps(r), flush=True)
        results.append(r)
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r) for r in results) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("native")
    n.add_argument("--models", nargs="+", default=["glm4.7-flash", "glm5.3"])
    n.add_argument("--source-device", default="cuda:0")
    n.add_argument("--chunk", type=int, default=int(os.environ.get("KVT_PREFILL_CHUNK", "1024")) // 4)
    n.add_argument("--max-new", type=int, default=512)
    n.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    n.add_argument("--tp-steps", type=int, default=64)
    n.add_argument("--out", default=None)
    q = sub.add_parser("parity")
    q.add_argument("--models", nargs="+", default=["glm4.7-flash", "glm5.3"])
    q.add_argument("--source-device", default="cuda:0")
    q.add_argument("--chunks", type=int, nargs="+", default=[256, 1024, 2048])
    q.add_argument("--long-tokens", type=int, default=3000)
    q.add_argument("--out", default=None)
    m = sub.add_parser("map")
    m.add_argument("--source-device", default="cuda:0")
    m.add_argument("--doc-len", type=int, default=4096)
    m.add_argument("--base-docs", type=int, default=2)
    m.add_argument("--nu", type=int, default=8)
    m.add_argument("--cont", type=int, default=128)
    m.add_argument("--stage2-doc", type=int, default=0, help="also one stage-2 step on a doc of this many tokens "
                   "(recipe: context_len 9216 = prompt + supervised turn; 10240 bounds it from above); 0 = skip")
    m.add_argument("--stage2-cont", type=int, default=1024)
    m.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "native":
        return cmd_native(a)
    if a.cmd == "parity":
        return cmd_parity(a)
    return cmd_map(a)


if __name__ == "__main__":
    raise SystemExit(main())
