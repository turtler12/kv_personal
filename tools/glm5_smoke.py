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


def cmd_map(a: argparse.Namespace) -> int:
    import math
    from types import SimpleNamespace

    import torch

    from kvt import arm as arm_mod
    from kvt.chat import GLM5
    from kvt.distill import full_forward_kl
    from kvt.glm5 import RowCache, prefill
    from kvt.glm5_map import _rope, capture_moments, distill, map_cache, solve_base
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
    held = capture_moments(smodel, tmodel, docs[a.base_docs: a.base_docs + 1], stride=16,
                           device=torch.device(a.source_device), label="smoke-held")
    t_cap = time.time() - t0
    sp, tp = resolve("glm4.7-flash"), resolve("glm5.3")
    t0 = time.time()
    base, nrmse = solve_base(acc, a.nu, 0.01, held=held, ids=(sp.model_id, sp.revision, tp.model_id, tp.revision))
    out["stage1"] = {"docs": a.base_docs, "doc_len": a.doc_len, "rows": acc.n, "capture_s": round(t_cap, 1),
                     "solve_s": round(time.time() - t0, 1), "heldout_nrmse": nrmse,
                     "index_layers": sum(base.has_index(t) for t in range(base.n_target)),
                     "bands_first_last": [base.source_layers[0], base.source_layers[-1]]}
    del acc, held
    torch.cuda.empty_cache()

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
    m = sub.add_parser("map")
    m.add_argument("--source-device", default="cuda:0")
    m.add_argument("--doc-len", type=int, default=4096)
    m.add_argument("--base-docs", type=int, default=2)
    m.add_argument("--nu", type=int, default=8)
    m.add_argument("--cont", type=int, default=128)
    m.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "native":
        return cmd_native(a)
    return cmd_map(a)


if __name__ == "__main__":
    raise SystemExit(main())
