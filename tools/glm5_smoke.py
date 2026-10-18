"""GPU smoke of the GLM-5 pair (1018): glm4.7-flash (source, bf16, one GPU) -> glm5.3 (receiver, FP8 over GPUs).

Run in the transformers-5 venv, e.g. on an 8 x H200 pod:

    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 python tools/glm5_smoke.py native --source-device cuda:0 [--models glm5.3 glm4.7-flash]
    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 python tools/glm5_smoke.py map ...      (the map part: see ``cmd_map``)

``native`` (per model): load (wall, GPUs, peak memory), then on a ZebraLogic prompt in the GLM5 receiver markup:
  1. chunked prefill parity: KVT_PREFILL_CHUNK-sized chunks vs one pass (max |logit diff|, top-1 agreement, every
     cache slot incl. GLM-5.3's indexer keys; DSA top-k ties may flip a few selections -> small, not zero, diffs);
  2. prefix + tail on a RowCache (kvt.arm.native_prefix_cache / run_on_prefix, the eval path) vs the full prompt;
  3. kvt.reason.generate (left-padded continuous batching) of the first 2 ZebraLogic rows, thinking on, greedy,
     ``--max-new`` tokens: the decoded text heads + whether thinking closed;
  4. decode throughput at batch 1 / 8 / 32 (``--tp-steps`` tokens per row on copies of one prompt): ms/step, tok/s;
  5. peak memory per GPU.
One JSON line per model at the end (also written to ``--out``).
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
    a = ap.parse_args(argv)
    if a.cmd == "native":
        return cmd_native(a)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
