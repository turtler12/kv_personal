"""Stage-1 capture throughput of the GLM-5 fit (1018): docs/hour per variant, and where a chunk forward spends time.

    KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_DOMAIN_DIR=... python tools/glm5_capture_bench.py [--chunks 1024 2048 4096]
        [--batch2-chunk 2048] [--profile-chunk 2048] [--out x.json]

On the first base docs of sweeps/1018_glm5_sup1k.json (31,488 tokens each):
  * per KVT_PREFILL_CHUNK: one doc's prefill on each model (GLM-4.7-Flash, GLM-5.3) and the full capture step
    (prefill both + features at stride 16 + moments) -> s/doc, docs/hour, peak GiB per GPU;
  * B = 2 docs per forward (both docs are exactly 31,488 tokens, so no padding): the two docs' features equal the
    one-doc features (max |diff|) and s/doc;
  * a torch.profiler table of one chunk forward of GLM-5.3 deep in a doc (CUDA time by kernel, top 25).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _sync() -> None:
    import torch

    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def _peaks() -> dict:
    import torch

    return {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())}


def _reset() -> None:
    import torch

    for i in range(torch.cuda.device_count()):
        try:
            torch.cuda.reset_peak_memory_stats(i)
        except RuntimeError:
            pass


def prefill_batch(model, docs: list[list[int]], *, chunk: int):
    """kvt.glm5.prefill for B equal-length docs in one batch: RowCache [B, ...]."""
    import torch
    from transformers import DynamicCache

    from kvt.glm5 import from_dynamic, input_device

    dev = input_device(model)
    ids = torch.tensor(docs, dtype=torch.long, device=dev)
    dyn = DynamicCache(config=model.config)
    with torch.inference_mode():
        for s in range(0, ids.shape[1], chunk):
            piece = ids[:, s:s + chunk]
            pos = torch.arange(s, s + piece.shape[1], device=dev).unsqueeze(0).expand(len(docs), -1)
            out = model(input_ids=piece, past_key_values=dyn, position_ids=pos, use_cache=True, logits_to_keep=1)
            dyn = out.past_key_values
    return from_dynamic(dyn)


def _row(rc, i):
    from kvt.glm5 import RowCache

    return RowCache([(k[i:i + 1], v[i:i + 1]) for k, v in rc], [None if x is None else x[i:i + 1] for x in rc.indexer])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", default="sweeps/1018_glm5_sup1k.json")
    ap.add_argument("--chunks", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--batch2-chunk", type=int, default=2048)
    ap.add_argument("--profile-chunk", type=int, default=2048)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import torch

    from kvt.calibration import select_calibration_tokens
    from kvt.glm5 import prefill, sync_all
    from kvt.glm5_map import Moments, cache_features
    from kvt.registry import load_model, load_tokenizer
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    tok = load_tokenizer("glm4.7-flash")
    docs, _ = select_calibration_tokens(rc.calibration_spec(), tok)
    docs = docs[:2]
    src = load_model("glm4.7-flash", device="cuda:0").model.eval()
    tgt = load_model("glm5.3", device="cuda:0").model.eval()
    stride = rc.base.stride
    out: dict = {"doc_tokens": len(docs[0]), "variants": {}}

    def capture_one(doc, chunk):
        """(s flash prefill, s glm5 prefill, s features+moments)"""
        sel = slice(0, len(doc), stride)
        t0 = time.time()
        _, s_rc = prefill(src, doc, chunk=chunk)
        _sync()
        t1 = time.time()
        _, t_rc = prefill(tgt, doc, chunk=chunk)
        _sync()
        t2 = time.time()
        sf = cache_features(src, s_rc, positions=sel)
        tf = cache_features(tgt, t_rc, positions=sel, index=True)
        dims = [(int(tf["key"][t].shape[-1]), int(tf["value"][t].shape[-1]),
                 0 if tf["index"][t] is None else int(tf["index"][t].shape[-1])) for t in range(len(tf["key"]))]
        acc = Moments(len(sf["key"]), (int(sf["key"][0].shape[-1]), int(sf["value"][0].shape[-1])), dims,
                      torch.device("cuda:0"))
        acc.add(sf, tf)
        sync_all()
        t3 = time.time()
        del s_rc, t_rc, sf, tf, acc
        sync_all()
        torch.cuda.empty_cache()
        return t1 - t0, t2 - t1, t3 - t2

    capture_one(docs[0][:2048], 1024)  # warm-up (kernel load / JIT)
    for ch in a.chunks:
        _reset()
        try:
            f, g, m = capture_one(docs[0], ch)
            tot = f + g + m
            out["variants"][f"chunk{ch}"] = {"flash_prefill_s": round(f, 1), "glm5_prefill_s": round(g, 1),
                                             "features_moments_s": round(m, 1), "s_per_doc": round(tot, 1),
                                             "docs_per_hour": round(3600 / tot, 1), "peak_gib": _peaks()}
        except torch.OutOfMemoryError as e:
            out["variants"][f"chunk{ch}"] = {"oom": str(e)[:160]}
            sync_all()
            torch.cuda.empty_cache()
        print(f"[capture-bench] chunk {ch}: {out['variants'][f'chunk{ch}']}", flush=True)

    # B = 2 docs per forward
    ch = a.batch2_chunk
    _reset()
    try:
        t0 = time.time()
        s_rc = prefill_batch(src, docs, chunk=ch)
        _sync()
        t1 = time.time()
        t_rc = prefill_batch(tgt, docs, chunk=ch)
        _sync()
        t2 = time.time()
        sel = slice(0, len(docs[0]), stride)
        diffs = {}
        for i in range(2):
            fb = cache_features(tgt, _row(t_rc, i), positions=sel, index=True)
            f1 = cache_features(tgt, prefill(tgt, docs[i], chunk=ch)[1], positions=sel, index=True)
            diffs[f"doc{i}"] = {k: max(float((x.float() - y.float().to(x.device)).abs().max()) / max(
                float(y.float().abs().max()), 1e-12) for x, y in zip(fb[k], f1[k]) if x is not None)
                for k in ("key", "value", "index")}
        out["variants"][f"batch2_chunk{ch}"] = {"flash_prefill_s_per_doc": round((t1 - t0) / 2, 1),
                                                "glm5_prefill_s_per_doc": round((t2 - t1) / 2, 1),
                                                "docs_per_hour_prefill_only": round(7200 / (t2 - t0), 1),
                                                "rel_maxdiff_vs_batch1": diffs, "peak_gib": _peaks()}
        del s_rc, t_rc
    except torch.OutOfMemoryError as e:
        out["variants"][f"batch2_chunk{ch}"] = {"oom": str(e)[:160]}
    sync_all()
    torch.cuda.empty_cache()
    print(f"[capture-bench] batch2: {out['variants'].get(f'batch2_chunk{ch}')}", flush=True)

    # profile one chunk forward deep in the doc
    pc = a.profile_chunk
    doc = docs[0]
    split = (len(doc) // 2 // pc) * pc
    _, pre = prefill(tgt, doc[:split], chunk=pc)
    from kvt.glm5 import input_device, to_dynamic

    dev = input_device(tgt)
    piece = torch.tensor([doc[split:split + pc]], device=dev)
    pos = torch.arange(split, split + pc, device=dev).unsqueeze(0)
    from torch.profiler import ProfilerActivity, profile

    sync_all()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof, torch.inference_mode():
        tgt(input_ids=piece, past_key_values=to_dynamic(tgt, pre), position_ids=pos, use_cache=True, logits_to_keep=1)
        sync_all()
    table = None
    for key in ("device_time_total", "cuda_time_total", "self_cpu_time_total"):
        try:
            table = prof.key_averages().table(sort_by=key, row_limit=25, max_name_column_width=70)
            break
        except (AttributeError, KeyError, ValueError, RuntimeError):
            continue
    out["profile"] = {"prefix_tokens": split, "chunk": pc, "table": table}
    print(table, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "profile"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
