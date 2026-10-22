"""GPU check for stage-1 round 4 (run on a GPU pod with podtest.sh; not a pytest file). Prints JSON lines.

``long``: ``doc_slots`` seconds and peak memory over the loaded weights of 32k / 64k / 128k random-token docs
(stride 16 and stride 1) on Qwen3 1.7B and 8B, with the attention / GEMM split of one profiled run, against the
FLOP roofline scaled from 32k. ``cache``: the per-model slot cache (``kvt.stats.slot_cache``) on the real pair, 32k
docs: a hit is ``torch.equal`` to the prefill that wrote it; seconds of a prefill, a miss (prefill + host copy), the
background write, a hit and a prefetched hit, at stride 16 and stride 1. ``chunks``: ``GqaAdapter.capture_chunks``
(stride 1, 16k-token pieces) of a 64k doc on the 8B against one ``capture_slots`` (bf16 closeness per layer) and the
peak memory of consuming the pieces vs holding the whole doc's slots.
"""

from __future__ import annotations

import json
import sys
import time

import torch

from kvt.config.load import load_models
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement
from kvt.stats.capture import doc_slots


def out(**kw: object) -> None:
    print(json.dumps(kw), flush=True)


def sync() -> None:
    torch.cuda.synchronize()


def load(name: str):  # noqa: ANN201
    return registry.load(load_models()[name], Placement(("cuda:0",)), speed=SpeedConfig())


def long(names: list[str], lengths: list[int]) -> None:
    from torch.profiler import ProfilerActivity, profile

    for name in names:
        a = load(name)
        sync()
        base = torch.cuda.memory_allocated()
        for stride in (16, 1):
            for L in lengths:
                ids = torch.randint(1000, 100000, (1, L))
                s = doc_slots(a, ids, stride=stride)
                del s
                sync()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                ts = []
                for _ in range(2):
                    t0 = time.perf_counter()
                    s = doc_slots(a, ids, stride=stride)
                    sync()
                    ts.append(round(time.perf_counter() - t0, 3))
                    del s
                peak = (torch.cuda.max_memory_allocated() - base) / 2**30
                cat: dict[str, float] = {}
                if stride == 16:
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        s = doc_slots(a, ids, stride=stride)
                        sync()
                        del s
                    for e in prof.key_averages():
                        if e.device_type.name != "CUDA":
                            continue
                        k = e.key.lower()
                        c = ("attn" if any(w in k for w in ("sdpa", "flash", "fmha", "attention", "cudnn")) else
                             "gemm" if any(w in k for w in ("nvjet", "gemm", "sm90", "cutlass")) else "other")
                        cat[c] = cat.get(c, 0.0) + e.self_device_time_total / 1e3
                out(check="long", model=name, L=L, stride=stride, s=ts, peak_gib=round(peak, 2),
                    ms_by_cat={k: round(v, 1) for k, v in cat.items()})
                torch.cuda.empty_cache()
        del a
        torch.cuda.empty_cache()


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


def timed(fn) -> tuple[float, object]:  # noqa: ANN001
    sync()
    t0 = time.perf_counter()
    got = fn()
    sync()
    return round(time.perf_counter() - t0, 3), got


def cache() -> None:
    import shutil

    from kvt.data.base import Doc
    from kvt.stats import slot_cache
    from kvt.stats.capture import Lookup, join_writes

    shutil.rmtree(slot_cache.root(), ignore_errors=True)
    for name in ("qwen3-1.7b", "qwen3-8b"):
        a = load(name)
        docs = [Doc(id=f"d{i}", ids=tuple(torch.randint(1000, 100000, (32768,)).tolist()), family=None)
                for i in range(3)]
        for stride in (16, 1):
            doc_slots(a, torch.tensor([list(docs[0].ids)]), stride=stride)          # warm-up
            t_pre, _ = timed(lambda: doc_slots(a, torch.tensor([list(docs[0].ids)]), stride=stride))
            lk = Lookup(a, stride)
            t_miss, want = timed(lambda: lk.slots(docs[:1])[0])
            t0 = time.perf_counter()
            join_writes()
            t_write = round(time.perf_counter() - t0, 3)
            hit = Lookup(a, stride)
            t_hit, got = timed(lambda: hit.slots(docs[:1])[0])
            equal = all(torch.equal(g, w) for s in want for g, w in zip(got[s], want[s], strict=True))  # type: ignore[index]
            lk.slots(docs[1:2])
            join_writes()
            ahead = Lookup(a, stride)
            ahead.prefetch(docs[1].ids)
            time.sleep(2.0)                                                         # the GPU busy elsewhere
            t_ahead, _ = timed(lambda: ahead.slots(docs[1:2])[0])
            gb = sum(t.numel() * t.element_size() for per in want.values() for t in per if t is not None) / 1e9  # type: ignore[union-attr]
            out(check="cache", model=name, stride=stride, entry_gb=round(gb, 2), prefill_s=t_pre, miss_s=t_miss,
                write_s=t_write, hit_s=t_hit, prefetched_hit_s=t_ahead, hits_equal=equal)
            del want, got
            torch.cuda.empty_cache()
        del a
        torch.cuda.empty_cache()


def chunks(L: int, chunk: int) -> None:
    a = load("qwen3-8b")
    ids = torch.randint(1000, 100000, (1, L), device="cuda")
    sync()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        whole = a.capture_slots(ids, stride=1)
    sync()
    peak_whole = (torch.cuda.max_memory_allocated() - base) / 2**30
    ref = {s: [t.cpu() for t in per] for s, per in whole.items()}
    del whole
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    worst = {"k": 0.0, "v": 0.0}
    at = 0
    for piece in a.capture_chunks(ids, stride=1, chunk=chunk):
        n = int(piece["k"][0].shape[1])
        for s in ("k", "v"):
            for layer, t in enumerate(piece[s]):
                worst[s] = max(worst[s], rel(t.cpu(), ref[s][layer][:, at:at + n]))
        at += n
        del piece
    sync()
    peak_pieces = (torch.cuda.max_memory_allocated() - base) / 2**30
    out(check="chunks", L=L, chunk=chunk, worst_rel=worst, peak_whole_gib=round(peak_whole, 2),
        peak_pieces_gib=round(peak_pieces, 2))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "long":
        long(sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")])
    elif mode == "cache":
        cache()
    elif mode == "chunks":
        chunks(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit(f"unknown mode {mode}")
