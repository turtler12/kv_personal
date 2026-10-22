"""GPU check for stage-2 round 4 (run on the H200 with podtest.sh; not a pytest file). Real Qwen3 1.7B -> 8B (a 2-doc
stage-1 base, 1024-row continuations, teacher memo hit), recompute OFF: per prefix length (7.5k .. 128k, synthetic
tokens) the wall ms and the peak memory above the loaded models of one train example (forward + backward) and of one
held-out example (source not cached), or ``OOM``; then the resolved speed knobs. ``--close`` adds the closeness check
of a chunked vs one-chunk map (train losses, adapter grads, held-out KL) at 16k. Prints JSON lines."""

from __future__ import annotations

import json
import sys
import time

import torch

from kvt.config.load import load_pair
from kvt.data.base import Example
from kvt.maps.trainable import TrainableMap
from kvt.perf import Perf
from kvt.train.batching import PairObjective, Stage2Speed, resolve_speed
from kvt.train.teacher import TeacherCache

LENGTHS = (7500, 16384, 32768, 65536, 98304, 131072)
GiB = 2 ** 30


def measure(fn) -> dict[str, object]:  # noqa: ANN001
    """Best-of-2 wall ms (after a warm call) and the peak allocated GiB above the starting allocation."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    try:
        fn()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / GiB
        best = float("inf")
        for _ in range(2):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"ms": "OOM", "peak_gib": "OOM"}
    return {"ms": round(best * 1000, 1), "peak_gib": round(peak, 2)}


def main() -> None:
    lengths = tuple(int(a) for a in sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1][0].isdigit() \
        else LENGTHS
    pf = Perf(load_pair("qwen3-1.7b__qwen3-8b", maps=("sup1k",)), "sup1k", 2)
    pf.stage1(2, context_len=2048)
    s2 = pf.method.stage2
    src, tgt = pf.src, pf.tgt
    dev = tgt.input_device
    slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in pf.base.target_slots()]
    torch.manual_seed(0)
    tmap = TrainableMap(pf.base.to(dev), s2.adapter, slots, device=dev)
    g = torch.Generator(device=dev).manual_seed(1)
    with torch.no_grad():
        for n, p in tmap.named_parameters():
            if n.endswith("__B"):
                p.copy_(torch.randn(p.shape, generator=g, device=dev) * 2e-3)
    exs = [Example(id=f"e{p}", prefix=pf.ids(p), cont=pf.ids(1024), thinking=None, group=f"e{p}") for p in lengths]
    ms = []
    for _ in range(2):                    # the first call also compiles the fused ops' grad-mode graphs
        t0 = time.perf_counter()
        speed = resolve_speed(pf.speed, src=src, tgt=tgt, train=exs, heldout=exs, device=dev)
        ms.append(round((time.perf_counter() - t0) * 1000, 1))
    print(json.dumps({"speed": speed.record(), "resolve_ms": ms,
                      "free_gib": round(torch.cuda.mem_get_info()[0] / GiB, 1)}), flush=True)
    one = Stage2Speed(recompute=False, src_cache_bytes=0)
    memo = TeacherCache(gpu_gb=20, host_gb=0, disk_dir=None, device=dev)
    obj = PairObjective(src, tgt, memo, teacher_topk=None, speed=one, device=dev, memo_train=True)
    if hasattr(speed, "map_chunk"):
        obj.speed = Stage2Speed(**{**one.record(), "map_chunk": speed.map_chunk})   # type: ignore[arg-type]
    for e in exs:
        row: dict[str, object] = {}
        try:
            obj.teacher_out(e, heldout=True)

            def train() -> None:
                with tgt.grad_context():
                    obj.loss(e, tmap, s2.loss).backward()
                tmap.zero_grad(set_to_none=True)

            row["train"] = measure(train)
            row["heldout"] = measure(lambda: obj.heldout_kl([e], tmap))
        except torch.OutOfMemoryError:
            row["teacher"] = "OOM"
        torch.cuda.empty_cache()
        print(json.dumps({f"p{len(e.prefix)}": row}), flush=True)
    if "--close" in sys.argv:
        print(json.dumps({"closeness": closeness(obj, tmap, pf, s2)}), flush=True)


def closeness(obj: PairObjective, tmap: TrainableMap, pf: Perf, s2) -> dict[str, float]:  # noqa: ANN001
    """A 16k example with the map in one chunk vs in 4k-token chunks: loss, adapter grads, held-out KL."""
    from dataclasses import replace

    e = Example(id="c16k", prefix=pf.ids(16384), cont=pf.ids(1024), thinking=None, group="c")
    obj.teacher_out(e, heldout=True)
    got = {}
    for chunk in (None, 4096):
        obj.speed = replace(obj.speed, map_chunk=chunk)
        tmap.zero_grad(set_to_none=True)
        with pf.tgt.grad_context():
            loss = obj.loss(e, tmap, s2.loss)
            loss.backward()
        got[chunk] = (float(loss), [p.grad.double().clone() for p in tmap.parameters() if p.grad is not None],
                      obj.heldout_kl([e], tmap))
    (l1, g1, h1), (l2, g2, h2) = got[None], got[4096]
    rel = [float((a - b).norm() / b.norm().clamp_min(1e-30)) for a, b in zip(g2, g1, strict=True) if b.norm() > 0]
    return {"loss_rel": abs(l2 - l1) / abs(l1), "grad_rel_max": max(rel), "heldout_rel": abs(h2 - h1) / abs(h1)}


if __name__ == "__main__":
    main()
