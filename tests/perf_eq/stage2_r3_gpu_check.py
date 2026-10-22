"""GPU check for stage-2 round 3 (run on the H200 with podtest.sh; not a pytest file). On the real Qwen3 1.7B -> 8B
pair (a 2-doc stage-1 base, 1024-token continuations): per-example wall ms of the map forward + backward, the train
loss forward + backward (memo hit), a held-out example (source cached, memo hit), a teacher miss and a source prefill
at the real self-study prefix lengths; then (unless ``--bench-only``, which also runs on the round-2 code) the
closeness checks: the fused map vs a float64 map (outputs and adapter grads), memo-hit teacher logits vs the forward's
own logits (``torch.equal``) and the hidden-state memo's size. Prints JSON."""

from __future__ import annotations

import json
import sys
import time

import torch

from kvt.config.load import load_pair
from kvt.data.base import Example
from kvt.maps import bridge
from kvt.maps.trainable import TrainableMap
from kvt.perf import Perf
from kvt.train.batching import PairObjective, resolve_speed
from kvt.train.teacher import TeacherCache

LENGTHS = (7500, 5700, 1500, 146)        # web / dialogue / code / puzzle-chat prefixes (meta p50)


def timed(fn, reps: int = 3) -> float:  # noqa: ANN001
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return round(best * 1000, 1)


def main() -> None:
    bench_only = "--bench-only" in sys.argv
    pf = Perf(load_pair("qwen3-1.7b__qwen3-8b", maps=("sup1k",)), "sup1k", 2)
    pf.stage1(2, context_len=2048)
    s2 = pf.method.stage2
    src, tgt = pf.src, pf.tgt
    dev = tgt.input_device
    base = pf.base.to(dev)
    slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in base.target_slots()]
    torch.manual_seed(0)
    tmap = TrainableMap(base, s2.adapter, slots, device=dev)
    g = torch.Generator(device=dev).manual_seed(1)
    with torch.no_grad():
        for n, p in tmap.named_parameters():
            if n.endswith("__B") or n.endswith("__V"):
                p.copy_(torch.randn(p.shape, generator=g, device=dev) * 2e-3)
    exs = {p: Example(id=f"e{p}", prefix=pf.ids(p), cont=pf.ids(1024), thinking=None, group=f"e{p}") for p in LENGTHS}
    memo = TeacherCache(gpu_gb=40, host_gb=0, disk_dir=None, device=dev)
    speed = resolve_speed(pf.speed, src=src, tgt=tgt, train=list(exs.values()), heldout=list(exs.values()), device=dev)
    obj = PairObjective(src, tgt, memo, teacher_topk=None, speed=speed, device=dev, memo_train=True)
    out: dict[str, object] = {"speed": speed.record()}
    for p, e in exs.items():
        row: dict[str, float] = {}
        ids = torch.tensor([list(e.source_ids)], device=src.input_device)
        with torch.no_grad():
            row["source_prefill_ms"] = timed(lambda: bridge.source_slots(src, ids))
            sl = bridge.source_slots(src, ids)

        def map_fb() -> None:
            with tgt.grad_context():
                y = tmap(sl)
                sum(v.float().square().mean() for per in y.values() for v in per if v is not None).backward()

        row["map_fwd_bwd_ms"] = timed(map_fb)
        with torch.no_grad():
            row["map_fwd_ms"] = timed(lambda: tmap(sl))
        obj.teacher = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=None, device=dev)
        row["teacher_miss_ms"] = timed(lambda: obj.teacher_out(e, heldout=False))
        obj.teacher = memo
        obj.teacher_out(e, heldout=True)

        def loss_fb() -> None:
            with tgt.grad_context():
                obj.loss(e, tmap, s2.loss).backward()

        row["train_loss_fwd_bwd_ms"] = timed(loss_fb)
        row["heldout_example_ms"] = timed(lambda: obj.heldout_kl([e], tmap))
        out[f"p{p}"] = row
        print(json.dumps({f"p{p}": row}), flush=True)
    if not bench_only:
        out["packing"] = packing(pf, obj, s2)
        out["closeness"] = closeness(pf, tmap, obj, exs[LENGTHS[2]], s2)
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    print(json.dumps(out, indent=1))


MIX = (7500, 5700, 1500, 146, 80, 146, 1500, 80)     # one eff_batch-8 step at the real family mix (40% short)


def packing(pf: Perf, obj: PairObjective, s2) -> dict[str, object]:  # noqa: ANN001
    """One 8-example step and its held-out check at the real family mix, one example per forward vs packed (flash
    varlen): wall ms, and the closeness of losses, adapter grads and held-out KLs, next to the kernel-noise floor of the
    per-example path (its attention on flash instead of cuDNN-first). On a conditioned base (16 full-length docs):
    the 2-doc bench base amplifies any bf16 difference by orders of magnitude."""
    from contextlib import nullcontext
    from dataclasses import replace

    from kvt.models import gqa
    from kvt.train.loss_terms import reduce_weights

    pf.stage1(16)
    tgt, dev = pf.tgt, pf.tgt.input_device
    slots = [s.name for s in tgt.cache.slots if s.trainable]
    torch.manual_seed(0)
    tmap = TrainableMap(pf.base.to(dev), s2.adapter, slots, device=dev)
    g = torch.Generator(device=dev).manual_seed(1)
    with torch.no_grad():
        for n, p in tmap.named_parameters():
            if n.endswith("__B"):
                p.copy_(torch.randn(p.shape, generator=g, device=dev) * 2e-3)
    exs = [Example(id=f"m{i}", prefix=pf.ids(p), cont=pf.ids(1024), thinking=None, group=f"m{i}")
           for i, p in enumerate(MIX)]
    obj.teacher = TeacherCache(gpu_gb=40, host_gb=0, disk_dir=None, device=dev)
    for e in exs:
        obj.teacher_out(e, heldout=True)
    w = reduce_weights("example_mean", exs)
    speed = obj.speed
    res: dict[str, object] = {}
    got = {}

    def step() -> torch.Tensor:
        tmap.zero_grad()
        vals = []
        with tgt.grad_context():
            for pack in obj.packs(exs):
                v = obj.losses([exs[i] for i in pack], tmap, s2.loss)
                sum(x * w[i] for i, x in zip(pack, v.unbind(0))).backward()
                vals.extend(zip(pack, v.detach().unbind(0)))
        return torch.stack([v for _, v in sorted(vals, key=lambda t: t[0])])

    for name, packable in (("one", False), ("packed", True), ("one_flash", False)):
        obj.packable = packable          # the idle-H200 auto budget (another process may hold memory now)
        obj.speed = replace(speed, recompute=False, pack_bytes=max(speed.pack_bytes, 25 * 2 ** 30))
        real = gqa.sdpa_first
        if name == "one_flash":
            gqa.sdpa_first = nullcontext
        try:
            if name != "one_flash":
                res[f"{name}_packs"] = obj.packs(exs)
                res[f"{name}_step_ms"] = timed(step)
                res[f"{name}_heldout_ms"] = timed(lambda: obj.heldout_kls(exs, tmap))
            got[name] = (step(), [p.grad.clone() for p in tmap.parameters()], obj.heldout_kls(exs, tmap))
        finally:
            gqa.sdpa_first = real
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))  # noqa: E731
    v1, g1, h1 = got["one"]
    for name in ("packed", "one_flash"):
        v, gr, h = got[name]
        res[f"{name}_vs_one_loss_rel"] = rel(v, v1)
        res[f"{name}_vs_one_grad_rel_median"] = float(torch.tensor([rel(a, b) for a, b in zip(gr, g1)
                                                                    if b.norm() > 0]).median())
        res[f"{name}_vs_one_heldout_rel_max"] = max(abs(a - b) / abs(b) for a, b in zip(h, h1))
    return res


def closeness(pf: Perf, tmap: TrainableMap, obj: PairObjective, e: Example, s2) -> dict[str, object]:  # noqa: ANN001
    """The fused map vs float64 on a real example; memo-hit logits vs the forward's logits."""
    from kvt.maps.trainable import _blocks

    src, tgt = pf.src, pf.tgt
    with torch.no_grad():
        sl = bridge.source_slots(src, torch.tensor([list(e.source_ids)], device=src.input_device))
    with tgt.grad_context():
        y = tmap(sl)
        loss = sum((v * torch.linspace(-1, 1, v.shape[-1], device=v.device)).square().mean()
                   for per in y.values() for v in per if v is not None)
        tmap.zero_grad()
        loss.backward()
    errs, gerrs = [], []
    for m in tmap.base.layers[:8]:                   # a few maps in float64 (k and v of the first target layers)
        t, s = m.target_layer, m.target_slot
        x = torch.cat(_blocks(m, sl), dim=-1).double()[0]
        A = getattr(tmap, f"L{t}__{s}__A").detach().double().requires_grad_(True)
        B = getattr(tmap, f"L{t}__{s}__B").detach().double().requires_grad_(True)
        W0 = m.W.to(x.device).double()
        xc = x if m.x_mean is None else x - m.x_mean.to(x.device).double()[0]
        ref = xc @ W0 + (xc @ A) @ B
        if m.y_mean is not None:
            ref = ref + m.y_mean.to(x.device).double()
        got = y[s][t][0].double()
        errs.append(float((got - ref).norm() / ref.norm()))
        (ref * torch.linspace(-1, 1, ref.shape[-1], device=ref.device, dtype=ref.dtype)).square().mean().backward()
        for name, r in (("A", A), ("B", B)):
            mine = getattr(tmap, f"L{t}__{s}__{name}").grad.double()
            gerrs.append(float((mine - r.grad).norm() / r.grad.norm().clamp_min(1e-30)))
    ids = torch.tensor([list(e.prefix) + list(e.cont)], device=tgt.input_device)
    with torch.no_grad():
        fwd = tgt.prefill(ids, logits_to_keep=len(e.cont)).logits[0]
    hit = obj.teacher_out(e, heldout=True).logits
    hidden = obj.teacher_hidden(e, heldout=True)
    return {"map_rel_err_vs_fp64_max": max(errs), "grad_rel_err_vs_fp64_max": max(gerrs),
            "memo_logits_equal_forward": bool(torch.equal(hit, fwd.to(hit.device))),
            "memo_logits_max_abs_diff": float((hit.float() - fwd.float().to(hit.device)).abs().max()),
            "memo_entry_mb": round(hidden.numel() * hidden.element_size() / 2 ** 20, 2),
            "logits_entry_mb": round(fwd.numel() * fwd.element_size() / 2 ** 20, 2)}


if __name__ == "__main__":
    main()
