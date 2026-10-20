"""GPU check for stage-2 round 1 (run on the H200 with podtest.sh; not a pytest file): on the real 1.7B -> 8B pair,
(1) the split-GEMM TrainableMap vs the fp32 base product: held-out KL, train loss and adapter grads; (2) map forward
time per example; (3) teacher time per example, unpadded one at a time vs one left-padded batch of 2. Prints JSON."""

from __future__ import annotations

import json
import time

import torch

from kvt.config.load import load_pair
from kvt.maps.trainable import TrainableMap
from kvt.perf import Perf
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.teacher import TeacherCache
from tests.perf_eq.stage2_r1_map_test import Fp32Map


class JitterMap(Fp32Map):
    """The noise floor: the fp32 product times (1 + 4e-6 * N(0, 1)), the split's relative error level."""

    def _base(self, t: int, s: str, x: torch.Tensor) -> torch.Tensor:
        y = super()._base(t, s, x)
        g = torch.Generator(device=y.device).manual_seed(1000 * t + len(s))
        return y * (1 + 4e-6 * torch.randn(y.shape, generator=g, device=y.device))


def timed(fn, reps: int = 3) -> float:  # noqa: ANN001
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main() -> None:
    pf = Perf(load_pair("qwen3-1.7b__qwen3-8b"), "sup1k", 8)
    pf.stage1(16)                  # a conditioned base (32k rows of 8192 features)
    dev = pf.tgt.input_device
    base = pf.base.to(dev)
    s2 = pf.method.stage2
    slots = [s.name for s in pf.tgt.cache.slots if s.trainable and s.name in base.target_slots()]
    from kvt.data.base import Example
    ex = [Example(id=f"g{i}", prefix=pf.ids(p), cont=pf.ids(1024), thinking=None, group=f"g{i}")
          for i, p in enumerate((6000, 5800, 3000, 7900))]
    maps = {}
    for name, cls in (("split", TrainableMap), ("fp32", Fp32Map), ("jitter", JitterMap)):
        torch.manual_seed(0)
        tm = cls(base, s2.adapter, slots, device=dev)
        g = torch.Generator(device=dev).manual_seed(1)
        with torch.no_grad():
            for n, p in tm.named_parameters():
                if n.endswith("__B"):
                    p.copy_(torch.randn(p.shape, generator=g, device=dev) * 2e-3)
        maps[name] = tm
    speed = Stage2Speed(train_batch=1, heldout_batch=1, train_tokens=2 ** 62, heldout_tokens=2 ** 62, recompute=False,
                        src_cache_bytes=0)
    obj = PairObjective(pf.src, pf.tgt, TeacherCache(gpu_gb=30, host_gb=0, disk_dir=None), teacher_topk=None,
                        speed=speed, device=dev, memo_train=True)
    out: dict[str, object] = {}
    with pf.tgt.grad_context():
        for name, tm in maps.items():
            kls = obj.heldout_kls(ex, tm)
            loss = obj.loss(ex[:2], tm, s2.loss)
            loss.sum().backward()
            out[name] = {"kls": kls, "loss": loss.tolist(),
                         "grads": {n: p.grad.detach().double() for n, p in tm.named_parameters()}}
    gf = out["fp32"].pop("grads")
    for name in ("split", "jitter"):
        gs = out[name].pop("grads")
        rel = sorted(float((gs[n] - gf[n]).norm() / gf[n].norm().clamp_min(1e-30)) for n in gf)
        out[f"{name}_vs_fp32"] = {"grad_rel_max": rel[-1], "grad_rel_median": rel[len(rel) // 2],
                                  "kl_rel_max": max(abs(a - b) / abs(b) for a, b in
                                                    zip(out[name]["kls"], out["fp32"]["kls"], strict=True))}
    maps.pop("jitter")
    slots_one = obj.source([ex[0]], heldout=False)[0]
    with torch.no_grad():
        for name, tm in maps.items():
            out[f"map_fwd_s_{name}"] = round(timed(lambda tm=tm: tm(slots_one)), 4)
    obj.memo_train = False
    obj.teacher = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=None)
    pair = ex[:2]
    out["teacher_s_per_ex_unpadded"] = round(timed(lambda: obj.teachers(pair, heldout=False)) / 2, 4)
    out["teacher_s_per_ex_padded_b2"] = round(timed(lambda: obj._teacher_forward(pair)) / 2, 4)
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    print("GPUCHECK " + json.dumps(out, default=str))


if __name__ == "__main__":
    main()
