"""GPU check for stage-2 round 2 (run on the H200 with podtest.sh; not a pytest file), real 1.7B -> 8B pair, one
6000 + 1024-token example: the student loss and its grads with the lower-right causal flash attention vs the round-1
boolean-mask sdpa (closeness + forward/backward time), teacher and held-out time per example, and a host-tier memo
put. Prints JSON."""

from __future__ import annotations

import json
import time

import torch

from kvt.config.load import load_pair
from kvt.data.base import Example
from kvt.maps.trainable import TrainableMap
from kvt.models.gqa import CAUSAL_IMPL
from kvt.perf import Perf
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.teacher import GiB, TeacherCache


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
    s2 = pf.method.stage2
    slots = [s.name for s in pf.tgt.cache.slots if s.trainable and s.name in pf.base.target_slots()]
    torch.manual_seed(0)
    tm = TrainableMap(pf.base.to(dev), s2.adapter, slots, device=dev)
    g = torch.Generator(device=dev).manual_seed(1)
    with torch.no_grad():
        for n, p in tm.named_parameters():
            if n.endswith("__B"):
                p.copy_(torch.randn(p.shape, generator=g, device=dev) * 2e-3)
    ex = Example(id="g0", prefix=pf.ids(6000), cont=pf.ids(1024), thinking=None, group="g0")
    obj = PairObjective(pf.src, pf.tgt, TeacherCache(gpu_gb=30, host_gb=0, disk_dir=None, device=dev), teacher_topk=None,
                        speed=Stage2Speed(recompute=False, src_cache_bytes=0), device=dev, memo_train=True)
    cfg = pf.tgt.model.config
    out: dict[str, object] = {}
    res = {}
    with pf.tgt.grad_context():
        for run in (CAUSAL_IMPL, "sdpa", "sdpa#2"):
            impl = run.split("#")[0]
            cfg._attn_implementation = impl

            def step() -> torch.Tensor:
                tm.zero_grad(set_to_none=True)
                loss = obj.loss(ex, tm, s2.loss)
                loss.backward()
                return loss

            out[f"loss_fwd_bwd_s_{run}"] = round(timed(step), 4)
            loss = step()
            res[run] = (float(loss.detach()), {n: p.grad.detach().double() for n, p in tm.named_parameters()})
            with torch.no_grad():
                out[f"heldout_s_per_ex_{run}"] = round(timed(lambda: obj.heldout_kls([ex], tm)), 4)
    cfg._attn_implementation = CAUSAL_IMPL
    for a, b in ((CAUSAL_IMPL, "sdpa"), ("sdpa#2", "sdpa")):     # the second pair = the run-to-run noise floor
        (l_a, g_a), (l_b, g_b) = res[a], res[b]
        rel = sorted(float((g_a[n] - g_b[n]).norm() / g_b[n].norm().clamp_min(1e-30)) for n in g_b)
        out[f"{a}_vs_{b}"] = {"loss": [l_a, l_b], "loss_rel": abs(l_a - l_b) / abs(l_b),
                              "grad_rel_median": rel[len(rel) // 2], "grad_rel_max": rel[-1]}
    with torch.no_grad():                        # which kernel is closer to an fp32 receiver (forward loss only)?
        losses = {}
        for impl in (CAUSAL_IMPL, "sdpa"):
            cfg._attn_implementation = impl
            losses[impl] = float(obj.loss(ex, tm, s2.loss))
        pf.tgt.model.float()
        pf.tgt.dtype, cfg._attn_implementation = torch.float32, "sdpa"
        obj.teacher = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=None)
        ref = float(obj.loss(ex, tm, s2.loss))
        pf.tgt.model.to(torch.bfloat16)
        pf.tgt.dtype, cfg._attn_implementation = torch.bfloat16, CAUSAL_IMPL
    out["fp32_receiver_loss"] = ref
    out["rel_err_vs_fp32"] = {k: abs(v - ref) / abs(ref) for k, v in losses.items()}
    obj.teacher = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=None)
    out["teacher_s_per_ex"] = round(timed(lambda: obj.teacher_out(ex, heldout=False)), 4)
    t = obj.teacher_out(ex, heldout=False)
    memo = TeacherCache(gpu_gb=0, host_gb=16, disk_dir=None, device=dev)
    time.sleep(3)                                     # the first slab is page-locked in the background meanwhile
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(8):
        memo.put(f"k{i}", t, heldout=False)
    out["memo_put_s_host_call"] = round((time.perf_counter() - t0) / 8, 4)
    assert all(torch.equal(memo.get(f"k{i}").logits.to(dev), t.logits) for i in range(8))
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / GiB, 1)
    print("GPUCHECK " + json.dumps(out, default=str))


if __name__ == "__main__":
    main()
