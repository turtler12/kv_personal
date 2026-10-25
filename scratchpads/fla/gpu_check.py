"""One-GPU check of fla + causal-conv1d for stage 2: probe, gradient error vs the torch reference, fwd+bwd speed."""

from __future__ import annotations

import json
import sys
import time

import torch
import torch.nn.functional as F

from kvt.models import gated_delta as gd

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
torch.cuda.set_device(dev)
import fla  # noqa: E402
import triton  # noqa: E402

print("VERSIONS", json.dumps({"torch": torch.__version__, "triton": triton.__version__, "fla": fla.__version__}))
d, r = gd.chunk(), gd.recurrent()
print("FAST_DIFFERS", d.fast is not d.ref, r.fast is not r.ref)
t0 = time.perf_counter()
print("PROBE", gd.probe(dev), dict(gd._FAST_BWD), f"{time.perf_counter() - t0:.1f}s")

for tokens, heads in ((150, 4), (2048, 24), (32768, 24)):
    errs = gd.compare(d, dev, tokens, heads=heads)
    print("GRAD", tokens, heads, json.dumps({k: float(f"{v:.2e}") for k, v in errs.items()}))
    torch.cuda.empty_cache()
print("GRAD-recurrent", json.dumps({k: float(f"{v:.2e}") for k, v in gd.compare(r, dev, 1, heads=24).items()}))


def bench(f, tokens: int, heads: int, reps: int = 3) -> tuple[float, float]:
    """Median seconds of one fwd+bwd and peak GiB."""
    g = torch.Generator(device=dev).manual_seed(0)

    def rnd(*s, dt=torch.bfloat16):
        return torch.randn(*s, generator=g, device=dev).to(dt).requires_grad_(True)

    times = []
    torch.cuda.reset_peak_memory_stats(dev)
    for i in range(reps + 1):
        q, k, v = rnd(1, tokens, heads, 128), rnd(1, tokens, heads, 128), rnd(1, tokens, heads, 128)
        gate = (-F.softplus(torch.randn(1, tokens, heads, generator=g, device=dev))).requires_grad_(True)
        beta = torch.sigmoid(torch.randn(1, tokens, heads, generator=g, device=dev)).to(torch.bfloat16)
        beta.requires_grad_(True)
        s0 = rnd(1, heads, 128, 128, dt=torch.float32)
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        o, s = f(q, k, v, g=gate, beta=beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True)
        (o.float().sum() + s.float().sum()).backward()
        torch.cuda.synchronize(dev)
        if i:
            times.append(time.perf_counter() - t)
        del q, k, v, gate, beta, s0, o, s
    return sorted(times)[len(times) // 2], torch.cuda.max_memory_allocated(dev) / 2 ** 30


for tokens in (8192, 32768):
    for heads in (24, 48):
        fast, fm = bench(d.fast, tokens, heads)
        ref, rm = bench(d.ref, tokens, heads, reps=1)
        print("SPEED", json.dumps({"tokens": tokens, "heads": heads, "fla_s": round(fast, 4), "ref_s": round(ref, 3),
                                   "x": round(ref / fast, 1), "fla_gib": round(fm, 1), "ref_gib": round(rm, 1)}))
        torch.cuda.empty_cache()

from transformers.models.qwen3_5 import modeling_qwen3_5 as M  # noqa: E402

conv_fast, conv_ref = M.causal_conv1d_fn, gd.reference(M.causal_conv1d_fn)
print("CONV_FAST_DIFFERS", not gd.falls_back(conv_fast))
for tokens, layout in ((4096, "contig"), (4096, "transposed"), (32768, "transposed")):
    ch = 5120
    g = torch.Generator(device=dev).manual_seed(1)
    if layout == "contig":
        x0 = torch.randn(1, ch, tokens, generator=g, device=dev).bfloat16()
    else:
        x0 = torch.randn(1, tokens, ch, generator=g, device=dev).bfloat16().transpose(1, 2)
    w0 = (torch.randn(ch, 4, generator=g, device=dev) * 0.3).bfloat16()
    b0 = (torch.randn(ch, generator=g, device=dev) * 0.1).bfloat16()
    w_o = torch.randn(1, ch, tokens, generator=g, device=dev)
    outs = []
    for f in (conv_fast, conv_ref):
        x, w, b = (t.detach().clone().requires_grad_(True) for t in (x0, w0, b0))
        if layout != "contig":
            x = x0.transpose(1, 2).detach().clone().requires_grad_(True)
            xin = x.transpose(1, 2)
        else:
            xin = x
        y = f(xin, w, b, activation="silu")
        outs.append([y.detach(), *torch.autograd.grad((y.float() * w_o).sum(), (x, w, b))])
    print("CONV", tokens, layout, json.dumps({n: float(f"{gd._ratio(a, b):.2e}")
                                               for n, a, b in zip(("y", "dx", "dw", "db"), *outs, strict=True)}))
print("DONE")
