"""GPU check of the pre-round-3 fixes (run on the pod with podtest.sh; not a pytest file):
``python tests/perf_eq/pre-r3_gpu_check.py [model ...]`` (default ``glm4.7-flash qwen3-1.7b``).

1. ``kernel``: SDPA under ``kvt.models.base.sdpa_first`` (cuDNN first) vs the flash order vs a float64 reference, with
   gradients: causal GQA (q == k, the A+LoRA / full-sequence training case), the MLA shape (d_qk 192, d_v 128), and a
   left-padded boolean mask with fully masked pad-query rows (must stay finite where the flash order is finite).
2. ``fill``: per model, the decode state's batched ``fill`` (fresh prompts of mixed lengths; tails after one inserted
   document prefix) and ``extend`` vs the native ``adapter.prefill`` first-token logits (bf16: max |diff| / max |ref|),
   and the native prefill under ``sdpa_first`` vs the flash order."""

from __future__ import annotations

import json
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from kvt.config.load import load_models
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import sdpa_first

FLASH = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def out(**kw: object) -> None:
    print(json.dumps(kw), flush=True)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30))


def kernel_case(name: str, b: int, hq: int, hkv: int, t: int, dqk: int, dv: int, mask: torch.Tensor | None,
                zero_pad_grad: bool = False) -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(b, hq, t, dqk, device="cuda", generator=g, dtype=torch.bfloat16)
    k = torch.randn(b, hkv, t, dqk, device="cuda", generator=g, dtype=torch.bfloat16)
    v = torch.randn(b, hkv, t, dv, device="cuda", generator=g, dtype=torch.bfloat16)
    dout = torch.randn(b, hq, t, dv, device="cuda", generator=g, dtype=torch.bfloat16)
    if zero_pad_grad:                              # as in training: no loss on pad positions
        dout = dout * mask.any(-1, keepdim=True)  # type: ignore[union-attr]
    rep = hq // hkv

    def run(ctx, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:  # noqa: ANN001
        x = [z.detach().to(dtype).requires_grad_(True) for z in (q, k, v)]
        kk, vv = (z.repeat_interleave(rep, 1) for z in x[1:])
        with ctx:
            o = sdpa(x[0], kk, vv, attn_mask=mask, is_causal=mask is None)
        o.backward(dout.to(dtype))
        return (o.detach(), *(z.grad for z in x))

    ref = run(sdpa_kernel([SDPBackend.MATH]), torch.float64)
    res = {}
    for label, ctx in (("sdpa_first", sdpa_first()), ("flash_order", sdpa_kernel(FLASH, set_priority=True))):
        got = run(ctx, torch.bfloat16)
        keep = slice(None) if mask is None else mask[:, :, :, :].any(-1, keepdim=True).expand_as(got[0])
        res[label] = {"out": rel(got[0][keep] if mask is not None else got[0], ref[0][keep] if mask is not None
                                 else ref[0]),
                      "dq": rel(torch.nan_to_num(got[1]), torch.nan_to_num(ref[1])),
                      "dk": rel(torch.nan_to_num(got[2]), torch.nan_to_num(ref[2])),
                      "dv": rel(torch.nan_to_num(got[3]), torch.nan_to_num(ref[3])),
                      "finite": bool(all(torch.isfinite(z).all() for z in got))}
    out(check="kernel", case=name, **res)


def kernels() -> None:
    kernel_case("gqa_causal_4k", 2, 16, 8, 4096, 128, 128, None)
    kernel_case("mla_causal_2k", 1, 20, 20, 2048, 192, 128, None)
    t = 512
    m = torch.ones(2, 1, t, t, dtype=torch.bool, device="cuda").tril()
    m[1, :, :, :100] = False                       # row 1 left-padded by 100: pad keys hidden ...
    m[1, :, :100, :] = False                       # ... and its pad queries see nothing (fully masked rows)
    kernel_case("gqa_leftpad_mask", 2, 16, 8, t, 128, 128, m)
    kernel_case("gqa_leftpad_mask_no_pad_loss", 2, 16, 8, t, 128, 128, m, zero_pad_grad=True)


def text_ids(tok, n: int, seed: int) -> torch.Tensor:  # noqa: ANN001
    import glob
    import os

    import transformers

    files = sorted(glob.glob(f"{os.path.dirname(transformers.__file__)}/models/*/modeling_*.py"))[seed::7]
    ids: list[int] = []
    for f in files:
        ids += tok.encode(open(f).read(), add_special_tokens=False)
        if len(ids) >= n:
            break
    return torch.tensor(ids[:n], dtype=torch.long)


def fill_check(name: str) -> None:
    models = load_models()
    spec = models[name]
    from kvt.models.placement import step_layout

    a = registry.load(spec, step_layout(None, spec, 32768, train=False).placement("receiver"), speed=SpeedConfig())
    dev = a.input_device

    def native(ids: torch.Tensor, ctx: object = None) -> torch.Tensor:
        with ctx or sdpa_first():  # type: ignore[attr-defined]
            return a.prefill(ids[None].to(dev)).logits[0, -1].float()

    with torch.no_grad():
        lens = [37, 300, 5, 1200, 90, 640]
        prompts = [text_ids(a.tok, n, i) for i, n in enumerate(lens)]
        ds = a.new_decode_state(8, 4096)
        ds.insert(2, a.prefill(text_ids(a.tok, 64, 9)[None].to(dev)).cache, 64)   # a used slot gets replaced
        slots = [0, 2, 3, 5, 6, 7]
        got = ds.fill(slots, prompts)
        fresh = [rel(got[i], native(p)) for i, p in enumerate(prompts)]
        flash = [rel(native(p, sdpa_kernel(FLASH, set_priority=True)), native(p)) for p in prompts[:3]]
        doc = text_ids(a.tok, 2000, 11)
        cache = a.prefill(doc[None].to(dev)).cache
        tails = [text_ids(a.tok, n, 20 + n) for n in (12, 40, 3)]
        for s in (1, 4, 0):
            ds.insert(s, cache, len(doc))
        got_t = ds.fill([1, 4, 0], tails, len(doc))
        tail = [rel(got_t[i], native(torch.cat([doc, t]))) for i, t in enumerate(tails)]
        more = text_ids(a.tok, 25, 30)
        one = rel(ds.extend(4, more), native(torch.cat([doc, tails[1], more])))
        floor = []                                 # bf16 noise: native prefix + tail forward vs one native prefill
        for t in tails:
            c = a.prefill(doc[None].to(dev)).cache
            with sdpa_first():
                lg = a.forward(t[None].to(dev), c, position_ids=torch.arange(len(doc), len(doc) + len(t))[None])
            floor.append(rel(lg.logits[0, -1].float(), native(torch.cat([doc, t]))))
        check = None
        if spec.adapter == "mla_dsa":
            from kvt.models.mla_dsa import decode_selfcheck

            check = decode_selfcheck(a, text_ids(a.tok, 1500, 40), n_new=4)["rel_err"]
    out(check="fill", model=name, fresh_rel=[round(x, 5) for x in fresh], tails_rel=[round(x, 5) for x in tail],
        extend_rel=round(one, 5), native_vs_native_rel=[round(x, 5) for x in floor], decode_selfcheck_rel=check,
        sdpa_first_vs_flash_rel=[round(x, 5) for x in flash],
        argmax_same=[bool(got[i].argmax() == native(p).argmax()) for i, p in enumerate(prompts)])


if __name__ == "__main__":
    kernels()
    for m in sys.argv[1:] or ["glm4.7-flash", "qwen3-1.7b"]:
        fill_check(m)
        torch.cuda.empty_cache()
