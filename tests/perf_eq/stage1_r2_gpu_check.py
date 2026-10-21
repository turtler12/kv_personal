"""GPU check for stage-1 round 2 (run on the H200 with podtest.sh; not a pytest file). Prints JSON lines.

1. ``kernel``: SDPA under ``capture.SDPA_ORDER`` (cuDNN first) vs flash vs a float64 reference at the stage-1 shapes:
   Qwen3 32k causal GQA (32q / 8kv and 16q / 8kv, d 128, ``enable_gqa`` as HF calls it) and the GLM-4.7-Flash MLA
   chunk (20 heads, d 256, 2048 queries on a 4096-key cache with a boolean mask), plus whether cuDNN takes the shape.
2. ``model``: Qwen3 1.7B and 8B slots (stride 1) and the last 64 logits of 300 / 9k tokens of real text, flash
   order vs ``SDPA_ORDER``, each against the same model in fp32: cuDNN's distance must be about flash's (bf16
   noise); at 32k (stride 16) cuDNN vs flash only, plus ``doc_slots`` seconds per 32k doc both ways.
3. ``moments``: ``MomentAccumulator.add`` of one real 32k doc (stride 16) vs the float64 GEMMs it replaced, time
   and relative error.
4. ``nrmse``: the held-out ``_accumulate`` of one select doc (stride 1) vs the per-head ``SlotLayerMap.apply`` path,
   time and the relative sum difference, for an uncentered and a centered base.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kvt.config.load import load_models, load_pair
from kvt.config.schema import SpeedConfig
from kvt.maps.artifact import SlotMap
from kvt.methods import nrmse
from kvt.methods.ridge import build_map, fit_layers, relative_depth_band, ridge_from_moments
from kvt.models import registry
from kvt.models.base import feature_groups, routing
from kvt.models.placement import step_layout
from kvt.stats.capture import doc_slots
from kvt.stats.moments import MomentAccumulator

FLASH_ORDER = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION]
REF_ORDER = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
SDPA_ORDER = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]  # kvt.models.base.sdpa_first


def out(**kw: object) -> None:
    print(json.dumps(kw), flush=True)


def timed(fn, reps: int = 2) -> float:  # noqa: ANN001
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / reps, 4)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


# ------------------------------------------------------------------------------------------------- 1. kernels
def ref_attention(q, k, v, mask, heads):  # noqa: ANN001, ANN201
    """float64 softmax attention of the listed query heads (GQA: kv head = h // groups)."""
    g = q.shape[1] // k.shape[1]
    outs = []
    for h in heads:
        qh, kh, vh = q[0, h].double(), k[0, h // g].double(), v[0, h // g].double()
        outs_h = []
        for a in range(0, qh.shape[0], 4096):
            s = qh[a:a + 4096] @ kh.T / qh.shape[-1] ** 0.5
            s = s.masked_fill(~mask[a:a + 4096], float("-inf"))
            outs_h.append(torch.softmax(s, -1) @ vh)
        outs.append(torch.cat(outs_h))
    return torch.stack(outs)


def kernel_check() -> None:
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    cases = [("qwen8b_32k", 32, 8, 32768, 32768, 128, True), ("qwen1.7b_32k", 16, 8, 32768, 32768, 128, True),
             ("glm_chunk", 20, 20, 2048, 4096, 256, False)]
    for name, hq, hk, nq, nk, d, causal in cases:
        q = torch.randn(1, hq, nq, d, device=dev, dtype=torch.bfloat16, generator=gen)
        k = torch.randn(1, hk, nk, d, device=dev, dtype=torch.bfloat16, generator=gen)
        v = torch.randn(1, hk, nk, d, device=dev, dtype=torch.bfloat16, generator=gen)
        full = torch.ones(nq, nk, dtype=torch.bool, device=dev).tril(nk - nq)          # lower-right causal
        heads = [0, hq // 2 + 1, hq - 1]
        ref = ref_attention(q, k, v, full, heads)

        def run(order, q=q, k=k, v=v, full=full, causal=causal):  # noqa: ANN001, ANN202
            with sdpa_kernel(order, set_priority=True):
                if causal:
                    return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=hq != hk)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=full[None, None])

        try:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                run([SDPBackend.CUDNN_ATTENTION])
            cudnn_takes = True
        except RuntimeError:
            cudnn_takes = False
        res = {}
        for label, order in (("flash_order", FLASH_ORDER), ("sdpa_order", SDPA_ORDER)):
            o = run(order)
            res[label] = {"ms": round(timed(lambda order=order: run(order), 3) * 1e3, 2),
                          "rel_vs_fp64": rel(o[0, heads], ref), "finite": bool(torch.isfinite(o).all())}
        out(check="kernel", case=name, cudnn_takes_shape=cudnn_takes, **res)
        del q, k, v, ref
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------- 2. models
def text_ids(tok, n: int) -> torch.Tensor:  # noqa: ANN001
    """``n`` tokens of real text: the transformers modeling sources installed on this machine."""
    import transformers

    root = os.path.dirname(transformers.__file__)
    files = sorted(glob.glob(f"{root}/models/*/modeling_*.py"))
    ids: list[int] = []
    for f in files:
        ids += tok.encode(open(f).read(), add_special_tokens=False)
        if len(ids) >= n:
            break
    return torch.tensor([ids[:n]], dtype=torch.long)


def slots_logits(a, ids: torch.Tensor, stride: int, order) -> tuple[dict, torch.Tensor]:  # noqa: ANN001
    with torch.no_grad(), sdpa_kernel(order, set_priority=True):
        o = a.prefill(ids.to(a.input_device), logits_to_keep=64)
        return a.to_slots(o.cache, stride=stride), o.logits.float()


def model_check(pair) -> dict:  # noqa: ANN001
    models = load_models()
    speed = SpeedConfig().over(pair.speed)
    loaded = {}
    for role, name in (("source", pair.source), ("receiver", pair.receiver)):
        lay = step_layout(models[pair.source], models[pair.receiver], 32768, train=True)
        a = registry.load(models[name], lay.placement(role), speed=speed)
        ids32 = text_ids(a.tok, 32768)
        cases = [(300, 1), (9216, 1), (32768, 16)]
        runs = {}
        for n, stride in cases:
            ids = ids32[:, :n]
            runs[n] = {lab: slots_logits(a, ids, stride, order) for lab, order in (("flash", FLASH_ORDER),
                                                                                  ("sdpa", SDPA_ORDER))}
        t_flash = timed(lambda a=a, ids32=ids32: slots_logits(a, ids32, 16, FLASH_ORDER), 2)
        t_new = timed(lambda a=a, ids32=ids32: doc_slots(a, ids32, stride=16), 2)
        s_f, s_c = runs[32768]["flash"][0], runs[32768]["sdpa"][0]
        out(check="model", model=name, tokens=32768, stride=16, sdpa_vs_flash_rel_max={
            sl: max(rel(x, y) for x, y in zip(s_c[sl], s_f[sl], strict=True)) for sl in s_f})
        del runs[32768], s_f, s_c
        torch.cuda.empty_cache()
        a.model.float()
        for n, stride in cases[:2]:     # the fp32 reference runs math attention (GQA): too big at 32k (kernel check)
            ref_s, ref_l = slots_logits(a, ids32[:, :n], stride, REF_ORDER)
            res = {}
            for lab, (s, lg) in runs[n].items():
                per = {sl: [rel(x, y) for x, y in zip(s[sl], ref_s[sl], strict=True)] for sl in s}
                res[lab] = {"logits_rel": rel(lg, ref_l), "argmax_agree": float((lg.argmax(-1) == ref_l.argmax(-1))
                                                                                .float().mean()),
                            **{f"{sl}_rel_mean": sum(v) / len(v) for sl, v in per.items()},
                            **{f"{sl}_rel_max": max(v) for sl, v in per.items()}}
            s_f, s_c = runs[n]["flash"][0], runs[n]["sdpa"][0]
            res["sdpa_vs_flash_k_rel_max"] = max(rel(x, y) for x, y in zip(s_c["k"], s_f["k"], strict=True))
            out(check="model", model=name, tokens=n, stride=stride, **res)
            del ref_s, ref_l
        out(check="doc_slots_time", model=name, flash_s=t_flash, sdpa_order_s=t_new)
        del runs, a
        torch.cuda.empty_cache()
        loaded[role] = name
    return loaded


# ------------------------------------------------------------------------------------------------- 3 + 4
def old_add(acc: MomentAccumulator, src: dict, tgt: dict) -> None:
    """The replaced float64 accumulation (round 1), on the accumulator's device."""
    from kvt.stats.moments import features

    for g in acc.groups:
        x = features(src, [(s, layer) for s in g.slots for layer in g.layers], slice(None), acc.device).double()
        acc.G[g.name].addmm_(x.T, x)
        for s in acc.fed[g.name]:
            y = features(tgt, [(s, layer) for layer in acc.tgt.slot(s).layers], slice(None), acc.device).double()
            acc.C[g.name][s].addmm_(x.T, y)


def old_accumulate(m: SlotMap, src: dict, tgt: dict, sums: dict) -> None:
    for lm in m.layers:
        x = torch.cat([src[slot][layer] for layer, slot in lm.inputs], dim=-1)
        pred = lm.apply(x, dtype=torch.float32)
        ref = tgt[lm.target_slot][lm.target_layer].double()
        acc = sums.setdefault(lm.target_slot, [0.0, 0.0])
        acc[0] += float(((pred.double() - ref) ** 2).sum())
        acc[1] += float((ref * ref).sum())


def moments_nrmse_check(pair) -> None:  # noqa: ANN001
    models = load_models()
    speed = SpeedConfig().over(pair.speed)
    lay = step_layout(models[pair.source], models[pair.receiver], 32768, train=True)
    src = registry.load(models[pair.source], lay.placement("source"), speed=speed)
    tgt = registry.load(models[pair.receiver], lay.placement("receiver"), speed=speed)
    route = routing(type(src), type(tgt), src.cache, tgt.cache)
    groups = feature_groups(route, src.cache)
    dev = tgt.input_device
    ids = text_ids(tgt.tok, 32768)
    s16, t16 = doc_slots(src, ids, stride=16), doc_slots(tgt, ids, stride=16)
    new = MomentAccumulator(groups, route, tgt.cache, target_cov=False, device=dev)
    t_new = timed(lambda: new.add(s16, t16), 2)
    old = MomentAccumulator(groups, route, tgt.cache, target_cov=False, device=dev)
    t_old = timed(lambda: old_add(old, s16, t16), 2)
    errs = {}
    for g in groups:
        errs[f"G_{g.name}_rel"] = rel(new.G[g.name], old.G[g.name])
        d_new, d_old = new.G[g.name].diagonal(), old.G[g.name].diagonal()
        errs[f"G_{g.name}_diag_maxrel"] = float(((d_new - d_old).abs() / d_old.abs().clamp_min(1e-30)).max())
        for s in new.fed[g.name]:
            errs[f"C_{g.name}_{s}_rel"] = rel(new.C[g.name][s], old.C[g.name][s])
    out(check="moments", add_s_per_doc=t_new, old_fp64_s_per_doc=t_old, **errs)
    del old
    torch.cuda.empty_cache()
    # bases from the (one-doc) moments: uncentered = the KVLingo base, centered = the topk / ridge kind
    m = new.result(docs_sha="x", stride=16, n_docs=1)
    n_src, n_tgt = len(groups[0].layers), tgt.cache.n_layers
    s1, t1 = doc_slots(src, ids, stride=1), doc_slots(tgt, ids, stride=1)
    for center in (False, True):
        layers = fit_layers(m, route, groups, tgt.cache, lambda t: relative_depth_band(t, n_src, n_tgt, 8),
                            ridge_from_moments, lambda s, c=center: {"lam": 0.01, "center": c, "intercept": False,
                                                                     "solve_dtype": "float32"})
        base = build_map(src.spec.identity(), tgt.spec.identity(), tgt.cache, layers).to(dev)
        doc: dict = {}
        t_n = timed(lambda base=base: (doc.clear(), nrmse._accumulate(base, s1, t1, doc),
                                       torch.stack(list(doc.values())).tolist()), 2)
        new_sums = {k: v.tolist() for k, v in doc.items()}
        old_sums: dict = {}
        t_o = timed(lambda base=base: (old_sums.clear(), old_accumulate(base, s1, t1, old_sums)), 2)
        torch.cuda.reset_peak_memory_stats()
        out(check="nrmse", center=center, new_s_per_doc=t_n, old_s_per_doc=t_o,
            sums_rel={s: [abs(a - b) / b for a, b in zip(new_sums[s], old_sums[s], strict=True)] for s in old_sums})
        del base
        torch.cuda.empty_cache()


def main(parts: list[str]) -> None:
    """``parts``: any of kernel, moments, model (default all)."""
    pair = load_pair("qwen3-1.7b__qwen3-8b")
    out(check="env", torch=torch.__version__, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0))
    parts = parts or ["kernel", "moments", "model"]
    if "kernel" in parts:
        kernel_check()
    if "moments" in parts:
        moments_nrmse_check(pair)
    if "model" in parts:
        model_check(pair)


if __name__ == "__main__":
    main(sys.argv[1:])
