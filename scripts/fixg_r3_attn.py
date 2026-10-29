"""fixmaps-gemma round 3, Step A: direction-vs-norm decomposition of the canonical map's k_g error on the 31B's 10
global layers, at the docmath question rows, plus the mandatory norm audit. No generation.

Per item (every ``--every``-th id of ``--ids``, eval order), builds the receiver's prefix cache of the context as the
eval does (``MappedPrefix.build``: native head rows, the map, the k_g oracle op of ``kvt.maps.bridge._oracle_op``) for
each arm, forwards the prompt's question rows on it, and captures each global layer's post-q_norm post-RoPE queries
and the attention's full keys / values (the registered ``kvt_gemma4`` attention function, wrapped; the model's own
attention runs unchanged). Logits ``scaling * q.k`` (Gemma 4: scaling 1.0, so raw q.k) are computed outside the model
in float32, one KV head (8 query heads) and a bounded row block at a time, and compared with the same forward on the
receiver's own (native) prefill of the context:

- context positions [0, T): Pearson r of arm vs native logits, top-8 / top-32 overlap with native, logit RMS / std
- full causal softmax (context + question rows): entropy, mass on native's top-8 context positions (``mass8``; and
  ``mass8x`` on native's top-8 after the native head rows, i.e. without the sink), mass on the head rows, TV and
  KL(native || arm) of the attention distributions
- audit (RoPE-free cached k_g, context rows after the native head rows), per (token, head): total key norm ratio
  |k_arm| / |k_nat|, centered ratio |k_arm - mu| / |k_nat - mu| (mu = per-head native mean over the item's rows),
  centered cosine, value norm ratio and value cosine; p10 / p50 / p90 per layer and pooled; rel k_g error
  ||k_arm - k_nat||_F / ||k_nat||_F
- the global layers' k_norm weight stats (min |w|, share |w| < .05)

The native 31B capture of k_g (the oracle ops' input) is taken once per item and replayed for every oracle arm.

    CUDA_VISIBLE_DEVICES=2 python scripts/fixg_r3_attn.py --ids /root/kvt/fixg/screen20_docmath_ids.txt \\
        --every 3 --aoutg fb05ef1ec2790b7b --out /root/kvt/fixg/r3/stepA.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

PAIR = "gemma-4-e4b__gemma-4-31b"
MAP = "sup1k_tad_nu4_p128_tok"
EVAL = "docmath@on"
ARMS = [  # (label, native slots, op, tau); canon = the plain map
    ("canon", None, None, None),
    ("norm", ("k_g",), "norm", None),
    ("dir", ("k_g",), "dir", None),
    ("norm_c", ("k_g",), "norm_c", None),
    ("dir_c", ("k_g",), "dir_c", None),
    ("x1.1", ("k_g",), "scale", 1.1),
    ("x1.25", ("k_g",), "scale", 1.25),
    ("x1.5", ("k_g",), "scale", 1.5),
    ("natg", ("k_g",), None, None),
]
ROW_BLOCK = 1 << 28   # max (query rows x keys) floats per logits block


def q3(x: torch.Tensor) -> list[float]:
    x = x.float().flatten()
    if x.numel() > 8_000_000:
        x = x[torch.randperm(x.numel(), device=x.device)[:8_000_000]]
    return [round(float(v), 4) for v in torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], device=x.device))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--n", type=int, default=0, help="first n of the selected items (0 = all)")
    ap.add_argument("--aoutg", default="", help="run key of the R1 aoutg map (canon arm only); empty = skip")
    ap.add_argument("--arms", default="", help="comma subset of arm labels (default all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    import kvt.maps.bridge as bridge
    from kvt import paths
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MAP_DTYPES, MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench as get_bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.models.gemma4 import GEMMA_IMPL

    ctx = config_context((PAIR,), (MAP,))
    spec, pair = ctx.evals.evals[EVAL], ctx.pairs[PAIR]
    canon_key = "b8437603d47f1de5"
    sm0 = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, canon_key)))
    arm = ArmId(kind="mapped", label=f"map:{MAP}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=sm0.digest(), map_dtype=spec.map_dtype,
                map_run_key=canon_key)
    del sm0
    t0 = time.time()
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      devices=("cuda:0",))
    src, dec = loaded.source, loaded.decoder
    assert src is not None and dec is not None
    slot_maps = {"canon": loaded.slot_map}
    if a.aoutg:
        sm = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, a.aoutg)))
        assert tokfeat.map_kind(sm) == tokfeat.map_kind(loaded.slot_map)
        slot_maps["aoutg"] = sm.to(lambda m: src.layer_devices[m.inputs[0][0]], MAP_DTYPES[spec.map_dtype])
    full = sorted(dec.lay.full)
    fset = set(full)
    out = open(a.out, "a")

    def emit(rec: dict) -> None:
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec)[:400], flush=True)

    # global-layer k_norm weights (S1: the derived value divides by w)
    wstats = {}
    for i in full:
        w = dec._norms(i)[0].detach().float().abs()
        wstats[i] = {"min_abs_w": round(float(w.min()), 5), "share_lt_0.05": round(float((w < 0.05).float().mean()), 5),
                     "share_lt_0.1": round(float((w < 0.1).float().mean()), 5), "w_q10_50_90": q3(w),
                     "max_abs_w": round(float(w.max()), 4)}
    emit({"kind": "knorm_w", "loaded_s": round(time.time() - t0), "global_layers": full, "per_layer": wstats})

    # ---- capture: wrap the registered attention function
    orig_attn = ALL_ATTENTION_FUNCTIONS[GEMMA_IMPL]
    st: dict = {"mode": None, "nat": {}, "res": {}, "T": 0, "hd": 0}

    def wrapper(module, query, key, value, attention_mask, *args, **kw):
        li = getattr(module, "layer_idx", None)
        if st["mode"] is not None and li in fset:
            scaling = kw.get("scaling")
            scaling = float(module.scaling if scaling is None else scaling)
            if st["mode"] == "native":
                st["nat"][li] = (query[0].detach().clone(), key[0].detach().clone(), value[0].detach().clone(),
                                 scaling)
            else:
                st["res"][li] = layer_metrics(li, query[0].detach(), key[0].detach(), value[0].detach(), scaling)
        return orig_attn(module, query, key, value, attention_mask, *args, **kw)

    ALL_ATTENTION_FUNCTIONS.register(GEMMA_IMPL, wrapper)
    assert ALL_ATTENTION_FUNCTIONS[GEMMA_IMPL] is wrapper

    codec = dec.codec_g

    def layer_metrics(li: int, qa: torch.Tensor, ka: torch.Tensor, va: torch.Tensor, scaling: float) -> dict:
        qn, kn, vn, _ = st["nat"][li]
        T, hd = st["T"], st["hd"]
        hq, nq, d = qa.shape
        hkv, nk, _ = ka.shape
        assert kn.shape[1] == nk == T + nq, (kn.shape, nk, T, nq)
        g = hq // hkv
        acc = {k: 0.0 for k in ("r", "ov8", "ov32", "ent", "mass8", "rms", "std", "ent_nat", "mass8_nat",
                                "rms_nat", "std_nat", "ctx_mass", "ctx_mass_nat", "mass8x", "mass8x_nat",
                                "head_mass", "head_mass_nat", "tv", "kl")}
        cnt = 0
        rows_per = max(1, ROW_BLOCK // nk)
        for h in range(hkv):
            ka_h, kn_h = ka[h].float(), kn[h].float()
            qa_h = qa[h * g:(h + 1) * g].float().reshape(g * nq, d)
            qn_h = qn[h * g:(h + 1) * g].float().reshape(g * nq, d)
            qi_all = torch.arange(nq, device=qa.device).repeat(g)   # question row index per flattened row
            for r0 in range(0, g * nq, rows_per):
                r1 = min(g * nq, r0 + rows_per)
                la = (qa_h[r0:r1] @ ka_h.T) * scaling
                ln = (qn_h[r0:r1] @ kn_h.T) * scaling
                qi = qi_all[r0:r1]
                allowed = torch.arange(nk, device=qa.device)[None] <= (T + qi)[:, None]
                ca, cn = la[:, :T], ln[:, :T]
                ac, nc = ca - ca.mean(-1, keepdim=True), cn - cn.mean(-1, keepdim=True)
                r = (ac * nc).sum(-1) / ((ac.pow(2).sum(-1) * nc.pow(2).sum(-1)).sqrt() + 1e-12)
                ta, tn = ca.topk(32, dim=-1).indices, cn.topk(32, dim=-1).indices
                ov32 = (ta[:, :, None] == tn[:, None, :]).any(-1).float().mean(-1)
                ov8 = (ta[:, :8, None] == tn[:, None, :8]).any(-1).float().mean(-1)
                pa = torch.softmax(la.masked_fill(~allowed, float("-inf")), dim=-1)
                pn = torch.softmax(ln.masked_fill(~allowed, float("-inf")), dim=-1)
                ent = -(pa * torch.log(pa.clamp_min(1e-30))).sum(-1)
                ent_n = -(pn * torch.log(pn.clamp_min(1e-30))).sum(-1)
                m8 = pa.gather(1, tn[:, :8]).sum(-1)
                m8n = pn.gather(1, tn[:, :8]).sum(-1)
                cx = cn[:, hd:]                      # native top-8 among the context rows after the head (no sink)
                tx = cx.topk(min(8, cx.shape[1]), dim=-1).indices + hd
                acc["mass8x"] += float(pa.gather(1, tx).sum())
                acc["mass8x_nat"] += float(pn.gather(1, tx).sum())
                acc["head_mass"] += float(pa[:, :hd].sum())
                acc["head_mass_nat"] += float(pn[:, :hd].sum())
                acc["tv"] += float(0.5 * (pa - pn).abs().sum())
                acc["kl"] += float((pn * (torch.log(pn.clamp_min(1e-30)) - torch.log(pa.clamp_min(1e-30)))).sum())
                n_ = r1 - r0
                acc["r"] += float(r.sum())
                acc["ov8"] += float(ov8.sum())
                acc["ov32"] += float(ov32.sum())
                acc["ent"] += float(ent.sum())
                acc["ent_nat"] += float(ent_n.sum())
                acc["mass8"] += float(m8.sum())
                acc["mass8_nat"] += float(m8n.sum())
                acc["ctx_mass"] += float(pa[:, :T].sum())
                acc["ctx_mass_nat"] += float(pn[:, :T].sum())
                raw_a, raw_n = ca / scaling, cn / scaling
                acc["rms"] += float(raw_a.pow(2).mean(-1).sqrt().sum())
                acc["rms_nat"] += float(raw_n.pow(2).mean(-1).sqrt().sum())
                acc["std"] += float(raw_a.std(-1).sum())
                acc["std_nat"] += float(raw_n.std(-1).sum())
                cnt += n_
                del la, ln, pa, pn, ca, cn, ac, nc
        res = {k: v / cnt for k, v in acc.items()}
        # audit on RoPE-free keys of the context rows after the head rows, per (token, head)
        pos = torch.arange(hd, T, device=ka.device)
        kr = codec.strip(ka[:, hd:T].float(), pos)
        knr = codec.strip(kn[:, hd:T].float(), pos)
        mu = knr.mean(dim=1, keepdim=True)
        na, nn_ = kr.norm(dim=-1), knr.norm(dim=-1)
        ca_, cn_ = kr - mu, knr - mu
        nca, ncn = ca_.norm(dim=-1), cn_.norm(dim=-1)
        cos_c = (ca_ * cn_).sum(-1) / (nca * ncn + 1e-12)
        cos_t = (kr * knr).sum(-1) / (na * nn_ + 1e-12)
        vva, vvn = va[:, hd:T].float(), vn[:, hd:T].float()
        vna, vnn = vva.norm(dim=-1), vvn.norm(dim=-1)
        vcos = (vva * vvn).sum(-1) / (vna * vnn + 1e-12)
        ratio, cratio, vratio = na / (nn_ + 1e-12), nca / (ncn + 1e-12), vna / (vnn + 1e-12)
        res["rel_err"] = float((kr - knr).pow(2).sum().sqrt() / knr.pow(2).sum().sqrt())
        res["rel_err_c"] = float((ca_ - cn_).pow(2).sum().sqrt() / cn_.pow(2).sum().sqrt())
        res["mean_share"] = float(mu.pow(2).sum() * knr.shape[1] / knr.pow(2).sum())   # ||mu||^2 T / ||k||^2
        res["v_rel_err"] = float((vva - vvn).pow(2).sum().sqrt() / vvn.pow(2).sum().sqrt())
        for name, x in (("k_ratio", ratio), ("kc_ratio", cratio), ("kc_cos", cos_c), ("k_cos", cos_t),
                        ("v_ratio", vratio), ("v_cos", vcos)):
            res[name + "_q"] = q3(x)
            res[name + "_mean"] = float(x.mean())
        sel = torch.randperm(ratio.numel(), device=ratio.device)[:4096]
        res["_sample"] = {name: x.flatten()[sel].cpu() for name, x in
                          (("k_ratio", ratio), ("kc_ratio", cratio), ("kc_cos", cos_c), ("v_ratio", vratio),
                           ("v_cos", vcos))}
        return res

    # ---- native-k_g capture replayed per item
    orig_nr = bridge.native_ranges
    nr_cache: dict = {"key": None, "pieces": None}

    def cached_nr(receiver, ids, *, chunk, names):
        key = (tuple(ids.shape), int(ids.sum()), int(ids[0, -64:].sum()), int(chunk), tuple(names))
        if nr_cache["key"] != key:
            nr_cache["pieces"] = None
            torch.cuda.empty_cache()
            pieces = [{k: [None if x is None else x.clone() for x in per] for k, per in p.items()}
                      for p in orig_nr(receiver, ids, chunk=chunk, names=names)]
            nr_cache.update(key=key, pieces=pieces)
        for p in nr_cache["pieces"]:
            yield {k: list(per) for k, per in p.items()}

    bridge.native_ranges = cached_nr

    want = Path(a.ids).read_text().split()[::a.every]
    keep = set(want)
    bench = get_bench(spec.bench)
    items = [it for it in eval_items(spec, bench, "eval", rules=ctx.rules) if it.id in keep]
    if a.n:
        items = items[:a.n]
    arms = [x for x in ARMS if not a.arms or x[0] in a.arms.split(",")]
    variants = [(lab, "canon", nat, op, tau) for lab, nat, op, tau in arms]
    if "aoutg" in slot_maps:
        variants.append(("aoutg", "aoutg", None, None, None))
    emit({"kind": "plan", "items": [it.id for it in items], "n": len(items), "variants": [v[0] for v in variants]})
    dev = dec.input_device
    samples: dict[str, dict[str, list]] = {}

    for n_it, it in enumerate(items):
        t1 = time.time()
        p = build_prompt(spec, it, loaded.model, loaded.tok, qonly=False)
        ctx_ids, q = list(p.ids[:p.context_len]), list(p.ids[p.context_len:])
        head = head_ids(spec, loaded.model, loaded.tok, p.thinking)
        st["T"], st["hd"] = len(ctx_ids), len(head)
        qids = torch.tensor([q], dtype=torch.long, device=dev)
        qpos = torch.arange(len(ctx_ids), len(ctx_ids) + len(q), device=dev)[None]
        with torch.inference_mode():
            nat_cache = dec.prefill(torch.tensor([ctx_ids], dtype=torch.long, device=dev)).cache
            st["mode"], st["nat"] = "native", {}
            dec.forward(qids, nat_cache, position_ids=qpos)
            st["mode"] = None
            del nat_cache
            torch.cuda.empty_cache()
            assert sorted(st["nat"]) == full, sorted(st["nat"])
            for lab, mname, nat, op, tau in variants:
                t2 = time.time()
                pre = MappedPrefix(key="x", ids=tuple(ctx_ids), source=src, slot_map=slot_maps[mname],
                                   map_dtype=spec.map_dtype, head=tuple(head), native=nat, op=op, tau=tau)
                cache = pre.build(dec)
                st["mode"], st["res"] = "arm", {}
                dec.forward(qids, cache, position_ids=qpos)
                st["mode"] = None
                del cache
                torch.cuda.empty_cache()
                assert sorted(st["res"]) == full
                per = {}
                for li in full:
                    rr = st["res"][li]
                    smp = rr.pop("_sample")
                    for k, v in smp.items():
                        samples.setdefault(lab, {}).setdefault(f"{li}:{k}", []).append(v)
                    per[li] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rr.items()}
                emit({"kind": "item", "item": it.id, "idx": n_it, "T": len(ctx_ids), "Q": len(q), "head": len(head),
                      "arm": lab, "secs": round(time.time() - t2, 1), "per_layer": per})
        nr_cache.update(key=None, pieces=None)
        st["nat"] = {}
        torch.cuda.empty_cache()
        print(f"item {n_it + 1}/{len(items)} {it.id} T {len(ctx_ids)} done in {time.time() - t1:.0f}s", flush=True)

    # pooled audit distributions per arm (per layer and over all global layers)
    for lab, d in samples.items():
        pooled: dict[str, dict] = {}
        for key, vals in d.items():
            li, name = key.split(":")
            x = torch.cat(vals)
            pooled.setdefault(name, {})[li] = q3(x)
        allq = {}
        for name in ("k_ratio", "kc_ratio", "kc_cos", "v_ratio", "v_cos"):
            x = torch.cat([torch.cat(d[f"{li}:{name}"]) for li in full])
            allq[name] = q3(x)
        emit({"kind": "audit_pooled", "arm": lab, "all_layers_q10_50_90": allq, "per_layer_q10_50_90": pooled})
    emit({"kind": "done", "secs": round(time.time() - t0)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
