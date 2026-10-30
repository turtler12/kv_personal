"""fixq round 3, STEP A (no generation): norm vs direction decomposition of the canonical s2 map's attention-slot
error on gsminf@on screen items, at the native continuation queries of the 16 Qwen3.8-27B full-attention layers.

Per item: (a) the receiver's native prefill, then a ``--cont``-token continuation (prompt tail + receiver-native
answer) whose post-RoPE queries / keys / values are recorded at the attention layers; (b) the s2 map's RoPE-free k / v
rows and the native rows of the same pieces, from the eval's own streamed build (``MappedPrefix.build`` with
``native=("k", "v")``; a spy on ``bridge._put_native``); (c) arms built per piece exactly as the eval would
(``bridge.swap_rows``, the blend formula; head rows native; rounded to bf16), RoPE applied at 0..n-1; attention of the
NATIVE continuation queries over [arm context keys + native continuation keys] (causal, GQA), o = p @ V_arm;
(d) per arm / layer: logit Pearson, top-8 / top-32 overlap, entropy, native-top-8 mass, context mass, logit std ratio,
attention-output relative MSE (context metrics over the mapped rows [head, n)); (e) the norm audit, s2 vs native.

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_attn_decomp.py --map sup1k_s2_tok --ref REF.jsonl --shard 0/2 \
        --out /root/kvt/fixq/r3/decomp_shard0.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proxy_score as ps  # noqa: E402
from fixq_aout_probe import PAIR  # noqa: E402

SWAPS = ("norm", "dir", "norm_c", "dir_c")
TAUS = (1.1, 1.25, 1.5)
ARMS = ("s2", "e0.75", "e0.5", *(f"kv_{m}" for m in SWAPS), *(f"k_{m}" for m in SWAPS), *(f"tau{t:g}" for t in TAUS))


def arm_rows(arm: str, kx: torch.Tensor, kn: torch.Tensor, vx: torch.Tensor, vn: torch.Tensor,
             heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One piece's (k, v) rows of ``arm`` in float32 (``x`` mapped, ``n`` native; [1, m, heads * d])."""
    from kvt.maps.bridge import swap_rows

    kx, kn, vx, vn = kx.float(), kn.float(), vx.float(), vn.float()
    if arm == "s2":
        return kx, vx
    if arm.startswith("e"):
        e = float(arm[1:])
        return kn + e * (kx - kn), vn + e * (vx - vn)
    if arm.startswith("kv_"):
        m = arm[3:]
        return swap_rows(kx, kn, m, heads), swap_rows(vx, vn, m, heads)
    if arm.startswith("k_"):
        return swap_rows(kx, kn, arm[2:], heads), vx
    if arm.startswith("tau"):
        return float(arm[3:]) * kx, vx
    raise ValueError(arm)


def q(x: torch.Tensor, qs: tuple[float, ...] = (0.1, 0.5, 0.9)) -> list[float]:
    x = x.flatten().float()
    if x.numel() > 1_000_000:
        x = x[torch.randperm(x.numel(), device=x.device)[:1_000_000]]
    return [float(v) for v in torch.quantile(x, torch.tensor(qs, device=x.device))]


def audit(x: torch.Tensor, n: torch.Tensor, heads: int) -> dict:
    """Norm audit over rows [1, T, heads * d]: per KV head, the aggregate RMS ratio |x| / |n| (total and centered by the
    native per-head mean of these rows), mean cosine (total / centered), per-token quantiles, and the slot NRMSE."""
    b, t, w = x.shape
    xh, nh = x.float().reshape(t, heads, w // heads), n.float().reshape(t, heads, w // heads)
    mu = nh.mean(0, keepdim=True)
    out: dict = {"nrmse": float(((xh - nh) ** 2).sum().sqrt() / (nh ** 2).sum().sqrt()),
                 "nrmse_c": float(((xh - nh) ** 2).sum().sqrt() / ((nh - mu) ** 2).sum().sqrt()), "heads": []}
    for h in range(heads):
        a, c = xh[:, h], nh[:, h]
        ac, cc = a - mu[0, h], c - mu[0, h]
        na, nc, nac, ncc = a.norm(dim=-1), c.norm(dim=-1), ac.norm(dim=-1), cc.norm(dim=-1)
        cos = (a * c).sum(-1) / (na * nc).clamp_min(1e-6)
        cosc = (ac * cc).sum(-1) / (nac * ncc).clamp_min(1e-6)
        out["heads"].append({
            "rms": float((na ** 2).sum().sqrt() / (nc ** 2).sum().sqrt()),
            "rms_c": float((nac ** 2).sum().sqrt() / (ncc ** 2).sum().sqrt()),
            "cos": float(cos.mean()), "cos_c": float(cosc.mean()),
            "mu_share": float(mu[0, h].norm() ** 2 / (nc ** 2).mean()),   # |mu|^2 / E|k|^2 (native)
            "ratio_q": q(na / nc.clamp_min(1e-6)), "ratio_c_q": q(nac / ncc.clamp_min(1e-6)),
            "cos_q": q(cos), "cos_c_q": q(cosc)})
    return out


def attn(qr: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor,
         scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits [G, R, C, n + C] and output [G, R, C, d] of queries ``qr`` [G, R, C, d] (GQA: G kv heads x R) over
    context keys / values ``kc`` / ``vc`` [G, n, d] and continuation ``kt`` / ``vt`` [G, C, d], causal on the
    continuation."""
    k = torch.cat([kc, kt], 1)
    v = torch.cat([vc, vt], 1)
    lg = torch.einsum("grcd,gkd->grck", qr, k) * scale
    c, n = qr.shape[2], kc.shape[1]
    mask = torch.ones(c, c, dtype=torch.bool, device=qr.device).triu(1)
    lg[..., n:].masked_fill_(mask, float("-inf"))
    p = lg.softmax(-1)
    return lg, torch.einsum("grck,gkd->grcd", p, v)


def metrics(lg: torch.Tensor, o: torch.Tensor, nat: dict, h0: int, n: int) -> dict:
    p = lg.softmax(-1)
    ctx = lg[..., h0:n]
    lc = ctx - ctx.mean(-1, keepdim=True)
    pear = (lc * nat["lc"]).sum(-1) / (lc.norm(dim=-1) * nat["lc"].norm(dim=-1)).clamp_min(1e-9)
    out = {"pearson": float(pear.mean()), "std_ratio": float((ctx.std(-1) / nat["std"]).mean()),
           "entropy": float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean()),
           "ctx_mass": float(p[..., h0:n].sum(-1).mean()),
           "mass8": float(p[..., h0:n].gather(-1, nat["top8"]).sum(-1).mean()),
           "aout_rel_mse": float(((o - nat["o"]) ** 2).sum() / (nat["o"] ** 2).sum())}
    for k in (8, 32):
        idx = ctx.topk(k, -1).indices
        out[f"top{k}"] = float(nat[f"m{k}"].gather(-1, idx).float().sum(-1).mean() / k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="sup1k_s2_tok")
    ap.add_argument("--ref", required=True, help="receiver-native gsminf@on rows (continuation top-up)")
    ap.add_argument("--shard", default="0/1", help="i/n: items at context rank r with r %% n == i")
    ap.add_argument("--pos", default="", help="explicit context ranks (overrides --shard)")
    ap.add_argument("--cont", type=int, default=128)
    ap.add_argument("--native-chunk", type=int, default=4096,
                    help="native prefill chunk; 4096 = the oracle's capture pieces (a long chunk whose length mod 8192 "
                         "is in ~(4096, 5500] gives different tail keys)")
    ap.add_argument("--out", required=True, help="JSONL, one row per item (appended; done items skipped)")
    a = ap.parse_args()

    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.arms import MappedPrefix
    from kvt.evals.base import ArmId
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.evals.run import load_arm
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps import bridge
    from kvt.pipeline.steps import pair_items_of

    pieces: list[dict] = []
    orig = bridge._put_native

    def spy(mapped, native, blend=None, swap=None, heads=None):  # noqa: ANN001, ANN202
        pieces.append({k: {i: (x.clone(), native[k][i][:, -int(x.shape[1]):].to(x.device).clone())
                           for i, x in enumerate(mapped[k]) if x is not None} for k in native if k in mapped})
        orig(mapped, native, blend, swap, heads)

    bridge._put_native = spy

    import transformers.models.qwen3_5.modeling_qwen3_5 as hfq
    cur: list[int] = [-1]
    on = [False]   # record only the continuation forward
    grab: dict[int, dict] = {}
    rope_orig = hfq.apply_rotary_pos_emb

    def rope_spy(qq, kk, cos, sin, *args, **kw):  # noqa: ANN001, ANN202
        qo, ko = rope_orig(qq, kk, cos, sin, *args, **kw)
        if on[0] and cur[0] >= 0:
            grab.setdefault(cur[0], {}).update(q=qo.detach().float(), k=ko.detach().float())
        return qo, ko

    hfq.apply_rotary_pos_emb = rope_spy

    ctx = config_context((PAIR,), (a.map,))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    ref = map_ref(pair, fit_inputs(ctx, PAIR, a.map).run_key)
    assert ref is not None, f"{a.map} not fitted"
    arm = ArmId(kind="mapped", label=f"map:{a.map}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest=ref[1], map_dtype=spec.map_dtype, map_run_key=ref[0])
    keep = set(pair_items_of(ctx, spec, PAIR, 20)[0])
    items = [it for it in eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules) if it.id in keep]
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      tokens=140_000)
    rec, tok = loaded.decoder, loaded.tok
    layers = tuple(rec.attn_layers)
    mods = rec._layers()
    hooks = []
    for i in layers:
        att = mods[i].self_attn

        def pre(_m, _args, _kw=None, i=i):  # noqa: ANN001, ANN202
            cur[0] = i

        def post(_m, _args, _out, i=i):  # noqa: ANN001, ANN202
            cur[0] = -1

        def vhook(_m, _args, out, i=i):  # noqa: ANN001, ANN202
            if on[0] and cur[0] == i:
                grab.setdefault(i, {})["v"] = out.detach().float()

        hooks += [att.register_forward_pre_hook(pre), att.register_forward_hook(post),
                  att.v_proj.register_forward_hook(vhook)]
    nkv, hd = rec.n_kv, rec.head_dim
    cfg = rec.model.config
    nq = int(getattr(cfg, "text_config", cfg).num_attention_heads)
    rep, scale = nq // nkv, hd ** -0.5
    answers = {json.loads(x)["id"]: json.loads(x).get("text") or "" for x in Path(a.ref).read_text().splitlines()[1:]}
    prompts = {it.id: build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False) for it in items}
    by = sorted(prompts, key=lambda i: prompts[i].context_len)
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    h0 = len(head)
    si, sn = (int(x) for x in a.shard.split("/"))
    ranks = [int(x) for x in a.pos.split(",")] if a.pos else [r for r in range(len(by)) if r % sn == si]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    print(f"{len(ranks)} items, head {h0}, layers {layers}, q heads {nq} kv {nkv} d {hd}", flush=True)
    for r in ranks:
        iid = by[r]
        if iid in done:
            continue
        p = prompts[iid]
        ids = tuple(p.ids[:p.context_len])
        n = len(ids)
        cont = list(p.ids[p.context_len:])[:a.cont]
        cont += tok(answers.get(iid, ""), add_special_tokens=False)["input_ids"][:a.cont - len(cont)]
        c = len(cont)
        t0 = time.time()
        row: dict = {"id": iid, "rank": r, "ctx": n, "cont": c, "head": h0, "layers": {}, "audit": {}}
        with torch.inference_mode():
            cache = rec.prefill(ps._ids(ids, rec.input_device), chunk=a.native_chunk).cache
            kpost = {i: cache.layers[i].keys[0, :, :n].float().clone() for i in layers}   # [G, n, d] native rotated
            grab.clear()
            on[0] = True
            ps.cont_logits(rec, cache, n, cont)
            on[0] = False
            del cache
            assert sorted(grab) == sorted(layers) and all(len(g) == 3 for g in grab.values()), sorted(grab)
            assert grab[layers[0]]["q"].shape[2] == c, grab[layers[0]]["q"].shape
            cq = {i: (grab[i]["q"][0], grab[i]["k"][0], grab[i]["v"][0].reshape(c, nkv, hd).transpose(0, 1))
                  for i in layers}   # q [H, C, d], k [G, C, d], v [G, C, d]
            grab.clear()
            torch.cuda.empty_cache()
            t1 = time.time()
            pieces.clear()
            mp = MappedPrefix(key=f"{iid}|r3", ids=ids, source=loaded.source, slot_map=loaded.slot_map,
                              map_dtype=arm.map_dtype, head=head, native=("k", "v"))
            mp.build(rec, 8192)
            torch.cuda.empty_cache()
            t2 = time.time()
            pos = torch.arange(n, device=rec.input_device)[None]
            rope_err = 0.0
            for i in layers:
                dev = kpost[i].device
                kx = torch.cat([pc["k"][i][0] for pc in pieces], 1).to(dev)
                kn = torch.cat([pc["k"][i][1] for pc in pieces], 1).to(dev)
                vx = torch.cat([pc["v"][i][0] for pc in pieces], 1).to(dev)
                vn = torch.cat([pc["v"][i][1] for pc in pieces], 1).to(dev)
                assert kx.shape[1] == n, (kx.shape, n)
                row["audit"][i] = {"k": audit(kx[:, h0:], kn[:, h0:], nkv), "v": audit(vx[:, h0:], vn[:, h0:], nkv)}
                qh, kt, vt = cq[i]
                qr = qh.reshape(nkv, rep, c, hd).to(dev)
                rot = lambda x: rec.codec.apply(x.reshape(n, nkv, hd).transpose(0, 1), pos.to(dev))  # noqa: E731
                knat = rot(kn[0].float())
                rope_err = max(rope_err, float((knat - kpost[i]).abs().max() / kpost[i].abs().max()))
                lg, o = attn(qr, kpost[i], vn[0].float().reshape(n, nkv, hd).transpose(0, 1), kt.to(dev), vt.to(dev),
                             scale)
                ctxl = lg[..., h0:n]
                lc = ctxl - ctxl.mean(-1, keepdim=True)
                top8 = ctxl.topk(8, -1).indices
                nat = {"lc": lc, "std": ctxl.std(-1), "o": o, "top8": top8}
                for k in (8, 32):
                    m = torch.zeros_like(ctxl, dtype=torch.bool)
                    m.scatter_(-1, ctxl.topk(k, -1).indices, True)
                    nat[f"m{k}"] = m
                pn = lg.softmax(-1)
                per = {"native": {"entropy": float(-(pn * pn.clamp_min(1e-30).log()).sum(-1).mean()),
                                  "ctx_mass": float(pn[..., h0:n].sum(-1).mean()),
                                  "mass8": float(pn[..., h0:n].gather(-1, top8).sum(-1).mean())}}
                del lg, pn, ctxl
                for name in ARMS:
                    ks, vs = [], []
                    start = 0
                    for pc in pieces:
                        kxp, knp = pc["k"][i]
                        vxp, vnp = pc["v"][i]
                        kk, vv = arm_rows(name, kxp.to(dev), knp.to(dev), vxp.to(dev), vnp.to(dev), nkv)
                        m = kk.shape[1]
                        if start < h0:   # native head rows (``_put_head`` runs after the splice)
                            hh = min(h0 - start, m)
                            kk[:, :hh], vv[:, :hh] = knp[:, :hh].float(), vnp[:, :hh].float()
                        ks.append(kk.to(torch.bfloat16))
                        vs.append(vv.to(torch.bfloat16))
                        start += m
                    ka = rot(torch.cat(ks, 1)[0].float())
                    va = torch.cat(vs, 1)[0].float().reshape(n, nkv, hd).transpose(0, 1)
                    lg, o = attn(qr, ka, va, kt.to(dev), vt.to(dev), scale)
                    per[name] = metrics(lg, o, nat, h0, n)
                    del lg, o, ka, va, ks, vs
                row["layers"][i] = per
                del kx, kn, vx, vn, nat
                torch.cuda.empty_cache()
            row["rope_rel_err"] = rope_err
        pieces.clear()
        row["secs"] = {"native": t1 - t0, "build": t2 - t1, "arms": time.time() - t2}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        mid = [i for i in layers if 31 <= i <= 55]
        s = {k: sum(row["layers"][i][k]["top32"] for i in mid) / len(mid) for k in ("s2", "e0.5", "kv_norm_c",
                                                                                   "kv_dir_c", "tau1.25")}
        au = sum(h["rms_c"] for i in layers for h in row["audit"][i]["k"]["heads"]) / (4 * len(layers))
        print(f"{iid} rank {r} ctx {n} ({time.time() - t0:.0f}s: native {t1 - t0:.0f} build {t2 - t1:.0f}) "
              f"rope_err {rope_err:.2e} K rms_c {au:.3f} top32@31-55 " + " ".join(f"{k} {v:.3f}" for k, v in s.items()),
              flush=True)
    for h in hooks:
        h.remove()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
