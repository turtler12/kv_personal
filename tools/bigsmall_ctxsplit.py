"""1017 big->small: held-out KL to the 8B split by how CONTEXT-DEPENDENT each supervised token is (coordinator request).

On the stage-2 held-out docs (prompt + chat tail + the 8B's 1k turn; store turns under KVT_POLICY_STORE), per
continuation token i:
  ctx_i  = KL(8B with the prompt || 8B on the continuation alone)    (how much the 8B's prediction uses the prompt)
  kl_i^a = KL(8B with the prompt || arm a's 1.7B)                    (arm a: native 1.7B, or a map's mapped cache)
Tokens are pooled over docs and split at the 80th percentile of ctx (top 20% = context-dependent). Reports, per arm:
the doc-mean KL (= the fit's held-out KL definition), the context-weighted KL (w_t = eps + (1-eps) ctx_t / mean_doc(ctx),
the FUSION-CW objective; the no-context pass keeps the '<|im_start|>user\n' header), the token-weighted KL on the
top-20% / the other 80%, KL(native 1.7B || arm) on the top-decile ctx tokens (fidelity), and paired per-doc SEs.

    python tools/bigsmall_ctxsplit.py --rc bigsmall.json --arm pilot:8B:<mapper> --arm SELF:1.7B:<mapper> \\
        --arm FUSE:'8B&1.7B':<mapper> [--n 100] [--out ctxsplit.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def per_token_kl(t_logits, s_logits):
    import torch

    tp = torch.log_softmax(t_logits.float(), -1)
    sp = torch.log_softmax(s_logits.float(), -1)
    return (tp.exp() * (tp - sp)).sum(-1)


def main(argv: list[str] | None = None) -> int:
    import torch
    from truncate_policy_store import fit_inputs

    from kvt.distill import DistillConfig, DocObjective, init_trainable, mixed_thinking_turns, prefix_cache
    from kvt.fusion import DualPrefillModel
    from kvt.mapper import load_mapper_artifact
    from kvt.registry import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True)
    ap.add_argument("--arm", action="append", default=[], help="NAME:PREFILL:MAPPER (PREFILL 8B | 1.7B | 8B&1.7B)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--top", type=float, default=0.2)
    ap.add_argument("--eps", type=float, default=0.1, help="CW-KL floor (= DistillConfig.cw_eps of FUSION-CW)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    big, small = load_model("8B", device=a.device), load_model("1.7B", device=a.device)
    dual = DualPrefillModel(big.model, small.model).eval()
    src_of = {"8B": big.model, "1.7B": small.model, "8B&1.7B": dual}
    fi = fit_inputs(a.rc, "8B", "8B", big.tokenizer)
    d = fi["d"]
    tails, pol = mixed_thinking_turns(None, "8B", big.tokenizer, fi["prompts"], fi["thinking"], d.continuation_len)
    docs = [p + t + c for p, t, c in zip(fi["prompts"], tails, pol)]
    conts = [len(t) + len(c) for t, c in zip(tails, pol)]
    he = list(range(fi["n_train"], len(docs)))[: a.n]
    cfg = DistillConfig(distill_rank=0, continuation_len=d.continuation_len)
    HEADER = big.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)  # kept in the no-context pass
    objs = {}
    for spec in a.arm:
        name, prefill, path = spec.split(":", 2)
        art = load_mapper_artifact(path, device="cpu")
        _p, coefs, lora, means = init_trainable(art, cfg, dev)
        objs[name] = DocObjective(src_of[prefill], small.model, art, cfg, coefs=coefs, lora=lora, means=means,
                                  teacher=None, plc=None, train_dev=dev, rt_dtype=torch.bfloat16)
    ctx, kl = [], {n: [] for n in ["1.7B native", *objs]}
    docmean = {n: [] for n in kl}
    cwmean = {n: [] for n in kl}   # context-weighted KL (eps .1, = DistillConfig.cw_eps), per doc then mean
    fid = {n: [] for n in objs}    # KL(native 1.7B || arm) per token (fidelity to the 1.7B's own reading)
    ws = []
    with torch.no_grad():
        for i in he:
            doc, c = docs[i], conts[i]
            split = len(doc) - c
            ids = torch.tensor([doc], device=dev)
            t = big.model(input_ids=ids, use_cache=False, logits_to_keep=c).logits[0]
            hdr = HEADER if doc[:len(HEADER)] == HEADER else []
            t0 = big.model(input_ids=torch.tensor([hdr + doc[split:]], device=dev), use_cache=False,
                           logits_to_keep=c).logits[0]
            dd = per_token_kl(t, t0).cpu()
            ctx.append(dd)
            w = a.eps + (1 - a.eps) * dd / dd.mean().clamp_min(1e-8)
            ws.append(w)
            s = small.model(input_ids=ids, use_cache=False, logits_to_keep=c).logits[0]
            v = per_token_kl(t, s).cpu()
            kl["1.7B native"].append(v)
            docmean["1.7B native"].append(float(v.mean()))
            cwmean["1.7B native"].append(float((w * v).sum() / w.sum()))
            pos = torch.arange(split, len(doc), device=dev)
            for name, obj in objs.items():
                src = obj._source_layers(doc[:split], None)
                mapped = obj.map_cache(src, torch.arange(split, device=dev))
                cache = prefix_cache([(k, v_) for k, v_ in mapped])
                out = small.model(input_ids=ids[:, split:], past_key_values=cache, cache_position=pos,
                                  position_ids=pos[None], use_cache=True)
                v = per_token_kl(t, out.logits[0]).cpu()
                kl[name].append(v)
                docmean[name].append(float(v.mean()))
                cwmean[name].append(float((w * v).sum() / w.sum()))
                fid[name].append(per_token_kl(s, out.logits[0]).cpu())
                del src, mapped, cache, out
    ctx_all = torch.cat(ctx)
    thr = float(torch.quantile(ctx_all.float(), 1 - a.top))
    top = ctx_all >= thr
    res = {"n_docs": len(he), "n_tokens": int(ctx_all.numel()), "top_frac": a.top, "ctx_threshold": thr,
           "ctx_mean_top": float(ctx_all[top].mean()), "ctx_mean_rest": float(ctx_all[~top].mean()), "arms": {}}
    dec = ctx_all >= float(torch.quantile(ctx_all.float(), 0.9))
    import math

    def se(xs: list[float]) -> float:
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1) / len(xs))

    for name, vs in kl.items():
        allv = torch.cat(vs)
        res["arms"][name] = {"doc_mean_kl": sum(docmean[name]) / len(docmean[name]), "doc_mean_kl_se": se(docmean[name]),
                             "cw_kl": sum(cwmean[name]) / len(cwmean[name]), "cw_kl_se": se(cwmean[name]),
                             "token_mean_kl": float(allv.mean()),
                             "kl_ctx_top": float(allv[top].mean()), "kl_ctx_rest": float(allv[~top].mean()),
                             "per_doc_kl": docmean[name], "per_doc_cw_kl": cwmean[name]}
        if name in fid:
            fa = torch.cat(fid[name])
            res["arms"][name]["kl_native_vs_arm_topdecile"] = float(fa[dec].mean())
            res["arms"][name]["kl_native_vs_arm_all"] = float(fa.mean())
        r = res["arms"][name]
        print(f"{name:14s} KL {r['doc_mean_kl']:.4f}±{r['doc_mean_kl_se']:.4f}  CW-KL {r['cw_kl']:.4f}±{r['cw_kl_se']:.4f}"
              f"  top{int(a.top * 100)}% ctx {r['kl_ctx_top']:.4f}  rest {r['kl_ctx_rest']:.4f}"
              + (f"  KL(native||arm) top-decile {r['kl_native_vs_arm_topdecile']:.4f} all {r['kl_native_vs_arm_all']:.4f}"
                 if name in fid else ""), flush=True)
    names = list(kl)
    for i, x in enumerate(names):  # paired per-doc differences (SE over the held-out docs)
        for y in names[i + 1:]:
            for key in ("per_doc_kl", "per_doc_cw_kl"):
                dlt = [p - q for p, q in zip(res["arms"][x][key], res["arms"][y][key])]
                print(f"  {x} - {y} {key[8:]}: {sum(dlt) / len(dlt):+.4f} ± {se(dlt):.4f} (paired SE)")
    print(f"ctx score KL(8B || 8B no prompt): threshold {thr:.3f}, mean top {res['ctx_mean_top']:.3f} rest "
          f"{res['ctx_mean_rest']:.3f} over {res['n_tokens']} tokens")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
