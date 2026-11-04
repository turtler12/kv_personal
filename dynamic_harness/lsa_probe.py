"""Does an LSA-style sparse-prefilled SOURCE cache still map through the kvt mapper?

Implements the sparse READ of Latent Sparse Attention (arXiv 2610.42147) inside
the source model's prefill via the transformers attention-interface registry:
each query attends to  sink  +  local window  +  top-k long-range keys ,
with selection by the TRUE post-RoPE attention score (the oracle indexer that
LSA's bucketed latent search approximates; if even this breaks the mapper,
bucketed LSA surely does; if it holds, LSA proper is worth distilling).

Arms on identical letter-scored QuALITY questions from a 5M-token haystack
(window selected by the dynamic harness, 16k budget):

  mapped_dense   selected window -> DENSE 3B prefill -> mapper -> 72B   (yesterday's arm)
  mapped_sparse  selected window -> SPARSE 3B prefill -> mapper -> 72B  (the probe)
  native_b       72B prefills the window itself (control)

Also records the K/V deviation (relative Frobenius) between the dense and
sparse source caches, per layer summary.

  python -m dynamic_harness.lsa_probe --mapper <path> --questions 25 \
      --sink 128 --window 1024 --topk 2048 --out out.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from kvt import arm as arm_mod
from kvt.mapper import load_mapper_artifact
from kvt.modeling import QwenRotaryAdapter
from kvt.registry import load_model

from .chunking import chunk_documents, est_tokens
from .experiment import build_haystack
from .harness import select_doc_level
from . import lsa_flat

LETTERS = "ABCD"

# ---- LSA-style sparse attention (prefill read restricted to sink+window+topk) ----

_SPARSE = {"enabled": False, "sink": 128, "window": 1024, "topk": 2048, "qblock": 1024}


def _repeat_kv(x: torch.Tensor, n: int) -> torch.Tensor:
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def sparse_prefill_attention(module, query, key, value, attention_mask, scaling=None,
                             dropout=0.0, **kwargs):
    """transformers attention-interface fn: causal attention over sink U window U top-k keys.

    query [B,Hq,Tq,D], key/value [B,Hkv,Tk,D] (post-RoPE). Only used for the
    source prefill (Tq == Tk, batch 1)."""
    cfg = _SPARSE
    b, hq, tq, d = query.shape
    hkv = key.shape[1]
    key_r = _repeat_kv(key, hq // hkv)
    val_r = _repeat_kv(value, hq // hkv)
    tk = key_r.shape[2]
    scale = scaling if scaling is not None else d ** -0.5

    if not cfg["enabled"] or tq == 1 or tk <= cfg["sink"] + cfg["window"] + cfg["topk"]:
        # dense fallback (decode steps, short prompts)
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key_r, val_r, is_causal=tq > 1, scale=scale)
        return out.transpose(1, 2).contiguous(), None

    sink, window, topk = cfg["sink"], cfg["window"], cfg["topk"]
    outs = []
    key_pos = torch.arange(tk, device=query.device)
    for qs in range(0, tq, cfg["qblock"]):
        qe = min(qs + cfg["qblock"], tq)
        qb = query[:, :, qs:qe]  # [B,H,tb,D]
        scores = torch.matmul(qb, key_r.transpose(-1, -2)).float() * scale  # [B,H,tb,Tk]
        qpos = torch.arange(qs, qe, device=query.device)
        causal = key_pos[None, :] <= qpos[:, None]  # [tb,Tk]
        local = (qpos[:, None] - key_pos[None, :]) < window
        is_sink = key_pos[None, :] < sink
        base = (local | is_sink) & causal  # always-kept
        # top-k among the remaining causal long-range keys, by true score
        cand = scores.masked_fill(~(causal & ~base)[None, None], float("-inf"))
        k_eff = min(topk, tk)
        vals, idx = cand.topk(k_eff, dim=-1)  # [B,H,tb,k]
        topk_mask = torch.zeros_like(scores, dtype=torch.bool)
        topk_mask.scatter_(-1, idx, vals > float("-inf"))  # only real candidates
        keep = base[None, None] | topk_mask  # never unset sink/window/self
        scores = scores.masked_fill(~keep, float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(qb.dtype)
        outs.append(torch.matmul(attn, val_r))
    out = torch.cat(outs, dim=2)
    return out.transpose(1, 2).contiguous(), None


def register_sparse(model) -> str:
    """Register the sparse fn and point the model's attention implementation at it."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["lsa_probe"] = sparse_prefill_attention
    model.config._attn_implementation = "lsa_probe"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "lsa_probe"
    return "lsa_probe"


def cache_deviation(dense: tuple, sparse: tuple) -> dict:
    """Relative Frobenius deviation of sparse vs dense source caches."""
    kd, vd = [], []
    for (dk, dv), (sk, sv) in zip(dense, sparse):
        kd.append(((sk.float() - dk.float()).norm() / (dk.float().norm() + 1e-9)).item())
        vd.append(((sv.float() - dv.float()).norm() / (dv.float().norm() + 1e-9)).item())
    return {"key_rel_frob_mean": sum(kd) / len(kd), "key_rel_frob_max": max(kd),
            "value_rel_frob_mean": sum(vd) / len(vd), "value_rel_frob_max": max(vd),
            "key_rel_frob_by_layer": kd}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", default="q25-3B")
    ap.add_argument("--decode", default="q25-72B")
    ap.add_argument("--mapper", required=True)
    ap.add_argument("--haystack-tokens", type=int, default=2_000_000)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--questions", type=int, default=25)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--native-window", type=int, default=128)
    ap.add_argument("--native-sink", type=int, default=1)
    ap.add_argument("--indexer", choices=["oracle", "flat"], default="oracle",
                    help="oracle = true-score topk; flat = real PCA+kmeans bucketed LSA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-device", default="cuda:0")
    ap.add_argument("--target-device", default="cuda:1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    _SPARSE.update(sink=args.sink, window=args.window, topk=args.topk)

    print("loading models ...", flush=True)
    a = load_model(args.prefill, device=args.source_device)
    b = load_model(args.decode, device=args.target_device)
    A, B, tok = a.model.eval(), b.model.eval(), b.tokenizer
    tid = args.target_device.split(",")[0]
    artifact = load_mapper_artifact(args.mapper, device=tid)
    srope, trope = QwenRotaryAdapter(A), QwenRotaryAdapter(B)
    if args.indexer == "flat":
        lsa_flat.register(A)
        sparse_cfg = lsa_flat.CFG
    else:
        register_sparse(A)
        sparse_cfg = _SPARSE
    letter_ids = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in LETTERS]

    docs, questions = build_haystack(args.haystack_tokens, seed=args.seed)
    chunks = chunk_documents(docs, target_tokens=400)
    print(f"haystack ~{sum(est_tokens(t) for _, t in docs):,} est tokens, {len(chunks)} chunks", flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(questions)
    questions = questions[: args.questions]

    def pick(logits) -> str:
        return LETTERS[max(range(4), key=lambda i: logits[0, letter_ids[i]].item())]

    def bridge(cache):
        return arm_mod.bridge_cache(A, B, artifact, cache, bridge="mapped",
                                    source_rope=srope, target_rope=trope)

    def finish(mapped, ids_b_ctx, split, tail_ids):
        cache = mapped
        if args.native_sink > 0:
            native = arm_mod.native_prefix_cache(B, ids_b_ctx[:, : args.native_sink])
            if hasattr(arm_mod, "splice_native_sink"):
                cache = arm_mod.splice_native_sink(native, cache, args.native_sink)
            else:
                s = args.native_sink
                cache = tuple(
                    (torch.cat([nk.to(bk.device, bk.dtype), bk[:, :, s:]], dim=2),
                     torch.cat([nv.to(bv.device, bv.dtype), bv[:, :, s:]], dim=2))
                    for (nk, nv), (bk, bv) in zip(native, cache))
        if split < ids_b_ctx.shape[1]:
            cache = arm_mod.run_on_prefix(B, ids_b_ctx[:, split:], cache).cache
        return arm_mod.run_on_prefix(B, tail_ids.to(tid), cache)

    rows = []
    correct = {k: 0 for k in ("mapped_dense", "mapped_sparse", "native_b", "none_b")}
    devs = []
    for n, q in enumerate(questions, 1):
        gold = LETTERS[q["gold_label"] - 1]
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
        tail_text = (f"Question: {q['question']}\n{opts}\n\n"
                     "Answer with the single letter of the best option.\nAnswer:")
        query = q["question"] + " " + " ".join(q["options"])
        sel = select_doc_level(chunks, query, args.budget, selector="bm25")
        window_text = sel.assemble()

        ctx_ids = tok(f"Document:\n{window_text}\n\n", return_tensors="pt",
                      add_special_tokens=False).input_ids
        tail_ids = tok(tail_text, return_tensors="pt", add_special_tokens=False).input_ids
        replay = min(args.native_window, int(ctx_ids.shape[1]) - 1)
        split = int(ctx_ids.shape[1]) - replay
        ids_a = ctx_ids[:, :split].to(args.source_device)
        ids_b_ctx = ctx_ids.to(tid)
        row = {"question": q["question"], "gold": gold, "window_tokens": int(ctx_ids.shape[1])}

        with torch.inference_mode():
            # dense source prefill
            sparse_cfg["enabled"] = False
            t0 = time.perf_counter()
            dense_cache = arm_mod.native_prefix_cache(A, ids_a)
            torch.cuda.synchronize()
            row["t_dense_prefill"] = time.perf_counter() - t0
            # sparse source prefill (LSA-style read)
            sparse_cfg["enabled"] = True
            t0 = time.perf_counter()
            sparse_cache = arm_mod.native_prefix_cache(A, ids_a)
            torch.cuda.synchronize()
            row["t_sparse_prefill"] = time.perf_counter() - t0
            sparse_cfg["enabled"] = False

            row["cache_deviation"] = cache_deviation(dense_cache, sparse_cache)
            devs.append(row["cache_deviation"]["key_rel_frob_mean"])

            out = finish(bridge(dense_cache), ids_b_ctx, split, tail_ids)
            row["mapped_dense"] = pick(out.logits)
            del out, dense_cache
            out = finish(bridge(sparse_cache), ids_b_ctx, split, tail_ids)
            row["mapped_sparse"] = pick(out.logits)
            del out, sparse_cache

            full_ids = torch.cat([ctx_ids, tail_ids], dim=1).to(tid)
            row["native_b"] = pick(arm_mod.run_native(B, full_ids).logits)
            row["none_b"] = pick(arm_mod.run_native(B, tail_ids.to(tid)).logits)
        torch.cuda.empty_cache()

        for k in correct:
            correct[k] += row[k] == gold
        rows.append(row)
        print(f"[{n}/{len(questions)}] gold={gold} "
              + " ".join(f"{k}={row[k]}{'+' if row[k] == gold else '-'}" for k in correct)
              + f" kdev={row['cache_deviation']['key_rel_frob_mean']:.4f}"
              + f" tA_dense={row['t_dense_prefill']:.2f}s tA_sparse={row['t_sparse_prefill']:.2f}s",
              flush=True)

    nq = len(rows)
    summary = {
        "accuracy": {k: c / nq for k, c in correct.items()},
        "mean_key_rel_frob": sum(devs) / len(devs),
        "indexer": args.indexer,
        "sparse": ({k: _SPARSE[k] for k in ("sink", "window", "topk")} if args.indexer == "oracle"
                   else {k: lsa_flat.CFG[k] for k in ("sink", "window", "top_p", "bucket_size", "latent_dim")}),
        "n": nq, "budget": args.budget,
        "prefill": args.prefill, "decode": args.decode, "mapper": args.mapper,
    }
    print("\n", json.dumps(summary["accuracy"], indent=1))
    print("mean key deviation:", round(summary["mean_key_rel_frob"], 4))
    if args.out:
        Path(args.out).write_text(json.dumps({**summary, "rows": rows}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
