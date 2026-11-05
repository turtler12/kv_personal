"""GLM LSA probe: does an LSA-flat sparse prefill perturb a GLM MLA cache enough to break reuse?

Intended pair: GLM-4.7-Flash -> GLM-5.3 through the lily kvt-slotmap-v1 map. GLM-5.3
(753 GB FP8, 8x H200 per lily's pair config) does not fit this lane's 4x H100, so this
runs the sanctioned fallback: GLM-4.7-Flash as a SELF-pair (source == receiver, direct
cache reuse, the mapper replaced by identity), which isolates exactly the quantity the
full pair needs from this lane: the sparse-vs-dense perturbation of the MLA latent
cache and whether answers survive it.

Arms on letter-scored QuALITY questions (16k windows from a >=1M-token haystack):
  mapped_dense   window -> DENSE GLM-4.7-Flash prefill -> cache reuse -> answer
  mapped_sparse  window -> LSA-flat SPARSE prefill -> cache reuse -> answer
  native_b       full fresh forward over window+question (control; == mapped_dense by construction)
  none_b         question only (floor)

Also: per-layer relative Frobenius deviation of the sparse vs dense MLA cache
(kv latent + rope-k slots) and dense/sparse prefill wall time.

  python -m dynamic_harness.lsa_probe_glm --questions 15 --out out.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .chunking import chunk_documents, est_tokens
from .experiment import build_haystack
from .harness import select_doc_level
from . import lsa_flat_glm

LETTERS = "ABCD"


def layer_tensors(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """DynamicCache -> [(kv_latent, k_rot)] per layer, regardless of tf minor version."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return [(k, v) for k, v in zip(cache.key_cache, cache.value_cache)]


def cache_deviation(dense, sparse) -> dict:
    kd, vd = [], []
    for (dk, dv), (sk, sv) in zip(layer_tensors(dense), layer_tensors(sparse)):
        kd.append(((sk.float() - dk.float()).norm() / (dk.float().norm() + 1e-9)).item())
        vd.append(((sv.float() - dv.float()).norm() / (dv.float().norm() + 1e-9)).item())
    return {"latent_rel_frob_mean": sum(kd) / len(kd), "latent_rel_frob_max": max(kd),
            "ropek_rel_frob_mean": sum(vd) / len(vd), "ropek_rel_frob_max": max(vd),
            "latent_rel_frob_by_layer": kd}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="zai-org/GLM-4.7-Flash")
    ap.add_argument("--revision", default="7dd20894a642a0aa287e9827cb1a1f7f91386b67")
    ap.add_argument("--haystack-tokens", type=int, default=1_200_000)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--questions", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maps", default=None,
                    help="distilled indexer safetensors (glm_distill_indexer); default PCA")
    ap.add_argument("--top-p", type=int, default=None, help="override buckets per query")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("loading model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16,
        device_map="auto", attn_implementation="sdpa").eval()
    lsa_flat_glm.register(model)
    if args.maps:
        lsa_flat_glm.load_maps(args.maps)
    if args.top_p:
        lsa_flat_glm.CFG["top_p"] = args.top_p
    cfg = lsa_flat_glm.CFG
    cfg["enabled"] = False
    letter_ids = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in LETTERS]
    dev0 = next(model.parameters()).device

    docs, questions = build_haystack(args.haystack_tokens, seed=args.seed)
    chunks = chunk_documents(docs, target_tokens=400)
    print(f"haystack ~{sum(est_tokens(t) for _, t in docs):,} est tokens, {len(chunks)} chunks", flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(questions)
    questions = questions[: args.questions]

    def pick(logits) -> str:
        return LETTERS[max(range(4), key=lambda i: logits[0, -1, letter_ids[i]].item())]

    def prefill(ids):
        from transformers import DynamicCache
        cache = DynamicCache()
        model(ids.to(dev0), past_key_values=cache, use_cache=True)
        return cache

    def answer_from(cache, n_ctx, tail_ids):
        out = model(tail_ids.to(dev0), past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(n_ctx, n_ctx + tail_ids.shape[1], device=dev0))
        return pick(out.logits)

    rows = []
    correct = {k: 0 for k in ("mapped_dense", "mapped_sparse", "native_b", "none_b")}
    devs, agree = [], 0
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
        n_ctx = int(ctx_ids.shape[1])
        row = {"question": q["question"], "gold": gold, "window_tokens": n_ctx}

        with torch.inference_mode():
            cfg["enabled"] = False
            t0 = time.perf_counter()
            dense_cache = prefill(ctx_ids)
            torch.cuda.synchronize()
            row["t_dense_prefill"] = time.perf_counter() - t0

            cfg["enabled"] = True
            t0 = time.perf_counter()
            sparse_cache = prefill(ctx_ids)
            torch.cuda.synchronize()
            row["t_sparse_prefill"] = time.perf_counter() - t0
            cfg["enabled"] = False

            row["cache_deviation"] = cache_deviation(dense_cache, sparse_cache)
            devs.append(row["cache_deviation"]["latent_rel_frob_mean"])

            row["mapped_dense"] = answer_from(dense_cache, n_ctx, tail_ids)
            del dense_cache
            row["mapped_sparse"] = answer_from(sparse_cache, n_ctx, tail_ids)
            del sparse_cache

            full_ids = torch.cat([ctx_ids, tail_ids], dim=1)
            out = model(full_ids.to(dev0))
            row["native_b"] = pick(out.logits)
            del out
            out = model(tail_ids.to(dev0))
            row["none_b"] = pick(out.logits)
            del out
        torch.cuda.empty_cache()

        agree += row["mapped_dense"] == row["mapped_sparse"]
        for k in correct:
            correct[k] += row[k] == gold
        rows.append(row)
        print(f"[{n}/{len(questions)}] gold={gold} "
              + " ".join(f"{k}={row[k]}{'+' if row[k] == gold else '-'}" for k in correct)
              + f" ldev={row['cache_deviation']['latent_rel_frob_mean']:.4f}"
              + f" tA_dense={row['t_dense_prefill']:.2f}s tA_sparse={row['t_sparse_prefill']:.2f}s",
              flush=True)

    nq = len(rows)
    summary = {
        "accuracy": {k: c / nq for k, c in correct.items()},
        "sparse_dense_agreement": agree / nq,
        "mean_latent_rel_frob": sum(devs) / len(devs),
        "sparse": {k: cfg[k] for k in ("sink", "window", "top_p", "bucket_size", "latent_dim")},
        "indexer": "distilled" if args.maps else "pca",
        "maps": args.maps,
        "n": nq, "budget": args.budget, "haystack_tokens": args.haystack_tokens,
        "model": args.model, "pair": "glm4.7-flash self-pair (GLM-5.3 does not fit 4x H100)",
    }
    print("\n", json.dumps(summary["accuracy"], indent=1))
    print("agreement:", summary["sparse_dense_agreement"],
          "mean latent deviation:", round(summary["mean_latent_rel_frob"], 4))
    if args.out:
        Path(args.out).write_text(json.dumps({**summary, "rows": rows}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
