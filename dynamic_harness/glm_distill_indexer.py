"""Distill the LSA indexer for GLM-4.7-Flash (MLA source).

The training-free PCA indexer measured 30% latent deviation and 9/15 answer
agreement on the GLM self-pair (vs 6-7% / 24 of 25 on GQA pairs): the MLA cache is
already a learned compression, so PCA directions rank keys poorly. This script
runs the paper's fix at small scale - distill ONLY the indexer:

  phase=capture  dense prefills over held-out 16k windows; per layer, store
                 head-pooled keys [Tk,D], sampled head-pooled queries [S,D],
                 and the TRUE head-summed attention logits [S,Tk] (the oracle
                 the keep-set should reproduce).
  phase=train    per layer, train Wq, Wk in R^{DxL} (warm-started at the PCA
                 basis) so softmax of the latent similarity matches the true
                 long-range attention distribution (KL), long-range = keys
                 outside sink+window (those are always kept anyway).
                 Report indexer recall@budget vs PCA on a held-out doc.
  phase=export   maps -> safetensors {layer_i_wq, layer_i_wk}.

Then lsa_probe_glm --maps <file> reruns the probe with the distilled indexer.

  python -m dynamic_harness.glm_distill_indexer --phase capture --docs 12
  python -m dynamic_harness.glm_distill_indexer --phase train --steps 300
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .chunking import chunk_documents, est_tokens
from .experiment import build_haystack
from . import lsa_flat_glm

CAPTURE = {
    "enabled": False,
    "sample_queries": 128,
    "store": None,       # dict: layer_idx -> list of shards
    "min_len": 4096,
}


def capture_attention(module, query, key, value, attention_mask, scaling=None,
                      dropout=0.0, **kwargs):
    """Dense SDPA + capture of pooled q/k and true head-summed logits."""
    b, h, tq, d = query.shape
    tk = key.shape[2]
    scale = scaling if scaling is not None else d ** -0.5
    if tq > 1 and tk > tq:
        qpos = tk - tq + torch.arange(tq, device=query.device)
        mask = torch.arange(tk, device=query.device)[None, :] <= qpos[:, None]
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask[None, None], scale=scale)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=tq > 1, scale=scale)

    if CAPTURE["enabled"] and tq > 1 and tq >= CAPTURE["min_len"]:
        li = getattr(module, "layer_idx", None)
        if li is not None:
            s = CAPTURE["sample_queries"]
            # sample query positions in the second half (long-range behavior)
            lo = tq // 2
            qi = torch.linspace(lo, tq - 1, s, device=query.device).long()
            q_s = query[0, :, qi]                      # [H, S, D]
            # true head-summed logits [S, Tk]
            logits = torch.einsum("hsd,htd->st", q_s.float(), key[0].float()) * scale
            shard = {
                "k_pool": key[0].mean(0).half().cpu(),          # [Tk, D]
                "q_pool": query[0].mean(0)[qi].half().cpu(),    # [S, D]
                "q_pos": qi.cpu(),
                "logits": logits.half().cpu(),                  # [S, Tk]
            }
            CAPTURE["store"].setdefault(li, []).append(shard)
    return out.transpose(1, 2).contiguous(), None


def register_capture(model) -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["lsa_capture"] = capture_attention
    model.config._attn_implementation = "lsa_capture"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "lsa_capture"


def windows_for_capture(n_docs: int, budget: int, seed: int) -> list[str]:
    """Plain document windows (NOT the probe's question-selected windows; and a
    different seed) - generic long text, like the paper distills on."""
    docs, _ = build_haystack(1_200_000, seed=seed)
    texts = []
    cur: list[str] = []
    cur_est = 0
    for _, text in docs:
        cur.append(text)
        cur_est += est_tokens(text)
        if cur_est >= budget:
            texts.append("\n\n".join(cur))
            cur, cur_est = [], 0
            if len(texts) >= n_docs:
                break
    return texts


def run_capture(args) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16,
        device_map="auto", attn_implementation="sdpa").eval()
    register_capture(model)
    CAPTURE["store"] = {}
    CAPTURE["enabled"] = True

    texts = windows_for_capture(args.docs, args.budget, args.seed)
    print(f"capturing {len(texts)} windows of ~{args.budget} tokens", flush=True)
    outdir = Path(args.capture_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(texts):
        ids = tok(text, return_tensors="pt", truncation=True,
                  max_length=args.budget).input_ids.to(next(model.parameters()).device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False)
        n_layers = len(CAPTURE["store"])
        torch.save({li: shards[-1] for li, shards in CAPTURE["store"].items()},
                   outdir / f"doc{i:02d}.pt")
        for shards in CAPTURE["store"].values():  # keep memory flat
            shards.clear()
        print(f"[{i+1}/{len(texts)}] {ids.shape[1]} toks, {n_layers} layers, "
              f"{time.perf_counter()-t0:.1f}s", flush=True)
    CAPTURE["enabled"] = False
    print("capture done ->", outdir)


def pca_basis(keys: torch.Tensor, dim: int) -> torch.Tensor:
    x = keys.float()
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=min(dim, x.shape[1]), niter=2)
    return v[:, :dim]


def indexer_recall(wq, wk, q, k, logits, sink, window, q_pos, budget) -> float:
    """Fraction of true top-`budget` long-range keys the latent ranking recovers in its top-budget."""
    lq = torch.nn.functional.normalize(q.float() @ wq, dim=-1)
    lk = torch.nn.functional.normalize(k.float() @ wk, dim=-1)
    sims = lq @ lk.T                                       # [S, Tk]
    tk = k.shape[0]
    key_pos = torch.arange(tk, device=q.device)
    longrange = (key_pos[None, :] >= sink) & (key_pos[None, :] <= (q_pos[:, None] - window))
    t = logits.float().masked_fill(~longrange, float("-inf"))
    s = sims.masked_fill(~longrange, float("-inf"))
    bt = min(budget, tk)
    true_top = t.topk(bt, dim=-1).indices
    student_top = s.topk(bt, dim=-1).indices
    hits = 0
    for i in range(true_top.shape[0]):
        hits += len(set(true_top[i].tolist()) & set(student_top[i].tolist()))
    return hits / (true_top.shape[0] * bt)


def run_train(args) -> None:
    dev = "cuda:0"
    files = sorted(Path(args.capture_dir).glob("doc*.pt"))
    if len(files) < 2:
        raise SystemExit("need >=2 capture docs (last is held out)")
    train_files, heldout_file = files[:-1], files[-1]
    print(f"train on {len(train_files)} docs, hold out {heldout_file.name}")
    heldout = torch.load(heldout_file, map_location=dev)
    first = torch.load(train_files[0], map_location="cpu")
    layers = sorted(first.keys())
    d_head = first[layers[0]]["k_pool"].shape[1]
    L = args.latent_dim
    print(f"{len(layers)} layers, head dim {d_head}, latent {L}")

    maps: dict[str, torch.Tensor] = {}
    report = {}
    for li in layers:
        shards = [torch.load(f, map_location=dev)[li] for f in train_files]
        wq = pca_basis(torch.cat([s["k_pool"] for s in shards]).to(dev), L).clone()
        wk = wq.clone()
        wq.requires_grad_(True); wk.requires_grad_(True)
        opt = torch.optim.Adam([wq, wk], lr=args.lr)

        for step in range(args.steps):
            s = shards[step % len(shards)]
            q, k = s["q_pool"].float(), s["k_pool"].float()
            logits, q_pos = s["logits"].float(), s["q_pos"]
            tk = k.shape[0]
            key_pos = torch.arange(tk, device=dev)
            longrange = (key_pos[None, :] >= args.sink) & \
                        (key_pos[None, :] <= (q_pos[:, None].to(dev) - args.window))
            row_ok = longrange.any(-1)
            if not row_ok.any():
                continue
            lr_mask = longrange[row_ok]
            lq = torch.nn.functional.normalize(q[row_ok] @ wq, dim=-1)
            lk = torch.nn.functional.normalize(k @ wk, dim=-1)
            sims = (lq @ lk.T) / args.tau
            t_logits = logits[row_ok].masked_fill(~lr_mask, float("-inf"))
            teacher = torch.softmax(t_logits / args.teacher_tau, dim=-1)
            logp = torch.log_softmax(sims.masked_fill(~lr_mask, float("-inf")), dim=-1)
            # -inf positions contribute 0 via teacher==0; mask to avoid 0 * -inf = nan
            loss = -(teacher * logp.masked_fill(~lr_mask, 0.0)).sum(-1).mean()
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([wq, wk], 1.0)
            opt.step()

        # held-out intrinsic recall, distilled vs PCA
        h = heldout[li]
        hq, hk = h["q_pool"].float().to(dev), h["k_pool"].float().to(dev)
        hl, hp = h["logits"].float().to(dev), h["q_pos"].to(dev)
        pca = pca_basis(hk, L)
        r_pca = indexer_recall(pca, pca, hq, hk, hl, args.sink, args.window, hp, args.recall_budget)
        r_dist = indexer_recall(wq.detach(), wk.detach(), hq, hk, hl,
                                args.sink, args.window, hp, args.recall_budget)
        maps[f"layer_{li}_wq"] = wq.detach().half().cpu().contiguous()
        maps[f"layer_{li}_wk"] = wk.detach().half().cpu().contiguous()
        report[li] = {"recall_pca": r_pca, "recall_distilled": r_dist, "final_loss": loss.item()}
        print(f"layer {li:2d}: recall@{args.recall_budget} PCA {r_pca:.3f} -> "
              f"distilled {r_dist:.3f}  (loss {loss.item():.3f})", flush=True)

    from safetensors.torch import save_file

    save_file(maps, args.maps_out)
    mean_p = sum(r["recall_pca"] for r in report.values()) / len(report)
    mean_d = sum(r["recall_distilled"] for r in report.values()) / len(report)
    Path(args.maps_out + ".report.json").write_text(json.dumps(
        {"mean_recall_pca": mean_p, "mean_recall_distilled": mean_d,
         "per_layer": report}, indent=2))
    print(f"\nmean indexer recall@{args.recall_budget}: PCA {mean_p:.3f} -> distilled {mean_d:.3f}")
    print("wrote", args.maps_out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["capture", "train"], required=True)
    ap.add_argument("--model", default="zai-org/GLM-4.7-Flash")
    ap.add_argument("--revision", default="7dd20894a642a0aa287e9827cb1a1f7f91386b67")
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--budget", type=int, default=16_000)
    ap.add_argument("--seed", type=int, default=7)  # != probe seed 0: disjoint docs
    ap.add_argument("--capture-dir", default="/tmp/glm_distill_capture")
    ap.add_argument("--maps-out", default="glm47flash_indexer_distilled.safetensors")
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--teacher-tau", type=float, default=2.0)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--recall-budget", type=int, default=2048)
    args = ap.parse_args()
    if args.phase == "capture":
        run_capture(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
