"""D-LSA (flat, training-free) read for GLM MLA prefill.

Same structure as lsa_flat.py (PCA latent -> spherical k-means buckets ->
top-p bucket read + sink + window), adapted to MLA: all heads share one
compressed latent, so the index is built ONCE per layer from the head-pooled
keys and the keep-set is shared across heads (this mirrors GLM-5.3's own DSA
design of a single shared indexer per layer). Registered via the transformers
attention-interface registry; dense fallback for decode/short prompts.
"""

from __future__ import annotations

import torch

CFG = {
    "enabled": False,
    "sink": 128,
    "window": 1024,
    "top_p": 16,
    "bucket_size": 128,
    "bucket_cap": 512,
    "latent_dim": 64,
    "qblock": 512,
    "kmeans_iters": 8,
    "calib_tokens": 8192,
    "stats": None,
    "maps": None,       # dict layer_idx -> (wq [D,L], wk [D,L]); None = PCA training-free
}


def load_maps(path: str, device: str = "cuda") -> None:
    """Load distilled indexer maps (glm_distill_indexer output) into CFG."""
    from safetensors.torch import load_file

    raw = load_file(path, device=device)
    maps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, t in raw.items():
        parts = name.split("_")  # layer_{i}_{wq|wk}
        li, kind = int(parts[1]), parts[2]
        wq, wk = maps.get(li, (None, None))
        if kind == "wq":
            maps[li] = (t.float(), wk)
        else:
            maps[li] = (wq, t.float())
    CFG["maps"] = maps
    print(f"lsa_flat_glm: loaded distilled indexer maps for {len(maps)} layers")


def _pca_basis(keys: torch.Tensor, dim: int) -> torch.Tensor:
    x = keys.float()
    x = x - x.mean(0, keepdim=True)
    try:
        _, _, v = torch.pca_lowrank(x, q=min(dim, x.shape[1]), niter=2)
        return v[:, :dim]
    except RuntimeError:
        v = torch.linalg.svd(x, full_matrices=False).Vh
        return v[:dim].T


def _rownorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _kmeans_buckets(latent_k: torch.Tensor, n_buckets: int, iters: int):
    t = latent_k.shape[0]
    idx = torch.linspace(0, t, n_buckets + 1, device=latent_k.device).long()
    centroids = torch.stack([
        latent_k[idx[i]:max(idx[i] + 1, idx[i + 1])].mean(0) for i in range(n_buckets)])
    centroids = _rownorm(centroids)
    labels = None
    for _ in range(iters):
        sims = latent_k @ centroids.T
        labels = sims.argmax(-1)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, labels, latent_k)
        counts = torch.bincount(labels, minlength=n_buckets).clamp_min(1)
        centroids = _rownorm(sums / counts[:, None])
    return labels, centroids


def lsa_flat_glm_attention(module, query, key, value, attention_mask, scaling=None,
                           dropout=0.0, **kwargs):
    """query [B,H,Tq,Dq], key [B,H,Tk,Dq], value [B,H,Tk,Dv] (MLA-expanded, H heads).

    Shared index: head-pooled keys/queries -> one bucket structure per layer,
    one keep-set per query row, attention gathered for all heads at once.
    """
    cfg = CFG
    b, h, tq, d = query.shape
    tk = key.shape[2]
    scale = scaling if scaling is not None else d ** -0.5
    min_len = cfg["sink"] + cfg["window"] + cfg["top_p"] * cfg["bucket_size"]

    if not cfg["enabled"] or tq == 1 or tk <= min_len:
        if tq > 1 and tk > tq:
            # cached continuation: bottom-right-aligned causal mask (sdpa is_causal is top-left)
            qpos = tk - tq + torch.arange(tq, device=query.device)
            mask = torch.arange(tk, device=query.device)[None, :] <= qpos[:, None]
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask[None, None], scale=scale)
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=tq > 1, scale=scale)
        return out.transpose(1, 2).contiguous(), None

    sink, window, cap = cfg["sink"], cfg["window"], cfg["bucket_cap"]
    n_buckets = max(8, tk // cfg["bucket_size"])
    dev = query.device
    q_offset = tk - tq

    # shared latent index from head-pooled keys: distilled maps if loaded, else PCA
    k_pool = key[0].mean(0)                               # [Tk, D]
    li = getattr(module, "layer_idx", None)
    maps = cfg.get("maps")
    if maps is not None and li in maps and maps[li][0] is not None:
        wq, wk = maps[li]
        wq, wk = wq.to(dev), wk.to(dev)
        latent_k = _rownorm(k_pool.float() @ wk)          # [Tk, dim]
        latent_q_all = _rownorm(query[0].mean(0).float() @ wq)
    else:
        basis = _pca_basis(k_pool[: cfg["calib_tokens"]], cfg["latent_dim"])
        latent_k = _rownorm(k_pool.float() @ basis)       # [Tk, dim]
        latent_q_all = _rownorm(query[0].mean(0).float() @ basis)  # [Tq, dim]
    labels, centroids = _kmeans_buckets(latent_k, n_buckets, cfg["kmeans_iters"])

    order = torch.argsort(labels)
    sorted_labels = labels[order]
    counts = torch.bincount(labels, minlength=n_buckets)
    slot = torch.arange(tk, device=dev) - torch.cumsum(
        torch.nn.functional.pad(counts, (1, 0))[:-1], 0)[sorted_labels]
    in_cap = slot < cap
    member_table = torch.full((n_buckets, cap), -1, device=dev, dtype=torch.long)
    member_table[sorted_labels[in_cap], slot[in_cap]] = order[in_cap]

    stats = cfg.get("stats")
    outs = torch.empty(b, h, tq, value.shape[-1], device=dev, dtype=query.dtype)
    for qs in range(0, tq, cfg["qblock"]):
        qe = min(qs + cfg["qblock"], tq)
        tb = qe - qs
        lq = latent_q_all[qs:qe]
        bucket_scores = lq @ centroids.T
        top_p = min(cfg["top_p"], n_buckets)
        _, picked = bucket_scores.topk(top_p, dim=-1)
        sel = member_table[picked].reshape(tb, -1)

        qpos = q_offset + torch.arange(qs, qe, device=dev)
        win_ids = (qpos[:, None] - torch.arange(window, device=dev)[None, :])
        sink_ids = torch.arange(sink, device=dev)[None, :].expand(tb, -1)
        sel_live = (sel >= sink) & (sel <= (qpos[:, None] - window))
        sel_block = torch.where(sel_live, sel, torch.full_like(sel, -1))
        sink_live = sink_ids < (qpos[:, None] - window + 1)
        sink_block = torch.where(sink_live, sink_ids, torch.full_like(sink_ids, -1))
        gather_ids = torch.cat([sel_block, win_ids, sink_block], dim=1)  # [tb, K]
        valid = (gather_ids >= 0) & (gather_ids <= qpos[:, None])
        gather_ids = gather_ids.clamp_min(0)

        if stats is not None:
            stats.setdefault("kept_keys", []).append(
                (valid.sum(dtype=torch.float32) / tb).item())

        for hh in range(h):  # per-head gather: bounds peak memory at [tb, K, D]
            k_sel = key[0, hh][gather_ids]                # [tb, K, D]
            v_sel = value[0, hh][gather_ids]              # [tb, K, Dv]
            qb = query[0, hh, qs:qe]                      # [tb, D]
            scores = torch.einsum("td,tkd->tk", qb.float(), k_sel.float()) * scale
            scores = scores.masked_fill(~valid, float("-inf"))
            attn = torch.softmax(scores, dim=-1).to(query.dtype)
            outs[0, hh, qs:qe] = torch.einsum("tk,tkd->td", attn, v_sel.to(query.dtype))
            del k_sel, v_sel

    return outs.transpose(1, 2).contiguous(), None


def register(model) -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["lsa_flat_glm"] = lsa_flat_glm_attention
    model.config._attn_implementation = "lsa_flat_glm"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "lsa_flat_glm"
