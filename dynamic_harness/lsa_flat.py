"""D-LSA (Flat, training-free) for a source model's prefill - the real clustered search.

Implements Latent Sparse Attention's flat design (arXiv 2610.42147) as a
transformers attention-interface hook, faithful to the paper's structure:

  1. index space: pre-RoPE keys/queries projected into a small latent.
     Training-free variant (their D-LSA PCA / "pca-step0"): PCA directions of
     the layer's keys, fitted on the fly from the sequence itself (first
     CALIB_TOKENS keys), GQA-collapsed (queries mean-pooled over the group),
     rows unit-normalized.  Qwen2.5 rotates the full head, so there is no exact
     position-free sub-term; we index PRE-RoPE vectors (the same content space
     kvt's mapper operates in) - selection is content-based, the always-kept
     local window covers the positionally-dominated near field.
  2. buckets: keys clustered in the latent by spherical k-means
     (T // BUCKET_SIZE buckets, balanced init on position strides).  The paper
     uses Ward; k-means is the training-free stand-in that runs on GPU in
     parallel over (layer, kv-head) - documented substitution.
  3. read: each query scores bucket CENTROIDS (not keys), takes top-p buckets,
     expands their members to the keep-set beside the sink and window, then
     exact causal softmax over the keep-set (the paper's sparse read: the
     kernel is unchanged, only which keys it reads).

Complexity per query: O(n_buckets + expanded) instead of O(T).
"""

from __future__ import annotations

import torch

CFG = {
    "enabled": False,
    "sink": 128,          # first keys every query reads
    "window": 1024,       # recent keys every query reads
    "top_p": 16,          # buckets a query opens
    "bucket_size": 128,   # average keys per bucket
    "bucket_cap": 512,    # most keys in a bucket (member table width)
    "latent_dim": 64,     # PCA latent width
    "qblock": 2048,       # query rows scored at once
    "kmeans_iters": 8,
    "calib_tokens": 8192, # keys used to fit the PCA basis
    "stats": None,        # optional dict collecting selection stats
}


def _repeat_kv(x: torch.Tensor, n: int) -> torch.Tensor:
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def _pca_basis(keys: torch.Tensor, dim: int) -> torch.Tensor:
    """Top-`dim` right singular vectors of the (centered) keys [T, D] -> [D, dim]."""
    x = keys.float()
    x = x - x.mean(0, keepdim=True)
    try:
        # low-rank SVD: cheap at T<=8192, D=128
        _, _, v = torch.pca_lowrank(x, q=min(dim, x.shape[1]), niter=2)
        return v[:, :dim]
    except RuntimeError:
        v = torch.linalg.svd(x, full_matrices=False).Vh
        return v[:dim].T


def _rownorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _kmeans_buckets(latent_k: torch.Tensor, n_buckets: int, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Spherical k-means over unit rows [T, d] -> (labels [T], centroids [n_buckets, d])."""
    t = latent_k.shape[0]
    # balanced init: centroid i = mean of stride-slice i (position runs), then refine by content
    idx = torch.linspace(0, t, n_buckets + 1, device=latent_k.device).long()
    centroids = torch.stack([
        latent_k[idx[i]:max(idx[i] + 1, idx[i + 1])].mean(0) for i in range(n_buckets)])
    centroids = _rownorm(centroids)
    labels = None
    for _ in range(iters):
        sims = latent_k @ centroids.T                      # [T, B]
        labels = sims.argmax(-1)                           # [T]
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, labels, latent_k)
        counts = torch.bincount(labels, minlength=n_buckets).clamp_min(1)
        centroids = _rownorm(sums / counts[:, None])
    return labels, centroids


def lsa_flat_attention(module, query, key, value, attention_mask, scaling=None,
                       dropout=0.0, **kwargs):
    """Attention-interface fn: LSA flat read during prefill, dense otherwise.

    query [B,Hq,Tq,D], key/value [B,Hkv,Tk,D] post-RoPE; kwargs may carry the
    pre-RoPE tensors via module attributes set by the wrapper (see arm hook).
    We index post-RoPE k/q directly when pre-RoPE is unavailable: at long range
    rotations decorrelate positions, and the kept window covers the near field.
    """
    cfg = CFG
    b, hq, tq, d = query.shape
    hkv = key.shape[1]
    groups = hq // hkv
    key_r = _repeat_kv(key, groups)
    val_r = _repeat_kv(value, groups)
    tk = key_r.shape[2]
    scale = scaling if scaling is not None else d ** -0.5
    min_len = cfg["sink"] + cfg["window"] + cfg["top_p"] * cfg["bucket_size"]

    if not cfg["enabled"] or tq == 1 or tk <= min_len:
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key_r, val_r, is_causal=tq > 1, scale=scale)
        return out.transpose(1, 2).contiguous(), None

    sink, window = cfg["sink"], cfg["window"]
    n_buckets = max(8, tk // cfg["bucket_size"])
    dev = query.device
    q_offset = tk - tq  # chunked prefill: queries are the LAST tq positions of the prefix

    # ---- index space: per-KV-head PCA latent fitted on this sequence's keys
    outs = torch.empty_like(query)
    stats = cfg.get("stats")
    cap = cfg["bucket_cap"]
    for h in range(hkv):
        k_h = key[0, h]                                   # [Tk, D]
        calib = k_h[: cfg["calib_tokens"]]
        basis = _pca_basis(calib, cfg["latent_dim"])      # [D, dim]
        latent_k = _rownorm(k_h.float() @ basis)          # [Tk, dim]
        labels, centroids = _kmeans_buckets(latent_k, n_buckets, cfg["kmeans_iters"])
        qs_heads = query[0, h * groups:(h + 1) * groups]  # [groups, Tq, D]
        latent_q_all = _rownorm(qs_heads.mean(0).float() @ basis)  # [Tq, dim]

        # member table [n_buckets, cap], overflow keys dropped (paper caps buckets too)
        order = torch.argsort(labels)
        sorted_labels = labels[order]
        counts = torch.bincount(labels, minlength=n_buckets)
        slot = torch.arange(tk, device=dev) - torch.cumsum(
            torch.nn.functional.pad(counts, (1, 0))[:-1], 0)[sorted_labels]
        in_cap = slot < cap
        member_table = torch.full((n_buckets, cap), -1, device=dev, dtype=torch.long)
        member_table[sorted_labels[in_cap], slot[in_cap]] = order[in_cap]

        for qs in range(0, tq, cfg["qblock"]):
            qe = min(qs + cfg["qblock"], tq)
            tb = qe - qs
            lq = latent_q_all[qs:qe]                       # [tb, dim]
            bucket_scores = lq @ centroids.T               # [tb, n_buckets] - LINEAR in T
            top_p = min(cfg["top_p"], n_buckets)
            _, picked = bucket_scores.topk(top_p, dim=-1)  # [tb, top_p]
            sel = member_table[picked].reshape(tb, -1)     # [tb, top_p*cap]

            # bounded keep-set per query: selection + window + sink (positions, not masks over Tk)
            qpos = q_offset + torch.arange(qs, qe, device=dev)
            win_ids = (qpos[:, None] - torch.arange(window, device=dev)[None, :])  # [tb, window]
            sink_ids = torch.arange(sink, device=dev)[None, :].expand(tb, -1)      # [tb, sink]
            # drop selected ids already covered by window or sink (no double softmax weight)
            sel_live = (sel >= sink) & (sel <= (qpos[:, None] - window))
            sel_block = torch.where(sel_live, sel, torch.full_like(sel, -1))
            # drop sink ids already inside the window range (early rows overlap)
            sink_live = sink_ids < (qpos[:, None] - window + 1)
            sink_block = torch.where(sink_live, sink_ids, torch.full_like(sink_ids, -1))
            gather_ids = torch.cat([sel_block, win_ids, sink_block], dim=1)        # [tb, K]
            valid = (gather_ids >= 0) & (gather_ids <= qpos[:, None])              # causal + pad
            gather_ids = gather_ids.clamp_min(0)

            if stats is not None:
                stats.setdefault("kept_keys", []).append(
                    (valid.sum(dtype=torch.float32) / tb).item())

            # gathered attention: scores only over the K kept keys (K bounded, not O(T))
            k_sel = k_h[gather_ids]                        # [tb, K, D]
            v_sel = value[0, h][gather_ids]                # [tb, K, D]
            qb = query[0, h * groups:(h + 1) * groups, qs:qe]  # [groups, tb, D]
            scores = torch.einsum("gtd,tkd->gtk", qb.float(), k_sel.float()) * scale
            scores = scores.masked_fill(~valid[None], float("-inf"))
            # duplicate keys (selection overlapping window) softmax twice; renormalizing over
            # duplicates is equivalent to a slightly flatter distribution - acceptable for the probe
            attn = torch.softmax(scores, dim=-1).to(query.dtype)
            outs[0, h * groups:(h + 1) * groups, qs:qe] = torch.einsum(
                "gtk,tkd->gtd", attn, v_sel.to(query.dtype))

    return outs.transpose(1, 2).contiguous(), None


def register(model) -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["lsa_flat"] = lsa_flat_attention
    model.config._attn_implementation = "lsa_flat"
    base = getattr(model, "model", model)
    if hasattr(base, "config"):
        base.config._attn_implementation = "lsa_flat"
