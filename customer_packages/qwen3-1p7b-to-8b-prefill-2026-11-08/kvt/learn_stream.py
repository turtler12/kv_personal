"""learn_streamed: one optimized k-sweep on (much) more calibration data than `learn()` holds.

`learn()` materializes every captured position on the GPU and refits per k -- fine for the default
50 x 1024 FineWeb tokens, but 4x more data already OOMs the 24 GB card, and large k (the NVIDIA
paper uses 8-20; 20 for big->small) is out of reach. Here:

  pass 1  capture every calibration doc through both models once (RoPE-free K/V, CPU RAM, bf16);
  pass 2  per target layer and K/V, accumulate centered ridge statistics for k_max on the GPU and
          solve EVERY k from the leading sub-block (top-k source layers are score-ordered prefixes,
          so the k-layer design is the first k*features columns of the k_max design).

Same math as `fit_centered_ridge` (verified to ~1e-6), same layer scoring (on the first
`score_docs` docs, as learn() scores its 50), same artifacts, held-out NRMSE and mapper store, so
`evaluate-benchmark --calibration <preset> [--k K]` finds the results.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import store
from .artifacts import sha256_file
from .calibration import CalibrationSpec, capture_content_cache, select_calibration_tokens
from .decode import _torch, empty_cuda
from .layer_selection import score_source_target_layer_matrix, select_top_k_source_layers
from .learn import _LAYER_SCORING_REGULARIZATION, LearnedMapper, _heldout_nrmse
from .mapper import (
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    _build_float32_design,
    load_mapper_artifact,
    save_mapper_artifact,
)
from .registry import load_model, resolve


def learn_streamed(
    prefill: str,
    decode: str,
    *,
    calibration: CalibrationSpec,
    k_candidates: Sequence[int] = (1, 2, 4, 8, 12, 16, 20),
    ridge_lambda: float = 0.01,
    capture_docs: int = 50,
    row_chunk: int = 8192,
    score_docs: int = 50,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> LearnedMapper:
    """Fit every k in `k_candidates` (small to paper-scale, e.g. 20 for big->small) in ONE pass.

    Pass 1: capture every training doc through both models once; RoPE-free K/V kept in CPU RAM.
    Pass 2: per target layer and K/V, accumulate centered ridge statistics for k_max on the GPU
    (fp32 chunk products into fp64, after a per-layer shift by the first chunk's mean, so the
    centering subtraction does not cancel), then solve every k in k_candidates from the leading
    sub-block -- top-k source layers are score-ordered prefixes, so the k-layer design is the first
    k*features columns of the k_max design. Same artifact / held-out NRMSE / store as learn().
    """

    torch = _torch()
    dev = torch.device(device)
    spec = calibration
    calib_key = spec.key()
    source_pin, target_pin = resolve(prefill), resolve(decode)
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=False, calib_key=calib_key)
    kmax = max(k_candidates)

    src = load_model(prefill, device=device, dtype=dtype)
    tgt = load_model(decode, device=device, dtype=dtype)
    train, selection = select_calibration_tokens(spec, src.tokenizer)
    print(f"learn_streamed {prefill}->{decode}: {len(train)} train docs, k in {sorted(k_candidates)}", flush=True)

    def capture(docs: list, stride: int) -> tuple:
        parts = {"sk": [], "sv": [], "tk": [], "tv": []}
        for start in range(0, len(docs), capture_docs):
            chunk = docs[start:start + capture_docs]
            sk, sv = capture_content_cache(src.model, chunk, stride=stride, dtype=dtype)
            tk, tv = capture_content_cache(tgt.model, chunk, stride=stride, dtype=dtype)
            for name, t in (("sk", sk), ("sv", sv), ("tk", tk), ("tv", tv)):
                parts[name].append(t.cpu())
            empty_cuda()
        return tuple(torch.cat(parts[n], dim=3) for n in ("sk", "sv", "tk", "tv"))

    sk, sv, tk, tv = capture(train, spec.capture_stride)          # pass 1 (CPU, bf16)
    hsk, hsv, htk, htv = (t.to(dev) for t in capture(selection, 1))
    del src, tgt
    empty_cuda()
    print(f"learn_streamed: captured {sk.shape[3]} positions per layer", flush=True)

    per_doc = sk.shape[3] // len(train)
    n_score = per_doc * min(score_docs, len(train))
    scores = score_source_target_layer_matrix(
        sk[:, :, :, :n_score].to(dev), sv[:, :, :, :n_score].to(dev),
        tk[:, :, :, :n_score].to(dev), tv[:, :, :, :n_score].to(dev),
        regularization=_LAYER_SCORING_REGULARIZATION)
    n_target = int(tk.shape[0])
    target_heads, target_dim = int(tk.shape[2]), int(tk.shape[4])
    src_heads, head_dim = int(sk.shape[2]), int(sk.shape[4])
    feat = src_heads * head_dim
    order = {layer: select_top_k_source_layers(scores, target_layer=layer, k=kmax) for layer in range(n_target)}

    maps: dict[int, dict[int, dict[str, tuple]]] = {k: {} for k in k_candidates}
    total = int(sk.shape[3])
    for layer in range(n_target):                                    # pass 2, one layer at a time
        for kind, s_all, t_all in (("key", sk, tk), ("value", sv, tv)):
            sel = order[layer]
            solved = twopass_layer(s_all, t_all[layer], sel, k_candidates, feat=feat,
                                   target_heads=target_heads, target_dim=target_dim,
                                   ridge_lambda=ridge_lambda, row_chunk=row_chunk, device=dev)
            for k, (coef, x_mean, y_mean) in solved.items():
                maps[k].setdefault(layer, {})[kind] = tuple(
                    LinearHeadMap(
                        weights=coef[:, h * target_dim:(h + 1) * target_dim].contiguous(),
                        x_mean=x_mean.contiguous(),
                        y_mean=y_mean[h * target_dim:(h + 1) * target_dim].contiguous(),
                        source_layers=sel[:k], target_layer=layer, target_head=h,
                        kind=kind, ridge_lambda=ridge_lambda,
                    ) for h in range(target_heads))
            empty_cuda()
        print(f"learn_streamed: solved target layer {layer + 1}/{n_target}", flush=True)
    del sk, sv, tk, tv

    for k in sorted(k_candidates):
        layer_maps = [TargetLayerMap(target_layer=layer, source_layers=order[layer][:k],
                                     key_maps=maps[k][layer]["key"], value_maps=maps[k][layer]["value"])
                      for layer in range(n_target)]
        artifact = TransferMapArtifact(
            source_model_id=source_pin.model_id, source_revision=source_pin.revision,
            target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            layer_maps=tuple(layer_maps), source_kv_heads=src_heads, head_dim=head_dim,
            metadata={"k": str(k), "ridge_lambda": str(ridge_lambda), "solve_dtype": "float64",
                      "standardize": "false", "fit": "twopass"},
        )
        nrmse = _heldout_nrmse(artifact, hsk, hsv, htk, htv)
        path = store.mapper_path(prefill, decode, k=k, **find_kw)
        save_mapper_artifact(artifact, path)
        store.record(store.MapperRecord(
            prefill=prefill, decode=decode, k=k, nrmse=nrmse, ridge_lambda=ridge_lambda,
            capture_stride=spec.capture_stride, standardize=False, calib_key=calib_key,
            source_model_id=source_pin.model_id, source_revision=source_pin.revision,
            target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            path=str(path), sha256=sha256_file(path), digest=artifact.digest()))
        print(f"learn_streamed {prefill}->{decode}: k={k} held-out NRMSE={nrmse:.4f}", flush=True)
        del artifact, maps[k]
    from .select_k import select_k  # canonical selection over everything just fitted

    chosen = select_k(prefill, decode, candidates=sorted(k_candidates), calibration=spec,
                      device=device, dtype=dtype)
    rec = store.find(prefill, decode, k=chosen["selected_k"], **find_kw)
    return LearnedMapper(load_mapper_artifact(rec.path, device=device), prefill, decode, rec.k, rec.path)


def twopass_layer(s_all: Any, t_layer: Any, sel: Sequence[int], k_candidates: Sequence[int], *, feat: int,
                  target_heads: int, target_dim: int, ridge_lambda: float, row_chunk: int, device: Any) -> dict:
    """Centered ridge for one target layer/kind, every k from the k_max sufficient statistics.
    s_all: [src_layers, 1, heads, N, dim] (CPU ok); t_layer: [1, heads, N, dim]. Returns
    {k: (coef [k*feat, heads*dim], x_mean [k*feat], y_mean [heads*dim])} on CPU, fp32."""

    torch = _torch()
    total = int(s_all.shape[3])
    gram = rhs = sx = sy = shift_x = shift_y = None
    n = 0
    for r in range(0, total, row_chunk):
        x = _build_float32_design(s_all[:, :, :, r:r + row_chunk].to(device), sel)
        y = t_layer[:, :, r:r + row_chunk].to(device).permute(0, 2, 1, 3).reshape(
            x.shape[0], target_heads * target_dim).float()
        if shift_x is None:  # per-layer shift -> the centering subtraction below does not cancel
            shift_x, shift_y = x.mean(0), y.mean(0)
            gram = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=device)
            rhs = torch.zeros(x.shape[1], y.shape[1], dtype=torch.float64, device=device)
            sx = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
            sy = torch.zeros(y.shape[1], dtype=torch.float64, device=device)
        x, y = x - shift_x, y - shift_y
        gram += (x.T @ x).double()
        rhs += (x.T @ y).double()
        sx += x.sum(0).double()
        sy += y.sum(0).double()
        n += x.shape[0]
        del x, y
    mx, my = sx / n, sy / n
    gram -= n * torch.outer(mx, mx)
    rhs -= n * torch.outer(mx, my)
    out = {}
    for k in k_candidates:  # top-k layers are score-ordered prefixes -> leading sub-block
        d = k * feat
        g = gram[:d, :d] + ridge_lambda * torch.eye(d, dtype=torch.float64, device=device)
        coef = torch.linalg.solve(g, rhs[:d]).float().cpu()
        out[k] = (coef, (mx[:d] + shift_x[:d].double()).float().cpu(), (my + shift_y.double()).float().cpu())
        del g
    return out
