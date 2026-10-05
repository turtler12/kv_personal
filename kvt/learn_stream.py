"""learn_streamed: fit the ridge mapper on (much) more calibration data at constant memory.

`learn()` materializes every captured position for both models and then solves -- fine for the
default 50 x 1024 FineWeb tokens, but 4x more data already OOMs the 24 GB card and crawls on CPU.
Ridge only needs sufficient statistics, so here calibration documents are streamed in chunks
through BOTH models (resident together) and, per (k, target layer, K/V), we accumulate

    n,  sum x,  sum y,  X^T X,  X^T Y        (chunk products on GPU in fp32, accumulated in fp64 in CPU RAM)

then solve the same centered ridge as `fit_centered_ridge`:
    (X^T X - n mx mx^T + lambda I) B = X^T Y - n mx my^T,   intercept via (x - mx) B + my.

Everything else is shared with `learn()`: layer selection (scored on the first `score_docs`
training documents, as the default fit scores its 50), `_build_float32_design` feature order,
the artifact types, held-out NRMSE on the selection split, the mapper store (so
`evaluate-benchmark --calibration <preset>` finds the result). Both models must fit on the GPU.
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
    k_candidates: Sequence[int] = (1, 2, 4),
    ridge_lambda: float = 0.01,
    chunk_docs: int = 25,
    score_docs: int = 50,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> LearnedMapper:
    torch = _torch()
    dev = torch.device(device)
    spec = calibration
    calib_key = spec.key()
    source_pin, target_pin = resolve(prefill), resolve(decode)
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=False, calib_key=calib_key)

    src = load_model(prefill, device=device, dtype=dtype)
    tgt = load_model(decode, device=device, dtype=dtype)
    train, selection = select_calibration_tokens(spec, src.tokenizer)
    print(f"learn_streamed {prefill}->{decode}: {len(train)} train docs x {spec.sequence_length} tok, "
          f"stride {spec.capture_stride}, {len(selection)} held-out docs", flush=True)

    def capture(docs: list, stride: int) -> tuple:
        sk, sv = capture_content_cache(src.model, docs, stride=stride, dtype=dtype)
        tk, tv = capture_content_cache(tgt.model, docs, stride=stride, dtype=dtype)
        return sk.to(dev), sv.to(dev), tk.to(dev), tv.to(dev)

    # 1) layer selection on the first `score_docs` training docs (same scorer as learn()).
    sk, sv, tk, tv = capture(train[:score_docs], spec.capture_stride)
    scores = score_source_target_layer_matrix(sk, sv, tk, tv, regularization=_LAYER_SCORING_REGULARIZATION)
    n_target = int(tk.shape[0])
    target_heads, target_dim = int(tk.shape[2]), int(tk.shape[4])
    src_heads, head_dim = int(sk.shape[2]), int(sk.shape[4])
    del sk, sv, tk, tv
    empty_cuda()
    plan = {(k, layer): select_top_k_source_layers(scores, target_layer=layer, k=k)
            for k in k_candidates for layer in range(n_target)}

    # 2) stream all training docs, accumulating sufficient statistics.
    stats: dict[tuple[int, int, str], list[Any]] = {}
    for start in range(0, len(train), chunk_docs):
        sk, sv, tk, tv = capture(train[start:start + chunk_docs], spec.capture_stride)
        accumulate(stats, plan, sk, sv, tk, tv)
        del sk, sv, tk, tv
        empty_cuda()
        print(f"learn_streamed: accumulated docs {start + 1}-{min(start + chunk_docs, len(train))}", flush=True)

    # 3) held-out selection split (stride 1, as learn()).
    hsk, hsv, htk, htv = capture(selection, 1)
    del src, tgt
    empty_cuda()

    best = None
    for k in sorted(k_candidates):
        layer_maps = solve_layer_maps(stats, plan, k, n_target, target_heads, target_dim, ridge_lambda)
        artifact = TransferMapArtifact(
            source_model_id=source_pin.model_id, source_revision=source_pin.revision,
            target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            layer_maps=tuple(layer_maps), source_kv_heads=src_heads, head_dim=head_dim,
            metadata={"k": str(k), "ridge_lambda": str(ridge_lambda), "solve_dtype": "float64",
                      "standardize": "false", "fit": "streamed"},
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
        if best is None or nrmse < best[1]:
            best = (k, nrmse, path)
    k, nrmse, path = best
    print(f"learn_streamed {prefill}->{decode}: SELECTED k={k} (NRMSE {nrmse:.4f})", flush=True)
    return LearnedMapper(load_mapper_artifact(path, device=device), prefill, decode, k, path)


def accumulate(stats: dict, plan: dict, sk: Any, sv: Any, tk: Any, tv: Any) -> None:
    """Add one chunk's ridge sufficient statistics (fp64, CPU) for every (k, layer, K/V)."""

    torch = _torch()
    target_heads, target_dim = int(tk.shape[2]), int(tk.shape[4])
    for (k, layer), selected in plan.items():
        for kind, s, t in (("key", sk, tk), ("value", sv, tv)):
            x = _build_float32_design(s, selected)
            y = t[layer].permute(0, 2, 1, 3).reshape(x.shape[0], target_heads * target_dim).float()
            st = stats.get((k, layer, kind))
            if st is None:  # fp64 accumulators in CPU RAM (GPU holds both models)
                st = stats[(k, layer, kind)] = [
                    0, torch.zeros(x.shape[1], dtype=torch.float64),
                    torch.zeros(y.shape[1], dtype=torch.float64),
                    torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64),
                    torch.zeros(x.shape[1], y.shape[1], dtype=torch.float64)]
            st[0] += x.shape[0]
            st[1] += x.sum(0).double().cpu()
            st[2] += y.sum(0).double().cpu()
            st[3] += (x.T @ x).double().cpu()
            st[4] += (x.T @ y).double().cpu()


def solve_layer_maps(stats: dict, plan: dict, k: int, n_target: int, target_heads: int, target_dim: int,
                     ridge_lambda: float) -> list:
    """Centered ridge from sufficient statistics -> TargetLayerMaps (same form as fit_transfer_map)."""

    torch = _torch()
    layer_maps = []
    for layer in range(n_target):
        maps = {}
        for kind in ("key", "value"):
            n, sx, sy, xtx, xty = stats[(k, layer, kind)]
            mx, my = sx / n, sy / n
            gram = xtx - n * torch.outer(mx, mx)
            rhs = xty - n * torch.outer(mx, my)
            coef = torch.linalg.solve(gram + ridge_lambda * torch.eye(gram.shape[0], dtype=gram.dtype), rhs).float()
            maps[kind] = tuple(
                LinearHeadMap(
                    weights=coef[:, h * target_dim:(h + 1) * target_dim].contiguous(),
                    x_mean=mx.float().contiguous(),
                    y_mean=my[h * target_dim:(h + 1) * target_dim].float().contiguous(),
                    source_layers=plan[(k, layer)], target_layer=layer, target_head=h,
                    kind=kind, ridge_lambda=ridge_lambda,
                ) for h in range(target_heads))
        layer_maps.append(TargetLayerMap(target_layer=layer, source_layers=plan[(k, layer)],
                                         key_maps=maps["key"], value_maps=maps["value"]))
    return layer_maps
