"""learn(prefill, decode) -> a ridge mapper, selecting k on a held-out calibration split.

Mirrors the original pipeline: fit a mapper for each k candidate on the train split
(FineWeb docs), then pick the k with the lowest reconstruction NRMSE on a disjoint
held-out "selection" split of FineWeb (task-agnostic). Results are cached on disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .artifacts import sha256_file
from .calibration import CalibrationSpec, capture_content_cache, select_calibration_tokens
from .decode import _torch, empty_cuda
from .layer_selection import score_source_target_layer_matrix
from .mapper import (
    TransferMapArtifact,
    fit_transfer_map,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    save_mapper_artifact,
)
from .registry import load_model, resolve
from . import store

_LAYER_SCORING_REGULARIZATION = 1e-6
_DEFAULT_K_CANDIDATES = (1, 2, 4, 8, 16, 24)


@dataclass(frozen=True, slots=True)
class LearnedMapper:
    artifact: TransferMapArtifact
    prefill: str
    decode: str
    selected_k: int
    path: str

    @property
    def source_layers_by_target(self) -> dict[int, tuple[int, ...]]:
        return {lm.target_layer: lm.source_layers for lm in self.artifact.layer_maps}


def _stack_to_layers(keys: Any, values: Any) -> tuple:
    # keys/values: [layers, 1, heads, seq, dim] -> legacy list [(k_l, v_l), ...]
    return tuple((keys[layer], values[layer]) for layer in range(keys.shape[0]))


def _heldout_nrmse(artifact: TransferMapArtifact, src_k: Any, src_v: Any, tgt_k: Any, tgt_v: Any) -> float:
    """Content-space reconstruction NRMSE of the mapper on the held-out selection split."""

    torch = _torch()
    source_cache = _stack_to_layers(src_k, src_v)
    positions = torch.arange(src_k.shape[3], device=src_k.device)
    mapped = map_source_cache_to_target_cache(
        source_cache, artifact, positions=positions, source_rope=None, target_rope=None
    )
    num = torch.zeros((), dtype=torch.float64, device=src_k.device)
    den = torch.zeros((), dtype=torch.float64, device=src_k.device)
    for layer, cl in enumerate(mapped):
        for pred, ref in ((cl.keys, tgt_k[layer]), (cl.values, tgt_v[layer])):
            diff = (pred.double() - ref.double())
            num = num + (diff * diff).sum()
            den = den + (ref.double() * ref.double()).sum()
    return float((num / den.clamp_min(1e-12)).sqrt().item())


def learn(
    prefill: str,
    decode: str,
    *,
    k: int | None = None,
    k_candidates: Sequence[int] = _DEFAULT_K_CANDIDATES,
    ridge_lambda: float = 0.01,
    capture_stride: int = 4,
    standardize: bool = False,
    reuse: bool = True,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    calibration: CalibrationSpec | None = None,
    fit_device: str | None = None,
) -> LearnedMapper:
    """Fit (or reuse) a ridge mapper for prefill(A)->decode(B), selecting k on held-out FineWeb.

    Pass ``k`` to force a fixed value (skips selection); otherwise every candidate in
    ``k_candidates`` is fit and the best held-out reconstruction is kept.
    """

    if prefill == decode:
        raise ValueError("learn() needs distinct prefill and decode models (A != B)")
    spec = calibration or CalibrationSpec(capture_stride=capture_stride)
    calib_key = spec.key()
    candidates = (k,) if k is not None else tuple(k_candidates)
    source_pin = resolve(prefill)
    target_pin = resolve(decode)
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=standardize, calib_key=calib_key)

    def _select() -> LearnedMapper:
        # Pick the best among the requested candidates (or the specific k) from cache.
        if k is not None:
            rec = store.find(prefill, decode, k=k, **find_kw)
        else:
            cached = [store.find(prefill, decode, k=c, **find_kw) for c in candidates]
            cached = [r for r in cached if r is not None]
            rec = min(cached, key=lambda r: r.nrmse) if cached else None
        if rec is None:
            raise RuntimeError("mapper selection found no cached candidate")
        return LearnedMapper(load_mapper_artifact(rec.path, device=device), prefill, decode, rec.k, rec.path)

    cached_ks = store.cached_ks(prefill, decode, **find_kw) if reuse else set()
    missing = [c for c in candidates if c not in cached_ks]
    if not missing:
        return _select()  # every requested k already fitted -> no models loaded

    torch = _torch()
    train_tokens, selection_tokens = select_calibration_tokens(spec, _tokenizer(prefill, device, dtype))

    # Capture source (train strided + selection full), free; then target; then fit (models freed).
    source = load_model(prefill, device=device, dtype=dtype)
    src_train_k, src_train_v = capture_content_cache(source.model, train_tokens, stride=spec.capture_stride, dtype=dtype)
    src_sel_k, src_sel_v = capture_content_cache(source.model, selection_tokens, stride=1, dtype=dtype)
    del source
    empty_cuda()
    target = load_model(decode, device=device, dtype=dtype)
    tgt_train_k, tgt_train_v = capture_content_cache(target.model, train_tokens, stride=spec.capture_stride, dtype=dtype)
    tgt_sel_k, tgt_sel_v = capture_content_cache(target.model, selection_tokens, stride=1, dtype=dtype)
    del target
    empty_cuda()

    # Captures run on `device`; the ridge fit + held-out scoring can run elsewhere (e.g. CPU RAM
    # for large calibration sets that don't fit beside the GPU's working set).
    dev = torch.device(fit_device or device)
    src_train_k, src_train_v = src_train_k.to(dev), src_train_v.to(dev)
    tgt_train_k, tgt_train_v = tgt_train_k.to(dev), tgt_train_v.to(dev)
    src_sel_k, src_sel_v = src_sel_k.to(dev), src_sel_v.to(dev)
    tgt_sel_k, tgt_sel_v = tgt_sel_k.to(dev), tgt_sel_v.to(dev)

    if src_train_k.shape[1:4] != tgt_train_k.shape[1:4]:
        raise ValueError(
            f"prefill/decode caches disagree on (batch, kv-heads, seq) "
            f"{tuple(src_train_k.shape[1:4])} vs {tuple(tgt_train_k.shape[1:4])}"
        )

    scores = score_source_target_layer_matrix(
        src_train_k, src_train_v, tgt_train_k, tgt_train_v, regularization=_LAYER_SCORING_REGULARIZATION
    )

    # Walk candidates in ASCENDING k. Fit the missing ones (cache each with its held-out
    # NRMSE), reuse cached NRMSE for the rest, and EARLY-STOP once NRMSE worsens 3 in a
    # row (e.g. k=2<4<8) so we don't pay for larger k that only overfits this calib budget.
    trend: list[float] = []
    for candidate in sorted(candidates):
        if candidate in cached_ks:
            rec_c = store.find(prefill, decode, k=candidate, **find_kw)
            nrmse = rec_c.nrmse if rec_c else float("inf")
        else:
            artifact = fit_transfer_map(
                src_train_k, src_train_v, tgt_train_k, tgt_train_v, layer_scores=scores, k=candidate,
                ridge_lambda=ridge_lambda, solve_dtype="float32", standardize=standardize,
                source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            )
            nrmse = _heldout_nrmse(artifact, src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v)
            path = store.mapper_path(prefill, decode, k=candidate, **find_kw)
            save_mapper_artifact(artifact, path)
            store.record(
                store.MapperRecord(
                    prefill=prefill, decode=decode, k=candidate, nrmse=nrmse, ridge_lambda=ridge_lambda,
                    capture_stride=spec.capture_stride, standardize=standardize, calib_key=calib_key,
                    source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                    target_model_id=target_pin.model_id, target_revision=target_pin.revision,
                    path=str(path), sha256=sha256_file(path), digest=artifact.digest(),
                )
            )
            print(f"learn {prefill}->{decode}: fit k={candidate} held-out NRMSE={nrmse:.4f}")
        trend.append(nrmse)
        if len(trend) >= 3 and trend[-1] > trend[-2] > trend[-3]:
            print(f"learn {prefill}->{decode}: early-stop (NRMSE rose 3 in a row "
                  f"{trend[-3]:.4f}<{trend[-2]:.4f}<{trend[-1]:.4f}) after k={candidate}; "
                  f"skipping larger k")
            break
    selected = _select()
    print(f"learn {prefill}->{decode}: SELECTED k={selected.selected_k}")
    return selected


def _tokenizer(name: str, device: str, dtype: str) -> Any:
    # The tokenizer is tiny; load just it for calibration selection without holding the model.
    return load_model(name, device=device, dtype=dtype).tokenizer
