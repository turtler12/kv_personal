"""learn(prefill, decode) -> a ridge mapper, fitting on FineWeb or reusing a cached one."""

from __future__ import annotations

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
    save_mapper_artifact,
)
from .registry import load_model, resolve
from . import store

_LAYER_SCORING_REGULARIZATION = 1e-6


@dataclass(frozen=True, slots=True)
class LearnedMapper:
    artifact: TransferMapArtifact
    prefill: str
    decode: str
    k: int
    path: str

    @property
    def source_layers_by_target(self) -> dict[int, tuple[int, ...]]:
        return {lm.target_layer: lm.source_layers for lm in self.artifact.layer_maps}


def learn(
    prefill: str,
    decode: str,
    *,
    k: int = 4,
    ridge_lambda: float = 0.01,
    capture_stride: int = 4,
    standardize: bool = False,  # matches the original config default
    reuse: bool = True,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    calibration: CalibrationSpec | None = None,
) -> LearnedMapper:
    """Return a ready mapper for prefill(A) -> decode(B); fit on FineWeb if not cached."""

    if prefill == decode:
        raise ValueError("learn() needs distinct prefill and decode models (A != B)")
    spec = calibration or CalibrationSpec(capture_stride=capture_stride)
    calib_key = spec.key()
    source_pin = resolve(prefill)
    target_pin = resolve(decode)

    if reuse:
        hit = store.find(
            prefill, decode, k=k, lam=ridge_lambda, stride=spec.capture_stride,
            standardize=standardize, calib_key=calib_key,
        )
        if hit is not None:
            artifact = load_mapper_artifact(hit.path, device=device)
            return LearnedMapper(artifact, prefill, decode, k, hit.path)

    torch = _torch()
    # Capture source, free it, then capture target — bounds peak VRAM to one model.
    source = load_model(prefill, device=device, dtype=dtype)
    tokens = select_calibration_tokens(spec, source.tokenizer)
    src_keys, src_values = capture_content_cache(
        source.model, tokens, stride=spec.capture_stride, dtype=dtype
    )
    del source
    empty_cuda()

    target = load_model(decode, device=device, dtype=dtype)
    tgt_keys, tgt_values = capture_content_cache(
        target.model, tokens, stride=spec.capture_stride, dtype=dtype
    )
    del target
    empty_cuda()

    if src_keys.shape[1:4] != tgt_keys.shape[1:4]:
        raise ValueError(
            "prefill/decode caches disagree on (batch, kv-heads, seq) "
            f"{tuple(src_keys.shape[1:4])} vs {tuple(tgt_keys.shape[1:4])}; "
            "same-family capture must use identical tokens and stride"
        )

    dev = torch.device(device)
    src_keys, src_values = src_keys.to(dev), src_values.to(dev)
    tgt_keys, tgt_values = tgt_keys.to(dev), tgt_values.to(dev)

    scores = score_source_target_layer_matrix(
        src_keys, src_values, tgt_keys, tgt_values, regularization=_LAYER_SCORING_REGULARIZATION
    )
    artifact = fit_transfer_map(
        src_keys,
        src_values,
        tgt_keys,
        tgt_values,
        layer_scores=scores,
        k=k,
        ridge_lambda=ridge_lambda,
        solve_dtype="float32",
        standardize=standardize,
        source_model_id=source_pin.model_id,
        source_revision=source_pin.revision,
        target_model_id=target_pin.model_id,
        target_revision=target_pin.revision,
    )
    path = store.mapper_path(
        prefill, decode, k=k, lam=ridge_lambda, stride=spec.capture_stride,
        standardize=standardize, calib_key=calib_key,
    )
    save_mapper_artifact(artifact, path)
    store.record(
        store.MapperRecord(
            prefill=prefill,
            decode=decode,
            k=k,
            ridge_lambda=ridge_lambda,
            capture_stride=spec.capture_stride,
            standardize=standardize,
            calib_key=calib_key,
            source_model_id=source_pin.model_id,
            source_revision=source_pin.revision,
            target_model_id=target_pin.model_id,
            target_revision=target_pin.revision,
            path=str(path),
            sha256=sha256_file(path),
            digest=artifact.digest(),
        )
    )
    # Reload on the requested device for immediate use (fit tensors were fp32 on GPU).
    artifact = load_mapper_artifact(str(path), device=device)
    return LearnedMapper(artifact, prefill, decode, k, str(path))
