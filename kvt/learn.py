"""learn(prefill, decode) -> a ridge mapper with k chosen by the CANONICAL rule.

Mirrors the original pipeline: fit a mapper for EVERY k candidate (default grid 1, 2, 4; no
early stop) on the train split of FineWeb, then select k with kvt.select_k on the disjoint
held-out selection split (task-agnostic): lowest boundary next-token NLL of the decode model on a
mapped prefix, ties by attention-output cosine, then mapping time. Reconstruction NRMSE is only
recorded as a diagnostic -- it never selects k. Results are cached on disk.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import sha256_file
from .calibration import CalibrationSpec, capture_content_cache, select_calibration_tokens
from .decode import _torch, empty_cuda
from .layer_selection import score_source_target_layer_matrix
from .mapper import (
    TransferMapArtifact,
    fit_heterofold_map,
    fit_transfer_map,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    save_mapper_artifact,
)
from .registry import FINEWEB, load_model, resolve
from . import store

_LAYER_SCORING_REGULARIZATION = 1e-6
_DEFAULT_K_CANDIDATES = (1, 2, 4)  # canonical grid (research config.py:54)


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


def _moments_mode() -> str:
    import os

    return os.environ.get("KVT_STAGE1_MOMENTS", "on").lower()


def moments_enabled() -> bool:
    """Stage-1 fits on an accelerator read off streamed float64 sufficient statistics (kvt/suffstats.py) unless
    ``KVT_STAGE1_MOMENTS=off`` (then: the former full-tensor fits on the fit device). ``force`` also uses them for a
    CPU fit device (CPU tests / debugging; a CPU fit is otherwise the original full-tensor fit, bit-identical)."""
    return _moments_mode() not in ("off", "0", "false", "no")


def _use_moments(device_type: str) -> bool:
    return _moments_mode() == "force" or (device_type != "cpu" and moments_enabled())


def _train_captures(prefill: str, decode: str, train_tokens: Any, *, stride: int, device: str,
                    dtype: str) -> tuple[Any, Any, Any, Any]:
    """Both models' content captures of the base docs through the shared capture store (kvt/capstore.py): each
    model is loaded (one at a time) only if its capture is not stored yet. Exact (the stored tensors ARE
    capture_content_cache's output)."""
    from .capstore import cached_capture

    src_k, src_v = cached_capture(prefill, train_tokens, stride=stride, dtype=dtype, device=device)
    tgt_k, tgt_v = cached_capture(decode, train_tokens, stride=stride, dtype=dtype, device=device)
    if src_k.shape[1] != tgt_k.shape[1] or src_k.shape[3] != tgt_k.shape[3]:
        # KV-head counts may differ (q25-1.5B/3B: 2, 7B: 4, target 72B: 8); the mapper
        # flattens all source heads, so only batch and token axes must agree.
        raise ValueError(
            f"prefill/decode caches disagree on (batch, seq) "
            f"{tuple(src_k.shape[1:4])} vs {tuple(tgt_k.shape[1:4])}"
        )
    return src_k, src_v, tgt_k, tgt_v


def shuffle_doc_rows(t: Any, n_docs: int) -> Any:
    """Null-map control (pair_shuffle="cross_doc"): the capture rows [..., seq_total, d] (dim 3) of EQUAL-sized
    document blocks reordered so block i holds document (i + 1) mod n's rows (kvt.distill.pair_partner)."""
    from .distill import pair_partner

    torch = _torch()
    rows = int(t.shape[3])
    if rows % n_docs:
        raise ValueError(f"pair_shuffle: {rows} capture rows do not split into {n_docs} equal documents")
    r = rows // n_docs
    idx = torch.cat([torch.arange(p * r, (p + 1) * r) for p in pair_partner(n_docs)])
    return t.index_select(3, idx)


def _stage1_moments(prefill: str, decode: str, train_tokens: Any, *, stride: int, device: str, dtype: str,
                    stats_device: Any, pair_shuffle: str = "none") -> tuple[Any, Any]:
    """(K, V) float64 sufficient statistics of the base docs on ``stats_device``: captures from the store (host
    memory-mapped), streamed in row chunks (``KVT_SUFFSTATS_CHUNK_ROWS``, default 4096). ``pair_shuffle="cross_doc"``
    (null-map control): the target rows of doc d are those of doc (d + 1) mod n (equal-length docs only)."""
    import os
    import time

    from .suffstats import MomentAccumulator, accumulate_kv_moments

    src_k, src_v, tgt_k, tgt_v = _train_captures(prefill, decode, train_tokens, stride=stride, device=device,
                                                 dtype=dtype)
    if pair_shuffle == "cross_doc":
        if len({len(t) for t in train_tokens}) != 1:
            raise ValueError("pair_shuffle: the base docs must have equal lengths")
        tgt_k, tgt_v = shuffle_doc_rows(tgt_k, len(train_tokens)), shuffle_doc_rows(tgt_v, len(train_tokens))
        print(f"learn {prefill}->{decode}: pair_shuffle=cross_doc -- stage-1 target rows of doc d = doc (d+1) mod "
              f"{len(train_tokens)}", flush=True)
    need = MomentAccumulator.bytes_for(source_layers=src_k.shape[0], target_layers=tgt_k.shape[0],
                                       kv_heads=src_k.shape[2], source_dim=src_k.shape[4],
                                       target_dim=tgt_k.shape[4])
    print(f"learn {prefill}->{decode}: stage-1 sufficient statistics ({src_k.shape[3]} rows, "
          f"{2 * need / 1e9:.1f} GB float64 K+V on {stats_device})", flush=True)
    start = time.time()
    acc_k, acc_v = accumulate_kv_moments(src_k, src_v, tgt_k, tgt_v, device=stats_device,
                                         chunk_rows=int(os.environ.get("KVT_SUFFSTATS_CHUNK_ROWS", "4096")))
    print(f"learn {prefill}->{decode}: statistics in {time.time() - start:.0f}s", flush=True)
    return acc_k, acc_v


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
    standardize: bool = False,
    reuse: bool = True,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    calibration: CalibrationSpec,
    fit_device: str | None = None,
    map_method: str = "ridge",
    calibrate: bool = True,
    attn_calib_config: Any = None,
    distill_config: Any = None,
    seed: int | None = None,
) -> LearnedMapper:
    """Fit (or reuse) a mapper for prefill(A)->decode(B) (ridge / rwridge: k selected on the held-out selection docs).

    ``map_method``:

    * ``"ridge"`` (centered ridge, reconstruction MSE): every candidate in ``k_candidates`` is fit and the
      canonical rule (kvt.select_k) picks k; pass ``k`` to force a fixed value (skips selection).
    * ``"heterofold"`` (closed-form Recolor moment match + optional rank-16 attention-output calibration):
      NO k selection -- the paper's fixed source neighbourhood {pi-4, pi, pi+4} per target layer, one map
      recorded under the sentinel k = 0 (``_HETEROFOLD_K``); calibrated unless ``calibrate=False``. ``k`` is refused.
    * ``"ridge_distill"`` (KVLingo): relative-depth ridge base (band ``DistillConfig.nu``, ``selected_k = nu``),
      then self-distillation unless ``calibrate=False``. ``k`` is refused.
    * ``"rwridge"``: retrieval-weighted ridge (archived method); same features and k selection as ridge.
    """

    if prefill == decode:
        raise ValueError("learn() needs distinct prefill and decode models (A != B)")
    if map_method not in {"ridge", "heterofold", "ridge_distill", "rwridge"}:
        raise ValueError("map_method must be 'ridge', 'heterofold', 'ridge_distill', or 'rwridge'")
    spec = calibration  # required: the base documents and their stride are never assumed
    if seed is not None:  # reproducible learned stages (adapter init, batch order); None = legacy unseeded behaviour
        import random

        import numpy as np

        torch_ = _torch()
        random.seed(seed)
        np.random.seed(seed)
        torch_.manual_seed(seed)
        torch_.cuda.manual_seed_all(seed)
    if map_method == "heterofold":
        if k is not None:
            raise ValueError("heterofold uses the paper's fixed 3-layer neighborhood; --k does not apply")
        return _learn_heterofold(
            prefill, decode, spec=spec, ridge_lambda=ridge_lambda, standardize=standardize,
            reuse=reuse, device=device, dtype=dtype, calibrate=calibrate,
            attn_calib_config=attn_calib_config, fit_device=fit_device,
        )
    if map_method == "ridge_distill":
        if k is not None:
            raise ValueError("ridge_distill picks source layers by relative depth with band nu "
                             "(DistillConfig.nu); --k does not apply")
        return _learn_ridge_distill(
            prefill, decode, spec=spec, ridge_lambda=ridge_lambda, standardize=standardize,
            reuse=reuse, device=device, dtype=dtype, fit_device=fit_device, calibrate=calibrate,
            distill_config=distill_config,
        )
    if map_method == "rwridge":  # weights come from queries >= min_gap tokens after the key
        from .rwridge import DEFAULT_RW_CONFIG

        if spec.sequence_length <= DEFAULT_RW_CONFIG.min_gap:
            raise ValueError(f"rwridge needs calibration docs longer than min_gap={DEFAULT_RW_CONFIG.min_gap} "
                             f"tokens (got {spec.sequence_length}); use e.g. --calibration fineweb-16k-s16")
    calib_key = spec.key()
    candidates = (k,) if k is not None else tuple(k_candidates)
    source_pin = resolve(prefill)
    target_pin = resolve(decode)
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=standardize,
                   calib_key=calib_key, method=map_method)

    def _select(models: Any = None) -> LearnedMapper:
        # Pick the best among the requested candidates (or the specific k) from cache.
        if k is not None:
            rec = store.find(prefill, decode, k=k, **find_kw)
        else:  # canonical selection: held-out boundary NLL (+ attention cosine), never reconstruction error
            from .select_k import select_k

            chosen = select_k(prefill, decode, candidates=candidates, calibration=spec,
                              device=device, dtype=dtype, map_method=map_method, models=models)
            rec = store.find(prefill, decode, k=chosen["selected_k"], **find_kw)
        if rec is None:
            raise RuntimeError("mapper selection found no cached candidate")
        return LearnedMapper(load_mapper_artifact(rec.path, device=device), prefill, decode, rec.k, rec.path)

    cached_ks = store.cached_ks(prefill, decode, **find_kw) if reuse else set()
    missing = [c for c in candidates if c not in cached_ks]
    if not missing:  # every requested k already fitted -> no models loaded (unless select_k must score them)
        selected = _select()
        if k is None:  # an interrupted fit of this slot left resume state: the decision is stored now
            from .resume import clear_slot

            clear_slot(prefill, decode, store.selection_path(prefill, decode, **find_kw))
        return selected

    torch = _torch()
    train_tokens, selection_tokens = select_calibration_tokens(spec, _tokenizer(prefill, device, dtype))
    fit_dev = torch.device(fit_device or device)
    if map_method == "ridge" and _use_moments(fit_dev.type):
        return _learn_ridge_from_moments(
            prefill, decode, spec=spec, candidates=candidates, missing=missing, cached_ks=cached_ks,
            ridge_lambda=ridge_lambda, standardize=standardize, device=device, dtype=dtype, stats_device=fit_dev,
            train_tokens=train_tokens, selection_tokens=selection_tokens, source_pin=source_pin,
            target_pin=target_pin, find_kw=find_kw, select=_select)

    # Capture source (train strided + selection full), free; then target; then fit (models freed).
    # Train captures come from the shared capture store (exact); selection docs are captured here at stride 1.
    src_train_k, src_train_v, tgt_train_k, tgt_train_v = _train_captures(
        prefill, decode, train_tokens, stride=spec.capture_stride, device=device, dtype=dtype)
    source = load_model(prefill, device=device, dtype=dtype)
    src_sel_k, src_sel_v = capture_content_cache(source.model, selection_tokens, stride=1, dtype=dtype)
    del source
    empty_cuda()
    target = load_model(decode, device=device, dtype=dtype)
    tgt_sel_k, tgt_sel_v = capture_content_cache(target.model, selection_tokens, stride=1, dtype=dtype)
    rw_weights = None
    if map_method == "rwridge":  # B's own long-range attention mass on the SAME train docs/stride grid
        from .rwridge import retrieval_sample_weights

        rw_weights = retrieval_sample_weights(target.model, train_tokens, stride=spec.capture_stride)
    del target
    empty_cuda()

    # Captures run on `device`; the ridge fit + held-out scoring can run elsewhere (e.g. CPU RAM
    # for large calibration sets that don't fit beside the GPU's working set).
    dev = torch.device(fit_device or device)
    src_train_k, src_train_v = src_train_k.to(dev), src_train_v.to(dev)
    tgt_train_k, tgt_train_v = tgt_train_k.to(dev), tgt_train_v.to(dev)
    src_sel_k, src_sel_v = src_sel_k.to(dev), src_sel_v.to(dev)
    tgt_sel_k, tgt_sel_v = tgt_sel_k.to(dev), tgt_sel_v.to(dev)

    if (src_train_k.shape[1] != tgt_train_k.shape[1]
            or src_train_k.shape[3] != tgt_train_k.shape[3]):
        # KV-head counts may differ (see _train_captures); batch and token axes must agree.
        raise ValueError(
            f"prefill/decode caches disagree on (batch, seq) "
            f"{tuple(src_train_k.shape[1:4])} vs {tuple(tgt_train_k.shape[1:4])}"
        )

    scores = score_source_target_layer_matrix(
        src_train_k, src_train_v, tgt_train_k, tgt_train_v, regularization=_LAYER_SCORING_REGULARIZATION
    )

    # Fit every missing candidate (no early stop, as in the original pipeline). Held-out NRMSE
    # is stored as a diagnostic only; selection is canonical (select_k) below.
    for candidate in sorted(candidates):
        if candidate in cached_ks:
            rec_c = store.find(prefill, decode, k=candidate, **find_kw)
            nrmse = rec_c.nrmse if rec_c else float("inf")
        else:
            if map_method == "rwridge":  # same features/targets/top-k as ridge; weighted per-head solve
                from .rwridge import fit_rwridge_map

                artifact = fit_rwridge_map(
                    src_train_k, src_train_v, tgt_train_k, tgt_train_v, rw_weights.to(dev),
                    layer_scores=scores, k=candidate, ridge_lambda=ridge_lambda, solve_dtype="float32",
                    standardize=standardize,
                    source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                    target_model_id=target_pin.model_id, target_revision=target_pin.revision,
                )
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
                    path=str(path), sha256=sha256_file(path), digest=artifact.digest(), method=map_method,
                )
            )
            print(f"learn {prefill}->{decode}: fit k={candidate} held-out NRMSE={nrmse:.4f}")
    selected = _select()
    print(f"learn {prefill}->{decode}: SELECTED k={selected.selected_k}")
    return selected


def _learn_ridge_from_moments(
    prefill: str, decode: str, *, spec: CalibrationSpec, candidates: tuple[int, ...], missing: list[int],
    cached_ks: set, ridge_lambda: float, standardize: bool, device: str, dtype: str, stats_device: Any,
    train_tokens: Any, selection_tokens: Any, source_pin: Any, target_pin: Any, find_kw: dict, select: Any,
) -> LearnedMapper:
    """GPU ridge stage 1 from streamed sufficient statistics (instructions/1013_code.md item 1): one capture pass
    (shared store) -> float64 moments on ``stats_device`` -> layer scores (same probes, float SST) and the fit of
    every missing k (same λ, float32 solve) -> statistics freed -> both models loaded once for the per-doc held-out
    NRMSE (diagnostic) and the canonical k selection (select_k reuses the loaded models). Equal to the full-tensor
    GPU path to float tolerance.

    Crash-resumable (kvt/resume.py): each fitted k is written to its store path right after its fit and registered
    in the slot's resume state; the held-out NRMSE is checkpointed per doc; the manifest records follow the NRMSE as
    before. A re-run of the same slot (same docs, settings, GPU model) reloads the registered mappers (sha256 +
    digest checked) instead of re-accumulating the statistics and refitting, continues the NRMSE from the last
    finished doc and select_k from its per-(k, doc) checkpoint. The resume state is deleted once the decision is
    stored."""
    from .layer_selection import RIDGE_SCORER, score_layer_matrix_from_moments
    from .mapper import fit_transfer_map_from_moments
    from .resume import ResumeState, crash_point, device_identity, slot_name, tokens_sha
    from .select_k import heldout_nrmse, load_pair
    from .suffstats import SCHEME

    torch = _torch()
    sel_path = store.selection_path(prefill, decode, **find_kw)
    rs = ResumeState(prefill, decode, slot_name(sel_path), {
        "kind": "ridge-stage1-moments", "slot": sel_path.name, "train_sha": tokens_sha(train_tokens),
        "selection_sha": tokens_sha(selection_tokens), "stage1_stats": SCHEME, "ridge_scorer": RIDGE_SCORER,
        "stats_device": torch.device(stats_device).type, "capture_gpu": device_identity(device), "dtype": dtype,
        "source_revision": source_pin.revision, "target_revision": target_pin.revision,
        "torch": torch.__version__.split("+")[0]})
    fitted, digests, shas = {}, {}, {}
    for candidate in sorted(missing):  # fitted by a crashed run of this slot -> reuse
        art = rs.load_artifact(f"k{candidate}", device="cpu")  # where a fresh fit's tensors live
        if art is not None:
            entry = rs.artifact_entry(f"k{candidate}")
            fitted[candidate], digests[candidate], shas[candidate] = art, entry["digest"], entry["sha256"]
            print(f"learn {prefill}->{decode}: k={candidate} already fitted by an interrupted run of this slot "
                  f"(digest {entry['digest'][:12]}) -> reused", flush=True)
    todo = [c for c in sorted(missing) if c not in fitted]
    if todo:
        acc_k, acc_v = _stage1_moments(prefill, decode, train_tokens, stride=spec.capture_stride, device=device,
                                       dtype=dtype, stats_device=stats_device)
        scores = score_layer_matrix_from_moments(acc_k, acc_v, regularization=_LAYER_SCORING_REGULARIZATION)
        for candidate in todo:
            artifact = fit_transfer_map_from_moments(
                acc_k, acc_v, layer_scores=scores, k=candidate, ridge_lambda=ridge_lambda, solve_dtype="float32",
                standardize=standardize, source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            )
            path = store.mapper_path(prefill, decode, k=candidate, **find_kw)
            save_mapper_artifact(artifact, path)  # the file the manifest records after the NRMSE (as before)
            fitted[candidate], digests[candidate], shas[candidate] = artifact, artifact.digest(), sha256_file(path)
            rs.register_artifact(f"k{candidate}", path, shas[candidate], digests[candidate])
            crash_point(f"ridge:fit{candidate}")
        del acc_k, acc_v
        empty_cuda()
    models = load_pair(prefill, decode, device=device, dtype=dtype)
    nrmses = heldout_nrmse(models, selection_tokens, fitted, device=device, dtype=dtype, resume=rs, digests=digests)
    for candidate in sorted(missing):
        path = store.mapper_path(prefill, decode, k=candidate, **find_kw)
        store.record(
            store.MapperRecord(
                prefill=prefill, decode=decode, k=candidate, nrmse=nrmses[candidate], ridge_lambda=ridge_lambda,
                capture_stride=spec.capture_stride, standardize=standardize, calib_key=spec.key(),
                source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                target_model_id=target_pin.model_id, target_revision=target_pin.revision,
                path=str(path), sha256=shas[candidate], digest=digests[candidate], method="ridge",
            )
        )
        print(f"learn {prefill}->{decode}: fit k={candidate} (sufficient statistics) held-out "
              f"NRMSE={nrmses[candidate]:.4f}")
    del fitted
    selected = select(models=models)
    del models
    empty_cuda()
    rs.clear()  # the decision is stored; select_k's own per-(k, doc) checkpoint stays next to the selection file
    print(f"learn {prefill}->{decode}: SELECTED k={selected.selected_k}")
    return selected


def _learn_ridge_distill(
    prefill: str,
    decode: str,
    *,
    spec: CalibrationSpec,
    ridge_lambda: float,
    standardize: bool,
    reuse: bool,
    device: str,
    dtype: str,
    fit_device: str | None,
    calibrate: bool,
    distill_config: Any,
) -> LearnedMapper:
    """KV-Lingo ``ridge_distill``. Stage 1 fits a ridge base (``DistillConfig.center_ridge``: False = the paper's
    uncentered no-bias map, ``kvt.distill``'s uncentered solve; True = :func:`kvt.mapper.fit_transfer_map`'s centered
    ridge) but assigns each target layer's source layers by the paper's RELATIVE-DEPTH scheme
    (:func:`kvt.layer_selection.relative_depth_scores`) with a band width ``nu`` (``DistillConfig.nu``) -- NOT the repo's R²/boundary-NLL k-selection. Stage 2 self-distils
    that base (logit-KL, :func:`kvt.distill.distill_artifact`). The result is recorded under the
    ``ridge_distill`` store namespace with its own selection JSON (``selected_k = nu``). With
    ``calibrate=False`` the relative-depth ridge base is kept as-is (no Stage 2)."""

    from .distill import DistillConfig, distill_artifact

    # ridge_distill always calibrates (both the ridge base and the self-distillation) on FineWeb
    # generic text -- never an eval-adjacent dataset (e.g. the QuALITY-train 'quality-4k' preset).
    # Sole exception: the explicit eval-matched long-QA corpus (kvt/evalmatched.py), an opt-in experiment.
    from .evalmatched import is_evalmatched
    from .task_corpus import is_task

    if spec.dataset.dataset_id != FINEWEB.dataset_id and not is_evalmatched(spec.dataset) and not is_task(spec.dataset):
        raise ValueError(
            f"ridge_distill calibrates only on FineWeb (generic text), never eval-adjacent data; "
            f"got calibration dataset {spec.dataset.dataset_id!r}. Use a fineweb-* calibration preset."
        )

    cfg = DistillConfig.resolve(distill_config)
    nu = cfg.nu
    from .distill import resolve_layer_override

    layer_override = resolve_layer_override(cfg)  # 1016_warp: explicit per-target-layer source layers
    if layer_override is not None and cfg.base_fit != "ridge":
        raise ValueError("layer_override applies to the relative-depth ridge base only (base_fit='ridge')")
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=standardize,
                   calib_key=spec.key(), method="ridge_distill")
    sel_path = store.selection_path(prefill, decode, **find_kw)
    if reuse:  # reuse a completed ridge_distill run (distilled, or base-only if --no-calibrate)
        existing = store.find(prefill, decode, **find_kw)
        if existing is not None:
            try:
                stored_distilled = bool(json.loads(sel_path.read_text()).get("distilled"))
            except (json.JSONDecodeError, OSError):
                stored_distilled = False
            done = stored_distilled if calibrate else True
            if not calibrate and stored_distilled:  # base-only requested, but this key holds a DISTILLED mapper
                raise ValueError(
                    f"{prefill}->{decode} ridge_distill slot {spec.key()} holds a distilled mapper but --no-calibrate "
                    "was requested (same key, different run). Use a store tag naming the base-only run "
                    "(e.g. kv_..._nod) or a typed RunConfig.")
            if done:
                art = load_mapper_artifact(existing.path, device=device)
                return LearnedMapper(art, prefill, decode, existing.k, existing.path)

    # Stage 1: capture content caches (as the ridge path does) and fit the base with RELATIVE-DEPTH
    # source-layer assignment (band width nu). Ridge solve uncentered unless cfg.center_ridge (kvt.distill).
    # The base is shared by every learned-stage variant on the same base docs -> kvt/basecache.py.
    from . import basecache

    torch = _torch()
    source_pin, target_pin = resolve(prefill), resolve(decode)
    train_tokens, selection_tokens = select_calibration_tokens(spec, _tokenizer(prefill, device, dtype))
    fit_dev = torch.device(fit_device or device)
    use_moments = _use_moments(fit_dev.type)
    bkey, bfields = basecache.base_key("ridge_distill_base", prefill, decode, spec, ridge_lambda=ridge_lambda,
                                       standardize=standardize, dtype=dtype,
                                       fit_device_type=fit_dev.type,
                                       tokens_sha=basecache.tokens_digest(train_tokens, selection_tokens),
                                       nu=nu, center_ridge=cfg.center_ridge, **_stats_knob(use_moments),
                                       # hashed only when set away from the default: existing keys unchanged
                                       **({"base_fit": cfg.base_fit} if cfg.base_fit != "ridge" else {}),
                                       **({"pair_shuffle": cfg.pair_shuffle}
                                          if getattr(cfg, "pair_shuffle", "none") != "none" else {}),
                                       **_override_knob(layer_override))
    cached = basecache.load("ridge_distill_base", prefill, decode, bkey)
    if cached is not None:
        base, bmeta = cached
        nrmse = float(bmeta["heldout_nrmse"])
        print(f"learn {prefill}->{decode}: ridge_distill base from cache {bkey} (held-out NRMSE={nrmse:.4f})")
    else:
        rs = _base_resume("ridge_distill_base", prefill, decode, bkey, bfields, use_moments)
        if cfg.base_fit == "recolor":  # 1016_recolor_base: HeteroFold Recolor moment-matching stage 1
            base, nrmse = _fit_recolor_distill_stage(prefill, decode, spec=spec, device=device, dtype=dtype,
                                                     fit_device=fit_device, source_pin=source_pin,
                                                     target_pin=target_pin, train_tokens=train_tokens,
                                                     selection_tokens=selection_tokens, use_moments=use_moments,
                                                     resume=rs)
        else:
            base, nrmse = _fit_relative_depth_stage(prefill, decode, spec=spec, cfg=cfg, nu=nu,
                                                    ridge_lambda=ridge_lambda,
                                                    standardize=standardize, device=device, dtype=dtype,
                                                    fit_device=fit_device, source_pin=source_pin,
                                                    target_pin=target_pin,
                                                    train_tokens=train_tokens, selection_tokens=selection_tokens,
                                                    use_moments=use_moments, resume=rs,
                                                    layer_override=layer_override)
        basecache.save("ridge_distill_base", prefill, decode, bkey, base, bfields, heldout_nrmse=nrmse)
        if rs is not None:
            rs.clear()

    # Stage 2: self-distil the relative-depth ridge base (unless --no-calibrate -> keep the base).
    distill_resume: list = []  # distillation crash-resume state: deleted once the artifact is saved (below)
    if calibrate:
        artifact = distill_artifact(
            prefill, decode, base, k=nu, calibration=spec, device=device, dtype=dtype, config=cfg,
            keep_resume=distill_resume,
        )
    else:
        artifact = dataclasses.replace(base, metadata={**base.metadata, "fit": "ridge_distill",
                                                        "stage": "base"})
    improved = artifact.metadata.get("distill_improved") != "false"  # false => best == ridge base

    path = store.mapper_path(prefill, decode, k=nu, **find_kw)
    save_mapper_artifact(artifact, path)
    store.record(store.MapperRecord(
        prefill=prefill, decode=decode, k=nu, nrmse=nrmse, ridge_lambda=ridge_lambda,
        capture_stride=spec.capture_stride, standardize=standardize, calib_key=spec.key(),
        source_model_id=source_pin.model_id, source_revision=source_pin.revision,
        target_model_id=target_pin.model_id, target_revision=target_pin.revision,
        path=str(path), sha256=sha256_file(path), digest=artifact.digest(), method="ridge_distill",
    ))
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text(json.dumps({
        "selection_rule": f"ridge_distill: relative-depth source-layer assignment (nu={nu}), "
                          "then KV-Lingo logit-KL self-distillation",
        "calibration": spec.key(), "selected_k": nu, "selected_path": str(path),
        "selected_digest": artifact.digest(), "distilled": bool(calibrate),
        "distill_improved_over_ridge": bool(improved) if calibrate else None,
    }, indent=1))
    for drs in distill_resume:
        drs.clear()
    if calibrate and not improved:
        print(f"learn {prefill}->{decode}: ridge_distill WARNING: self-distillation did NOT beat the "
              f"ridge base on held-out KL; the selected map IS the undistilled relative-depth ridge "
              f"base (checkpoint step -1).", flush=True)
    print(f"learn {prefill}->{decode}: ridge_distill nu={nu} "
          f"{'DISTILLED' if calibrate else 'BASE'} -> digest {artifact.digest()[:12]}", flush=True)
    return LearnedMapper(artifact, prefill, decode, nu, str(path))



def _override_knob(layer_override: dict[int, tuple[int, ...]] | None) -> dict[str, str]:
    """Base-cache / resume key knob for the 1016 warped-window arm: hashed only when an override is active, so
    every existing (relative-depth) base key is unchanged. The digest pins the EXACT per-layer assignment."""
    if layer_override is None:
        return {}
    import hashlib as _hashlib
    import json as _json

    canon = {str(t): list(layer_override[t]) for t in sorted(layer_override)}
    return {"layer_override": _hashlib.sha256(_json.dumps(canon, sort_keys=True).encode()).hexdigest()[:16]}


def _stage1_scores(n_src: int, n_tgt: int, nu: int, layer_override: dict[int, tuple[int, ...]] | None) -> Any:
    """Stage-1 layer scores: the explicit override (first nu listed layers per target) when given, else the
    paper's relative-depth band."""
    from .layer_selection import override_layer_scores, relative_depth_scores

    if layer_override is not None:
        return override_layer_scores(layer_override, n_src, n_tgt, k=nu)
    return relative_depth_scores(n_src, n_tgt)


def _fit_relative_depth_stage(prefill: str, decode: str, *, spec: CalibrationSpec, cfg: Any, nu: int,
                              ridge_lambda: float, standardize: bool, device: str, dtype: str,
                              fit_device: str | None, source_pin: Any, target_pin: Any, train_tokens: Any,
                              selection_tokens: Any, use_moments: bool = False,
                              resume: Any = None,
                              layer_override: dict[int, tuple[int, ...]] | None = None) -> tuple[Any, float]:
    """KVLingo stage 1: capture both models on the (already selected) base docs and fit the relative-depth ridge
    base (or, with ``layer_override``, the 1016 warped-window base: each target layer's nu source layers come from
    the explicit per-target-layer assignment instead of the proportional-depth band). Returns (base artifact,
    held-out NRMSE). Frees every capture before returning.

    ``use_moments`` (accelerator fit device): the base is read off streamed float64 sufficient statistics on the fit
    device and the held-out NRMSE is computed one selection doc at a time (float tolerance vs the full-tensor fit)."""
    from .distill import fit_relative_depth_base

    torch = _torch()
    if use_moments:
        base = resume.load_artifact("base") if resume is not None else None
        if base is not None:
            print(f"learn {prefill}->{decode}: ridge_distill base already fitted by an interrupted run -> reused",
                  flush=True)
        else:
            acc_k, acc_v = _stage1_moments(prefill, decode, train_tokens, stride=spec.capture_stride, device=device,
                                           dtype=dtype, stats_device=torch.device(fit_device or device),
                                           pair_shuffle=getattr(cfg, "pair_shuffle", "none"))
            n_src, n_tgt = acc_k.source_layers, acc_k.target_layers
            if not 1 <= nu <= n_src:
                raise ValueError(f"DistillConfig.nu must satisfy 1 <= nu <= {n_src} (source layers), got {nu}")
            base = fit_relative_depth_base(
                None, None, None, None, layer_scores=_stage1_scores(n_src, n_tgt, nu, layer_override), k=nu,
                ridge_lambda=ridge_lambda, standardize=standardize, center=cfg.center_ridge,
                source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                target_model_id=target_pin.model_id, target_revision=target_pin.revision, moments=(acc_k, acc_v),
            )
            base = dataclasses.replace(base, metadata={
                **base.metadata,
                "layer_scheme": "override" if layer_override is not None else "relative-depth",
                "nu": str(nu), "center_ridge": str(cfg.center_ridge), **_override_knob(layer_override)})
            del acc_k, acc_v
            empty_cuda()
            if resume is not None:
                resume.save_artifact("base", base)
        return base, _base_heldout_nrmse(prefill, decode, base, selection_tokens, device=device, dtype=dtype,
                                         resume=resume)
    if getattr(cfg, "pair_shuffle", "none") != "none":
        raise NotImplementedError("pair_shuffle: only the streamed-moments stage 1 (accelerator fit device)")
    src_train_k, src_train_v, tgt_train_k, tgt_train_v = _train_captures(
        prefill, decode, train_tokens, stride=spec.capture_stride, device=device, dtype=dtype)
    source = load_model(prefill, device=device, dtype=dtype)
    src_sel_k, src_sel_v = capture_content_cache(source.model, selection_tokens, stride=1, dtype=dtype)
    del source
    empty_cuda()
    target = load_model(decode, device=device, dtype=dtype)
    tgt_sel_k, tgt_sel_v = capture_content_cache(target.model, selection_tokens, stride=1, dtype=dtype)
    del target
    empty_cuda()

    dev = torch.device(fit_device or device)
    src_train_k, src_train_v = src_train_k.to(dev), src_train_v.to(dev)
    tgt_train_k, tgt_train_v = tgt_train_k.to(dev), tgt_train_v.to(dev)
    src_sel_k, src_sel_v = src_sel_k.to(dev), src_sel_v.to(dev)
    tgt_sel_k, tgt_sel_v = tgt_sel_k.to(dev), tgt_sel_v.to(dev)

    n_src, n_tgt = int(src_train_k.shape[0]), int(tgt_train_k.shape[0])
    if not 1 <= nu <= n_src:
        raise ValueError(f"DistillConfig.nu must satisfy 1 <= nu <= {n_src} (source layers), got {nu}")
    scores = _stage1_scores(n_src, n_tgt, nu, layer_override)
    base = fit_relative_depth_base(
        src_train_k, src_train_v, tgt_train_k, tgt_train_v, layer_scores=scores, k=nu,
        ridge_lambda=ridge_lambda, standardize=standardize, center=cfg.center_ridge,
        source_model_id=source_pin.model_id, source_revision=source_pin.revision,
        target_model_id=target_pin.model_id, target_revision=target_pin.revision,
    )
    base = dataclasses.replace(base, metadata={
        **base.metadata,
        "layer_scheme": "override" if layer_override is not None else "relative-depth",
        "nu": str(nu), "center_ridge": str(cfg.center_ridge), **_override_knob(layer_override)})
    nrmse = _heldout_nrmse(base, src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v)
    # Stage 1 is done with its captures: free them (on --fit-device, default the GPU) before Stage 2 loads
    # both models -- at a 16k/32k base they are tens of GB (selection docs are captured at stride 1).
    del src_train_k, src_train_v, tgt_train_k, tgt_train_v, src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v
    empty_cuda()
    return base, nrmse

def _fit_recolor_distill_stage(prefill: str, decode: str, *, spec: CalibrationSpec, device: str, dtype: str,
                               fit_device: str | None, source_pin: Any, target_pin: Any, train_tokens: Any,
                               selection_tokens: Any, use_moments: bool = False,
                               resume: Any = None) -> tuple[Any, float]:
    """KVLingo stage 1 variant (DistillConfig.base_fit='recolor'): the HeteroFold Recolor moment-matching base
    (kvt.mapper.fit_heterofold_map[_from_moments], fixed 3-layer alignment neighbourhood) in place of the
    relative-depth ridge. The artifact is the same TransferMapArtifact format (per-layer LinearHeadMaps with
    x_mean/coef/y_mean), so distill_artifact's reconstruct_layer_affine consumes it unchanged. Metadata is
    retagged as a ridge_distill stage-1 base for provenance."""
    from .mapper import fit_heterofold_map

    torch = _torch()
    if use_moments:
        from .mapper import fit_heterofold_map_from_moments

        artifact = resume.load_artifact("base") if resume is not None else None
        if artifact is not None:
            print(f"learn {prefill}->{decode}: ridge_distill Recolor base already fitted by an interrupted run "
                  "-> reused", flush=True)
        else:
            acc_k, acc_v = _stage1_moments(prefill, decode, train_tokens, stride=spec.capture_stride, device=device,
                                           dtype=dtype, stats_device=torch.device(fit_device or device))
            artifact = fit_heterofold_map_from_moments(
                acc_k, acc_v, radius=4, solve_dtype="float32",
                source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            )
            artifact = dataclasses.replace(artifact, metadata={**artifact.metadata, "fit": "ridge_distill",
                                                               "stage": "base", "base_fit": "recolor"})
            del acc_k, acc_v
            empty_cuda()
            if resume is not None:
                resume.save_artifact("base", artifact)
        return artifact, _base_heldout_nrmse(prefill, decode, artifact, selection_tokens, device=device, dtype=dtype,
                                             resume=resume)
    src_train_k, src_train_v, tgt_train_k, tgt_train_v = _train_captures(
        prefill, decode, train_tokens, stride=spec.capture_stride, device=device, dtype=dtype)
    source = load_model(prefill, device=device, dtype=dtype)
    src_sel_k, src_sel_v = capture_content_cache(source.model, selection_tokens, stride=1, dtype=dtype)
    del source
    empty_cuda()
    target = load_model(decode, device=device, dtype=dtype)
    tgt_sel_k, tgt_sel_v = capture_content_cache(target.model, selection_tokens, stride=1, dtype=dtype)
    del target
    empty_cuda()
    artifact = fit_heterofold_map(
        src_train_k, src_train_v, tgt_train_k, tgt_train_v, radius=4, solve_dtype="float32",
        stats_device=None,
        source_model_id=source_pin.model_id, source_revision=source_pin.revision,
        target_model_id=target_pin.model_id, target_revision=target_pin.revision,
    )
    artifact = dataclasses.replace(artifact, metadata={**artifact.metadata, "fit": "ridge_distill",
                                                       "stage": "base", "base_fit": "recolor"})
    del src_train_k, src_train_v, tgt_train_k, tgt_train_v
    nrmse = _heldout_nrmse(artifact, src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v)
    del src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v
    empty_cuda()
    return artifact, nrmse


def _base_heldout_nrmse(prefill: str, decode: str, base: Any, selection_tokens: Any, *, device: str, dtype: str,
                        resume: Any) -> float:
    """Held-out NRMSE of a stage-1 base, one selection doc at a time (checkpointed per doc when ``resume``)."""
    from .select_k import heldout_nrmse, load_pair

    entry = resume.artifact_entry("base") if resume is not None else None
    digests = {"base": entry["digest"] if entry else base.digest()} if resume is not None else None
    models = load_pair(prefill, decode, device=device, dtype=dtype)
    nrmse = heldout_nrmse(models, selection_tokens, {"base": base}, device=device, dtype=dtype, resume=resume,
                          digests=digests)["base"]
    del models
    empty_cuda()
    return nrmse


def _base_resume(kind: str, prefill: str, decode: str, bkey: str, bfields: dict, use_moments: bool) -> Any:
    """Resume state of a stage-1 base fit on the sufficient-statistics path (None otherwise: the full-tensor path
    holds every capture in memory and is not checkpointed). Keyed by the base-cache key (exact docs, settings, GPU)."""
    if not use_moments:
        return None
    from .resume import ResumeState

    return ResumeState(prefill, decode, f"{kind}-{bkey}", {**bfields, "base_key": bkey})


def _stats_knob(use_moments: bool) -> dict[str, str]:
    """Base-cache key knob: bases read off sufficient statistics never mix with full-tensor fits (float tolerance)."""
    from .suffstats import SCHEME

    return {"stage1_stats": SCHEME} if use_moments else {}


_HETEROFOLD_K = 0  # sentinel k for the single fixed-neighborhood heterofold map (no sweep)


def _learn_heterofold(
    prefill: str,
    decode: str,
    *,
    spec: CalibrationSpec,
    ridge_lambda: float,
    standardize: bool,
    reuse: bool,
    device: str,
    dtype: str,
    calibrate: bool,
    attn_calib_config: Any,
    fit_device: str | None = None,
) -> LearnedMapper:
    """Fit the HeteroFold mapper: ONE fixed 3-layer-neighborhood Recolor base (no k sweep, no
    canonical k selection), then the attention-output calibration. Writes a selection JSON (with
    the sentinel k=0) so the store / needle plot resolve the mapper exactly like a ridge one.

    The captures always stay in host RAM. With ``fit_device`` None or CPU the Recolor base is the
    original full-tensor CPU fit (bit-identical to before); with an accelerator ``fit_device``
    (e.g. ``cuda:0``) its sufficient statistics are streamed to that device in row chunks
    (``fit_heterofold_map(stats_device=...)``) -- far faster, equal to float tolerance."""

    source_pin, target_pin = resolve(prefill), resolve(decode)
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=standardize,
                   calib_key=spec.key(), method="heterofold")
    if reuse:
        existing = store.find(prefill, decode, **find_kw)  # reads selection JSON -> k=0
        sel_path = store.selection_path(prefill, decode, **find_kw)
        done = existing is not None
        if done:
            try:
                stored_calibrated = bool(json.loads(sel_path.read_text()).get("calibrated"))
            except (json.JSONDecodeError, OSError):
                stored_calibrated = False
            if calibrate:  # don't reuse a base that was never calibrated (e.g. a crashed run)
                done = stored_calibrated
            elif stored_calibrated:  # Recolor-only requested, but this key holds a CALIBRATED mapper
                raise ValueError(
                    f"{prefill}->{decode} heterofold slot {spec.key()} holds a calibrated mapper but --no-calibrate "
                    "was requested (same key, different run). Use a store tag that names the Recolor-only run "
                    "(e.g. hf_d50_nocal@<preset>) or a typed RunConfig.")
        if done:
            art = load_mapper_artifact(existing.path, device=device)
            return LearnedMapper(art, prefill, decode, existing.k, existing.path)

    from . import basecache

    torch = _torch()
    stats_device = None
    if fit_device is not None and torch.device(fit_device).type != "cpu":
        stats_device = torch.device(fit_device)
    # The Recolor base is shared by every calibration variant on the same base docs -> kvt/basecache.py.
    train_tokens, selection_tokens = select_calibration_tokens(spec, _tokenizer(prefill, device, dtype))
    use_moments = _use_moments("cpu" if stats_device is None else stats_device.type)
    if use_moments and stats_device is None:  # KVT_STAGE1_MOMENTS=force on a CPU fit
        stats_device = torch.device("cpu")
    bkey, bfields = basecache.base_key("heterofold_base", prefill, decode, spec, ridge_lambda=ridge_lambda,
                                       standardize=standardize, dtype=dtype,
                                       fit_device_type="cpu" if stats_device is None else stats_device.type,
                                       tokens_sha=basecache.tokens_digest(train_tokens, selection_tokens),
                                       radius=4, solve_dtype="float32", **_stats_knob(use_moments))
    cached = basecache.load("heterofold_base", prefill, decode, bkey)
    if cached is not None:
        artifact, bmeta = cached
        nrmse = float(bmeta["heldout_nrmse"])
        print(f"learn {prefill}->{decode}: heterofold Recolor base from cache {bkey} (held-out NRMSE={nrmse:.4f})")
    else:
        rs = _base_resume("heterofold_base", prefill, decode, bkey, bfields, use_moments)
        artifact, nrmse = _fit_recolor_stage(prefill, decode, spec=spec, device=device, dtype=dtype,
                                             stats_device=stats_device, source_pin=source_pin, target_pin=target_pin,
                                             train_tokens=train_tokens, selection_tokens=selection_tokens,
                                             use_moments=use_moments, resume=rs)
        basecache.save("heterofold_base", prefill, decode, bkey, artifact, bfields, heldout_nrmse=nrmse)
        if rs is not None:
            rs.clear()
    path = store.mapper_path(prefill, decode, k=_HETEROFOLD_K, **find_kw)
    save_mapper_artifact(artifact, path)
    store.record(store.MapperRecord(
        prefill=prefill, decode=decode, k=_HETEROFOLD_K, nrmse=nrmse, ridge_lambda=ridge_lambda,
        capture_stride=spec.capture_stride, standardize=standardize, calib_key=spec.key(),
        source_model_id=source_pin.model_id, source_revision=source_pin.revision,
        target_model_id=target_pin.model_id, target_revision=target_pin.revision,
        path=str(path), sha256=sha256_file(path), digest=artifact.digest(), method="heterofold",
    ))
    sel_path = store.selection_path(prefill, decode, **find_kw)
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text(json.dumps({
        "selection_rule": "heterofold: fixed 3-layer alignment neighborhood {pi-4, pi, pi+4} (no k sweep)",
        "calibration": spec.key(), "selected_k": _HETEROFOLD_K, "selected_path": str(path),
        "selected_digest": artifact.digest(), "heldout_nrmse": nrmse, "calibrated": False,
    }, indent=1))
    print(f"learn {prefill}->{decode}: heterofold Recolor base fit (held-out NRMSE={nrmse:.4f})")
    selected = LearnedMapper(artifact, prefill, decode, _HETEROFOLD_K, str(path))
    if calibrate:
        selected = _calibrate_selected(
            prefill, decode, selected, spec=spec, find_kw=find_kw, source_pin=source_pin,
            target_pin=target_pin, device=device, dtype=dtype, config=attn_calib_config,
        )
    return selected



def _fit_recolor_stage(prefill: str, decode: str, *, spec: CalibrationSpec, device: str, dtype: str,
                       stats_device: Any, source_pin: Any, target_pin: Any, train_tokens: Any,
                       selection_tokens: Any, use_moments: bool = False, resume: Any = None) -> tuple[Any, float]:
    """HeteroFold stage 1: capture both models on the (already selected) base docs and fit the Recolor base.
    Returns (base artifact, held-out NRMSE); frees every capture before returning.

    ``use_moments`` (accelerator ``stats_device``): Recolor is read off ONE float64 accumulation of the full
    sufficient statistics (instead of one streamed pass over the captures per target layer; same float64 moments),
    and the held-out NRMSE is computed one selection doc at a time."""
    if use_moments:
        from .mapper import fit_heterofold_map_from_moments

        artifact = resume.load_artifact("base") if resume is not None else None
        if artifact is not None:
            print(f"learn {prefill}->{decode}: Recolor base already fitted by an interrupted run -> reused", flush=True)
        else:
            acc_k, acc_v = _stage1_moments(prefill, decode, train_tokens, stride=spec.capture_stride, device=device,
                                           dtype=dtype, stats_device=stats_device)
            artifact = fit_heterofold_map_from_moments(
                acc_k, acc_v, radius=4, solve_dtype="float32",
                source_model_id=source_pin.model_id, source_revision=source_pin.revision,
                target_model_id=target_pin.model_id, target_revision=target_pin.revision,
            )
            del acc_k, acc_v
            empty_cuda()
            if resume is not None:
                resume.save_artifact("base", artifact)
        return artifact, _base_heldout_nrmse(prefill, decode, artifact, selection_tokens, device=device, dtype=dtype,
                                             resume=resume)
    src_train_k, src_train_v, tgt_train_k, tgt_train_v = _train_captures(
        prefill, decode, train_tokens, stride=spec.capture_stride, device=device, dtype=dtype)
    source = load_model(prefill, device=device, dtype=dtype)
    src_sel_k, src_sel_v = capture_content_cache(source.model, selection_tokens, stride=1, dtype=dtype)
    del source
    empty_cuda()
    target = load_model(decode, device=device, dtype=dtype)
    tgt_sel_k, tgt_sel_v = capture_content_cache(target.model, selection_tokens, stride=1, dtype=dtype)
    del target
    empty_cuda()

    artifact = fit_heterofold_map(
        src_train_k, src_train_v, tgt_train_k, tgt_train_v, radius=4, solve_dtype="float32",
        stats_device=stats_device,
        source_model_id=source_pin.model_id, source_revision=source_pin.revision,
        target_model_id=target_pin.model_id, target_revision=target_pin.revision,
    )
    # The train captures are not used past the base fit (calibration recaptures its own docs):
    # free them before the held-out scoring so its transients don't stack on ~100 GB of captures.
    del src_train_k, src_train_v, tgt_train_k, tgt_train_v
    if stats_device is not None:
        empty_cuda()
    nrmse = _heldout_nrmse(artifact, src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v)
    del src_sel_k, src_sel_v, tgt_sel_k, tgt_sel_v  # host RAM for the calibration captures (48 GiB at 32k)
    return artifact, nrmse

def _calibrate_selected(
    prefill: str,
    decode: str,
    selected: LearnedMapper,
    *,
    spec: CalibrationSpec,
    find_kw: dict,
    source_pin: Any,
    target_pin: Any,
    device: str,
    dtype: str,
    config: Any,
) -> LearnedMapper:
    """Apply attention-output calibration to the selected k's Recolor base, overwrite its mapper
    file, re-record it, and repoint the selection JSON at the calibrated digest."""

    from .attn_calib import calibrate_artifact

    # Read the base record BEFORE overwriting the file -- store.find checks the on-disk sha256,
    # which stops matching the moment we save the calibrated artifact over it.
    base_rec = store.find(prefill, decode, k=selected.selected_k, **find_kw)
    if base_rec is None:  # pragma: no cover - the base was just fitted and recorded
        raise RuntimeError("calibration lost the base mapper record")
    resume_states: list = []  # early-stopping resume state: deleted once the calibrated artifact is saved (below)
    calibrated = calibrate_artifact(
        prefill, decode, selected.artifact, k=selected.selected_k,
        calibration=spec, device=device, dtype=dtype, config=config, keep_resume=resume_states,
    )
    path = Path(selected.path)  # overwrite the selected-k mapper in place
    save_mapper_artifact(calibrated, path)
    store.record(dataclasses.replace(
        base_rec, path=str(path), sha256=sha256_file(path), digest=calibrated.digest(),
    ))
    sel_path = store.selection_path(prefill, decode, **find_kw)
    selection = json.loads(sel_path.read_text())
    selection["selected_digest"] = calibrated.digest()
    selection["selected_path"] = str(path)
    selection["calibrated"] = True
    sel_path.write_text(json.dumps(selection, indent=1))
    for rs in resume_states:
        rs.clear()
    print(f"learn {prefill}->{decode}: CALIBRATED selected k={selected.selected_k} "
          f"-> digest {calibrated.digest()[:12]}", flush=True)
    return LearnedMapper(calibrated, prefill, decode, selected.selected_k, str(path))


def _tokenizer(name: str, device: str, dtype: str) -> Any:
    # Only the tokenizer (no weights) for calibration selection: the same pinned files load_model uses.
    from .registry import load_tokenizer

    return load_tokenizer(name)
