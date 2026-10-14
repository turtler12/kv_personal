"""select_k: the CANONICAL k-selection rule of the original research pipeline
(research/router/research/real_kv_transfer/pipeline.py:657-818, `_select_mapper_candidate`).

For every candidate k (already-fitted mapper), on the held-out FineWeb selection docs (the same
disjoint split `learn()` holds out -- never the eval benchmarks):

  * map the source content cache of tokens [0, L-2) into the decode model (its RoPE re-applied),
  * decode token L-2 at position L-2 on that cache with the decode model,
  * NLL of token L-1  -> mean over docs = `mean_selection_nll`;
  * secondary: cosine between the decode model's last-position attention outputs (o_proj inputs)
    with the mapped cache vs its native forward over tokens[:-1], mean over layers then docs;
  * tertiary: mean mapping time.

selected = min(valid, key=(mean_selection_nll, -mean_attention_output_cosine, mean_mapping_ms, k)).
No early stopping; a non-finite NLL marks the candidate invalid. Default grid (1, 2, 4) as in the
original configs. The decision is written to the mapper store as selection-<settings>.json and
`store.find()` (k unspecified) then returns the selected mapper, so evaluation uses it.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from typing import Any

from . import store
from .arm import AttentionCapture
from .calibration import CALIBRATIONS, DEFAULT_CALIBRATION, capture_content_cache, select_calibration_tokens
from .decode import _torch, decode_boundary, empty_cuda, model_device
from .learn import _stack_to_layers, learn
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache
from .layer_selection import RIDGE_SCORER
from .modeling import QwenRotaryAdapter
from .registry import load_model

SELECTION_RULE = "lowest prefix NLL, then highest attention cosine, then mapping time"


def load_pair(prefill: str, decode: str, *, device: str, dtype: str) -> tuple[Any, Any]:
    """Both checkpoints resident for the per-doc held-out passes: B on ``device``, A on ``$KVT_PREFILL_DEVICE`` if set
    (e.g. a second GPU when A + B do not fit one device -- placement only; same kernels on the same GPU model),
    else on ``device``."""
    import os

    src = load_model(prefill, device=os.environ.get("KVT_PREFILL_DEVICE") or device, dtype=dtype)
    tgt = load_model(decode, device=device, dtype=dtype)
    return src, tgt


def heldout_nrmse(models: tuple[Any, Any], selection: Sequence[Sequence[int]], artifacts: dict[Any, Any], *,
                  device: str, dtype: str) -> dict[Any, float]:
    """Held-out content-space reconstruction NRMSE (diagnostic only) of every artifact on the selection docs, one doc
    at a time: A's and B's stride-1 content caches of the doc (as ``capture_content_cache``), A's mapped by each
    artifact (no RoPE), ``sqrt(sum (pred - ref)^2 / sum ref^2)`` accumulated in float64 over every doc -- the
    quantity ``kvt.learn._heldout_nrmse`` computes on the concatenated selection capture (equal to float64
    summation order), without holding that capture (32 x 32k tokens at stride 1, 120-275 GB per model)."""
    torch = _torch()
    src, tgt = models
    num = {key: torch.zeros((), dtype=torch.float64, device=device) for key in artifacts}
    den = {key: torch.zeros((), dtype=torch.float64, device=device) for key in artifacts}
    for doc in selection:
        sk, sv = capture_content_cache(src.model, [doc], stride=1, dtype=dtype, device=model_device(src.model))
        tk, tv = capture_content_cache(tgt.model, [doc], stride=1, dtype=dtype, device=device)
        source_cache = _stack_to_layers(sk.to(device), sv.to(device))
        positions = torch.arange(sk.shape[3], device=device)
        for key, artifact in artifacts.items():
            mapped = map_source_cache_to_target_cache(source_cache, artifact, positions=positions,
                                                      source_rope=None, target_rope=None)
            for layer, cl in enumerate(mapped):
                for pred, ref in ((cl.keys, tk[layer]), (cl.values, tv[layer])):
                    diff = pred.double() - ref.double()
                    num[key] += (diff * diff).sum()
                    den[key] += (ref.double() * ref.double()).sum()
                    del diff
            del mapped
        del sk, sv, tk, tv, source_cache
        empty_cuda()
    return {key: float((num[key] / den[key].clamp_min(1e-12)).sqrt().item()) for key in artifacts}


_LAMBDA, _STANDARDIZE = 0.01, False


def select_k(
    prefill: str,
    decode: str,
    *,
    candidates: Sequence[int] = (1, 2, 4),
    calibration: Any,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    map_method: str = "ridge",
    force: bool = False,
    models: Any = None,
) -> dict[str, Any]:
    """Canonical k decision (module docstring). ``models=(prefill, decode)`` reuses already-loaded checkpoints
    (``load_pair``); otherwise both are loaded (A on ``$KVT_PREFILL_DEVICE`` if set, else ``device``) and freed."""
    if map_method not in {"ridge", "rwridge"}:  # rwridge = weighted ridge, same k rule
        raise ValueError(
            "select_k is the canonical k rule for the ridge map; heterofold uses the paper's fixed "
            "3-layer neighborhood (no k sweep) and is fit end-to-end by kvt.learn"
        )
    torch = _torch()
    spec = CALIBRATIONS[calibration] if isinstance(calibration, str) else calibration
    calibration = next((n for n, c in CALIBRATIONS.items() if c == spec), spec.key())
    find_kw = dict(lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                   calib_key=spec.key(), method=map_method)
    recs = {}
    for k in candidates:  # every candidate must be fitted (fit any that are missing)
        rec = store.find(prefill, decode, k=k, **find_kw)
        if rec is None:
            print(f"select_k {prefill}->{decode}: candidate k={k} is not fitted -> FITTING it now ({map_method}, "
                  f"calib {spec.key()})", flush=True)
            learn(prefill, decode, k=k, calibration=spec, device=device, dtype=dtype, map_method=map_method)
            rec = store.find(prefill, decode, k=k, **find_kw)
        recs[k] = rec

    # The canonical decision is a pure function of the candidate mappers (+ the fixed selection docs): if the stored
    # selection was made over exactly these candidates (same k set, same digests), reuse it without loading any
    # model. (Recomputing could only flip an exact tie via the wall-clock mapping-time tie-break.)
    sel_path = store.selection_path(prefill, decode, **find_kw)
    if not force and sel_path.exists():
        try:
            prior = json.loads(sel_path.read_text())
            stored = {int(c["k"]): c.get("digest") for c in prior.get("candidates", [])}
            same_rule = prior.get("selection_rule") == SELECTION_RULE and prior.get("dtype", dtype) == dtype
            if same_rule and stored == {k: r.digest for k, r in recs.items()} and prior.get("selected_k") in stored:
                print(f"select_k {prefill}->{decode}: reusing stored decision k={prior['selected_k']} "
                      f"(same {len(stored)} candidates)", flush=True)
                return prior
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    owned = models is None
    if owned:
        models = load_pair(prefill, decode, device=device, dtype=dtype)
    src, tgt = models
    _, selection = select_calibration_tokens(spec, src.tokenizer)
    model = tgt.model.eval()
    rope = QwenRotaryAdapter(model)
    artifacts = {k: load_mapper_artifact(recs[k].path, device=device) for k in candidates}
    nlls = {k: [] for k in candidates}
    cosines = {k: [] for k in candidates}
    mapping_ms = {k: [] for k in candidates}
    reasons: dict[int, str | None] = {k: None for k in candidates}
    # One selection doc at a time (prefill on A, map with every candidate, score on B, free): the per-(k, doc)
    # computation is exactly the former one (A's stride-1 content cache of the whole doc, sliced to [0, L-2); B's
    # native last-position attention over tokens[:-1]; boundary decode of token L-2), without holding every
    # selection doc's stride-1 capture (32 x 32k tokens ~ a whole training capture) in host RAM. Docs may differ in
    # length.
    for i, doc in enumerate(selection):
        length = len(doc)
        tokens = torch.tensor([doc], device=device)
        with AttentionCapture(model) as captured, torch.inference_mode():
            model(input_ids=tokens[:, :-1], use_cache=False, logits_to_keep=1)
        native = [t.clone() for t in captured]
        sk, sv = capture_content_cache(src.model, [doc], stride=1, dtype=dtype, device=model_device(src.model))
        for k in candidates:
            if reasons[k] is not None:
                continue
            prefix = _stack_to_layers(sk[:, :, :, :length - 2].to(device), sv[:, :, :, :length - 2].to(device))
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            mapped = map_source_cache_to_target_cache(
                prefix, artifacts[k], positions=torch.arange(length - 2, device=device),
                source_rope=None, target_rope=rope)
            torch.cuda.synchronize(device)
            mapping_ms[k].append((time.perf_counter() - start) * 1000)
            legacy = [(layer.keys, layer.values) for layer in mapped]  # handed over (decode_boundary frees it)
            del mapped, prefix
            with AttentionCapture(model) as captured:
                out = decode_boundary(model, tokens[:, -2:-1], legacy)
            nll = float(torch.nn.functional.cross_entropy(out.logits[:, -1, :].float(), tokens[:, -1]).item())
            if not math.isfinite(nll):
                reasons[k] = f"sample {i}: next-token NLL must be finite"
                continue
            nlls[k].append(nll)
            per_layer = [float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).mean())
                         for a, b in zip(captured, native)]
            cosines[k].append(sum(per_layer) / len(per_layer))
            del legacy, out
        del sk, sv, native, tokens
        empty_cuda()
    metrics = []
    for k in candidates:
        rec, reason = recs[k], reasons[k]
        metrics.append({
            "k": k, "path": rec.path, "digest": rec.digest, "heldout_nrmse": rec.nrmse,
            "valid": reason is None, "invalid_reason": reason,
            "mean_selection_nll": sum(nlls[k]) / len(nlls[k]) if reason is None else None,
            "mean_attention_output_cosine": sum(cosines[k]) / len(cosines[k]) if reason is None else None,
            "mean_mapping_ms": sum(mapping_ms[k]) / len(mapping_ms[k]) if mapping_ms[k] else None,
        })
        m = metrics[-1]
        print(f"select_k {prefill}->{decode} k={k}: NLL={m['mean_selection_nll']} "
              f"cos={m['mean_attention_output_cosine']} ms={m['mean_mapping_ms']} valid={m['valid']}", flush=True)
    del artifacts
    if owned:
        del src, tgt, model, models
    empty_cuda()
    valid = [m for m in metrics if m["valid"]]
    if not valid:
        raise RuntimeError(f"no valid k candidate for {prefill}->{decode}")
    chosen = min(valid, key=lambda m: (m["mean_selection_nll"], -m["mean_attention_output_cosine"],
                                       m["mean_mapping_ms"], m["k"]))
    result = {"selection_rule": SELECTION_RULE, "dtype": dtype, "calibration": calibration,
              "selection_docs": len(selection), "ridge_scorer": RIDGE_SCORER,
              "candidates": metrics, "selected_k": chosen["k"], "selected_path": chosen["path"],
              "selected_digest": chosen["digest"]}
    path = store.selection_path(prefill, decode, **find_kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"select_k {prefill}->{decode}: SELECTED k={chosen['k']} ({SELECTION_RULE}) -> {path}", flush=True)
    return result
