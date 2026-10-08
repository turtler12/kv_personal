"""evaluate_lm: LM metrics A->B (mapped) vs B->B (native) on WikiText-2, cache-aware.

Per-chunk metric bundles are cached by (prefill rev, decode rev, mapper digest, chunk
index, lengths, wikitext rev, k, rollout_tokens, dtype). A fully-cached run loads no
models (chunk index + decode rev fix the content deterministically). A->A is omitted —
not meaningful for language modeling.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import arm as arm_mod
from . import cache as cache_mod
from . import store
from .calibration import CALIBRATIONS, CalibrationSpec
from .decode import (
    _torch, empty_cuda, greedy_rollout, model_device, score_continuation, token_agreement,
)
from .evaluate import (
    bootstrap_ci, clamp_cosine_roundoff, kl_divergence_from_logits, mean_cosine_similarity,
    perplexity_from_nll, top1_agreement, top_k_overlap,
)
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .registry import WIKITEXT, load_model, resolve

PREFIX_LENGTH = 1024
CONTINUATION_LENGTH = 1024
_K_MAPPER = 1
_LAMBDA = 0.01
_STRIDE = 4
_STANDARDIZE = False


def _wikitext_chunks(tokenizer: Any, *, count: int) -> list[list[int]]:
    from datasets import load_dataset  # lazy

    dataset = load_dataset(
        WIKITEXT.dataset_id, name=WIKITEXT.name, split=WIKITEXT.split, revision=WIKITEXT.revision
    )
    text = "\n\n".join(row[WIKITEXT.text_key] for row in dataset if row[WIKITEXT.text_key].strip())
    ids = tokenizer.encode(text, add_special_tokens=False)
    chunk = PREFIX_LENGTH + CONTINUATION_LENGTH
    out = []
    for i in range(count):
        start = i * chunk
        if start + chunk > len(ids):
            raise ValueError(f"WikiText exhausted after {i} chunks; requested {count}")
        out.append(ids[start : start + chunk])
    return out


def _np(logits: Any) -> Any:
    return logits.float().cpu().numpy()


def _attn_cosine(ref: list[Any] | None, cand: list[Any] | None) -> float | None:
    if not ref or not cand:
        return None
    vals = [
        clamp_cosine_roundoff(float(mean_cosine_similarity(np.asarray(r), np.asarray(c), axis=-1)))
        for r, c in zip(ref, cand, strict=True)
    ]
    return float(np.mean(vals))


def evaluate_lm(
    prefill_name: str,
    decode_name: str,
    *,
    prompts: int = 50,
    k: int = 5,
    rollout_tokens: int = 128,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    torch = _torch()
    source_pin = resolve(prefill_name)
    target_pin = resolve(decode_name)
    calib_key = CALIBRATIONS["fineweb-1k"].key()
    rec = store.find(prefill_name, decode_name, lam=_LAMBDA, stride=_STRIDE,
                     standardize=_STANDARDIZE, calib_key=calib_key)
    digest = rec.digest if rec else None

    _state: dict[str, Any] = {}

    def ensure_loaded() -> None:
        if "decode" in _state:
            return
        prefill = load_model(prefill_name, device=device, dtype=dtype)
        decode = load_model(decode_name, device=device, dtype=dtype)
        _state["prefill"] = prefill.model.eval()
        _state["decode"] = decode.model.eval()
        _state["source_rope"] = QwenRotaryAdapter(_state["prefill"])
        _state["target_rope"] = QwenRotaryAdapter(_state["decode"])
        _state["chunks"] = _wikitext_chunks(decode.tokenizer, count=prompts)
        if rec is not None:
            _state["artifact"] = load_mapper_artifact(rec.path, device=device)
            _state["digest"] = rec.digest
        else:  # never fit silently from an eval (kvt.evaluate_benchmark.MissingMapperError)
            raise RuntimeError(f"no fineweb-1k ridge mapper for {prefill_name}->{decode_name}; fit it first: "
                               f"kvt learn --prefill {prefill_name} --decode {decode_name} --calibration fineweb-1k")
            _state["artifact"] = lm.artifact
            _state["digest"] = lm.artifact.digest()

    # If no mapper is cached we must fit it (so A->B keys use a stable digest).
    if digest is None:
        ensure_loaded()
        digest = _state["digest"]

    store_cache = cache_mod.lm_cache(prefill_name, decode_name)
    keys = ["ppl_bb", "ppl_ab", "top1_ab", "kl_ab", "top5_ab", "attn_ab", "rollout_ab"]
    acc: dict[str, list[float]] = {key: [] for key in keys}

    for index in range(prompts):
        components = {
            "bundle": "lm", "prefill_id": source_pin.model_id, "prefill_rev": source_pin.revision,
            "decode_id": target_pin.model_id, "decode_rev": target_pin.revision,
            "mapper_digest": digest, "chunk_index": index, "prefix_len": PREFIX_LENGTH,
            "cont_len": CONTINUATION_LENGTH, "wikitext_rev": WIKITEXT.revision, "k": k,
            "rollout_tokens": rollout_tokens, "dtype": dtype,
        }
        cache_key = cache_mod.make_key(components)
        value = store_cache.get(cache_key)
        if value is None:
            ensure_loaded()
            decode_model = _state["decode"]
            prefill_model = _state["prefill"]
            tgt_device = model_device(decode_model)
            ids = _state["chunks"][index]
            tokens = torch.tensor([ids], dtype=torch.long)
            prefix = tokens[:, :PREFIX_LENGTH]
            continuation = tokens[:, PREFIX_LENGTH:].to(tgt_device)
            bb = arm_mod.run_native(decode_model, prefix, capture_attention=True)
            ab = arm_mod.run_bridged(
                prefill_model, decode_model, _state["artifact"], prefix, bridge="mapped",
                source_rope=_state["source_rope"], target_rope=_state["target_rope"],
                capture_attention=True,
            )
            ref_np, cand_np = _np(bb.logits), _np(ab.logits)
            bb_roll = greedy_rollout(decode_model, bb.logits, bb.cache, tokens=rollout_tokens)
            ab_roll = greedy_rollout(decode_model, ab.logits, ab.cache, tokens=rollout_tokens)
            value = {
                "ppl_bb": perplexity_from_nll(
                    score_continuation(decode_model, bb.logits, bb.cache, continuation)),
                "ppl_ab": perplexity_from_nll(
                    score_continuation(decode_model, ab.logits, ab.cache, continuation)),
                "top1_ab": top1_agreement(ref_np, cand_np),
                "kl_ab": kl_divergence_from_logits(ref_np, cand_np),
                "top5_ab": top_k_overlap(ref_np, cand_np, k=k),
                "attn_ab": _attn_cosine(bb.attentions, ab.attentions),
                "rollout_ab": token_agreement(bb_roll, ab_roll),
            }
            store_cache.put(cache_key, components, value)
            store_cache.flush()  # per-chunk durability -> resumable
            empty_cuda()
        for key in keys:
            if value.get(key) is not None:
                acc[key].append(value[key])

    store_cache.flush()

    def _ci(key: str) -> list[float] | None:
        if not acc[key]:
            return None
        ci = bootstrap_ci(acc[key], n_resamples=2000)
        return [ci.lower, ci.upper]

    def _mean(key: str) -> float | None:
        return float(np.mean(acc[key])) if acc[key] else None

    metrics = [
        {"metric": "perplexity", "A->B": _mean("ppl_ab"), "B->B": _mean("ppl_bb"), "ci": _ci("ppl_ab")},
        {"metric": "next_token_top1", "A->B": _mean("top1_ab"), "B->B": 1.0, "ci": _ci("top1_ab")},
        {"metric": "next_token_kl", "A->B": _mean("kl_ab"), "B->B": 0.0, "ci": _ci("kl_ab")},
        {"metric": f"next_token_top{k}_overlap", "A->B": _mean("top5_ab"), "B->B": 1.0,
         "ci": _ci("top5_ab")},
        {"metric": "attention_cosine", "A->B": _mean("attn_ab"), "B->B": 1.0, "ci": _ci("attn_ab")},
        {"metric": "rollout_agreement", "A->B": _mean("rollout_ab"), "B->B": 1.0,
         "ci": _ci("rollout_ab")},
    ]
    return {
        "command": "evaluate-lm", "prefill": prefill_name, "decode": decode_name,
        "prompts": prompts, "k": k, "rollout_tokens": rollout_tokens, "metrics": metrics,
    }
