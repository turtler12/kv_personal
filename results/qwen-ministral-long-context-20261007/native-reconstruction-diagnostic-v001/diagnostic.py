"""Read-only frozen-receiver cache diagnosis; never updates campaign source or gates.

Call run_comparison with an already loaded FrozenLM. GPU admission and immutable
input selection belong to the external operator, which must hold existing locks.
"""
from __future__ import annotations

import gc
import torch
from transformers import DynamicCache


def cache_pairs(cache):
    """Return native cache tensors without mutating their ownership or contents."""
    return [(layer.keys, layer.values) for layer in cache.layers]


def independent_cache(cache, config, prefix_length=None):
    """Clone every layer before suffix/decode calls, which can mutate a cache."""
    result = DynamicCache(config=config)
    for index, (key, value) in enumerate(cache_pairs(cache)):
        if prefix_length is not None:
            key, value = key[..., :prefix_length, :], value[..., :prefix_length, :]
        result.update(key.clone(), value.clone(), index)
    return result


def tensor_difference(left, right):
    if left.shape != right.shape:
        raise ValueError('compared tensor geometries differ')
    a, b = left.detach().float(), right.detach().float()
    difference = a - b
    result = dict(shape=list(left.shape), left_dtype=str(left.dtype),
                  right_dtype=str(right.dtype), equal=torch.equal(left, right),
                  finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                  max_abs=float(difference.abs().max()),
                  rms=float(difference.square().mean().sqrt()))
    if left.ndim == 1:
        result['cosine'] = float(torch.nn.functional.cosine_similarity(a[None], b[None]))
    return result


def cache_difference(left, right):
    a, b = cache_pairs(left), cache_pairs(right)
    if len(a) != len(b):
        raise ValueError('compared cache layer counts differ')
    rows = [dict(layer=i, key=tensor_difference(ak, bk), value=tensor_difference(av, bv))
            for i, ((ak, av), (bk, bv)) in enumerate(zip(a, b, strict=True))]
    changed = [r['layer'] for r in rows if not r['key']['equal'] or not r['value']['equal']]
    return dict(all_equal=not changed, first_differing_layer=changed[0] if changed else None,
                layers=rows)


@torch.no_grad()
def native_prefix_with_raw(lm, prefix):
    """Capture raw projections during the SAME use_cache=True native call."""
    raw = {kind: [None] * len(lm.layers) for kind in ('k', 'v')}
    handles = []
    try:
        for index, layer in enumerate(lm.layers):
            for kind in ('k', 'v'):
                def save(_module, _args, output, i=index, c=kind):
                    raw[c][i] = output[0].detach()
                handles.append(getattr(layer.self_attn, kind + '_proj').register_forward_hook(save))
        logits, cache = lm.forward(prefix)
        del logits
    finally:
        for handle in handles:
            handle.remove()
    if any(x is None for side in raw.values() for x in side):
        raise RuntimeError('same-call raw capture missed a layer')
    return raw, cache


def logit_summary(logits):
    vector = logits.detach().float().reshape(-1)
    values, ids = vector.topk(2)
    return dict(top_two_ids=ids.cpu().tolist(), top_two_logits=values.cpu().tolist(),
                top_two_margin=float(values[0] - values[1]), finite=bool(torch.isfinite(vector).all()))


@torch.no_grad()
def forced_trajectory(lm, first_logits, cache, history):
    """Compare all legs under identical fixed history; these are NOT free generations."""
    vectors = [first_logits[0, -1].detach().float().cpu().clone()]
    for token in history:
        logits, cache = lm.forward([int(token)], cache)
        vectors.append(logits[0, -1].detach().float().cpu().clone())
        del logits
    return vectors


@torch.no_grad()
def run_comparison(lm, prefix, suffix, history):
    """Four legs: full, genuine split, same-call reinjection, old capture/reinjection.

    Returns scalar evidence and CPU logit tensors for positions0..len(history).
    No language-model parameters are changed. The caller must save all results,
    retain all failures and repeat this complete comparison once.
    """
    if not prefix or not suffix or any(type(x) is not int for x in prefix + suffix + history):
        raise ValueError('prefix and suffix must be nonempty integer token sequences')
    if lm.wrapper.training or any(p.requires_grad for p in lm.wrapper.parameters()):
        raise RuntimeError('diagnostic requires frozen evaluation-mode language model')
    traces = {}
    lm.forward_lengths.clear()
    a_first, a_full = lm.forward(prefix + suffix)
    a_prefix = independent_cache(a_full, lm.config, len(prefix))
    traces['A_full_initial'] = list(lm.forward_lengths)
    a_vectors = forced_trajectory(lm, a_first, a_full, history)
    traces['A_full'] = list(lm.forward_lengths)
    del a_first, a_full
    gc.collect()

    lm.forward_lengths.clear()
    raw_b, native_b = native_prefix_with_raw(lm, prefix)
    traces['B_prefix'] = list(lm.forward_lengths)
    rebuilt_c = lm.cache(raw_b)
    del raw_b
    raw_d = lm.capture(prefix)
    traces['D_prefix_capture'] = list(lm.forward_lengths)[len(traces['B_prefix']):]
    rebuilt_d = lm.cache(raw_d)
    del raw_d
    comparisons = {'A_prefix_B': cache_difference(a_prefix, native_b),
                   'B_C': cache_difference(native_b, rebuilt_c),
                   'C_D': cache_difference(rebuilt_c, rebuilt_d)}
    del a_prefix
    gc.collect()
    vectors = {'A': a_vectors}
    # Keep immutable references for comparisons; each suffix receives an explicit
    # independent clone even where DynamicCache currently happens to concatenate.
    for label, reference in [('B', native_b), ('C', rebuilt_c), ('D', rebuilt_d)]:
        lm.forward_lengths.clear()
        active = independent_cache(reference, lm.config)
        first, active = lm.forward(suffix, active)
        vectors[label] = forced_trajectory(lm, first, active, history)
        traces[label + '_suffix_and_forced_history'] = list(lm.forward_lengths)
        del first, active
        gc.collect()
    pairs = [('A', 'B'), ('B', 'C'), ('C', 'D'), ('A', 'D')]
    logit_comparisons = {a + '_' + b: [dict(position=i, **tensor_difference(x, y))
                                     for i, (x, y) in enumerate(zip(vectors[a], vectors[b], strict=True))]
                         for a, b in pairs}
    summaries = {label: [dict(position=i, **logit_summary(v)) for i, v in enumerate(values)]
                 for label, values in vectors.items()}
    return dict(prefix_tokens=len(prefix), suffix_tokens=len(suffix),
                forced_history=list(history), diagnostic_only=True,
                free_generation=False, scientific_success=False,
                cache_comparisons=comparisons, logit_comparisons=logit_comparisons,
                logit_summaries=summaries, forward_lengths=traces), vectors
