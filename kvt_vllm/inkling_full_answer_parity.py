"""Separate native chunking drift from cache serialization regressions.

Policy is declared in source before released-model diagnostics: every chunk
schedule must preserve the native distribution and confident decisions, and
export/restore must preserve the identical scheduled computation bit-for-bit.
No model weights, cache values, precision, or prepared-row formats are changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_state_bridge import export_state

FORMAT = "inkling-native-cache-parity-v2"
POLICY = dict(bridge="bit-exact", max_mean_kl_nats=0.01, max_token_kl_nats=0.05,
              confident_teacher_margin_nats=0.1, max_confident_top1_flips=0)


class NativeParityError(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__("native cache parity failed: " + "; ".join(report["failures"]))


def logit_diagnostics(reference, candidate):
    """Full-vocabulary metrics in CPU FP64; no probability truncation/top-k KL."""
    if reference.ndim != 2 or candidate.shape != reference.shape or not len(reference) or reference.shape[1] < 2:
        raise ValueError("parity logits must have matching nonempty [rows, vocabulary] geometry")
    exact = torch.equal(reference, candidate)
    native, other = reference.detach().double().cpu(), candidate.detach().double().cpu()
    if not torch.isfinite(native).all() or not torch.isfinite(other).all():
        return dict(finite=False, exact_equal=False)
    native_logp, other_logp = native.log_softmax(-1), other.log_softmax(-1)
    kl = (native_logp.exp() * (native_logp - other_logp)).sum(-1)
    delta = other - native
    shift = delta.mean(-1)
    centered = delta - shift[:, None]
    native_two = native.topk(2, dim=-1)
    other_two = other.topk(2, dim=-1)
    teacher_top, candidate_top = native_two.indices[:, 0], other_two.indices[:, 0]
    margin = native_two.values[:, 0] - native_two.values[:, 1]
    flips = candidate_top != teacher_top
    confident = flips & (margin >= POLICY["confident_teacher_margin_nats"])
    return dict(
        finite=True, exact_equal=exact, rows=len(native), vocabulary=native.shape[1],
        kl_nats_per_token=kl.tolist(), mean_kl_nats=float(kl.mean()), max_kl_nats=float(kl.max()),
        max_absolute_error=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()),
        centered_max_absolute_error=float(centered.abs().max()), centered_rmse=float(centered.square().mean().sqrt()),
        logit_shift_per_token=shift.tolist(), top1_agreement=float((~flips).double().mean()),
        teacher_top1_ids=teacher_top.tolist(), candidate_top1_ids=candidate_top.tolist(),
        teacher_top1_margin_nats=margin.tolist(),
        candidate_top1_margin_nats=(other_two.values[:, 0] - other_two.values[:, 1]).tolist(),
        teacher_margin_to_candidate_nats=(native_two.values[:, 0] - native.gather(1, candidate_top[:, None])[:, 0]).tolist(),
        flipped_positions=flips.nonzero().flatten().tolist(), confident_flip_positions=confident.nonzero().flatten().tolist(),
    )


def _live_prefix(receiver, prefix_ids, chunk_size):
    cache = None
    for start in range(0, len(prefix_ids), chunk_size):
        ids = torch.tensor([prefix_ids[start:start + chunk_size]], device=receiver.device, dtype=torch.long)
        cache = receiver.model.model(ids, cache=cache, use_cache=True).cache
    return cache


def _fidelity_failures(name, comparison):
    if not comparison["finite"]:
        return [name + ": nonfinite logits"]
    failures = []
    if comparison["mean_kl_nats"] > POLICY["max_mean_kl_nats"]:
        failures.append(name + ": mean native KL exceeds 0.01 nats/token")
    if comparison["max_kl_nats"] > POLICY["max_token_kl_nats"]:
        failures.append(name + ": token native KL exceeds 0.05 nats")
    if comparison["confident_flip_positions"]:
        failures.append(name + ": confident native top1 decision changed")
    return failures


@torch.no_grad()
def native_cache_parity(receiver, prefix_ids, suffix_ids, *, max_direct_tokens=128, report_path=None):
    """Compare direct, untouched native cache, and exported/restored native cache.

    Uses every supplied prefix/suffix token. Both configured chunking and the
    previous canary's forced half-prefix chunking are explicitly reported and
    gated. Live/restored continuations receive the exact same kwargs tensors.
    The JSON is persisted and printed before enforcing any gate.
    """
    prefix_ids, suffix_ids = list(prefix_ids), list(suffix_ids)
    total, prefix = len(prefix_ids) + len(suffix_ids), len(prefix_ids)
    if not prefix_ids or not suffix_ids or total > max_direct_tokens:
        raise ValueError("native direct parity canary exceeds its bounded token budget")
    ids = torch.tensor([prefix_ids + suffix_ids], device=receiver.device, dtype=torch.long)
    complete_mask = torch.ones(1, total, device=receiver.device, dtype=torch.long)
    positions = torch.arange(total, device=receiver.device).unsqueeze(0)
    direct = receiver.model(ids, attention_mask=complete_mask, position_ids=positions,
                            use_cache=True, logits_to_keep=len(suffix_ids)).logits[0].cpu()
    suffix_kwargs = dict(input_ids=ids[:, prefix:], attention_mask=complete_mask,
                         position_ids=positions[:, prefix:], use_cache=True, logits_to_keep=0)
    schedules = dict(configured=receiver.prefill_chunk_size,
                     legacy_forced_split=min(receiver.prefill_chunk_size, max(1, prefix // 2)))
    report = dict(format=FORMAT, policy=dict(POLICY), tokens=total, prefix_tokens=prefix,
                  suffix_tokens=len(suffix_ids), prefix_ids_sha256=digest(prefix_ids), suffix_ids_sha256=digest(suffix_ids),
                  prefix_ids=prefix_ids, suffix_ids=suffix_ids, suffix_positions=positions[0, prefix:].cpu().tolist(),
                  schedules={}, failures=[])
    computed = {}
    for name, chunk_size in schedules.items():
        if chunk_size in computed:
            comparisons = computed[chunk_size]
        else:
            cache = _live_prefix(receiver, prefix_ids, chunk_size)
            snapshot = export_state(cache, receiver.config)
            live = receiver.model(cache=cache, **suffix_kwargs).logits[0].cpu()
            restored = receiver.model(cache=receiver.restored(snapshot), **suffix_kwargs).logits[0].cpu()
            comparisons = dict(direct_to_live=logit_diagnostics(direct, live),
                               live_to_restored=logit_diagnostics(live, restored),
                               direct_to_restored=logit_diagnostics(direct, restored))
            computed[chunk_size] = comparisons
        report["schedules"][name] = dict(chunk_size=chunk_size,
            prefix_chunks=[min(chunk_size, prefix - start) for start in range(0, prefix, chunk_size)],
            comparisons=comparisons)
        bridge = comparisons["live_to_restored"]
        if not bridge["finite"] or not bridge["exact_equal"]:
            report["failures"].append(name + ": export/restore changed identical-schedule logits (bit-exact required)")
        for route in ("direct_to_live", "direct_to_restored"):
            report["failures"].extend(_fidelity_failures(name + "/" + route, comparisons[route]))
    report["passed"] = not report["failures"]
    configured = report["schedules"]["configured"]["comparisons"]["direct_to_restored"]
    # Stable summary fields for the supervisor; detailed route metrics are above.
    report.update(max_absolute_error=configured.get("max_absolute_error"),
                  kl=configured.get("mean_kl_nats"), argmax_agreement=configured.get("top1_agreement"))
    if report_path is not None:
        atomic_write(Path(report_path), report)
    print(json.dumps(dict(event="native-cache-parity", report=report)), flush=True)
    if not report["passed"]:
        raise NativeParityError(report)
    return report
