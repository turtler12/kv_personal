"""TRAIN-only detached norm balancing; probes never supply the final gradients."""
from __future__ import annotations

import hashlib
import math

import torch


def state_digest(value):
    """Hash exact tensor bytes, copying at most one state tensor to CPU at a time."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(repr((type(item).__name__, item)).encode())
        else:
            raise TypeError(f'unsupported state fingerprint type: {type(item)}')

    visit(value)
    return digest.hexdigest()


def probe_state(mapper, optimizer):
    return dict(mapper=state_digest(mapper.state_dict()),
                configuration=state_digest(dict(
                    trainable=[(name, p.requires_grad) for name, p in mapper.named_parameters()],
                    modes=[(name, m.training, getattr(m, 'nonlinear', None))
                           for name, m in mapper.named_modules()])),
                gradients=state_digest({name: p.grad for name, p in mapper.named_parameters()}),
                optimizer=state_digest(optimizer.state_dict()))


def frozen_audit(models):
    result = {}
    for name, model in models.items():
        trainable = [key for key, p in model.named_parameters() if p.requires_grad]
        gradients = [key for key, p in model.named_parameters() if p.grad is not None]
        if trainable or gradients:
            raise RuntimeError(f'{name} must remain frozen with no gradients: '
                               f'trainable={trainable}, gradients={gradients}')
        result[name] = dict(trainable_parameters=0, populated_gradients=0)
    return result


def _probe_norm(objective, named_parameters, allowed_unused, label):
    if objective.ndim != 0 or not bool(torch.isfinite(objective.detach())):
        raise FloatingPointError(f'{label}: objective must be finite scalar')
    if not objective.requires_grad:
        raise RuntimeError(f'{label}: entirely disconnected objective')
    gradients = torch.autograd.grad(objective, [p for _, p in named_parameters],
                                    retain_graph=True, create_graph=False, allow_unused=True)
    try:
        missing = [name for (name, _), grad in zip(named_parameters, gradients, strict=True)
                   if grad is None]
        if len(missing) == len(named_parameters):
            raise RuntimeError(f'{label}: entirely disconnected objective; missing={missing}')
        unexpected = set(missing) - set(allowed_unused)
        if unexpected:
            raise RuntimeError(f'{label}: unexpected unused parameters: {sorted(unexpected)}')
        # Missing, explicitly allowed parameters contribute exact zeros. Connected
        # zero gradients (e.g. zero-initialized residual factors) remain included.
        norm = math.hypot(*(float(torch.linalg.vector_norm(g.detach(), dtype=torch.float64))
                            for g in gradients if g is not None))
        if not math.isfinite(norm) or norm == 0:
            raise FloatingPointError(f'{label}: zero or nonfinite probe norm: {norm}')
        return norm, missing
    finally:
        # Only Python scalars and names escape; no probe gradient survives to the
        # other probe or the separate final backward.
        del gradients


def balanced_weight(behavior, cache, *, mapper, optimizer, case,
                    allowed_unused=()):
    """Return a detached Python coefficient and auditable TRAIN-only probe record.

    Joint CacheMapper uses all trainable parameters: production passes the empty
    allowlist. Any future exception requires a reviewed, explicit parameter name.
    """
    if case.get('split') != 'train' or case.get('task') not in ('lookup', 'composition', 'prose'):
        raise ValueError('norm balancing requires a synthetic TRAIN case')
    named = [(name, p) for name, p in mapper.named_parameters() if p.requires_grad]
    if not named:
        raise ValueError('norm balancing requires trainable mapper parameters')
    if set(allowed_unused) - {name for name, _ in named}:
        raise ValueError('unused allowlist contains unknown/nontrainable parameter names')
    expected = [id(p) for _, p in named]
    actual = [id(p) for group in optimizer.param_groups for p in group['params']]
    if actual != expected:
        raise ValueError('optimizer must contain exactly the ordered trainable mapper parameters')
    before = probe_state(mapper, optimizer)
    try:
        n_behavior, missing_behavior = _probe_norm(behavior, named, allowed_unused, 'behavior')
        n_cache, missing_cache = _probe_norm(cache, named, allowed_unused, 'cache')
    finally:
        after = probe_state(mapper, optimizer)
        if before != after:
            raise RuntimeError('probe mutated mapper, .grad fields, or optimizer state')
    unclamped = .1 * n_behavior / n_cache
    if not math.isfinite(unclamped) or unclamped <= 0:
        raise FloatingPointError('nonfinite/underflowed balancing ratio')
    coefficient = min(5000., max(.05, unclamped))
    return coefficient, dict(
        behavior_norm=n_behavior, cache_norm=n_cache, unclamped_lambda=unclamped,
        applied_lambda=coefficient, lower_bound_hit=unclamped <= .05,
        upper_bound_hit=unclamped >= 5000., nominal_achieved_ratio=coefficient * n_cache / n_behavior,
        target_component_ratio=.1, allowed_unused=list(allowed_unused),
        behavior_missing_parameters=missing_behavior, cache_missing_parameters=missing_cache,
        ordered_trainable_parameters=[name for name, _ in named],
        probe_state_before=before, probe_state_after=after, probe_state_unchanged=True,
        probe_gradients_released=True)
