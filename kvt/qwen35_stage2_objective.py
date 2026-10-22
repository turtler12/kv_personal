"""Modular stage-2 objective API for Qwen3.5 ablations.

The production default remains the exact pure receiver-policy forward KL used
by :mod:`kvt.qwen35_refine` (``kl_only``). This module adds two explicit,
opt-in ablation terms on top of that KL:

* ``state`` -- a normalized MSE between the mapped-and-replayed typed cache
  state and the receiver-native typed cache state, at the same boundary KL
  is already measured at.
* ``transition`` -- a normalized MSE between a native receiver replay applied
  to the mapped state and the corresponding receiver-native state after the
  same teacher-forced token horizon.

Both ablation terms are normalized by **frozen** per-slot calibration scales
(``CALIBRATION_SCALE_V1``) measured by prior real-weight probes, not by any
statistic of the current run or batch. This keeps the ablation's numeric
scale stable and auditable across runs instead of silently renormalizing
itself when the training distribution shifts.

Component replay -- reconstructing a predicted DeltaNet state by replaying
mapped ``k``/``v``/``beta``/``g`` through Qwen3.8's native recurrence, per
``results/qwen35-deltanet-components-20261020/README.md`` -- exists as pure
math in :mod:`kvt.qwen35_component_replay`. Stage 2 uses the smaller exact
receiver bridge in :func:`kvt.qwen35.one_step_transition` and
:func:`kvt.qwen35.multi_step_transition`: the receiver's official forward
computes each token's native components and applies its convolution/recurrent
updates to a differentiable typed mapped cache. This supports exact one-step
compatibility plus opt-in 16/64/256-token replay distillation without
inventing a second model interface or detaching the mapped state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache

OBJECTIVE_KL_ONLY = "kl_only"
OBJECTIVE_KL_STATE = "kl_state"
OBJECTIVE_KL_TRANSITION = "kl_transition"
OBJECTIVE_KL_TRANSITION_STATE = "kl_transition_state"
OBJECTIVE_CHOICE_KL = "choice_kl"
OBJECTIVE_CHOICE_KL_TRANSITION = "choice_kl_transition"
OBJECTIVES: tuple[str, ...] = (
    OBJECTIVE_KL_ONLY,
    OBJECTIVE_KL_STATE,
    OBJECTIVE_KL_TRANSITION,
    OBJECTIVE_KL_TRANSITION_STATE,
    OBJECTIVE_CHOICE_KL,
    OBJECTIVE_CHOICE_KL_TRANSITION,
)

# Frozen, pre-registered per-slot normalization scales. Each is the held-out
# ridge NRMSE baseline of a real-weight Qwen3.5-9B -> Qwen3.8-27B probe, so a
# normalized loss of 1.0 means "about as hard as the linear baseline already
# known to generalize." These are calibration constants, not fit parameters:
# they must not be refit per run, and changing them requires a new probe and
# a new ``CALIBRATION_SCALE_VERSION``.
#
# - linear_recurrent: ridge NRMSE of the *accumulated* recurrent state,
#   results/qwen35-recurrent-linearity-20261020/README.md ("Mean NRMSE": 0.8412).
# - linear_conv_q/k/v: ridge NRMSE of the corresponding DeltaNet update
#   variable, results/qwen35-deltanet-components-20261020/README.md.
# - attn_key/attn_value: no dedicated calibration probe exists yet for full
#   attention cache transfer, so these use the neutral scale 1.0 (plain MSE).
CALIBRATION_SCALE_V1: Mapping[str, float] = {
    "attn_key": 1.0,
    "attn_value": 1.0,
    "linear_conv_q": 0.4309,
    "linear_conv_k": 0.5191,
    "linear_conv_v": 0.4981,
    "linear_recurrent": 0.8412,
}
CALIBRATION_SCALE_VERSION = "qwen35-stage2-calibration-scale-v1"


class ObjectiveError(ValueError):
    """The requested stage-2 objective configuration is invalid or unsupported."""


@dataclass(frozen=True, slots=True)
class ObjectiveSpec:
    """Fully resolved, fail-closed stage-2 loss weights for one labeled objective."""

    label: str
    kl_weight: float
    state_weight: float
    transition_weight: float
    calibration_scale_version: str

    @property
    def wants_state(self) -> bool:
        return self.state_weight > 0.0

    @property
    def wants_transition(self) -> bool:
        return self.transition_weight > 0.0


def _positive(name: str, label: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ObjectiveError(
            f"{name} must be a finite positive number for objective {label!r}, got {value!r}"
        )
    return value


def _zero(name: str, label: str, value: float) -> None:
    if float(value) != 0.0:
        raise ObjectiveError(
            f"{name} must be exactly 0.0 for objective {label!r} (not requested), got {value!r}"
        )


def specification(
    label: str,
    *,
    state_weight: float = 0.0,
    transition_weight: float = 0.0,
) -> ObjectiveSpec:
    """Resolve one stage-2 objective label into fixed, fail-closed loss weights.

    ``kl_only`` is the frozen default: ``state_weight`` and ``transition_weight``
    must both be exactly ``0.0``, reproducing the original pure-KL objective
    bit-for-bit. Every ablation label requires the weight(s) it is named for
    to be finite and strictly positive, and requires the weight(s) it does
    *not* name to be exactly zero, so a mistyped CLI flag combination fails
    before any GPU work starts instead of silently training a different
    objective than the one requested.
    """

    if label not in OBJECTIVES:
        raise ObjectiveError(f"unsupported stage-2 objective: {label!r}; choose from {OBJECTIVES}")

    wants_state = label in (OBJECTIVE_KL_STATE, OBJECTIVE_KL_TRANSITION_STATE)
    wants_transition = label in (
        OBJECTIVE_KL_TRANSITION,
        OBJECTIVE_KL_TRANSITION_STATE,
        OBJECTIVE_CHOICE_KL_TRANSITION,
    )

    resolved_state = (
        _positive("state_loss_weight", label, state_weight) if wants_state else 0.0
    )
    resolved_transition = (
        _positive("transition_loss_weight", label, transition_weight) if wants_transition else 0.0
    )
    if not wants_state:
        _zero("state_loss_weight", label, state_weight)
    if not wants_transition:
        _zero("transition_loss_weight", label, transition_weight)

    return ObjectiveSpec(
        label=label,
        kl_weight=1.0,
        state_weight=resolved_state,
        transition_weight=resolved_transition,
        calibration_scale_version=CALIBRATION_SCALE_VERSION,
    )


def typed_slot_tensor(layer: Any, slot: str, *, qk_heads: int, head_dim: int) -> Any | None:
    """Extract one named slot tensor from a typed :class:`LayerState`.

    Mirrors the slot layout used by :mod:`kvt.qwen35_map` and
    :mod:`kvt.qwen35_diagnostics` (attention key/value, or linear
    conv-packed q/k/v and recurrent state), but takes explicit head geometry
    so it works for either the source or the target typed cache. Does not
    detach: callers that need gradients (state/transition loss) and callers
    that need detached diagnostics both get the tensor they ask for.
    """

    if isinstance(layer, FullAttentionState):
        if slot == "attn_key":
            return layer.keys
        if slot == "attn_value":
            return layer.values
        return None
    if isinstance(layer, LinearAttentionState):
        if slot == "linear_recurrent":
            return layer.recurrent_state
        if slot in ("linear_conv_q", "linear_conv_k", "linear_conv_v"):
            value = layer.conv_state
            if value is None:
                return None
            width = int(qk_heads) * int(head_dim)
            q, k, v = value.split((width, width, value.shape[1] - 2 * width), dim=1)
            return {"linear_conv_q": q, "linear_conv_k": k, "linear_conv_v": v}[slot]
        return None
    raise TypeError(f"unsupported typed cache layer: {type(layer).__name__}")


_SLOTS_BY_KIND = {
    FullAttentionState: ("attn_key", "attn_value"),
    LinearAttentionState: ("linear_conv_q", "linear_conv_k", "linear_conv_v", "linear_recurrent"),
}


def normalized_state_loss(
    candidate: Qwen35Cache,
    target: Qwen35Cache,
    *,
    target_qk_heads: int,
    target_head_dim: int,
    scales: Mapping[str, float] = CALIBRATION_SCALE_V1,
    included_slots: tuple[str, ...] | None = None,
) -> Any:
    """Mean, frozen-scale-normalized squared error between two typed caches.

    For every slot present in both typed caches, computes
    ``mean((candidate - target)^2) / (scale^2 * mean(target^2))`` using the
    frozen calibration scale for that slot, then averages across slots. A
    value of ``1.0`` means the candidate's squared error matches the
    pre-registered ridge baseline for that slot; smaller is better. Fails
    closed (raises :class:`ObjectiveError`) rather than dividing by a
    near-zero reference, and on any layer-count or shape mismatch between
    the two typed caches. ``included_slots`` can restrict the comparison to a
    named subset; the transition objective uses only ``linear_recurrent`` so
    unchanged attention history is not accidentally counted as a DeltaNet
    transition error.
    """

    import torch

    requested = None if included_slots is None else set(included_slots)
    unknown_requested = sorted((requested or set()) - set(CALIBRATION_SCALE_V1))
    if unknown_requested:
        raise ObjectiveError(f"unknown included state-loss slots: {unknown_requested}")

    if len(candidate) != len(target):
        raise ObjectiveError(
            f"typed cache layer counts differ: candidate {len(candidate)}, target {len(target)}"
        )
    unknown = sorted(set(scales) - set(CALIBRATION_SCALE_V1))
    if unknown:
        raise ObjectiveError(f"unknown calibration scale slots: {unknown}")

    total = None
    slot_count = 0
    for candidate_layer, target_layer in zip(candidate.layers, target.layers, strict=True):
        if type(candidate_layer) is not type(target_layer):
            raise ObjectiveError(
                "typed cache layer kinds differ between candidate and target at the same index"
            )
        slots = _SLOTS_BY_KIND[type(target_layer)]
        if requested is not None:
            slots = tuple(slot for slot in slots if slot in requested)
        for slot in slots:
            candidate_tensor = typed_slot_tensor(
                candidate_layer, slot, qk_heads=target_qk_heads, head_dim=target_head_dim
            )
            target_tensor = typed_slot_tensor(
                target_layer, slot, qk_heads=target_qk_heads, head_dim=target_head_dim
            )
            if candidate_tensor is None or target_tensor is None:
                continue
            if tuple(candidate_tensor.shape) != tuple(target_tensor.shape):
                raise ObjectiveError(
                    f"state loss shape mismatch at slot {slot}: "
                    f"{tuple(candidate_tensor.shape)} vs {tuple(target_tensor.shape)}"
                )
            scale = float(scales[slot])
            if not math.isfinite(scale) or scale <= 0.0:
                raise ObjectiveError(f"calibration scale for slot {slot} must be finite and positive, got {scale!r}")
            target_float = target_tensor.to(candidate_tensor.device, dtype=torch.float32)
            reference = float(target_float.detach().pow(2).mean().item())
            if not math.isfinite(reference) or reference <= 1e-12:
                raise ObjectiveError(
                    f"state loss reference power for slot {slot} is degenerate ({reference!r}); "
                    "refusing to divide by a near-zero reference"
                )
            error = (candidate_tensor.float() - target_float).pow(2).mean()
            normalized = error / (scale * scale * reference)
            total = normalized if total is None else total + normalized
            slot_count += 1
    if slot_count == 0:
        raise ObjectiveError("state loss found no comparable slots between the two typed caches")
    return total / slot_count


def transition_loss(
    previous_mapped: Qwen35Cache,
    native_previous: Qwen35Cache,
    native_next: Qwen35Cache,
    *,
    transition_replay: Callable[[Qwen35Cache], Qwen35Cache] | None,
    target_qk_heads: int,
    target_head_dim: int,
    scales: Mapping[str, float] = CALIBRATION_SCALE_V1,
) -> Any:
    """Receiver-native replay consistency on typed caches.

    ``transition_replay`` must apply the receiver's official update over the
    configured teacher-forced token horizon to ``previous_mapped`` and return
    the resulting typed cache. Stage 2 wires this to
    :func:`kvt.qwen35.one_step_transition` for the legacy horizon and
    :func:`kvt.qwen35.multi_step_transition` for longer replay, preserving
    gradients through the mapped boundary state while the frozen receiver
    computes exact token-dependent DeltaNet components and recurrence updates.
    The loss compares only ``linear_recurrent`` slots; attention history is
    deliberately excluded because it is not part of the DeltaNet transition.
    Passing ``transition_replay=None`` fails closed rather than silently
    degrading to the state-only term.
    """

    if transition_replay is None:
        raise ObjectiveError(
            "transition loss requires an explicit typed-cache receiver replay callable"
        )
    predicted_next = transition_replay(previous_mapped)
    if len(predicted_next) != len(native_previous):
        raise ObjectiveError(
            "transition_replay returned a typed cache with a different layer count "
            f"than the native reference: {len(predicted_next)} vs {len(native_previous)}"
        )
    del native_previous  # only used by callers to build transition_replay; not needed again here
    return normalized_state_loss(
        predicted_next,
        native_next,
        target_qk_heads=target_qk_heads,
        target_head_dim=target_head_dim,
        scales=scales,
        included_slots=("linear_recurrent",),
    )


def combine(
    spec: ObjectiveSpec,
    *,
    kl: Any,
    state: Any | None = None,
    transition: Any | None = None,
) -> Any:
    """Combine the resolved per-term losses with ``spec``'s fixed weights.

    Fails closed if a required term is missing or an unwanted term was
    computed anyway, so the caller cannot accidentally fold an ablation term
    into the default ``kl_only`` run (or vice versa).
    """

    if spec.wants_state and state is None:
        raise ObjectiveError(f"objective {spec.label!r} requires a state loss term")
    if not spec.wants_state and state is not None:
        raise ObjectiveError(f"objective {spec.label!r} does not use a state loss term")
    if spec.wants_transition and transition is None:
        raise ObjectiveError(f"objective {spec.label!r} requires a transition loss term")
    if not spec.wants_transition and transition is not None:
        raise ObjectiveError(f"objective {spec.label!r} does not use a transition loss term")

    total = spec.kl_weight * kl
    if state is not None:
        total = total + spec.state_weight * state
    if transition is not None:
        total = total + spec.transition_weight * transition
    return total


__all__ = [
    "CALIBRATION_SCALE_V1",
    "CALIBRATION_SCALE_VERSION",
    "OBJECTIVE_KL_ONLY",
    "OBJECTIVE_KL_STATE",
    "OBJECTIVE_KL_TRANSITION",
    "OBJECTIVE_KL_TRANSITION_STATE",
    "OBJECTIVES",
    "ObjectiveError",
    "ObjectiveSpec",
    "combine",
    "normalized_state_loss",
    "specification",
    "transition_loss",
    "typed_slot_tensor",
]
