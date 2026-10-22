from __future__ import annotations

import pytest
import torch

from kvt.qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache
from kvt.qwen35_stage2_objective import (
    CALIBRATION_SCALE_V1,
    OBJECTIVE_KL_ONLY,
    OBJECTIVE_KL_STATE,
    OBJECTIVE_KL_TRANSITION_STATE,
    ObjectiveError,
    combine,
    normalized_state_loss,
    specification,
    transition_loss,
)


def _attention_cache(keys: torch.Tensor, values: torch.Tensor) -> Qwen35Cache:
    return Qwen35Cache([FullAttentionState(keys, values, True)])


def test_default_objective_is_pure_kl_only() -> None:
    spec = specification(OBJECTIVE_KL_ONLY)
    assert spec.kl_weight == 1.0
    assert spec.state_weight == 0.0
    assert spec.transition_weight == 0.0
    assert not spec.wants_state
    assert not spec.wants_transition


def test_kl_only_rejects_nonzero_ablation_weights() -> None:
    with pytest.raises(ObjectiveError, match="must be exactly 0.0"):
        specification(OBJECTIVE_KL_ONLY, state_weight=0.1)
    with pytest.raises(ObjectiveError, match="must be exactly 0.0"):
        specification(OBJECTIVE_KL_ONLY, transition_weight=0.1)


def test_kl_state_requires_a_positive_state_weight() -> None:
    with pytest.raises(ObjectiveError, match="must be a finite positive number"):
        specification(OBJECTIVE_KL_STATE, state_weight=0.0)
    with pytest.raises(ObjectiveError, match="must be a finite positive number"):
        specification(OBJECTIVE_KL_STATE, state_weight=-1.0)
    with pytest.raises(ObjectiveError, match="must be a finite positive number"):
        specification(OBJECTIVE_KL_STATE, state_weight=float("nan"))
    spec = specification(OBJECTIVE_KL_STATE, state_weight=0.25)
    assert spec.wants_state and not spec.wants_transition
    assert spec.state_weight == 0.25


def test_kl_state_rejects_an_unrequested_transition_weight() -> None:
    with pytest.raises(ObjectiveError, match="must be exactly 0.0"):
        specification(OBJECTIVE_KL_STATE, state_weight=0.25, transition_weight=0.1)


def test_kl_transition_state_requires_both_positive_weights() -> None:
    with pytest.raises(ObjectiveError):
        specification(OBJECTIVE_KL_TRANSITION_STATE, state_weight=0.25, transition_weight=0.0)
    with pytest.raises(ObjectiveError):
        specification(OBJECTIVE_KL_TRANSITION_STATE, state_weight=0.0, transition_weight=0.25)
    spec = specification(OBJECTIVE_KL_TRANSITION_STATE, state_weight=0.25, transition_weight=0.5)
    assert spec.wants_state and spec.wants_transition


def test_unsupported_objective_label_fails_closed() -> None:
    with pytest.raises(ObjectiveError, match="unsupported stage-2 objective"):
        specification("not_a_real_objective")


def test_choice_objectives_resolve_kl_and_optional_transition() -> None:
    from kvt.qwen35_stage2_objective import (
        OBJECTIVE_CHOICE_KL,
        OBJECTIVE_CHOICE_KL_TRANSITION,
    )

    choice = specification(OBJECTIVE_CHOICE_KL)
    assert choice.kl_weight == 1.0
    assert not choice.wants_transition
    transitioned = specification(OBJECTIVE_CHOICE_KL_TRANSITION, transition_weight=0.2)
    assert transitioned.kl_weight == 1.0
    assert transitioned.transition_weight == 0.2
    assert transitioned.wants_transition


def test_combine_matches_kl_only_exactly_for_the_default_objective() -> None:
    spec = specification(OBJECTIVE_KL_ONLY)
    kl = torch.tensor(1.25)
    total = combine(spec, kl=kl)
    torch.testing.assert_close(total, kl)


def test_combine_fails_closed_on_missing_or_extra_terms() -> None:
    kl_only = specification(OBJECTIVE_KL_ONLY)
    with pytest.raises(ObjectiveError, match="does not use a state loss term"):
        combine(kl_only, kl=torch.tensor(1.0), state=torch.tensor(0.1))

    kl_state = specification(OBJECTIVE_KL_STATE, state_weight=0.1)
    with pytest.raises(ObjectiveError, match="requires a state loss term"):
        combine(kl_state, kl=torch.tensor(1.0))


def test_combine_weights_each_requested_term() -> None:
    spec = specification(
        OBJECTIVE_KL_TRANSITION_STATE, state_weight=2.0, transition_weight=3.0
    )
    total = combine(
        spec, kl=torch.tensor(1.0), state=torch.tensor(5.0), transition=torch.tensor(7.0)
    )
    torch.testing.assert_close(total, torch.tensor(1.0 + 2.0 * 5.0 + 3.0 * 7.0))


def test_normalized_state_loss_is_zero_for_an_identical_cache() -> None:
    cache = _attention_cache(torch.randn(1, 1, 4, 2), torch.randn(1, 1, 4, 2))
    loss = normalized_state_loss(cache, cache, target_qk_heads=2, target_head_dim=1)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_normalized_state_loss_uses_frozen_calibration_scale() -> None:
    target = _attention_cache(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    candidate = _attention_cache(torch.ones(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    # attn slots use the neutral scale 1.0, and target reference power is 0 for
    # "attn_value" -> only "attn_key" contributes, with scale 1.0 and a
    # nonzero candidate but zero target reference, which must fail closed.
    with pytest.raises(ObjectiveError, match="degenerate"):
        normalized_state_loss(candidate, target, target_qk_heads=1, target_head_dim=1)


def _recurrent_only_cache(recurrent: torch.Tensor) -> Qwen35Cache:
    return Qwen35Cache([LinearAttentionState(None, recurrent, False, True, True)])


def test_normalized_state_loss_scales_by_frozen_recurrent_constant() -> None:
    target = _recurrent_only_cache(torch.full((1, 1, 1, 1), 2.0))
    candidate = _recurrent_only_cache(torch.full((1, 1, 1, 1), 3.0))
    scale = CALIBRATION_SCALE_V1["linear_recurrent"]
    loss = normalized_state_loss(candidate, target, target_qk_heads=1, target_head_dim=0)
    expected = (1.0**2) / (scale * scale * (2.0**2))
    assert float(loss) == pytest.approx(expected, rel=1e-5)


def test_normalized_state_loss_rejects_mismatched_layer_counts() -> None:
    one_layer = _attention_cache(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    two_layers = Qwen35Cache(
        [
            FullAttentionState(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1), True),
            FullAttentionState(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1), True),
        ]
    )
    with pytest.raises(ObjectiveError, match="layer counts differ"):
        normalized_state_loss(one_layer, two_layers, target_qk_heads=1, target_head_dim=1)


def test_normalized_state_loss_rejects_mismatched_shapes() -> None:
    target = _attention_cache(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    candidate = _attention_cache(torch.zeros(1, 1, 3, 1), torch.zeros(1, 1, 3, 1))
    with pytest.raises(ObjectiveError, match="shape mismatch"):
        normalized_state_loss(candidate, target, target_qk_heads=1, target_head_dim=1)


def test_normalized_state_loss_rejects_unknown_calibration_slots() -> None:
    cache = _attention_cache(torch.randn(1, 1, 2, 1), torch.randn(1, 1, 2, 1))
    with pytest.raises(ObjectiveError, match="unknown calibration scale slots"):
        normalized_state_loss(
            cache, cache, target_qk_heads=1, target_head_dim=1, scales={"bogus_slot": 1.0}
        )


def test_normalized_state_loss_is_differentiable_through_the_candidate() -> None:
    target = _attention_cache(torch.full((1, 1, 2, 1), 2.0), torch.ones(1, 1, 2, 1))
    keys = torch.ones(1, 1, 2, 1, requires_grad=True)
    candidate = _attention_cache(keys, torch.ones(1, 1, 2, 1))
    loss = normalized_state_loss(candidate, target, target_qk_heads=1, target_head_dim=1)
    loss.backward()
    assert keys.grad is not None
    assert torch.count_nonzero(keys.grad) > 0


def test_transition_loss_fails_closed_without_a_replay_callable() -> None:
    cache = _attention_cache(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    with pytest.raises(ObjectiveError, match="receiver replay"):
        transition_loss(
            cache,
            cache,
            cache,
            transition_replay=None,
            target_qk_heads=1,
            target_head_dim=1,
        )


def test_transition_loss_calls_the_supplied_replay_and_compares_recurrent_state() -> None:
    previous_mapped = _recurrent_only_cache(torch.full((1, 1, 1, 1), 0.5))
    native_previous = _recurrent_only_cache(torch.full((1, 1, 1, 1), 1.0))
    native_next = _recurrent_only_cache(torch.full((1, 1, 1, 1), 2.0))
    calls = []

    def replay(state: Qwen35Cache) -> Qwen35Cache:
        calls.append(state)
        return native_next

    loss = transition_loss(
        previous_mapped,
        native_previous,
        native_next,
        transition_replay=replay,
        target_qk_heads=1,
        target_head_dim=1,
    )
    assert calls == [previous_mapped]
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_transition_loss_ignores_full_attention_history() -> None:
    recurrent = LinearAttentionState(
        None, torch.full((1, 1, 1, 1), 2.0), False, True, True
    )
    native_next = Qwen35Cache(
        [
            FullAttentionState(torch.ones(1, 1, 2, 1), torch.ones(1, 1, 2, 1), True),
            recurrent,
        ]
    )
    predicted_next = Qwen35Cache(
        [
            FullAttentionState(
                torch.full((1, 1, 2, 1), 100.0),
                torch.full((1, 1, 2, 1), -100.0),
                True,
            ),
            recurrent,
        ]
    )
    loss = transition_loss(
        predicted_next,
        native_next,
        native_next,
        transition_replay=lambda state: state,
        target_qk_heads=1,
        target_head_dim=1,
    )
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_transition_loss_rejects_a_replay_with_the_wrong_layer_count() -> None:
    previous_mapped = _attention_cache(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    native_previous = _attention_cache(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1))
    bad_next = Qwen35Cache(
        [
            FullAttentionState(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1), True),
            FullAttentionState(torch.zeros(1, 1, 2, 1), torch.zeros(1, 1, 2, 1), True),
        ]
    )
    with pytest.raises(ObjectiveError, match="different layer count"):
        transition_loss(
            previous_mapped,
            native_previous,
            bad_next,
            transition_replay=lambda state: bad_next,
            target_qk_heads=1,
            target_head_dim=1,
        )
