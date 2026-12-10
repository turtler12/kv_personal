import pytest
import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_question_film import apply, gains, question_feature
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_question_film_fit import actual_error, chosen_queries, question_positions


def test_conditioner_ignores_context_and_continuation_and_masks_crossing_tokens():
    table = torch.randn(100, 12)
    projection = torch.randn(12, 16)
    ids = list(range(20))
    row = dict(input_ids_sha256=digest(ids), question_positions=[10, 11, 12], continuation_positions=[17, 18, 19])
    pos = question_positions(row, ids, 8)
    value = question_feature(ids, pos, table, projection)
    changed = ids.copy()
    changed[:10] = [85] * 10
    changed[13:] = [86] * 7
    assert torch.equal(question_feature(changed, pos, table, projection), value)
    with pytest.raises(AssertionError):
        question_positions(dict(row, question_positions=[10, 17]), ids, 8)
    with pytest.raises(AssertionError):
        question_positions(row, changed, 8)
    capture = dict(positions=torch.tensor([9, 10, 11, 12, 16, 17, 18, 19]))
    row["requested_capture_positions"] = capture["positions"].tolist()
    chosen = chosen_queries(capture, row)
    assert [(kind, ix.tolist()) for kind, ix in chosen] == [("question", [2, 3]), ("answer", [6, 7])]


def test_value_gain_preserves_keys_and_opening_and_one_is_frozen_exactly():
    torch.manual_seed(57)
    token, kv = torch.randn(21, 128), torch.randn(21, 2, 128).bfloat16()
    key, value = torch.randn(2, 385, 128).bfloat16()
    original = apply_weights(token, kv, 12, key, value)
    assert torch.equal(apply(token, kv, 12, key, value, 1), original)
    for gain in (0, 0.3, 1.5, 2):
        result = apply(token, kv, 12, key, value, gain)
        assert torch.equal(result[:, 0], original[:, 0])
        assert torch.equal(result[:12], kv[:12])
    weights = dict(
        mean=torch.zeros(16), scale=torch.ones(16), conditional=torch.zeros(8, 17), unconditional=torch.zeros(8)
    )
    assert torch.equal(gains(torch.randn(16), weights, conditional=True), torch.ones(8))


def test_calibration_evaluates_actual_bfloat16_rounding_not_float_proxy():
    native = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    correction = torch.tensor([[0.012, 0.034], [0.056, 0.078]])
    frozen = (native + correction).bfloat16().float()
    ex = dict(
        native=native,
        correction=correction,
        frozen=frozen,
        mass=torch.eye(2)[None],
        error=torch.zeros(1, 2, 2),
        energy=torch.ones(1, 2),
    )
    assert actual_error(ex, 1) == 0
    expected = (((native + 0.3 * correction).bfloat16().float() - frozen).square().sum(-1)).mean()
    assert actual_error(ex, 0.3) == float(expected)
