from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "continuation_scoring", HERE / "continuation_scoring.py"
)
assert SPEC is not None and SPEC.loader is not None
scoring = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scoring)


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def ids() -> tuple[list[int], list[int], list[int]]:
    prefix = list(range(100, 107))
    continuation = [index % 5 for index in range(65)]
    return prefix, continuation, continuation[1:]


def cached_trace(prefix: list[int], continuation: list[int]) -> list[dict[str, object]]:
    consumed = continuation[:-1]
    return [
        {
            "model_id": "receiver",
            "purpose": "natural-relative-transfer",
            "input_tokens": 64,
            "input_ids_sha256": digest([consumed]),
            "cache_present": True,
            "cache_seq_length": len(prefix),
            "prefix_tokens_forwarded": 0,
            "used_native_prefix": False,
            "generated_native_prefix": False,
        }
    ]


def test_score_logits_matches_independent_nll_and_full_kl() -> None:
    _, _, targets = ids()
    native = torch.zeros((1, 64, 5), dtype=torch.float64)
    arm = torch.zeros_like(native)
    for index, target in enumerate(targets):
        native[0, index, target] = 2.0
        arm[0, index, target] = 1.0
        arm[0, index, (target + 1) % 5] = 0.5

    measured = scoring.score_logits(native, arm, targets, torch)
    labels = torch.tensor(targets)
    wanted_native = torch.nn.functional.cross_entropy(
        native.float().reshape(-1, 5), labels
    ).item()
    wanted_arm = torch.nn.functional.cross_entropy(
        arm.float().reshape(-1, 5), labels
    ).item()
    native_probability = native.float().softmax(-1)
    wanted_kl = (
        native_probability
        * (native.float().log_softmax(-1) - arm.float().log_softmax(-1))
    ).sum(-1).mean().item()

    assert measured["native_nll"] == pytest.approx(wanted_native)
    assert measured["arm_nll"] == pytest.approx(wanted_arm)
    assert measured["nll_delta"] == pytest.approx(wanted_arm - wanted_native)
    assert measured["kl_native_to_arm"] == pytest.approx(wanted_kl, abs=1e-6)
    assert measured["scored_tokens"] == 64
    assert measured["target_ids_sha256"] == digest([targets])


def test_native_cached_parity_and_exact_arm_inventory() -> None:
    _, _, targets = ids()
    native = torch.randn((1, 64, 11), generator=torch.Generator().manual_seed(9))
    arms = {name: native.clone() for name in scoring.REQUIRED_CACHED_ARMS}
    measured = scoring.score_arm_set(native, arms, targets, torch)
    assert list(measured) == list(scoring.REQUIRED_CACHED_ARMS)
    assert abs(measured["native_cached"]["nll_delta"]) < 1e-7
    assert abs(measured["native_cached"]["kl_native_to_arm"]) < 1e-7

    del arms["shuffled_source"]
    with pytest.raises(scoring.ContinuationScoringError, match="missing=.*shuffled_source"):
        scoring.score_arm_set(native, arms, targets, torch)


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda tensor: tensor[:, :-1], "matching.*shapes"),
        (lambda tensor: tensor.clone().index_fill_(2, torch.tensor([0]), float("nan")), "finite"),
    ],
)
def test_score_logits_rejects_bad_shapes_and_nonfinite_values(mutation, message: str) -> None:
    _, _, targets = ids()
    native = torch.zeros((1, 64, 8))
    with pytest.raises(scoring.ContinuationScoringError, match=message):
        scoring.score_logits(native, mutation(native), targets, torch)


def test_target_binding_rejects_wrong_labels_and_out_of_vocab_ids() -> None:
    _, continuation, targets = ids()
    wrong = targets.copy()
    wrong[3] += 1
    with pytest.raises(scoring.ContinuationScoringError, match=r"continuation_ids\[1:\]"):
        scoring.validate_target_ids(continuation, wrong)
    with pytest.raises(scoring.ContinuationScoringError, match="exceeds"):
        scoring.score_logits(
            torch.zeros((1, 64, 5)), torch.zeros((1, 64, 5)), [9] * 64, torch
        )


def test_validates_native_full_prefill_and_cached_suffix_geometry() -> None:
    prefix, continuation, targets = ids()
    full_inputs = prefix + continuation[:-1]
    full_trace = [
        {
            "model_id": "receiver",
            "purpose": "natural-relative-transfer",
            "input_tokens": len(full_inputs),
            "input_ids_sha256": digest([full_inputs]),
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": len(prefix),
            "used_native_prefix": True,
            "generated_native_prefix": True,
        }
    ]
    full = scoring.validate_execution(
        full_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id="receiver",
        purpose="natural-relative-transfer",
    )
    cached = scoring.validate_execution(
        cached_trace(prefix, continuation),
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id="receiver",
        purpose="natural-relative-transfer",
    )
    prefill_trace = [
        {
            "input_tokens": len(prefix),
            "input_ids_sha256": digest([prefix]),
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": len(prefix),
            "used_native_prefix": True,
            "generated_native_prefix": True,
        }
    ]
    prefill = scoring.validate_prefill(prefill_trace, prefix)

    assert full["consumed_input_ids"] == full_inputs
    assert full["cache_tokens_consumed"] == 0
    assert cached["consumed_input_ids"] == continuation[:-1]
    assert cached["cache_tokens_consumed"] == len(prefix)
    assert cached["target_ids"] == targets
    assert prefill["resulting_cache_tokens"] == len(prefix)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("prefix_tokens_forwarded", 7, "geometry"),
        ("cache_seq_length", 99, "geometry"),
        ("input_ids_sha256", "0" * 64, "different token IDs"),
        ("input_tokens", 63, "wrong token count"),
    ],
)
def test_cached_trace_rejects_prefix_leak_wrong_cache_and_consumed_ids(
    field: str, value: object, message: str
) -> None:
    prefix, continuation, _ = ids()
    trace = cached_trace(prefix, continuation)
    trace[0][field] = value
    with pytest.raises(scoring.ContinuationScoringError, match=message):
        scoring.validate_execution(
            trace,
            len(prefix),
            continuation,
            execution_kind="cached_suffix",
        )


def test_rejects_wrong_continuation_length_and_native_without_prefix_ids() -> None:
    prefix, continuation, _ = ids()
    with pytest.raises(scoring.ContinuationScoringError, match="exactly 65"):
        scoring.validate_execution(
            cached_trace(prefix, continuation),
            len(prefix),
            continuation[:-1],
            execution_kind="cached_suffix",
        )
    with pytest.raises(scoring.ContinuationScoringError, match="requires prefix_ids"):
        scoring.validate_execution(
            cached_trace(prefix, continuation),
            len(prefix),
            continuation,
            execution_kind="native_full",
        )
