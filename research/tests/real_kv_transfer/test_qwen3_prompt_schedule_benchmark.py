from __future__ import annotations

from pathlib import Path

import pytest

from router.research.real_kv_transfer.qwen3_prompt_schedule_benchmark import (
    GateSignal,
    prefix_agreement,
    parse_args,
    select_route,
)
from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import DEFAULT_CONFIG


def test_prefix_agreement_stops_at_first_mismatch() -> None:
    assert prefix_agreement([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert prefix_agreement([1, 2], [9, 2]) == 0
    assert prefix_agreement([1, 2], [1, 2]) == 2


def test_prefix_agreement_requires_equal_blocks() -> None:
    with pytest.raises(ValueError, match="equal length"):
        prefix_agreement([1], [1, 2])


def test_route_uses_best_mapped_signal_and_selected_k() -> None:
    signal = GateSignal(gate_width=4, native_agreement=3, ridge_agreement=2, direct_agreement=1)

    decision = select_route(signal, assistant_k=6, min_mapped_agreement=2)

    assert decision.route == "assistant_model"
    assert decision.selected_k == 6
    assert decision.reason == "agreement_gate_passed"
    assert signal.mapped_agreement == 2
    assert signal.mapped_fraction == pytest.approx(0.5)


def test_route_falls_back_to_native_below_mapped_threshold() -> None:
    signal = GateSignal(gate_width=4, native_agreement=4, ridge_agreement=1, direct_agreement=0)

    decision = select_route(signal, assistant_k=4, min_mapped_agreement=2)

    assert decision.route == "native"
    assert decision.selected_k is None
    assert decision.reason == "mapped_agreement_below_threshold"


def test_optional_native_guard_can_force_native_route() -> None:
    signal = GateSignal(gate_width=4, native_agreement=1, ridge_agreement=4, direct_agreement=4)

    decision = select_route(
        signal, assistant_k=4, min_mapped_agreement=2, require_native_agreement=2
    )

    assert decision.route == "native"
    assert decision.reason == "native_agreement_below_threshold"


def test_route_validation_rejects_invalid_policy() -> None:
    signal = GateSignal(gate_width=4, native_agreement=1, ridge_agreement=1, direct_agreement=1)
    with pytest.raises(ValueError, match="assistant_k"):
        select_route(signal, assistant_k=0, min_mapped_agreement=1)
    with pytest.raises(ValueError, match="within gate width"):
        select_route(signal, assistant_k=1, min_mapped_agreement=5)


def test_cli_defaults_to_pinned_split_device_campaign(tmp_path: Path) -> None:
    args = parse_args([
        "--mapper", "mapper.safetensors",
        "--output", str(tmp_path / "out.json"),
        "--prompt", "hello",
    ])

    assert args.config == DEFAULT_CONFIG
    assert args.draft_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.gate_width == 4
    assert args.assistant_k == 4
    assert args.min_mapped_agreement == 2


def test_cli_rejects_threshold_wider_than_gate(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args([
            "--mapper", "mapper.safetensors",
            "--output", str(tmp_path / "out.json"),
            "--prompt", "hello",
            "--gate-width", "2",
            "--min-mapped-agreement", "3",
        ])
