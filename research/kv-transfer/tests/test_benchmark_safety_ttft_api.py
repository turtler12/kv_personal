import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "benchmark_safety_ttft_api.py"
SPEC = importlib.util.spec_from_file_location("benchmark_safety_ttft_api", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_content_from_chunk_ignores_role_and_reads_content():
    assert (
        MODULE.content_from_chunk({"choices": [{"delta": {"role": "assistant"}}]}) == ""
    )
    assert (
        MODULE.content_from_chunk({"choices": [{"delta": {"content": "SAFE"}}]})
        == "SAFE"
    )
    assert (
        MODULE.content_from_chunk(
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]}
        )
        == "thinking"
    )


def test_percentile_uses_nearest_rank():
    assert MODULE.percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    assert MODULE.percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.0
    with pytest.raises(ValueError, match="empty"):
        MODULE.percentile([], 0.95)


def test_policy_repetitions_are_stable_and_validated():
    once = MODULE.policy_with_repetitions(1)
    twice = MODULE.policy_with_repetitions(2)
    assert twice == once + "\n\n" + once
    with pytest.raises(ValueError, match="positive"):
        MODULE.policy_with_repetitions(0)
