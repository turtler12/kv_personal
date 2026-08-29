import pytest

from tools.compare_qwen32_to_8b_ui import HTML, validate_request


def test_ui_contains_both_models_and_metrics():
    assert "Native Qwen3-8B" in HTML
    assert "32B prefill → 8B decode" in HTML
    assert "TTFT" in HTML
    assert "Decode" in HTML
    assert "Total" in HTML
    assert "Native Qwen3-32B" in HTML
    assert "32B → 8B decode speedup vs native 32B" in HTML
    assert "8B prefill → 32B decode" in HTML
    assert "Prior held-out quality gates failed" in HTML
    assert "8B → 32B decode TPS" in HTML


def test_validate_request_applies_defaults_and_trims_prompt():
    assert validate_request({"prompt": "  hello  "}) == {
        "prompt": "hello",
        "max_new_tokens": 128,
        "warmups": 1,
        "repetitions": 1,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": ""},
        {"prompt": "hi", "max_new_tokens": 0},
        {"prompt": "hi", "warmups": -1},
        {"prompt": "hi", "repetitions": True},
    ],
)
def test_validate_request_rejects_invalid_input(payload):
    with pytest.raises(ValueError):
        validate_request(payload)
