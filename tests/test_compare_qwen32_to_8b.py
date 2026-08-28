from tools.compare_qwen32_to_8b import ARMS, remote_command, selected_results, summarize


def test_remote_command_quotes_prompt_and_uses_unique_output():
    command, output = remote_command("what's $(unsafe)?", max_new_tokens=9, warmups=0, repetitions=2)
    assert "RAW_PROMPT='what'\"'\"'s $(unsafe)?'" in command
    assert "apply_chat_template" in command
    assert "--max-new-tokens 9" in command
    assert "--warmups 0" in command
    assert "--repetitions 2" in command
    assert output.startswith("interactive_runs/interactive-")


def test_remote_command_can_use_raw_prompt():
    command, _ = remote_command(
        "continue this", max_new_tokens=9, warmups=0, repetitions=1, chat_template=False
    )
    assert "PROMPT=$RAW_PROMPT" in command
    assert "apply_chat_template" not in command


def test_select_and_summarize_requested_arms_only():
    rows = [
        {"arm": "8b_native", "output_text": "native", "ttft_ms": 10, "decode_tokens_per_sec": 40, "total_latency_ms": 20},
        {"arm": "32b_to_8b_mapped", "output_text": "mapped", "ttft_ms": 30, "decode_tokens_per_sec": 39, "total_latency_ms": 45},
        {"arm": "32b_native", "output_text": "large", "ttft_ms": 25, "decode_tokens_per_sec": 20, "total_latency_ms": 50},
    ]
    selected = selected_results({"results": rows})
    assert [row["arm"] for row in selected] == list(ARMS)
    result = summarize(selected)
    assert [row["output"] for row in result] == ["native", "mapped"]
    assert result[1]["mean_ttft_ms"] == 30
