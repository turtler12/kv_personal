from __future__ import annotations

import pytest

from integrations.openhands.run_openhands import build_llm_kwargs, build_parser


def test_build_llm_kwargs_configures_cache_aware_chat_mode() -> None:
    kwargs = build_llm_kwargs(
        model="openai/onetriangle-coder",
        api_key="gateway-key",
        base_url="http://127.0.0.1:8010/v1/",
        project="kv_cache",
        role="implementation",
        repo_snapshot="abc123",
    )

    assert kwargs["model"] == "openai/onetriangle-coder"
    assert kwargs["base_url"] == "http://127.0.0.1:8010/v1"
    assert kwargs["api_mode"] == "chat"
    assert kwargs["native_tool_calling"] is False
    assert kwargs["caching_prompt"] is True
    assert kwargs["capability_overrides"] == {
        "supports_prompt_cache": True,
        "supports_prompt_cache_key": True,
    }
    assert kwargs["temperature"] == 0
    assert kwargs["max_output_tokens"] == 1_024
    assert kwargs["input_cost_per_token"] == 0
    assert kwargs["output_cost_per_token"] == 0
    assert kwargs["extra_headers"] == {
        "X-OneTriangle-Project": "kv_cache",
        "X-OneTriangle-Role": "implementation",
        "X-OneTriangle-Repo-Snapshot": "abc123",
    }
    assert kwargs["litellm_extra_body"] == {
        "one_triangle": {
            "project": "kv_cache",
            "role": "implementation",
            "repo_snapshot": "abc123",
        }
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", ""),
        ("api_key", "  "),
        ("base_url", ""),
    ],
)
def test_build_llm_kwargs_rejects_missing_connection_values(
    field: str,
    value: str,
) -> None:
    values = {
        "model": "openai/onetriangle-coder",
        "api_key": "gateway-key",
        "base_url": "http://127.0.0.1:8010/v1",
        "project": "kv_cache",
        "role": "implementation",
        "repo_snapshot": "abc123",
    }
    values[field] = value

    with pytest.raises(ValueError, match=field):
        build_llm_kwargs(**values)


def test_parser_defaults_target_the_local_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "ONE_TRIANGLE_MODEL",
        "ONE_TRIANGLE_BASE_URL",
        "ONE_TRIANGLE_API_KEY",
        "ONE_TRIANGLE_PROJECT",
        "ONE_TRIANGLE_ROLE",
        "ONE_TRIANGLE_REPO_SNAPSHOT",
        "OPENHANDS_WORKSPACE",
    ):
        monkeypatch.delenv(name, raising=False)

    args = build_parser().parse_args(["inspect the repository"])

    assert args.model == "openai/onetriangle-coder"
    assert args.project == "kv_cache"
    assert args.role == "openhands-agent"
    assert args.repo_snapshot == "working-tree"
