"""Run an OpenHands agent against a OneTriangle OpenAI-compatible gateway.

OpenHands is imported only by ``run_agent`` so configuration code and
``--help`` remain usable before the optional SDK packages are installed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence


def build_llm_kwargs(
    *,
    model: str,
    api_key: str,
    base_url: str,
    project: str,
    role: str,
    repo_snapshot: str,
) -> dict[str, Any]:
    """Return deterministic OpenHands LLM arguments without reading global state."""
    if not model.strip():
        raise ValueError("model must not be empty")
    if not api_key.strip():
        raise ValueError("api_key must not be empty")
    if not base_url.strip():
        raise ValueError("base_url must not be empty")

    metadata = {
        "X-OneTriangle-Project": project,
        "X-OneTriangle-Role": role,
        "X-OneTriangle-Repo-Snapshot": repo_snapshot,
    }
    return {
        "model": model,
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "api_mode": "chat",
        "native_tool_calling": False,
        "caching_prompt": True,
        "capability_overrides": {
            "supports_prompt_cache": True,
            "supports_prompt_cache_key": True,
        },
        "extra_headers": metadata,
        "litellm_extra_body": {
            "one_triangle": {
                "project": project,
                "role": role,
                "repo_snapshot": repo_snapshot,
            }
        },
        "temperature": 0,
        "max_output_tokens": 1_024,
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "usage_id": f"onetriangle:{project}:{role}",
    }


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run OpenHands through a OneTriangle OpenAI-compatible gateway."
    )
    parser.add_argument("prompt", help="Task for the OpenHands agent")
    parser.add_argument(
        "--workspace",
        default=_env("OPENHANDS_WORKSPACE", os.getcwd()),
        help="Repository workspace available to the agent (default: current directory)",
    )
    parser.add_argument(
        "--model",
        default=_env("ONE_TRIANGLE_MODEL", "openai/onetriangle-coder"),
        help="LiteLLM/OpenHands model name",
    )
    parser.add_argument(
        "--base-url",
        default=_env("ONE_TRIANGLE_BASE_URL"),
        help="OpenAI-compatible API root, for example http://localhost:8000/v1",
    )
    parser.add_argument(
        "--api-key",
        default=_env("ONE_TRIANGLE_API_KEY"),
        help="Gateway API key (prefer ONE_TRIANGLE_API_KEY over a command-line value)",
    )
    parser.add_argument(
        "--project",
        default=_env("ONE_TRIANGLE_PROJECT", "kv_cache"),
        help="OneTriangle project metadata value",
    )
    parser.add_argument(
        "--role",
        default=_env("ONE_TRIANGLE_ROLE", "openhands-agent"),
        help="OneTriangle role metadata value",
    )
    parser.add_argument(
        "--repo-snapshot",
        default=_env("ONE_TRIANGLE_REPO_SNAPSHOT", "working-tree"),
        help="OneTriangle repository snapshot identifier, preferably an immutable Git SHA",
    )
    return parser


def _required(value: str | None, flag: str, env_name: str) -> str:
    if value:
        return value
    raise SystemExit(f"{flag} is required (or set {env_name})")


def run_agent(args: argparse.Namespace) -> None:
    """Import OpenHands lazily, construct its default agent, and run one task."""
    try:
        from openhands.sdk import Conversation, LLM
        from openhands.tools.preset.default import get_default_agent
    except ImportError as exc:
        raise SystemExit(
            "OpenHands is not installed. Run: "
            "python -m pip install openhands-sdk openhands-tools"
        ) from exc

    workspace = Path(args.workspace).expanduser().resolve()
    if not workspace.is_dir():
        raise SystemExit(f"workspace is not a directory: {workspace}")

    llm_kwargs = build_llm_kwargs(
        model=args.model,
        api_key=_required(args.api_key, "--api-key", "ONE_TRIANGLE_API_KEY"),
        base_url=_required(args.base_url, "--base-url", "ONE_TRIANGLE_BASE_URL"),
        project=args.project,
        role=args.role,
        repo_snapshot=args.repo_snapshot,
    )
    llm = LLM(**llm_kwargs)
    with TemporaryDirectory(prefix="onetriangle-openhands-") as persistence_dir:
        conversation = Conversation(
            agent=get_default_agent(llm=llm, cli_mode=True),
            workspace=str(workspace),
            persistence_dir=persistence_dir,
        )
        try:
            conversation.send_message(args.prompt)
            conversation.run()
        finally:
            conversation.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_agent(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
