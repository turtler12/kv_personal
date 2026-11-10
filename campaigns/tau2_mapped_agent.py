"""Public tau2 Agent adapter for an exact KVT mapped-generation endpoint.

The adapter preserves tau2's standard LLMAgent prompt, message history, tools, and
ToolCall objects. It refuses to start unless the serving endpoint attests the exact
pair/map path. The endpoint itself must perform source native prefill, sup1k_s2_tok
mapping, receiver KV injection, and receiver generation for every turn.
"""
from __future__ import annotations

import os

import httpx
from tau2.agent.llm_agent import LLMAgent
from tau2.registry import registry

EXPECTED = {
    "pair": "qwen3.5-4b__qwen3.8-27b",
    "map": "sup1k_s2_tok",
    "source": "qwen3.5-4b",
    "receiver": "qwen3.8-27b",
    "generation_path": "kvt_exact_mapped_cache",
    "multi_turn_tools": True,
}


class ExactKvtMappedAgent(LLMAgent):
    """Standard tau2 text agent routed to an attested exact KVT endpoint."""

    def __init__(self, tools, domain_policy, llm="openai/qwen3.8-27b-kvt-mapped", llm_args=None, **kwargs):
        base = os.environ.get("TAU2_MAPPED_BASE_URL")
        if not base:
            raise RuntimeError("TAU2_MAPPED_BASE_URL is required")
        api_key = os.environ.get("TAU2_MAPPED_API_KEY", "not-needed")
        headers = {"Authorization": f"Bearer {api_key}"}
        with httpx.Client(timeout=10) as client:
            response = client.get(base.rstrip("/") + "/v1/kvt/provenance", headers=headers)
            response.raise_for_status()
            proof = response.json()
        mismatches = {key: (proof.get(key), value) for key, value in EXPECTED.items() if proof.get(key) != value}
        if mismatches:
            raise RuntimeError(f"mapped endpoint provenance mismatch: {mismatches}")
        args = dict(llm_args or {})
        args["api_base"] = base.rstrip("/") + "/v1"
        args["api_key"] = api_key
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=args,
                         additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()))


def create_exact_kvt_mapped_agent(tools, domain_policy, **kwargs):
    return ExactKvtMappedAgent(tools=tools, domain_policy=domain_policy, **kwargs)


def register() -> None:
    if registry.get_agent_factory("exact_kvt_mapped_agent") is None:
        registry.register_agent_factory(create_exact_kvt_mapped_agent, "exact_kvt_mapped_agent")
