from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from campaigns import tau2_mapped_service as service


def tool(name: str = "lookup") -> dict:
    return {"type": "function", "function": {"name": name, "description": "Look up a record",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}


def request(**updates) -> dict:
    body = {"model": service.MODEL_ID, "messages": [{"role": "user", "content": "Find A"}],
            "tools": [tool()], "tool_choice": "auto", "max_completion_tokens": 100}
    body.update(updates)
    return body


def test_provenance_matches_agent_contract_and_exact_pins() -> None:
    expected = {"pair": service.PAIR, "map": service.MAP_NAME, "source": service.SOURCE,
                "receiver": service.RECEIVER, "generation_path": "kvt_exact_mapped_cache",
                "multi_turn_tools": True}
    assert {key: service.PROVENANCE[key] for key in expected} == expected
    assert service.PROVENANCE["map_run_key"] == "bde6c40991a72115"
    assert service.PROVENANCE["map_digest"] == "fedaf565543273da"
    assert len(service.PROVENANCE["source_revision"]) == 40
    assert len(service.PROVENANCE["receiver_revision"]) == 40


def test_normalize_full_multiturn_tool_history() -> None:
    messages = [
        {"role": "system", "content": "Follow policy."},
        {"role": "user", "content": "Find A"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": None, "index": 0,
            "provider_specific_fields": None, "extra_headers": {"x": "ignored"},
            "function": {"name": "lookup", "arguments": '{"id":"A"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status":"ok"}'},
    ]
    normalized = service.normalize_messages(messages)
    assert normalized[2]["tool_calls"][0]["function"]["arguments"] == {"id": "A"}
    assert normalized[-1] == {"role": "tool", "content": '{"status":"ok"}'}


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "x"}, {"role": "system", "content": "late"}],
    [{"role": "assistant", "content": "done"}],
    [{"role": "tool", "tool_call_id": "missing", "content": "x"}],
    [{"role": "user", "content": ["not text"]}],
])
def test_invalid_message_histories_are_rejected(messages) -> None:
    with pytest.raises(service.RequestError):
        service.normalize_messages(messages)


class Tokenizer:
    def __init__(self):
        self.call = None

    def apply_chat_template(self, messages, **kwargs):
        self.call = (messages, kwargs)
        if kwargs["add_generation_prompt"]:
            return {"input_ids": [[11, 22, 33]]}
        if kwargs.get("tools"):
            return {"input_ids": [[11, 22]]}
        return {"input_ids": [[22]]}


def test_render_uses_receiver_template_tools_and_thinking_off() -> None:
    tok = Tokenizer()
    messages = service.normalize_messages([{"role": "user", "content": "Find A"}])
    tools = service.normalize_tools([tool()])
    assert service.render_prompt(tok, messages, tools) == (11, 22, 33)
    assert tok.call == (messages, {"tools": tools, "tokenize": True, "add_generation_prompt": True,
                                   "enable_thinking": False})


def exchange(call_id: str, name: str, arguments: dict, result: str) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}},
        ]},
        {"role": "tool", "content": result},
    ]


def test_prompt_guard_is_noop_for_ordinary_history() -> None:
    messages = [{"role": "system", "content": "Follow policy."}, {"role": "user", "content": "Find A"}]
    assert service.guarded_messages(messages, [tool()]) == messages


def test_prompt_guard_handles_unavailable_tool_and_lists_declared_functions() -> None:
    messages = [
        {"role": "system", "content": "Follow policy."},
        {"role": "user", "content": "Find A"},
        *exchange("call_1", "computer_use", {}, "Error: Tool 'computer_use' not found"),
    ]
    guarded = service.guarded_messages(messages, [tool("lookup"), tool("calculate")])
    assert guarded[0] == messages[0]
    assert len(guarded) == len(messages)
    assert guarded[-1]["content"] == (
        "Error: Tool 'computer_use' not found\n\n---\n"
        "Tool-use guard: declared functions are: lookup, calculate. "
        "Do not retry unavailable tools; use only a declared function or ask the user."
    )


def test_prompt_guard_blocks_repeated_identical_call_and_result() -> None:
    messages = [
        {"role": "user", "content": "Help"},
        *exchange("call_1", "calculate", {"expression": "1 + 1"}, "2"),
        *exchange("call_2", "calculate", {"expression": "1 + 1"}, "2"),
    ]
    guarded = service.guarded_messages(messages, [tool("calculate")])
    assert len(guarded) == len(messages)
    assert all(message["role"] != "system" for message in guarded)
    assert guarded[-1]["content"] == (
        "2\n\n---\n"
        "Tool-use guard: do not repeat the same call that just returned the same result. "
        "Choose a different declared action or ask the user."
    )


@pytest.mark.parametrize(("second_arguments", "second_result"), [
    ({"expression": "2 + 2"}, "4"),
    ({"expression": "1 + 1"}, "two"),
])
def test_prompt_guard_ignores_nonidentical_exchanges(second_arguments, second_result) -> None:
    messages = [
        {"role": "user", "content": "Help"},
        *exchange("call_1", "calculate", {"expression": "1 + 1"}, "2"),
        *exchange("call_2", "calculate", second_arguments, second_result),
    ]
    assert service.guarded_messages(messages, [tool("calculate")]) == messages


def test_prompt_guard_does_not_mutate_inputs() -> None:
    messages = [
        {"role": "system", "content": "Follow policy."},
        *exchange("call_1", "computer_use", {}, "Error: Tool 'computer_use' not found"),
    ]
    tools = [tool("lookup")]
    original_messages, original_tools = copy.deepcopy(messages), copy.deepcopy(tools)
    guarded = service.guarded_messages(messages, tools)
    guarded[1]["tool_calls"][0]["function"]["arguments"]["changed"] = True
    guarded[-1]["content"] = "changed"
    assert guarded is not messages
    assert messages == original_messages
    assert tools == original_tools


def test_native_tool_head_preserves_only_system_and_tool_schema_rows() -> None:
    tok = Tokenizer()
    messages = service.normalize_messages([
        {"role": "system", "content": "Follow policy."},
        {"role": "user", "content": "Find A"},
    ])
    tools = service.normalize_tools([tool()])
    assert service.render_native_tool_head(tok, messages, tools) == (11,)
    assert service.render_native_tool_head(tok, messages, None) == ()


class BoundaryTokenizer:
    """Small additive chat template whose message boundaries are observable."""

    _content_ids = {"policy": 10, "first": 20, "prior answer": 30, "latest": 40,
                    "result one": 60, "result two": 61}

    def apply_chat_template(self, messages, **kwargs):
        ids = [1] if kwargs.get("tools") else []
        for message in messages:
            if message["role"] == "assistant" and message.get("tool_calls"):
                ids.append(50)
            else:
                ids.append(self._content_ids[str(message.get("content", ""))])
        if kwargs["add_generation_prompt"]:
            ids.append(99)
        return {"input_ids": [ids]}


def _boundary_messages(raw: list[dict]) -> list[dict]:
    return service.normalize_messages(raw)


def test_mapped_prefix_first_user_is_only_receiver_native_head() -> None:
    tok = BoundaryTokenizer()
    messages = _boundary_messages([
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "first"},
    ])
    tools = service.normalize_tools([tool()])
    full = service.render_prompt(tok, messages, tools)

    assert full == (1, 10, 20, 99)
    assert service.render_native_head(tok, messages, tools) == (1, 10)
    assert service.render_mapped_prefix(tok, messages, tools, full) == (1, 10)


def test_mapped_prefix_later_user_maps_only_prior_context() -> None:
    tok = BoundaryTokenizer()
    messages = _boundary_messages([
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "prior answer"},
        {"role": "user", "content": "latest"},
    ])
    tools = service.normalize_tools([tool()])
    full = service.render_prompt(tok, messages, tools)
    mapped = service.render_mapped_prefix(tok, messages, tools, full)

    assert full == (1, 10, 20, 30, 40, 99)
    assert mapped == (1, 10, 20, 30)
    assert full[len(mapped):] == (40, 99)


class StrictBoundaryTokenizer(BoundaryTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        if not any(message["role"] == "user" for message in messages):
            raise RuntimeError("No user query found in messages.")
        return super().apply_chat_template(messages, **kwargs)


def test_mapped_prefix_later_user_never_renders_userless_history() -> None:
    tok = StrictBoundaryTokenizer()
    messages = _boundary_messages([
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "prior answer"},
        {"role": "user", "content": "latest"},
    ])
    tools = service.normalize_tools([tool()])
    full = service.render_prompt(tok, messages, tools)

    assert service.render_mapped_prefix(tok, messages, tools, full) == (1, 10, 20, 30)


def test_mapped_prefix_two_user_turns_keeps_both_exchanges_native(monkeypatch) -> None:
    monkeypatch.setenv("KVT_NATIVE_TAIL_USER_TURNS", "2")
    tok = BoundaryTokenizer()
    messages = _boundary_messages([
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "prior answer"},
        {"role": "user", "content": "latest"},
    ])
    tools = service.normalize_tools([tool()])
    full = service.render_prompt(tok, messages, tools)

    assert service.render_mapped_prefix(tok, messages, tools, full) == (1, 10)
    assert full[2:] == (20, 30, 40, 99)


def test_runtime_uses_bounded_mapped_prefix_for_multiturn() -> None:
    tok = BoundaryTokenizer()
    captured = {}
    messages = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "prior answer"},
        {"role": "user", "content": "latest"},
    ]
    requested = service.validate_request(request(messages=messages, tools=[tool()]))

    def generate(req, ids):
        captured.update(req=req, ids=ids)
        return service.Generation("done", len(ids), 1)

    response = service.Runtime(tok, generate).complete(requested)

    assert response["choices"][0]["message"]["content"] == "done"
    assert captured["ids"] == (1, 10, 20, 30, 40, 99)
    assert captured["req"]["_native_head"] == (1, 10)
    assert captured["req"]["_mapped_prefix_ids"] == (1, 10, 20, 30)


@pytest.mark.parametrize("value", ["0", "5", "bad"])
def test_native_tail_user_turns_rejects_invalid_values(value: str) -> None:
    with pytest.raises(RuntimeError, match=r"integer in \[1, 4\]"):
        service.native_tail_user_turns(value)


def test_mapped_prefix_tool_result_keeps_call_and_all_results_native() -> None:
    tok = BoundaryTokenizer()
    messages = _boundary_messages([
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": {"id": "A"}}},
            {"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": {"id": "B"}}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result one"},
        {"role": "tool", "tool_call_id": "call_2", "content": "result two"},
    ])
    tools = service.normalize_tools([tool()])
    full = service.render_prompt(tok, messages, tools)
    mapped = service.render_mapped_prefix(tok, messages, tools, full)

    assert full == (1, 10, 20, 50, 60, 61, 99)
    assert mapped == (1, 10)
    assert full[len(mapped):] == (20, 50, 60, 61, 99)


def test_render_with_pinned_receiver_tokenizer_when_cached() -> None:
    from huggingface_hub import constants

    from kvt.config.load import load_model
    from kvt.models import registry

    try:
        tok = registry.load_tokenizer(load_model(service.RECEIVER), cache_dir=constants.HF_HUB_CACHE,
                                      local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("pinned Qwen3.8 tokenizer is not in the local HF cache")
    if tok.vocab_size < 1000:
        pytest.skip("pinned Qwen3.8 tokenizer cache is incomplete")
    if tok.chat_template is None:
        tok.chat_template = (Path(__file__).resolve().parents[1] / "models/data/qwen3.8-27b_chat_template.jinja").read_text()
    messages = service.normalize_messages([{"role": "system", "content": "Follow policy."},
                                           {"role": "user", "content": "Find A"}])
    tools = service.normalize_tools([tool()])
    ids = service.render_prompt(tok, messages, tools)
    expected = tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True,
                                       enable_thinking=False)
    assert ids == tuple(expected["input_ids"] if hasattr(expected, "keys") else expected)
    text = tok.decode(ids, skip_special_tokens=False)
    assert "# Tools" in text and "<|im_start|>assistant" in text and "<think>" not in text


def test_plain_content_strips_chatml_boundaries() -> None:
    assert service.parse_tool_calls("answer<|im_end|>", set()) == ("answer", [])


def test_tool_call_parser_returns_openai_arguments_json() -> None:
    text = "Checking.\n<tool_call>\n<function=lookup>\n<parameter=id>\nA\n</parameter>\n" \
           "<parameter=limit>\n2\n</parameter>\n</function>\n</tool_call>"
    content, calls = service.parse_tool_calls(text, {"lookup"})
    assert content == "Checking."
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"id": "A", "limit": 2}
    assert calls[0]["id"].startswith("call_")


def test_declared_tool_call_wrapper_is_normalized() -> None:
    text = "<tool_call><function=call><parameter=name>lookup</parameter>" \
           '<parameter=arguments>{"id":"A"}</parameter></function></tool_call>'
    content, calls = service.parse_tool_calls(text, {"lookup"})
    assert content is None
    assert calls[0]["function"]["name"] == "lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"id": "A"}


def test_generic_wrapper_json_body_is_strictly_normalized() -> None:
    text = '<tool_call><function=call_function> {"name":"get_reservation_details",' \
           '"arguments":{"reservation_id":"3RK2T9"}} </function></tool_call>'
    content, calls = service.parse_tool_calls(text, {"get_reservation_details"})
    assert content is None
    assert calls[0]["function"]["name"] == "get_reservation_details"
    assert json.loads(calls[0]["function"]["arguments"]) == {"reservation_id": "3RK2T9"}


@pytest.mark.parametrize("body", [
    '{"name":"lookup","arguments":{"id":"A"},"extra":true}',
    '{"name":"unknown","arguments":{"id":"A"}}',
    '{"name":"lookup","arguments":',
    '{"name":"lookup","arguments":"not an object"}',
    '{"name":"lookup","arguments":{"id":"A"}} trailing',
])
def test_generic_wrapper_json_body_rejects_non_exact_inputs(body: str) -> None:
    text = f"<tool_call><function=call_function>{body}</function></tool_call>"
    assert service.parse_tool_calls(text, {"lookup"}) == (text, [])


def test_json_body_repair_preserves_parameter_and_non_wrapper_input_behavior() -> None:
    parameter_text = "<tool_call><function=call><parameter=name>lookup</parameter>" \
                     '<parameter=arguments>{"id":"A"}</parameter></function></tool_call>'
    _, calls = service.parse_tool_calls(parameter_text, {"lookup"})
    assert calls[0]["function"]["name"] == "lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"id": "A"}

    input_text = '<tool_call><function=lookup>{"id":"A"}</function></tool_call>'
    assert service.parse_tool_calls(input_text, {"lookup"}) == (input_text, [])


def test_opt_in_generic_tool_wrapper_is_normalized(monkeypatch) -> None:
    monkeypatch.setenv("KVT_GENERIC_TOOL_WRAPPERS", "1")
    text = "<tool_call><function=computer_use><parameter=action>get_user_details</parameter>" \
           "<parameter=user_id>raj_sanchez_7340</parameter></function></tool_call>"
    _, calls = service.parse_tool_calls(text, {"get_user_details"})
    assert calls[0]["function"]["name"] == "get_user_details"
    assert json.loads(calls[0]["function"]["arguments"]) == {"user_id": "raj_sanchez_7340"}


@pytest.mark.parametrize(("arguments", "allowed"), [
    ({"action": "left_click", "x": 1}, {"get_user_details"}),
    ({"action": "get_user_details", "name": "get_user_details"}, {"get_user_details"}),
])
def test_generic_tool_wrapper_rejects_unknown_or_ambiguous_dispatch(monkeypatch, arguments, allowed) -> None:
    monkeypatch.setenv("KVT_GENERIC_TOOL_WRAPPERS", "1")
    name, normalized = service.normalize_generic_tool_wrapper("computer_use", arguments, allowed)
    assert name == "computer_use"
    assert normalized is arguments


def test_generic_tool_wrapper_flag_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_GENERIC_TOOL_WRAPPERS", raising=False)
    arguments = {"action": "get_user_details", "user_id": "raj_sanchez_7340"}
    assert service.normalize_generic_tool_wrapper("computer_use", arguments, {"get_user_details"}) == (
        "computer_use", arguments)


def test_declared_generic_wrapper_is_not_normalized(monkeypatch) -> None:
    monkeypatch.setenv("KVT_GENERIC_TOOL_WRAPPERS", "1")
    arguments = {"action": "get_user_details", "user_id": "raj_sanchez_7340"}
    assert service.normalize_generic_tool_wrapper(
        "computer_use", arguments, {"computer_use", "get_user_details"}) == ("computer_use", arguments)


def test_generic_tool_wrapper_normalization_does_not_mutate_arguments() -> None:
    arguments = {"action": "get_user_details", "user_id": "raj_sanchez_7340"}
    original = dict(arguments)
    _, normalized = service.normalize_generic_tool_wrapper(
        "computer_use", arguments, {"get_user_details"}, enabled=True)
    assert arguments == original
    assert normalized == {"user_id": "raj_sanchez_7340"}
    assert normalized is not arguments


@pytest.mark.parametrize("text", [
    "<tool_call><function=call><parameter=name>unknown</parameter>"
    '<parameter=arguments>{"id":"A"}</parameter></function></tool_call>',
    "<tool_call><function=call><parameter=name>lookup</parameter>"
    '<parameter=arguments>"not an object"</parameter></function></tool_call>',
    "<tool_call><function=call><parameter=name>lookup</parameter>"
    '<parameter=arguments>{"id":"A"}</parameter><parameter=extra>true</parameter></function></tool_call>',
    "<tool_call><function=other><parameter=name>lookup</parameter>"
    '<parameter=arguments>{"id":"A"}</parameter></function></tool_call>',
])
def test_malformed_or_undeclared_tool_call_wrappers_are_not_rewritten(text) -> None:
    _, calls = service.parse_tool_calls(text, {"lookup"})
    assert calls[0]["function"]["name"] in {"call", "other"}


def test_malformed_tool_calls_are_returned_as_plain_model_content() -> None:
    text = "<tool_call><function=lookup><parameter=id>A</function></tool_call>"
    assert service.parse_tool_calls(text, {"lookup"}) == (text, [])


def test_undeclared_tool_call_is_returned_like_native_openai_server() -> None:
    _, calls = service.parse_tool_calls("<tool_call><function=computer_use></function></tool_call>", {"lookup"})
    assert calls[0]["function"]["name"] == "computer_use"


def test_tool_parser_preserves_native_style_content_after_call() -> None:
    content, calls = service.parse_tool_calls(
        "before <tool_call><function=lookup></function></tool_call> after<|im_end|>",
        {"lookup"},
    )
    assert content == "before\nafter"
    assert calls[0]["function"]["name"] == "lookup"


def test_official_function_calls_format_is_parsed_with_surrounding_content() -> None:
    text = 'Checking. <function_calls><invoke name="get_reservation_details">' \
           '<parameter name="reservation_id">3RK2T9</parameter></invoke></function_calls> Done.'
    content, calls = service.parse_tool_calls(text, {"get_reservation_details"})
    assert content == "Checking.\nDone."
    assert calls[0]["function"]["name"] == "get_reservation_details"
    assert json.loads(calls[0]["function"]["arguments"]) == {"reservation_id": "3RK2T9"}


def test_official_function_calls_format_parses_multiple_parameters_and_json_array() -> None:
    text = '<function_calls><invoke name="update_reservation_passengers">' \
           '<parameter name="reservation_id">3RK2T9</parameter>' \
           '<parameter name="passengers">[{"first_name":"Ada","last_name":"Lovelace"}]</parameter>' \
           '</invoke></function_calls>'
    content, calls = service.parse_tool_calls(text, {"update_reservation_passengers"})
    assert content is None
    assert calls[0]["function"]["name"] == "update_reservation_passengers"
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "reservation_id": "3RK2T9",
        "passengers": [{"first_name": "Ada", "last_name": "Lovelace"}],
    }


@pytest.mark.parametrize("text", [
    '<function_calls><invoke name="unknown"><parameter name="id">A</parameter></invoke></function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id">A</parameter>'
    '<parameter name="id">B</parameter></invoke></function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id">A</invoke></function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id">A</parameter>'
    '<extra/></invoke></function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id" extra="x">A</parameter>'
    '</invoke></function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id"><extra/></parameter>'
    '</invoke></function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id">A</parameter></invoke> trailing'
    '</function_calls>',
    '<function_calls><invoke name="lookup"><parameter name="id">A</parameter></invoke>'
    '</function_calls></function_calls>',
])
def test_official_function_calls_format_rejects_non_exact_blocks(text: str) -> None:
    assert service.parse_tool_calls(text, {"lookup"}) == (text, [])


def test_official_function_calls_support_does_not_change_existing_parser_behavior() -> None:
    text = "before <tool_call><function=lookup><parameter=id>2</parameter></function></tool_call> after"
    content, calls = service.parse_tool_calls(text, {"lookup"})
    assert content == "before\nafter"
    assert json.loads(calls[0]["function"]["arguments"]) == {"id": 2}


def test_runtime_returns_official_function_calls_format_as_declared_tool_call() -> None:
    generated = service.Generation(
        'I will check. <function_calls><invoke name="get_reservation_details">'
        '<parameter name="reservation_id">3RK2T9</parameter></invoke></function_calls>',
        prompt_tokens=4,
        completion_tokens=3,
    )
    requested = service.validate_request(request(
        tools=[reservation_tool()],
        tool_choice="required",
    ))
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(requested)
    message = response["choices"][0]["message"]
    assert message["content"] == "I will check."
    assert message["tool_calls"][0]["function"]["name"] == "get_reservation_details"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "reservation_id": "3RK2T9",
    }


def flight_tool() -> dict:
    return {"type": "function", "function": {"name": "search_direct_flight",
            "description": "Search direct flights", "parameters": {"type": "object", "properties": {
                "origin": {"type": "string"}, "destination": {"type": "string"},
                "date": {"type": "string"},
            }, "required": ["origin", "destination", "date"]}}}


def official_one_stop_flight_tool() -> dict:
    tool = copy.deepcopy(flight_tool())
    tool["function"]["name"] = "search_onestop_flight"
    tool["function"]["description"] = "Search one-stop flights"
    return tool


def user_details_tool() -> dict:
    return {"type": "function", "function": {"name": "get_user_details",
            "description": "Get user details", "parameters": {"type": "object", "properties": {
                "user_id": {"type": "string"},
            }, "required": ["user_id"]}}}


def confirmed_route_messages(*extra: str) -> list[dict]:
    messages = [
        {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
        {"role": "user", "content": "I need a flight from JFK to SEA on May 20, 2024."},
        {"role": "assistant", "content": "JFK is a New York airport and SEA serves Seattle."},
        {"role": "user", "content": "Yes, JFK is my preferred New York origin airport and SEA is my destination."},
    ]
    messages.extend({"role": "user", "content": text} for text in extra)
    return messages


@pytest.mark.parametrize(("name", "tool"), [
    ("search_direct_flight", flight_tool()),
    ("search_onestop_flight", official_one_stop_flight_tool()),
])
def test_confirmed_route_normalizes_same_city_declared_search_without_mutation(name, tool) -> None:
    calls = [raw_call(name, {"origin": "EWR", "destination": "SEA", "date": "2024-05-20"})]
    messages = confirmed_route_messages()
    tools = [tool]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_confirmed_flight_route(
        calls, "Searching EWR to SEA on May 20, 2024.", messages, tools, enabled=True)

    assert normalized is not calls
    assert normalized[0]["function"]["name"] == name
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, messages, tools) == original


@pytest.mark.parametrize(("messages", "content"), [
    (confirmed_route_messages("Actually, use LGA instead of JFK."),
     "Searching EWR to SEA on May 20, 2024."),
    (confirmed_route_messages("Yes, JFK to SEA, though LGA to SEA could also work."),
     "Searching EWR to SEA on May 20, 2024."),
    ([{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
      {"role": "user", "content": "I need a flight from JFK to SEA on May 20, 2024."}],
     "Searching EWR to SEA on May 20, 2024."),
    (confirmed_route_messages(), "Searching EWR to LAX on May 20, 2024."),
])
def test_confirmed_route_refuses_changes_ambiguity_missing_confirmation_and_unrelated_routes(
    messages, content,
) -> None:
    calls = [raw_call("search_direct_flight", {
        "origin": "EWR", "destination": "SEA", "date": "2024-05-20",
    })]
    assert service.normalize_confirmed_flight_route(
        calls, content, messages, [flight_tool()], enabled=True) is calls


def test_confirmed_route_normalization_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_CONFIRMED_ROUTE_NORMALIZATION", raising=False)
    calls = [raw_call("search_direct_flight", {
        "origin": "EWR", "destination": "SEA", "date": "2024-05-20",
    })]
    assert service.normalize_confirmed_flight_route(
        calls, "Searching EWR to SEA on May 20, 2024.",
        confirmed_route_messages(), [flight_tool()]) is calls


def reservation_tool() -> dict:
    return {"type": "function", "function": {"name": "get_reservation_details",
            "description": "Get reservation details", "parameters": {"type": "object",
            "properties": {"reservation_id": {"type": "string"}},
            "required": ["reservation_id"]}}}


def booking_tool() -> dict:
    return {"type": "function", "function": {"name": "book_reservation",
            "parameters": {"type": "object", "properties": {
                "user_id": {"type": "string"}, "flights": {"type": "array"},
            }, "required": ["user_id", "flights"]}}}


def schema_tool(properties: dict, name: str = "lookup") -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": properties,
    }}}


def raw_call(name: str, arguments: dict) -> dict:
    return {"id": "call_1", "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments, separators=(",", ":")),
    }}


def gui_call() -> list[dict]:
    return [{"id": "call_gui", "type": "function", "function": {
        "name": "computer_use", "arguments": '{"action":"left_click","coordinate":[12,34]}',
    }}]


def telecom_phone_tool() -> dict:
    return {"type": "function", "function": {
        "name": "get_customer_by_phone", "description": "Find customer and lines by phone",
        "parameters": {"type": "object", "properties": {
            "phone_number": {"type": "string"},
        }, "required": ["phone_number"]},
    }}


def telecom_history(phone_number: str = "555-123-2002") -> list[dict]:
    return [
        {"role": "system", "content": "Follow the telecom support policy."},
        {"role": "user", "content": (
            f"My phone number is {phone_number}. I am abroad and mobile data is not working."
        )},
    ]


def flight_messages() -> list[dict]:
    return [
        {"role": "system", "content": "Current time: 2025-05-25T12:00:00Z"},
        {"role": "user", "content": "Please find me a nonstop option."},
    ]


def reservation_flight_messages() -> list[dict]:
    return [
        {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_reservation_details", {"reservation_id": "ABC123"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "reservation_id": "ABC123", "flights": [{
                "flight_number": "HAT271", "origin": "ORD", "destination": "PHL",
                "date": "2024-05-26",
            }],
        })},
        {"role": "assistant", "content": "The reservation includes direct flight HAT271."},
        {"role": "user", "content": "Please confirm HAT271 for the replacement."},
    ]


def user_reservation_messages(reservations: list[str] | object = None) -> list[dict]:
    listed = ["NM1VX1", "QZ7P2K", "AB3C4D"] if reservations is None else reservations
    return [
        {"role": "user", "content": "Please check my reservations."},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_user_details", {"user_id": "user-1"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "user_id": "user-1", "reservations": listed,
        })},
    ]


def reservation_detail_exchange(identifier: str, result_identifier: str | None = None) -> list[dict]:
    call = raw_call("get_reservation_details", {"reservation_id": identifier})
    call["id"] = f"call_{identifier}"
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
            "reservation_id": result_identifier if result_identifier is not None else identifier,
        })},
    ]


def repeated_route_date_messages() -> list[dict]:
    return [
        {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
        {"role": "user", "content": "I need a one-stop flight from JFK to SEA on May 20, 2024."},
        {"role": "assistant", "content": "I'll look for JFK to SEA on May 20, 2024."},
        {"role": "user", "content": "Yes, JFK to SEA on May 20, 2024."},
    ]


def test_undeclared_gui_repair_extracts_unique_direct_flight_without_mutation() -> None:
    calls = gui_call()
    messages = flight_messages()
    tools = [flight_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_undeclared_gui_call(
        calls, "I will search for a direct flight from ORD to PHL on May 26.", messages, tools,
        enabled=True)

    assert normalized is not calls
    assert normalized[0]["function"]["name"] == "search_direct_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "ORD", "destination": "PHL", "date": "2025-05-26",
    }
    assert (calls, messages, tools) == original


def test_telecom_history_gui_repair_uses_unique_phone_without_mutation() -> None:
    calls = gui_call()
    messages = telecom_history()
    tools = [telecom_phone_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_undeclared_telecom_history_call(
        calls,
        "I'll check the line details for phone number 555-123-2002 and roaming status.",
        messages,
        tools,
        enabled=True,
    )

    assert normalized is not calls
    assert normalized[0]["id"] == "call_gui"
    assert normalized[0]["function"]["name"] == "get_customer_by_phone"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "phone_number": "555-123-2002",
    }
    assert (calls, messages, tools) == original


def test_telecom_history_gui_repair_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_TELECOM_HISTORY_GUI_REPAIR", raising=False)
    calls = gui_call()
    assert service.normalize_undeclared_telecom_history_call(
        calls,
        "I'll check the line details for phone number 555-123-2002 and roaming status.",
        telecom_history(),
        [telecom_phone_tool()],
    ) is calls


@pytest.mark.parametrize("content,messages", [
    ("I'll check the line details and roaming status.", telecom_history("555-123-2002") + [
        {"role": "user", "content": "The other line is 555-123-2003."},
    ]),
    ("I'll check phone number 555-123-2002.", telecom_history()),
    ("I'll check the line details for 555-123-2002.", telecom_history()),
    (None, telecom_history()),
])
def test_telecom_history_gui_repair_rejects_ambiguity_or_insufficient_evidence(
    content, messages,
) -> None:
    calls = gui_call()
    assert service.normalize_undeclared_telecom_history_call(
        calls, content, messages, [telecom_phone_tool()], enabled=True,
    ) is calls


@pytest.mark.parametrize("calls", [
    [{"id": "call_gui", "type": "function", "function": {
        "name": "computer_use", "arguments": "not-json",
    }}],
    [{"id": "call_gui", "type": "function", "function": {
        "name": "computer_use", "arguments": '{"action":"type","coordinate":[12,34]}',
    }}],
    [{"id": "call_gui", "type": "function", "function": {
        "name": "computer_use", "arguments": '{"action":"left_click"}',
    }}],
    gui_call() + gui_call(),
])
def test_telecom_history_gui_repair_rejects_malformed_multiple_or_unsafe_calls(calls) -> None:
    assert service.normalize_undeclared_telecom_history_call(
        calls,
        "I'll check the line details for phone number 555-123-2002 and roaming status.",
        telecom_history(),
        [telecom_phone_tool()],
        enabled=True,
    ) is calls


@pytest.mark.parametrize("tools", [
    [],
    [tool("get_customer_by_phone")],
    [{"type": "function", "function": {
        "name": "get_customer_by_phone", "parameters": {"type": "object", "properties": {
            "phone_number": {"type": "string"}, "write": {"type": "boolean"},
        }, "required": ["phone_number"]},
    }}],
    [telecom_phone_tool(), telecom_phone_tool()],
])
def test_telecom_history_gui_repair_requires_exact_declared_read_schema(tools) -> None:
    calls = gui_call()
    assert service.normalize_undeclared_telecom_history_call(
        calls,
        "I'll check the line details for phone number 555-123-2002 and roaming status.",
        telecom_history(),
        tools,
        enabled=True,
    ) is calls


def exact_telecom_lookup_history(user_text: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": "Follow the telecom support policy."},
        {"role": "user", "content": user_text or (
            "Check the line for phone 555-123-2002 and tell me whether a 2.0 GB refuel is possible."
        )},
    ]


def test_exact_history_telecom_lookup_synthesizes_observed_shape_without_mutation() -> None:
    calls: list[dict] = []
    messages = exact_telecom_lookup_history()
    tools = [telecom_phone_tool()]
    draft = "Let me check the details of your lines. I see L1001, L1002, and L1003."
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.synthesize_exact_history_telecom_lookup(
        calls, draft, messages, tools, enabled=True)

    assert len(normalized) == 1
    assert normalized[0]["id"].startswith("call_") and len(normalized[0]["id"]) == 29
    assert normalized[0]["type"] == "function"
    assert normalized[0]["function"]["name"] == "get_customer_by_phone"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "phone_number": "555-123-2002",
    }
    assert (calls, messages, tools) == original


def test_exact_history_telecom_lookup_accepts_exact_repeated_response() -> None:
    repeated = "I found lines L1001, L1002, and L1003."
    messages = [
        {"role": "assistant", "content": repeated},
        *exact_telecom_lookup_history(),
    ]
    normalized = service.synthesize_exact_history_telecom_lookup(
        [], repeated, messages, [telecom_phone_tool()], enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "phone_number": "555-123-2002",
    }


def test_exact_history_telecom_lookup_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_TELECOM_EXACT_HISTORY_REPAIR", raising=False)
    calls: list[dict] = []
    assert service.synthesize_exact_history_telecom_lookup(
        calls, "Let me check the details of your lines.", exact_telecom_lookup_history(),
        [telecom_phone_tool()],
    ) is calls


@pytest.mark.parametrize("user_text", [
    "Check the line for 555-123-2002 or 555-123-2003.",
    "Check the line for phone 5551232002.",
    "Is a 2.0 GB refuel possible for 555-123-2002?",
    "Please refuel the line for 555-123-2002 by 2.0 GB.",
    "What is 2.0 + 2.0 for 555-123-2002?",
])
def test_exact_history_telecom_lookup_fails_closed_for_ambiguous_or_nonlookup_intent(
    user_text: str,
) -> None:
    calls: list[dict] = []
    assert service.synthesize_exact_history_telecom_lookup(
        calls, "Let me check the details of your lines.", exact_telecom_lookup_history(user_text),
        [telecom_phone_tool()], enabled=True,
    ) is calls


@pytest.mark.parametrize("tools", [
    [],
    [tool("get_customer_by_phone")],
    [{"type": "function", "function": {
        "name": "get_customer_by_phone", "parameters": {"type": "object", "properties": {
            "phone_number": {"type": "string"}, "line_id": {"type": "string"},
        }, "required": ["phone_number"]},
    }}],
    [telecom_phone_tool(), telecom_phone_tool()],
])
def test_exact_history_telecom_lookup_requires_one_exact_declared_schema(tools) -> None:
    calls: list[dict] = []
    assert service.synthesize_exact_history_telecom_lookup(
        calls, "Let me check the details of your lines.", exact_telecom_lookup_history(), tools,
        enabled=True,
    ) is calls


def test_exact_history_telecom_lookup_preserves_existing_tool_call() -> None:
    calls = [raw_call("update_customer", {"phone_number": "555-123-2002"})]
    original = copy.deepcopy(calls)
    assert service.synthesize_exact_history_telecom_lookup(
        calls, "Let me check the details of your lines.", exact_telecom_lookup_history(),
        [telecom_phone_tool()], enabled=True,
    ) is calls
    assert calls == original


def test_runtime_wires_opt_in_exact_history_telecom_lookup(monkeypatch) -> None:
    monkeypatch.setenv("KVT_TELECOM_EXACT_HISTORY_REPAIR", "1")
    draft = "Let me check the details of your lines. I see L1001, L1002, and L1003."
    validated = service.validate_request(request(
        messages=exact_telecom_lookup_history(), tools=[telecom_phone_tool()],
    ))
    original = copy.deepcopy(validated)

    response = service.Runtime(
        Tokenizer(), lambda _req, _ids: service.Generation(draft, 7, 4),
    ).complete(validated)

    message = response["choices"][0]["message"]
    assert message["content"] == draft
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["function"]["name"] == "get_customer_by_phone"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "phone_number": "555-123-2002",
    }
    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert response["usage"] == {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}
    assert validated == original


def test_runtime_exact_history_telecom_lookup_regression_is_noop(monkeypatch) -> None:
    monkeypatch.setenv("KVT_TELECOM_EXACT_HISTORY_REPAIR", "1")
    response = service.Runtime(
        Tokenizer(), lambda _req, _ids: service.Generation("The answer is 4.", 2, 3),
    ).complete(service.validate_request(request(
        messages=[{"role": "user", "content": "What is 2 + 2?"}],
        tools=[telecom_phone_tool()],
    )))
    assert response["choices"][0]["message"] == {"role": "assistant", "content": "The answer is 4."}


def transfer_tool(properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": "transfer_to_human_agents",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}} if properties is None else properties,
            "required": ["summary"] if required is None else required,
        },
    }}


def transfer_history() -> list[dict]:
    repeated = "Please check that the APN is set to internet and restart the phone."
    return [
        {"role": "system", "content": "Follow the telecom support policy."},
        {"role": "user", "content": "Mobile data is not working while I am abroad."},
        {"role": "assistant", "content": repeated},
        {"role": "user", "content": "I checked it. It still does not work."},
        {"role": "assistant", "content": repeated},
        {"role": "user", "content": "Transfer me to a supervisor now."},
    ]


def test_exact_history_human_transfer_matches_official_repeated_shape_without_mutation() -> None:
    calls: list[dict] = []
    messages, tools = transfer_history(), [transfer_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_exact_history_human_transfer(
        calls, "Please check that the APN is set to internet and restart the phone.",
        messages, tools, enabled=True,
    )

    assert len(normalized) == 1
    assert normalized[0]["id"].startswith("call_") and len(normalized[0]["id"]) == 29
    assert normalized[0]["type"] == "function"
    assert normalized[0]["function"]["name"] == "transfer_to_human_agents"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "summary": (
            "User explicitly requested a human supervisor after repeated troubleshooting "
            "responses did not resolve the issue."
        ),
    }
    assert (calls, messages, tools) == original


def test_exact_history_human_transfer_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_EXACT_HISTORY_HUMAN_TRANSFER", raising=False)
    calls: list[dict] = []
    assert service.normalize_exact_history_human_transfer(
        calls, "Let me check the APN again.", transfer_history(), [transfer_tool()],
    ) is calls


@pytest.mark.parametrize("latest", [
    "This is frustrating.",
    "Please escalate this issue.",
    "Maybe a human could help.",
    "Transfer me to a supervisor and reset my network settings.",
])
def test_exact_history_human_transfer_rejects_weak_or_ambiguous_escalation(latest) -> None:
    messages = transfer_history()
    messages[-1] = {"role": "user", "content": latest}
    calls: list[dict] = []
    assert service.normalize_exact_history_human_transfer(
        calls, "Let me check the APN again.", messages, [transfer_tool()], enabled=True,
    ) is calls


def test_exact_history_human_transfer_requires_troubleshooting_or_exact_repeat() -> None:
    messages = [
        {"role": "user", "content": "My mobile data is unavailable."},
        {"role": "assistant", "content": "I understand the problem."},
        {"role": "user", "content": "Transfer me to a human agent."},
    ]
    calls: list[dict] = []
    assert service.normalize_exact_history_human_transfer(
        calls, "I understand.", messages, [transfer_tool()], enabled=True,
    ) is calls


def test_exact_history_human_transfer_preserves_existing_declared_action() -> None:
    calls = [raw_call("reset_network", {"line_id": "line-1"})]
    original = copy.deepcopy(calls)
    assert service.normalize_exact_history_human_transfer(
        calls, "I will reset the network now.", transfer_history(), [transfer_tool()], enabled=True,
    ) is calls
    assert calls == original


@pytest.mark.parametrize("tools", [
    [],
    [tool("transfer_to_human_agents")],
    [transfer_tool({"summary": {"type": "string"}, "priority": {"type": "string"}})],
    [transfer_tool(required=[])],
    [transfer_tool({"summary": {"type": "integer"}})],
    [transfer_tool(), transfer_tool()],
])
def test_exact_history_human_transfer_requires_exact_summary_schema(tools) -> None:
    calls: list[dict] = []
    assert service.normalize_exact_history_human_transfer(
        calls, "Let me check the APN again.", transfer_history(), tools, enabled=True,
    ) is calls


def test_runtime_wires_opt_in_exact_history_human_transfer_and_preserves_content(monkeypatch) -> None:
    monkeypatch.setenv("KVT_EXACT_HISTORY_HUMAN_TRANSFER", "1")
    draft = "Please check that the APN is set to internet and restart the phone."
    validated = service.validate_request(request(messages=transfer_history(), tools=[transfer_tool()]))
    original = copy.deepcopy(validated)

    response = service.Runtime(
        Tokenizer(), lambda _req, _ids: service.Generation(draft, 7, 4),
    ).complete(validated)

    message = response["choices"][0]["message"]
    assert message["content"] == draft
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["function"]["name"] == "transfer_to_human_agents"
    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert response["usage"] == {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}
    assert validated == original


def test_runtime_exact_history_transfer_regression_is_noop_for_ordinary_request(monkeypatch) -> None:
    monkeypatch.setenv("KVT_EXACT_HISTORY_HUMAN_TRANSFER", "1")
    response = service.Runtime(
        Tokenizer(), lambda _req, _ids: service.Generation("Your line is active.", 2, 3),
    ).complete(service.validate_request(request(
        messages=[{"role": "user", "content": "Is my line active?"}],
        tools=[transfer_tool()],
    )))
    assert response["choices"][0]["message"] == {"role": "assistant", "content": "Your line is active."}


def test_undeclared_gui_repair_grounds_official_one_stop_flight_without_mutation() -> None:
    calls = gui_call()
    messages = repeated_route_date_messages()
    tools = [official_one_stop_flight_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_undeclared_gui_call(
        calls, "Let me search for one-stop flights from JFK to SEA:", messages, tools,
        enabled=True)

    assert normalized is not calls
    assert normalized[0]["function"]["name"] == "search_onestop_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, messages, tools) == original


def test_undeclared_gui_repair_grounds_one_stop_route_and_date_from_content() -> None:
    calls = gui_call()
    normalized = service.normalize_undeclared_gui_call(
        calls, "Let me search one-stop flights JFK to SEA on May 20, 2024.",
        [{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"}],
        [official_one_stop_flight_tool()], enabled=True)

    assert normalized[0]["function"]["name"] == "search_onestop_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }


@pytest.mark.parametrize("messages", [
    repeated_route_date_messages() + [
        {"role": "user", "content": "Also consider JFK to SEA on May 21, 2024."},
    ],
    repeated_route_date_messages() + [
        {"role": "user", "content": "Also consider BOS to SEA on May 20, 2024."},
    ],
])
def test_undeclared_gui_repair_rejects_ambiguous_one_stop_route_or_date(messages) -> None:
    calls = gui_call()
    assert service.normalize_undeclared_gui_call(
        calls, "Let me search for one-stop flights from JFK to SEA:", messages,
        [official_one_stop_flight_tool()], enabled=True) is calls


def test_undeclared_gui_repair_rejects_wrong_gui_action_for_one_stop() -> None:
    calls = gui_call()
    calls[0]["function"]["arguments"] = '{"action":"screenshot"}'
    assert service.normalize_undeclared_gui_call(
        calls, "Let me search for one-stop flights from JFK to SEA:",
        repeated_route_date_messages(), [official_one_stop_flight_tool()], enabled=True) is calls


@pytest.mark.parametrize("calls", [
    [{"id": "call_gui", "type": "function", "function": {
        "name": "computer_use", "arguments": "not-json",
    }}],
    gui_call() + gui_call(),
])
def test_undeclared_gui_repair_rejects_malformed_or_multiple_gui_calls(calls) -> None:
    assert service.normalize_undeclared_gui_call(
        calls, "Let me search for one-stop flights from JFK to SEA:",
        repeated_route_date_messages(), [official_one_stop_flight_tool()], enabled=True) is calls


@pytest.mark.parametrize("tools", [
    [],
    [flight_tool()],
    [{"type": "function", "function": {
        "name": "search_onestop_flight",
        "parameters": {"type": "object", "properties": {
            "origin": {"type": "string"}, "destination": {"type": "string"},
            "date": {"type": "string"}, "cabin": {"type": "string"},
        }, "required": ["origin", "destination", "date"]},
    }}],
])
def test_undeclared_gui_repair_requires_exact_one_stop_tool_schema(tools) -> None:
    calls = gui_call()
    assert service.normalize_undeclared_gui_call(
        calls, "Let me search for one-stop flights from JFK to SEA:",
        repeated_route_date_messages(), tools, enabled=True) is calls


def test_undeclared_gui_repair_one_stop_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_UNDECLARED_GUI_REPAIR", raising=False)
    calls = gui_call()
    assert service.normalize_undeclared_gui_call(
        calls, "Let me search for one-stop flights from JFK to SEA:",
        repeated_route_date_messages(), [official_one_stop_flight_tool()]) is calls


@pytest.mark.parametrize("content", [
    "I will search for a direct flight from ORD to PHL on February 30.",
    ("I will search for a direct flight from ORD to PHL on May 26, then search for a direct flight "
     "from ORD to JFK on May 26."),
    "I clicked the search button.",
])
def test_undeclared_gui_repair_never_rewrites_malformed_ambiguous_or_incomplete_content(content) -> None:
    calls = gui_call()
    assert service.normalize_undeclared_gui_call(
        calls, content, flight_messages(), [flight_tool()], enabled=True) is calls


def test_undeclared_gui_repair_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_UNDECLARED_GUI_REPAIR", raising=False)
    calls = gui_call()
    assert service.normalize_undeclared_gui_call(
        calls, "I will search for a direct flight from ORD to PHL on May 26.",
        flight_messages(), [flight_tool()]) is calls


def reservation_shell_call(command: str = 'echo "Checking reservation 59XX6W"') -> list[dict]:
    return [{"id": "call_history", "type": "function", "function": {
        "name": "computer_use", "arguments": json.dumps({"action": "bash", "command": command}),
    }}]


def exact_history_messages() -> list[dict]:
    return user_reservation_messages(["4K2M9Q", "59XX6W", "8PL3RZ"])


def test_undeclared_reservation_history_repair_preserves_id_and_inputs() -> None:
    calls = reservation_shell_call()
    messages = exact_history_messages()
    tools = [reservation_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_undeclared_reservation_history_call(
        calls, "Let me check the second reservation.", messages, tools, enabled=True)

    assert normalized is not calls
    assert normalized[0]["id"] == "call_history"
    assert normalized[0]["function"]["name"] == "get_reservation_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"reservation_id": "59XX6W"}
    assert (calls, messages, tools) == original


@pytest.mark.parametrize(("calls", "content", "messages", "tools"), [
    (reservation_shell_call('echo "Checking reservation 59XX6W"; rm -rf /'),
     "Let me check the second reservation.", exact_history_messages(), [reservation_tool()]),
    (reservation_shell_call('echo "Updating reservation 59XX6W"'),
     "Let me update the second reservation.", exact_history_messages(), [reservation_tool()]),
    (reservation_shell_call(), "Let me process the second reservation.",
     exact_history_messages(), [reservation_tool()]),
    (reservation_shell_call(), "Let me check the first reservation.",
     exact_history_messages(), [reservation_tool()]),
    (reservation_shell_call(), "Let me check the second reservation.",
     user_reservation_messages(["4K2M9Q"]), [reservation_tool()]),
    (reservation_shell_call() + reservation_shell_call(), "Let me check the second reservation.",
     exact_history_messages(), [reservation_tool()]),
    ([{"id": "call_history", "type": "function", "function": {
        "name": "computer_use", "arguments": "not-json"}}],
     "Let me check the second reservation.", exact_history_messages(), [reservation_tool()]),
    (reservation_shell_call(), "Let me check the second reservation.", exact_history_messages(), []),
])
def test_undeclared_reservation_history_repair_conservative_noops(
    calls, content, messages, tools,
) -> None:
    assert service.normalize_undeclared_reservation_history_call(
        calls, content, messages, tools, enabled=True) is calls


def test_undeclared_reservation_history_repair_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_UNDECLARED_RESERVATION_HISTORY_REPAIR", raising=False)
    calls = reservation_shell_call()
    assert service.normalize_undeclared_reservation_history_call(
        calls, "Let me check the second reservation.", exact_history_messages(),
        [reservation_tool()]) is calls


def test_undeclared_reservation_history_repair_does_not_change_direct_flight_gui() -> None:
    calls = gui_call()
    assert service.normalize_undeclared_reservation_history_call(
        calls, "I will search for a direct flight from ORD to PHL on May 26.",
        flight_messages(), [flight_tool()], enabled=True) is calls


@pytest.mark.parametrize(("content", "tools", "expected"), [
    ("Let me retrieve the reservation details for 3RK2T9.", [reservation_tool()],
     ("get_reservation_details", {"reservation_id": "3RK2T9"})),
    ("Let me search direct flights LAS to DEN on May 19, 2024.", [flight_tool()],
     ("search_direct_flight", {"origin": "LAS", "destination": "DEN", "date": "2024-05-19"})),
    ("Let me search one-stop flights LAS to DEN on May 19, 2024.", [official_one_stop_flight_tool()],
     ("search_onestop_flight", {"origin": "LAS", "destination": "DEN", "date": "2024-05-19"})),
])
def test_narrated_read_synthesizes_one_complete_declared_call_without_mutation(
    content, tools, expected,
) -> None:
    messages = flight_messages()
    original = copy.deepcopy((messages, tools))

    normalized = service.normalize_narrated_read_call(
        [], content, messages, tools, enabled=True)

    assert normalized[0]["function"]["name"] == expected[0]
    assert json.loads(normalized[0]["function"]["arguments"]) == expected[1]
    assert (messages, tools) == original


@pytest.mark.parametrize("arrow", ["→", "->"])
def test_narrated_read_synthesizes_task15_arrow_route_without_mutation(arrow) -> None:
    calls: list[dict] = []
    content = (
        "Let me check the available flights for both routes on May 24th... "
        f"First, let's look at **ATL {arrow} PHL** on May 24th:"
    )
    messages = [{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"}]
    tools = [flight_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_narrated_read_call(
        calls, content, messages, tools, enabled=True)

    assert normalized is not calls
    assert len(normalized) == 1
    assert normalized[0]["function"]["name"] == "search_direct_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "ATL", "destination": "PHL", "date": "2024-05-24",
    }
    assert (calls, messages, tools) == original


@pytest.mark.parametrize("content", [
    "First ATL → PHL on May 24th, then ATL → BWI on May 24th.",
    "First ATL → PHL on May 24th, but May 25th also works.",
    "First, let's look at Atlanta → Philadelphia on May 24th.",
    "First, let's look at ATLA → PHL on May 24th.",
    "First, let's look at ATL → PHL on May 24th for a one-stop flight.",
])
def test_narrated_read_task15_arrow_route_fails_closed(content) -> None:
    calls: list[dict] = []
    messages = [{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"}]

    assert service.normalize_narrated_read_call(
        calls, content, messages, [flight_tool()], enabled=True) is calls


def test_narrated_read_task15_arrow_route_requires_empty_calls_and_exact_schema() -> None:
    content = "First, let's look at ATL → PHL on May 24th."
    messages = [{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"}]
    calls = [raw_call("web_search", {"query": "ATL PHL"})]
    malformed_tool = schema_tool({
        "origin": {"type": "string"}, "destination": {"type": "string"},
        "date": {"type": "string"},
    }, "search_direct_flight")

    assert service.normalize_narrated_read_call(
        calls, content, messages, [flight_tool()], enabled=True) is calls
    empty_calls: list[dict] = []
    assert service.normalize_narrated_read_call(
        empty_calls, content, messages, [malformed_tool], enabled=True) is empty_calls


def test_narrated_read_grounds_one_named_id_in_latest_user_reservations_without_mutation() -> None:
    messages = user_reservation_messages()
    tools = [reservation_tool()]
    original = copy.deepcopy((messages, tools))

    normalized = service.normalize_narrated_read_call(
        [], "I'll check each reservation. First, let's look at NM1VX1:",
        messages, tools, enabled=True)

    assert json.loads(normalized[0]["function"]["arguments"]) == {"reservation_id": "NM1VX1"}
    assert (messages, tools) == original


@pytest.mark.parametrize(("content", "used", "expected"), [
    ("Let me start with the first reservation:", [], "NM1VX1"),
    ("Let me look at the next reservation:", ["NM1VX1"], "QZ7P2K"),
    ("Now I'll check the next reservation:", ["NM1VX1", "QZ7P2K"], "AB3C4D"),
])
def test_narrated_read_derives_first_or_next_unused_reservation_in_order(
    content, used, expected,
) -> None:
    messages = user_reservation_messages()
    for identifier in used:
        messages.extend(reservation_detail_exchange(identifier))

    normalized = service.normalize_narrated_read_call(
        [], content, messages, [reservation_tool()], enabled=True)

    assert json.loads(normalized[0]["function"]["arguments"]) == {"reservation_id": expected}


def test_narrated_read_excludes_only_ids_with_exact_prior_call_and_result() -> None:
    messages = user_reservation_messages()
    messages.extend(reservation_detail_exchange("NM1VX1", result_identifier="WRONG"))

    assert service.normalize_narrated_read_call(
        [], "Let me look at the next reservation:", messages,
        [reservation_tool()], enabled=True) == []


@pytest.mark.parametrize("content", [
    "I'll check each reservation. Let's look at NM1VX1 and QZ7P2K:",
    "Let me start with the first and next reservation:",
    "Let's look at NM1VX1:",
])
def test_narrated_read_noops_on_ambiguous_or_unqualified_reservation_narration(content) -> None:
    calls: list[dict] = []
    assert service.normalize_narrated_read_call(
        calls, content, user_reservation_messages(), [reservation_tool()], enabled=True) is calls


@pytest.mark.parametrize("messages", [
    user_reservation_messages(reservations="NM1VX1"),
    user_reservation_messages(reservations=["NM1VX1", "NM1VX1"]),
    user_reservation_messages() + [{"role": "assistant", "content": "", "tool_calls": [
        raw_call("get_user_details", {"user_id": "user-1"}),
    ]}],
])
def test_narrated_read_noops_on_malformed_latest_user_reservation_history(messages) -> None:
    calls: list[dict] = []
    assert service.normalize_narrated_read_call(
        calls, "Let me start with the first reservation:", messages,
        [reservation_tool()], enabled=True) is calls


def test_narrated_read_redirects_only_empty_required_collection_without_mutation() -> None:
    calls = [raw_call("book_reservation", {"user_id": "user-1", "flights": []})]
    tools = [flight_tool(), booking_tool()]
    original = copy.deepcopy((calls, tools))

    normalized = service.normalize_narrated_read_call(
        calls, "Let me search direct flights JFK to SEA on May 20, 2024.",
        flight_messages(), tools, enabled=True)

    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "search_direct_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, tools) == original


def test_narrated_read_redirects_one_undeclared_web_search_to_exact_one_stop_call() -> None:
    calls = [raw_call("web_search", {"query": "one stop flights JFK SEA May 20 2024"})]
    tools = [official_one_stop_flight_tool()]
    original = copy.deepcopy((calls, tools))

    normalized = service.normalize_narrated_read_call(
        calls, "Let me search one stop flights JFK to SEA on May 20, 2024.",
        flight_messages(), tools, enabled=True)

    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "search_onestop_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, tools) == original


def test_user_details_history_synthesizes_promised_exact_call_without_mutation() -> None:
    calls: list[dict] = []
    messages = [{"role": "user", "content": "My user_id is user-4821. Please check my account."}]
    tools = [user_details_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.synthesize_user_details_history(
        calls, "I'll pull your profile now.", messages, tools, enabled=True)

    assert normalized is not calls
    assert normalized[0]["function"]["name"] == "get_user_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"user_id": "user-4821"}
    assert (calls, messages, tools) == original


@pytest.mark.parametrize(("calls", "content", "messages", "tools"), [
    ([], "I'll pull your profile now.", [
        {"role": "user", "content": "user_id: user-1"},
        {"role": "user", "content": "user_id: user-2"},
    ], [user_details_tool()]),
    ([], "I'll pull your profile now.", [
        {"role": "user", "content": "Please check my account."},
    ], [user_details_tool()]),
    ([], "Your profile is ready.", [
        {"role": "user", "content": "user_id: user-1"},
    ], [user_details_tool()]),
    ([raw_call("web_search", {"query": "profile"})], "I'll pull your profile now.", [
        {"role": "user", "content": "user_id: user-1"},
    ], [user_details_tool()]),
    ([], "I'll pull your profile now.", [
        {"role": "user", "content": "user_id: user-1"},
    ], []),
    ([], "I'll pull your profile now.", [
        {"role": "user", "content": "user_id: user-1"},
    ], [schema_tool({"user_id": {"type": "integer"}}, "get_user_details")]),
])
def test_user_details_history_noops_on_ambiguity_malformed_or_unsafe_inputs(
    calls, content, messages, tools,
) -> None:
    assert service.synthesize_user_details_history(
        calls, content, messages, tools, enabled=True) is calls


def test_user_details_history_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_USER_DETAILS_EXACT_HISTORY", raising=False)
    calls: list[dict] = []
    assert service.synthesize_user_details_history(
        calls, "I'll get your details now.",
        [{"role": "user", "content": "user_id: user-1"}], [user_details_tool()]) is calls


@pytest.mark.parametrize(("calls", "content", "tool_value", "expected_name"), [
    ([raw_call("web_search", {"query": "direct flights"})],
     "I'll search for direct flights.", flight_tool(), "search_direct_flight"),
    ([raw_call("web_search", {"query": "one-stop flights"})],
     "I'll search for one-stop flights.", official_one_stop_flight_tool(), "search_onestop_flight"),
    ([], "I'll search the web again for one-stop flights.",
     official_one_stop_flight_tool(), "search_onestop_flight"),
])
def test_web_flight_history_redirects_exact_grounded_search_without_mutation(
    calls, content, tool_value, expected_name,
) -> None:
    messages = repeated_route_date_messages()
    tools = [tool_value]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_web_flight_history(
        calls, content, messages, tools, enabled=True)

    assert normalized[0]["function"]["name"] == expected_name
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, messages, tools) == original


def test_web_flight_history_extracts_official_no_on_query_without_mutation() -> None:
    calls = [raw_call("web_search", {
        "query": "one-stop flights JFK to SEA May 20 2024",
    })]
    content = "Let me search for one-stop flights from JFK to Seattle on May 20, 2024"
    messages = [
        {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
        {"role": "user", "content": "Find me a one-stop flight from New York to Seattle."},
    ]
    tools = [official_one_stop_flight_tool()]
    original = copy.deepcopy((calls, messages, tools))

    normalized = service.normalize_web_flight_history(
        calls, content, messages, tools, enabled=True)

    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "search_onestop_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, messages, tools) == original


@pytest.mark.parametrize("query", [
    "one-stop flights JFK to SEA February 30 2024",
    "one-stop flights JFK SEA May 20 2024",
    "one-stop flights JFK to SEA May 20 2024 and LAX to SFO May 21 2024",
])
def test_web_flight_history_query_fallback_noops_on_malformed_or_ambiguous_routes(query) -> None:
    calls = [raw_call("web_search", {"query": query})]
    messages = [{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"}]

    assert service.normalize_web_flight_history(
        calls, "Let me search for one-stop flights.", messages,
        [official_one_stop_flight_tool()], enabled=True) is calls


def test_web_flight_history_query_fallback_requires_exact_official_schema() -> None:
    calls = [raw_call("web_search", {
        "query": "one-stop flights JFK to SEA May 20 2024",
    })]
    stale_tool = official_one_stop_flight_tool()
    stale_tool["function"]["name"] = "search_one_stop_flight"

    assert service.normalize_web_flight_history(
        calls, "Let me search for one-stop flights.",
        [{"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"}],
        [stale_tool], enabled=True) is calls


@pytest.mark.parametrize(("calls", "content", "messages", "tools"), [
    ([raw_call("web_search", {"query": "direct flights"})], "I'll search for direct flights.",
     repeated_route_date_messages() + [{"role": "user", "content": "Also LAX to SFO on May 21, 2024."}],
     [flight_tool()]),
    ([raw_call("web_search", {"query": "direct and one-stop flights"})],
     "I'll search for direct and one-stop flights.", repeated_route_date_messages(), [flight_tool()]),
    ([raw_call("web_search", {"query": ["direct flights"]})], "I'll search for direct flights.",
     repeated_route_date_messages(), [flight_tool()]),
    ([raw_call("web_search", {"query": "direct flights"}), raw_call("web_search", {"query": "again"})],
     "I'll search for direct flights.", repeated_route_date_messages(), [flight_tool()]),
    ([raw_call("lookup", {"id": "x"})], "I'll search for direct flights.",
     repeated_route_date_messages(), [flight_tool()]),
    ([], "I'll search the web for direct flights.", repeated_route_date_messages(), []),
    ([], "I'll search for direct flights.", repeated_route_date_messages(), [flight_tool()]),
])
def test_web_flight_history_noops_on_ambiguity_malformed_or_unsafe_inputs(
    calls, content, messages, tools,
) -> None:
    assert service.normalize_web_flight_history(
        calls, content, messages, tools, enabled=True) is calls


def test_web_flight_history_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_WEB_FLIGHT_EXACT_HISTORY", raising=False)
    calls = [raw_call("web_search", {"query": "direct flights"})]
    assert service.normalize_web_flight_history(
        calls, "I'll search for direct flights.", repeated_route_date_messages(), [flight_tool()]) is calls


def test_narrated_read_grounds_generic_direct_search_in_exact_reservation_segment() -> None:
    messages = reservation_flight_messages()
    content = "Let me search for available flights from ORD to PHL on May 26 and confirm HAT271."
    original = copy.deepcopy(messages)

    normalized = service.normalize_narrated_read_call(
        [], content, messages, [flight_tool()], enabled=True)

    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "ORD", "destination": "PHL", "date": "2024-05-26",
    }
    assert messages == original


def test_narrated_read_redirects_web_search_with_exact_reservation_segment() -> None:
    calls = [raw_call("web_search", {"query": "ORD PHL flights May 26 HAT271"})]
    messages = reservation_flight_messages()
    original = copy.deepcopy((calls, messages))

    normalized = service.normalize_narrated_read_call(
        calls, "Let me search for available flights from ORD to PHL on May 26 and confirm HAT271.",
        messages, [flight_tool()], enabled=True)

    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "search_direct_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "ORD", "destination": "PHL", "date": "2024-05-26",
    }
    assert (calls, messages) == original


def test_narrated_read_grounds_missing_one_stop_date_in_unique_route_history() -> None:
    calls = [raw_call("web_search", {"query": "one stop JFK SEA"})]
    messages = repeated_route_date_messages()
    original = copy.deepcopy((calls, messages))

    normalized = service.normalize_narrated_read_call(
        calls, "Let me search for one-stop flights from JFK to SEA:", messages,
        [official_one_stop_flight_tool()], enabled=True)

    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "search_onestop_flight"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert (calls, messages) == original


def test_narrated_read_rejects_missing_or_ambiguous_grounding_evidence() -> None:
    direct_content = "Let me search for available flights from ORD to PHL on May 26 and confirm HAT271."
    assert service.normalize_narrated_read_call(
        [], direct_content, flight_messages(), [flight_tool()], enabled=True) == []

    wrong_segment = reservation_flight_messages()
    wrong_segment[2]["content"] = json.dumps({"flights": [{
        "flight_number": "HAT271", "origin": "ORD", "destination": "JFK",
    }]})
    assert service.normalize_narrated_read_call(
        [], direct_content, wrong_segment, [flight_tool()], enabled=True) == []

    ambiguous_dates = repeated_route_date_messages() + [
        {"role": "assistant", "content": "JFK to SEA on May 21, 2024 is another possibility."},
    ]
    calls = [raw_call("web_search", {"query": "one stop JFK SEA"})]
    assert service.normalize_narrated_read_call(
        calls, "Let me search for one-stop flights from JFK to SEA:", ambiguous_dates,
        [official_one_stop_flight_tool()], enabled=True) is calls


@pytest.mark.parametrize(("calls", "content", "tools"), [
    ([], "Let me retrieve the reservation details.", [reservation_tool()]),
    ([], "Let me search direct flights LAS to DEN.", [flight_tool()]),
    ([], "Let me search one-stop flights LAS to DEN on May 19, 2024.",
     [schema_tool({"origin": {"type": "string"}, "destination": {"type": "string"}},
                  "search_onestop_flight")]),
    ([], "Let me search direct flights LAS to DEN on May 19, 2024, then let me search one-stop flights "
         "LAS to DEN on May 19, 2024.", [flight_tool(), official_one_stop_flight_tool()]),
    ([], "Let me retrieve the reservation details for A1 and let me retrieve the reservation details for B2.",
     [reservation_tool()]),
    ([raw_call("book_reservation", {"user_id": "u", "flights": []}),
      raw_call("book_reservation", {"user_id": "u", "flights": []})],
     "Let me search direct flights JFK to SEA on May 20, 2024.", [flight_tool(), booking_tool()]),
    ([raw_call("book_reservation", {"user_id": "u", "flights": ["AA1"]})],
     "Let me search direct flights JFK to SEA on May 20, 2024.", [flight_tool(), booking_tool()]),
    ([], "Let me retrieve the reservation details for 3RK2T9.",
     [schema_tool({"reservation_id": {"type": "string"}, "extra": {"type": "string"}},
                  "get_reservation_details")]),
])
def test_narrated_read_noops_on_unsafe_or_incomplete_inputs(calls, content, tools) -> None:
    assert service.normalize_narrated_read_call(
        calls, content, flight_messages(), tools, enabled=True) is calls


def test_narrated_read_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_NARRATED_READ_CALL_REPAIR", raising=False)
    calls: list[dict] = []
    assert service.normalize_narrated_read_call(
        calls, "Let me retrieve the reservation details for 3RK2T9.",
        flight_messages(), [reservation_tool()]) is calls


def test_schema_string_coercion_converts_zip_integer() -> None:
    calls = [raw_call("find_user_id_by_name_zip", {
        "first_name": "Mei", "last_name": "Kovacs", "zip": 28236,
    })]
    tools = [schema_tool({
        "first_name": {"type": "string", "description": "Customer first name"},
        "last_name": {"type": "string", "title": "Customer last name"},
        "zip": {"type": "string", "description": "Five-digit ZIP code"},
    }, "find_user_id_by_name_zip")]
    normalized = service.normalize_string_tool_arguments(calls, tools, enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "first_name": "Mei", "last_name": "Kovacs", "zip": "28236",
    }


def test_schema_string_coercion_converts_float_and_bool_stably() -> None:
    calls = [raw_call("lookup", {"ratio": 2.5, "whole": 2.0, "active": True, "disabled": False})]
    properties = {name: {"type": "string"} for name in ("ratio", "whole", "active", "disabled")}
    normalized = service.normalize_string_tool_arguments(calls, [schema_tool(properties)], enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "ratio": "2.5", "whole": "2.0", "active": "true", "disabled": "false",
    }


def test_schema_string_coercion_flag_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_SCHEMA_COERCE_STRINGS", raising=False)
    calls = [raw_call("lookup", {"id": 123})]
    assert service.normalize_string_tool_arguments(calls, [schema_tool({"id": {"type": "string"}})]) is calls


def test_schema_string_coercion_leaves_excluded_values_unchanged() -> None:
    arguments = {"text": "already", "null": None, "array": [1], "object": {"x": 1},
                 "union": 3, "any_of": 4, "number": 5, "undeclared": 6, "infinite": float("inf")}
    properties = {
        "text": {"type": "string"}, "null": {"type": "string"}, "array": {"type": "string"},
        "object": {"type": "string"}, "union": {"type": ["string", "integer"]},
        "any_of": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "number": {"type": "integer"}, "infinite": {"type": "string"},
    }
    normalized = service.normalize_string_tool_arguments(
        [raw_call("lookup", arguments)], [schema_tool(properties)], enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == arguments


def test_schema_string_coercion_only_changes_declared_calls_without_mutation() -> None:
    calls = [raw_call("lookup", {"id": 123}), raw_call("undeclared", {"id": 456})]
    tools = [schema_tool({"id": {"type": "string"}})]
    original_calls, original_tools = copy.deepcopy(calls), copy.deepcopy(tools)
    normalized = service.normalize_string_tool_arguments(calls, tools, enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {"id": "123"}
    assert normalized[1] == calls[1]
    assert calls == original_calls
    assert tools == original_tools
    assert normalized is not calls


def test_calculate_wrapper_normalizes_exact_declared_function_expression() -> None:
    calls = [raw_call("calculate", {
        "expression": 'find_user_id_by_name_zip("Mei", "Kovacs", "28236")',
    })]
    tools = [schema_tool({
        "first_name": {"type": "string"},
        "last_name": {"type": "string"},
        "zip": {"type": "string"},
    }, "find_user_id_by_name_zip")]
    original = copy.deepcopy(calls)
    normalized = service.normalize_calculate_tool_wrappers(calls, tools, enabled=True)
    assert normalized[0]["function"]["name"] == "find_user_id_by_name_zip"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "first_name": "Mei", "last_name": "Kovacs", "zip": "28236",
    }
    assert calls == original


@pytest.mark.parametrize("expression", [
    "1 + 1",
    'unknown_tool("x")',
    'calculate("1 + 1")',
    'find_user_id_by_name_zip(*["Mei", "Kovacs", "28236"])',
    'find_user_id_by_name_zip(first_name=get_name())',
])
def test_calculate_wrapper_rejects_non_strict_expressions(expression: str) -> None:
    calls = [raw_call("calculate", {"expression": expression})]
    tools = [schema_tool({"first_name": {"type": "string"}}, "find_user_id_by_name_zip")]
    assert service.normalize_calculate_tool_wrappers(calls, tools, enabled=True) == calls


def test_runtime_wires_opt_in_calculate_wrapper_normalization(monkeypatch) -> None:
    monkeypatch.setenv("KVT_CALCULATE_TOOL_WRAPPERS", "1")
    generated = call_generation("calculate", {
        "expression": 'find_user_id_by_name_zip("Mei", "Kovacs", "28236")',
    })
    requested = request(tools=[
        schema_tool({"expression": {"type": "string"}}, "calculate"),
        schema_tool({
            "first_name": {"type": "string"},
            "last_name": {"type": "string"},
            "zip": {"type": "string"},
        }, "find_user_id_by_name_zip"),
    ], tool_choice="required")
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(requested))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "find_user_id_by_name_zip"
    assert json.loads(call["function"]["arguments"])["zip"] == "28236"


def identifier_tool(name: str, field: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {field: {"type": "string"}}, "required": [field],
    }}}


def calculate_tool() -> dict:
    return schema_tool({"expression": {"type": "string"}}, "calculate")


def name_zip_lookup_tool() -> dict:
    return {"type": "function", "function": {
        "name": "find_user_id_by_name_zip",
        "parameters": {
            "type": "object",
            "properties": {
                "first_name": {"type": "string"},
                "last_name": {"type": "string"},
                "zip": {"type": "string"},
            },
            "required": ["first_name", "last_name", "zip"],
            "additionalProperties": False,
        },
    }}


def retail_name_zip_messages(content: str = "My name is Mei Kovacs and my ZIP is 28236.") -> list[dict]:
    return [{"role": "user", "content": content}]


def test_promised_calculate_redirect_uses_exact_name_zip_history_without_mutation() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = retail_name_zip_messages()
    tools = [calculate_tool(), name_zip_lookup_tool()]
    original = copy.deepcopy((calls, messages, tools))
    content = (
        "Let me try to look up your account again using the "
        "find_user_id_by_name_zip function."
    )

    normalized = service.normalize_promised_calculate_redirect(
        calls, content, messages, tools, enabled=True)

    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "find_user_id_by_name_zip"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "first_name": "Mei", "last_name": "Kovacs", "zip": "28236",
    }
    assert (calls, messages, tools) == original


@pytest.mark.parametrize("content,messages,calls,tools", [
    ("Let me look up your account using find_user_id_by_name_zip.",
     retail_name_zip_messages("My name is Mei Kovacs."),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), name_zip_lookup_tool()]),
    ("Let me look up your account using find_user_id_by_name_zip.",
     retail_name_zip_messages("My name is Mei Kovacs, ZIP 28236; name is Ana Silva, ZIP 10001."),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), name_zip_lookup_tool()]),
    ("Let me calculate 1 + 1 before using find_user_id_by_name_zip.",
     retail_name_zip_messages(), [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), name_zip_lookup_tool()]),
    ("Let me look up your account using find_user_id_by_name_zip.",
     retail_name_zip_messages(), [raw_call("calculate", {"expression": "1 +"})],
     [calculate_tool(), name_zip_lookup_tool()]),
    ("Let me look up your account using find_user_id_by_name_zip.",
     retail_name_zip_messages(),
     [raw_call("calculate", {"expression": "1 + 1"}),
      raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), name_zip_lookup_tool()]),
    ("Let me look up your account using find_user_id_by_name_zip.",
     retail_name_zip_messages(), [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), schema_tool({"name": {"type": "string"}},
                                    "find_user_id_by_name_zip")]),
    ("Let me look up your account using find_user_id_by_name_zip.",
     retail_name_zip_messages(), [raw_call("update_user", {"user_id": "user_1"})],
     [calculate_tool(), name_zip_lookup_tool(),
      schema_tool({"user_id": {"type": "string"}}, "update_user")]),
    ("Let me look up your account again.", retail_name_zip_messages(),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), name_zip_lookup_tool()]),
])
def test_promised_name_zip_redirect_fails_closed(
    content: str, messages: list[dict], calls: list[dict], tools: list[dict],
) -> None:
    assert service.normalize_promised_calculate_redirect(
        calls, content, messages, tools, enabled=True) is calls


def test_promised_name_zip_redirect_noops_after_successful_same_lookup() -> None:
    messages = retail_name_zip_messages()
    messages.extend(exchange(
        "prior_lookup", "find_user_id_by_name_zip",
        {"first_name": "Mei", "last_name": "Kovacs", "zip": "28236"},
        '{"user_id":"user_1"}',
    ))
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    assert service.normalize_promised_calculate_redirect(
        calls,
        "Let me look up your account again using find_user_id_by_name_zip.",
        messages, [calculate_tool(), name_zip_lookup_tool()], enabled=True,
    ) is calls


def test_promised_name_zip_redirect_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PROMISED_CALCULATE_REDIRECT", raising=False)
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    assert service.normalize_promised_calculate_redirect(
        calls,
        "Let me look up your account again using find_user_id_by_name_zip.",
        retail_name_zip_messages(), [calculate_tool(), name_zip_lookup_tool()],
    ) is calls


def test_runtime_repairs_official_name_zip_loop_and_env_off(monkeypatch) -> None:
    content = (
        "Let me try to look up your account again using the "
        "find_user_id_by_name_zip function."
    )
    generated = service.Generation(
        content + '<tool_call><function=calculate><parameter=expression>"1 + 1"</parameter>'
        "</function></tool_call>", 2, 1)
    requested = request(
        messages=retail_name_zip_messages(),
        tools=[calculate_tool(), name_zip_lookup_tool()],
        tool_choice="required",
    )

    monkeypatch.delenv("KVT_PROMISED_CALCULATE_REDIRECT", raising=False)
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(copy.deepcopy(requested)))
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "calculate"

    monkeypatch.setenv("KVT_PROMISED_CALCULATE_REDIRECT", "1")
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(copy.deepcopy(requested)))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "find_user_id_by_name_zip"
    assert json.loads(call["function"]["arguments"]) == {
        "first_name": "Mei", "last_name": "Kovacs", "zip": "28236",
    }


def test_promised_name_zip_redirect_regression_is_noop_for_declared_lookup() -> None:
    calls = [raw_call("find_user_id_by_name_zip", {
        "first_name": "Mei", "last_name": "Kovacs", "zip": "28236",
    })]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me use find_user_id_by_name_zip now.", retail_name_zip_messages(),
        [calculate_tool(), name_zip_lookup_tool()], enabled=True,
    ) is calls


def retail_user_order_messages(orders: list[object] | object | None = None) -> list[dict]:
    if orders is None:
        orders = ["order_1", "order_2"]
    return [
        {"role": "user", "content": "Find which order contains the requested products."},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_user_details", {"user_id": "user_1"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "user_id": "user_1", "orders": orders,
        })},
    ]


def test_promised_calculate_redirect_uses_exact_user_order_history_without_mutation() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = retail_user_order_messages()
    tools = [calculate_tool(), identifier_tool("get_order_details", "order_id")]
    original = copy.deepcopy((calls, messages, tools))
    content = (
        "Let me check the details of both orders to find which one contains the water bottle, "
        "pet bed, and office chair."
    )
    normalized = service.normalize_promised_calculate_redirect(
        calls, content, messages, tools, enabled=True)
    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "get_order_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"order_id": "order_1"}
    assert (calls, messages, tools) == original


def test_promised_calculate_redirect_selects_next_unused_exact_user_order() -> None:
    messages = retail_user_order_messages()
    messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_order_details", {"order_id": "order_1"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"order_id":"order_1"}'},
    ])
    normalized = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "0"})],
        "Let me inspect the other order to determine which contains the office chair.",
        messages, [calculate_tool(), identifier_tool("get_order_details", "order_id")], enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {"order_id": "order_2"}


@pytest.mark.parametrize("content,messages,calls,tools", [
    ("Let me calculate 1 + 1, then check both orders to find the chair.",
     retail_user_order_messages(), [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), identifier_tool("get_order_details", "order_id")]),
    ("Let me check both orders.", retail_user_order_messages(),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), identifier_tool("get_order_details", "order_id")]),
    ("Let me check both orders to find the chair.", retail_user_order_messages(["order_1", "order_1"]),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), identifier_tool("get_order_details", "order_id")]),
    ("Let me check both orders to find the chair.", retail_user_order_messages({"order_id": "order_1"}),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), identifier_tool("get_order_details", "order_id")]),
    ("Let me check both orders to find the chair.", retail_user_order_messages(),
     [raw_call("calculate", {"expression": "1 + 1"}),
      raw_call("calculate", {"expression": "0"})],
     [calculate_tool(), identifier_tool("get_order_details", "order_id")]),
    ("Let me check both orders to find the chair.", retail_user_order_messages(),
     [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), identifier_tool("update_order", "order_id")]),
])
def test_promised_user_order_redirect_fails_closed(
    content: str, messages: list[dict], calls: list[dict], tools: list[dict],
) -> None:
    assert service.normalize_promised_calculate_redirect(
        calls, content, messages, tools, enabled=True) is calls


def test_promised_user_order_redirect_noops_when_no_unused_order() -> None:
    messages = retail_user_order_messages()
    for order_id in ("order_1", "order_2"):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_order_details", {"order_id": order_id}),
        ]})
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me check both orders to find the chair.", messages,
        [calculate_tool(), identifier_tool("get_order_details", "order_id")], enabled=True) is calls


@pytest.mark.parametrize("mutation", ["malformed_result", "foreign_prior_lookup"])
def test_promised_user_order_redirect_rejects_malformed_or_ambiguous_history(
    mutation: str,
) -> None:
    messages = retail_user_order_messages()
    if mutation == "malformed_result":
        messages[2]["content"] = '{"orders":'
    else:
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_order_details", {"order_id": "unknown_order"}),
        ]})
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me check both orders to find the chair.", messages,
        [calculate_tool(), identifier_tool("get_order_details", "order_id")], enabled=True) is calls


def test_promised_calculate_redirect_uses_unique_content_label_without_mutation() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    tools = [calculate_tool(), identifier_tool("get_product_details", "product_id")]
    messages = [{"role": "user", "content": "Tell me about the product"}]
    original = copy.deepcopy((calls, tools, messages))
    normalized = service.normalize_promised_calculate_redirect(
        calls, "Let me get product details. product_id: 8310926033", messages, tools, enabled=True)
    assert normalized[0]["id"] == "call_1"
    assert normalized[0]["type"] == "function"
    assert normalized[0]["function"]["name"] == "get_product_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"product_id": "8310926033"}
    assert (calls, tools, messages) == original


def test_promised_calculate_redirect_selects_direct_label_among_distinct_identifier_tools() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    tools = [
        calculate_tool(),
        identifier_tool("get_user_details", "user_id"),
        identifier_tool("get_order_details", "order_id"),
        identifier_tool("get_product_details", "product_id"),
    ]
    original = copy.deepcopy((calls, tools))
    normalized = service.normalize_promised_calculate_redirect(
        calls, "Let me check product_id: 8310926033 now.", [], tools, enabled=True)
    assert normalized[0]["function"]["name"] == "get_product_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "product_id": "8310926033",
    }
    assert (calls, tools) == original


def test_promised_calculate_redirect_noops_when_distinct_fields_are_both_labeled() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    tools = [
        calculate_tool(),
        identifier_tool("get_order_details", "order_id"),
        identifier_tool("get_product_details", "product_id"),
    ]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me check order_id: order_1 and product_id: product_1 now.", [], tools,
        enabled=True,
    ) is calls


def test_promised_calculate_redirect_selects_order_hash_labels_in_order() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    tools = [
        calculate_tool(),
        identifier_tool("get_user_details", "user_id"),
        identifier_tool("get_order_details", "order_id"),
        identifier_tool("get_product_details", "product_id"),
    ]
    content = "Let me check Order #W6390527, Order #W7800651, and Order #W8065207."
    first = service.normalize_promised_calculate_redirect(
        calls, content, [], tools, enabled=True)
    assert first[0]["function"]["name"] == "get_order_details"
    assert json.loads(first[0]["function"]["arguments"]) == {"order_id": "W6390527"}

    messages = [{"role": "assistant", "content": "", "tool_calls": [first[0]]}]
    second = service.normalize_promised_calculate_redirect(
        calls, content, messages, tools, enabled=True)
    assert json.loads(second[0]["function"]["arguments"]) == {"order_id": "W7800651"}


def test_content_identifier_values_requires_explicit_hash_for_display_label() -> None:
    assert service._content_identifier_values(
        "Let me check the orders to find the item.", "order_id") == []


def test_promised_calculate_redirect_resolves_foreign_relation_among_distinct_schemas() -> None:
    messages = [{"role": "tool", "content": json.dumps({"items": [
        {"item_id": "8538875209", "product_id": "product_water"},
        {"item_id": "8384507844", "product_id": "product_lamp"},
    ]})}]
    tools = [
        calculate_tool(),
        identifier_tool("get_user_details", "user_id"),
        identifier_tool("get_order_details", "order_id"),
        identifier_tool("get_product_details", "product_id"),
    ]
    normalized = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "1 + 1"})],
        "Let me inspect item_id: 8538875209 now.", messages, tools, enabled=True)
    assert normalized[0]["function"]["name"] == "get_product_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "product_id": "product_water",
    }


def test_promised_calculate_redirect_uses_entity_mention_with_ordered_history_ids() -> None:
    messages = [{"role": "tool", "content": json.dumps({"orders": [
        {"order_id": "W6390527"},
        {"order_id": "W7800651"},
        {"order_id": "W8065207"},
    ]})}]
    tools = [
        calculate_tool(),
        identifier_tool("get_user_details", "user_id"),
        identifier_tool("get_order_details", "order_id"),
        identifier_tool("get_product_details", "product_id"),
    ]
    first = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "1 + 1"})],
        "Let me check the orders in your account now.", messages, tools, enabled=True)
    assert first[0]["function"]["name"] == "get_order_details"
    assert json.loads(first[0]["function"]["arguments"]) == {"order_id": "W6390527"}

    messages.append({"role": "assistant", "content": "", "tool_calls": [first[0]]})
    second = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "1 + 1"})],
        "Let me check the orders in your account now.", messages, tools, enabled=True)
    assert json.loads(second[0]["function"]["arguments"]) == {"order_id": "W7800651"}


def test_promised_calculate_redirect_falls_back_to_exact_tool_result_key() -> None:
    messages = [{"role": "tool", "content": '{"order_id":"order_123","status":"pending"}'}]
    normalized = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "2 * 3"})], "I'll check the order now.", messages,
        [calculate_tool(), identifier_tool("lookup_order", "order_id")], enabled=True)
    assert normalized[0]["function"]["name"] == "lookup_order"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"order_id": "order_123"}


@pytest.mark.parametrize("used,expected", [
    ([], "product_water"),
    (["product_water"], "product_lamp"),
])
def test_promised_calculate_redirect_maps_ordered_related_identifiers(
    used: list[str], expected: str,
) -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = [
        {"role": "tool", "content": json.dumps({"items": [
            {"item_id": "8538875209", "product_id": "product_water"},
            {"item_id": "8384507844", "product_id": "product_lamp"},
        ]})},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_product_details", {"product_id": product_id}) for product_id in used
        ]},
    ]
    original = copy.deepcopy((calls, messages))
    normalized = service.normalize_promised_calculate_redirect(
        calls,
        "I'll get water bottle (item_id: 8538875209) and desk lamp "
        "(item_id: 8384507844) details now.",
        messages, [calculate_tool(), identifier_tool("get_product_details", "product_id")],
        enabled=True,
    )
    assert normalized[0]["function"]["name"] == "get_product_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"product_id": expected}
    assert (calls, messages) == original


@pytest.mark.parametrize("tool_contents", [
    [json.dumps({"items": [
        {"item_id": "8538875209", "product_id": "product_a"},
        {"item_id": "8538875209", "product_id": "product_b"},
    ]})],
    [json.dumps({"item_id": "8538875209", "nested": {"product_id": "product_a"}})],
    ['{"items":'],
])
def test_promised_calculate_redirect_noops_for_ambiguous_or_invalid_relation(
    tool_contents: list[str],
) -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = [{"role": "tool", "content": content} for content in tool_contents]
    assert service.normalize_promised_calculate_redirect(
        calls, "I'll get item_id: 8538875209 details now.", messages,
        [calculate_tool(), identifier_tool("get_product_details", "product_id")], enabled=True,
    ) is calls


def test_promised_calculate_redirect_prefers_direct_target_label_over_relation() -> None:
    messages = [{"role": "tool", "content": json.dumps({
        "item_id": "8538875209", "product_id": "related_product",
    })}]
    normalized = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "1 + 1"})],
        "I'll get item_id: 8538875209 using product_id: direct_product now.", messages,
        [calculate_tool(), identifier_tool("get_product_details", "product_id")], enabled=True,
    )
    assert json.loads(normalized[0]["function"]["arguments"]) == {"product_id": "direct_product"}


@pytest.mark.parametrize("used,expected", [
    ([], "8310926033"),
    (["8310926033"], "6817146515"),
])
def test_promised_calculate_redirect_selects_first_ordered_unused_labeled_identifier(
    used: list[str], expected: str,
) -> None:
    messages = [{"role": "assistant", "content": "", "tool_calls": [
        raw_call("get_product_details", {"product_id": product_id}) for product_id in used
    ]}]
    normalized = service.normalize_promised_calculate_redirect(
        [raw_call("calculate", {"expression": "1 + 1"})],
        "Let me inspect product_id: 8310926033 then product_id: 6817146515.", messages,
        [calculate_tool(), identifier_tool("get_product_details", "product_id")], enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {"product_id": expected}


def test_promised_calculate_redirect_noops_when_all_labeled_identifiers_are_used() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = [{"role": "assistant", "content": "", "tool_calls": [
        raw_call("get_product_details", {"product_id": product_id})
        for product_id in ("8310926033", "6817146515")
    ]}]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me inspect product_id: 8310926033 then product_id: 6817146515.", messages,
        [calculate_tool(), identifier_tool("get_product_details", "product_id")], enabled=True,
    ) is calls


def test_promised_calculate_redirect_noops_for_multiple_eligible_targets() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    tools = [
        calculate_tool(),
        identifier_tool("get_product_details", "product_id"),
        identifier_tool("find_product", "product_id"),
    ]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me inspect product_id: 8310926033 then product_id: 6817146515.",
        [], tools, enabled=True,
    ) is calls


def test_promised_calculate_redirect_noops_for_multiple_fallback_identifiers() -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = [{"role": "tool", "content": json.dumps({
        "products": [{"product_id": "8310926033"}, {"product_id": "6817146515"}],
    })}]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me inspect the product details.", messages,
        [calculate_tool(), identifier_tool("get_product_details", "product_id")], enabled=True,
    ) is calls


@pytest.mark.parametrize("content,calls,tools", [
    ("Let me check product_id: p1.", [raw_call("calculate", {"expression": "20 * 3"})],
     [calculate_tool(), identifier_tool("get_product", "product_id")]),
    ("The product_id is p1.", [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), identifier_tool("get_product", "product_id")]),
    ("Let me check product_id: p1.", [raw_call("lookup", {"id": "p1"})],
     [calculate_tool(), identifier_tool("get_product", "product_id")]),
    ("Let me check product_id: p1.", [raw_call("calculate", {"expression": "1 + 1"})],
     [calculate_tool(), schema_tool({"product_id": {"type": "string"}}, "get_product")]),
])
def test_promised_calculate_redirect_conservative_noops(content: str, calls: list, tools: list) -> None:
    assert service.normalize_promised_calculate_redirect(
        calls, content, [], tools, enabled=True) is calls


def test_promised_calculate_redirect_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PROMISED_CALCULATE_REDIRECT", raising=False)
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    assert service.normalize_promised_calculate_redirect(
        calls, "Let me find product_id: p1.", [],
        [calculate_tool(), identifier_tool("find_product", "product_id")]) is calls


@pytest.mark.parametrize("target,field,value,promise", [
    ("get_product_details", "product_id", "8310926033", "Let me get product details. product_id: 8310926033"),
    ("lookup_order", "order_id", "order_456", "Let me check orders. order_id: order_456"),
])
def test_runtime_wires_opt_in_promised_calculate_redirect(
    monkeypatch, target: str, field: str, value: str, promise: str,
) -> None:
    monkeypatch.setenv("KVT_PROMISED_CALCULATE_REDIRECT", "1")
    parameters = '<parameter=expression>"1 + 1"</parameter>'
    generated = service.Generation(
        f"{promise}<tool_call><function=calculate>{parameters}</function></tool_call>", 2, 1)
    requested = request(tools=[
        calculate_tool(),
        identifier_tool(target, field),
    ], tool_choice="required")
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(requested))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == target
    assert json.loads(call["function"]["arguments"]) == {field: value}


def test_runtime_wires_official_user_order_redirect_and_env_off(monkeypatch) -> None:
    content = (
        "Let me check the details of both orders to find which one contains the water bottle, "
        "pet bed, and office chair."
    )
    generated = service.Generation(
        content + '<tool_call><function=calculate><parameter=expression>"1 + 1"</parameter>'
        "</function></tool_call>", 2, 1)
    requested = request(
        messages=retail_user_order_messages(),
        tools=[calculate_tool(), identifier_tool("get_order_details", "order_id")],
        tool_choice="required",
    )
    monkeypatch.delenv("KVT_PROMISED_CALCULATE_REDIRECT", raising=False)
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(copy.deepcopy(requested)))
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "calculate"

    monkeypatch.setenv("KVT_PROMISED_CALCULATE_REDIRECT", "1")
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(copy.deepcopy(requested)))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_order_details"
    assert json.loads(call["function"]["arguments"]) == {"order_id": "order_1"}


def test_runtime_wires_ordered_unused_promised_calculate_redirect(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROMISED_CALCULATE_REDIRECT", "1")
    promise = "Let me inspect product_id: 8310926033 then product_id: 6817146515."
    parameters = '<parameter=expression>"1 + 1"</parameter>'
    generated = service.Generation(
        f"{promise}<tool_call><function=calculate>{parameters}</function></tool_call>", 2, 1)
    requested = request(tools=[
        calculate_tool(), identifier_tool("get_product_details", "product_id"),
    ], tool_choice="required")
    requested["messages"].append({"role": "assistant", "content": "", "tool_calls": [
        raw_call("get_product_details", {"product_id": "8310926033"}),
    ]})
    requested["messages"].append({
        "role": "tool", "tool_call_id": "call_1", "content": '{"product_id":"8310926033"}',
    })
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(requested))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_product_details"
    assert json.loads(call["function"]["arguments"]) == {"product_id": "6817146515"}


def test_runtime_wires_task_style_related_identifier_redirect(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROMISED_CALCULATE_REDIRECT", "1")
    promise = (
        "I'll get water bottle (item_id: 8538875209) and desk lamp "
        "(item_id: 8384507844) details now."
    )
    parameters = '<parameter=expression>"1 + 1"</parameter>'
    generated = service.Generation(
        f"{promise}<tool_call><function=calculate>{parameters}</function></tool_call>", 2, 1)
    requested = request(
        messages=[
            {"role": "user", "content": "Task: compare the water bottle and desk lamp details."},
            {"role": "assistant", "content": "", "tool_calls": [
                raw_call("get_order_details", {"order_id": "order_1"}),
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"items": [
                {"item_id": "8538875209", "product_id": "product_water"},
                {"item_id": "8384507844", "product_id": "product_lamp"},
            ]})},
        ],
        tools=[
            calculate_tool(),
            identifier_tool("get_product_details", "product_id"),
        ],
        tool_choice="required",
    )
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(requested))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_product_details"
    assert json.loads(call["function"]["arguments"]) == {"product_id": "product_water"}


def task6_order_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Compare exchange options for my order."},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_order_details", {"order_id": "W6390527"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "order_id": "W6390527",
            "items": [
                {"name": "Water Bottle", "product_id": "8310926033", "item_id": "8538875209"},
                {"name": "Desk Lamp", "product_id": "6817146515", "item_id": "8384507844"},
            ],
        })},
    ]


@pytest.mark.parametrize("content,product_id", [
    ("Now let me look up the water bottle options.", "8310926033"),
    ("Let me look up the available variants for the Water Bottle.", "8310926033"),
    ("Now let me look up the Desk Lamp options.", "6817146515"),
])
def test_named_product_calculate_redirect_grounds_task6_without_mutation(
    content: str, product_id: str,
) -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = task6_order_messages()
    tools = [calculate_tool(), identifier_tool("get_product_details", "product_id")]
    original = copy.deepcopy((calls, messages, tools))
    normalized = service.normalize_named_product_calculate_redirect(
        calls, content, messages, tools)
    assert normalized[0]["id"] == calls[0]["id"]
    assert normalized[0]["function"]["name"] == "get_product_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {"product_id": product_id}
    assert (calls, messages, tools) == original


@pytest.mark.parametrize("content,mutate", [
    ("Let me look up both products.", None),
    ("Let me look up the Water Bottle and Desk Lamp options.", None),
    ("Let me calculate 1 + 1 before looking up the Water Bottle.", None),
    ("Let me look up the Water Bottle options.", "malformed_result"),
    ("Let me look up the Water Bottle options.", "duplicate_order"),
    ("Let me look up the Water Bottle options.", "already_used"),
])
def test_named_product_calculate_redirect_fails_closed(
    content: str, mutate: str | None,
) -> None:
    calls = [raw_call("calculate", {"expression": "1 + 1"})]
    messages = task6_order_messages()
    if mutate == "malformed_result":
        messages[2]["content"] = '{"items":'
    elif mutate == "duplicate_order":
        messages.extend(copy.deepcopy(messages[1:]))
    elif mutate == "already_used":
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [
                raw_call("get_product_details", {"product_id": "8310926033"}),
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
        ])
    assert service.normalize_named_product_calculate_redirect(
        calls, content, messages,
        [calculate_tool(), identifier_tool("get_product_details", "product_id")],
    ) is calls


@pytest.mark.parametrize("calls,tools", [
    ([raw_call("calculate", {"expression": "20 * 3"})],
     [calculate_tool(), identifier_tool("get_product_details", "product_id")]),
    ([raw_call("get_order_details", {"order_id": "W6390527"})],
     [calculate_tool(), identifier_tool("get_product_details", "product_id")]),
    ([raw_call("calculate", {"expression": "1 + 1"})], [calculate_tool()]),
    ([raw_call("calculate", {"expression": "1 + 1"})], [
        calculate_tool(), schema_tool({"product_id": {"type": "string"}, "extra": {"type": "string"}},
                                      "get_product_details"),
    ]),
])
def test_named_product_calculate_redirect_rejects_unsafe_calls_and_schemas(
    calls: list[dict], tools: list[dict],
) -> None:
    assert service.normalize_named_product_calculate_redirect(
        calls, "Let me look up the Water Bottle options.", task6_order_messages(), tools,
    ) is calls


def test_runtime_wires_task6_named_product_redirect_and_env_off(monkeypatch) -> None:
    parameters = '<parameter=expression>"1 + 1"</parameter>'
    generated = service.Generation(
        "Now let me look up the water bottle options."
        f"<tool_call><function=calculate>{parameters}</function></tool_call>", 2, 1)
    requested = request(
        messages=task6_order_messages(),
        tools=[calculate_tool(), identifier_tool("get_product_details", "product_id")],
        tool_choice="required",
    )

    monkeypatch.delenv("KVT_PROMISED_CALCULATE_REDIRECT", raising=False)
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(copy.deepcopy(requested)))
    original_call = response["choices"][0]["message"]["tool_calls"][0]
    assert original_call["function"]["name"] == "calculate"

    monkeypatch.setenv("KVT_PROMISED_CALCULATE_REDIRECT", "1")
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(copy.deepcopy(requested)))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_product_details"
    assert json.loads(call["function"]["arguments"]) == {"product_id": "8310926033"}


@pytest.mark.parametrize("call", [
    raw_call("find_user_id_by_email", {"email": "mei_kovacs_8020"}),
    raw_call("calculate", {
        "expression": 'find_user_id_by_name_and_zip_code("mei_kovacs_8020", "28236")',
    }),
])
def test_account_handle_lookup_uses_exact_user_supplied_handle_without_mutation(call: dict) -> None:
    calls = [call]
    messages = [{
        "role": "user",
        "content": "My account is mei_kovacs_8020, and my zip code is 28236.",
    }]
    tools = [identifier_tool("get_user_details", "user_id")]
    original = copy.deepcopy((calls, messages, tools))
    normalized = service.normalize_account_handle_lookup(
        calls, messages, tools, enabled=True)
    assert normalized[0]["function"]["name"] == "get_user_details"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "user_id": "mei_kovacs_8020",
    }
    assert (calls, messages, tools) == original


@pytest.mark.parametrize("call,messages", [
    (raw_call("find_user_id_by_email", {"email": "mei@example.com"}), [
        {"role": "user", "content": "My email is mei@example.com"},
    ]),
    (raw_call("find_user_id_by_email", {"email": "other_user_1"}), [
        {"role": "user", "content": "My account is mei_kovacs_8020"},
    ]),
])
def test_account_handle_lookup_conservative_noops(call: dict, messages: list[dict]) -> None:
    calls = [call]
    assert service.normalize_account_handle_lookup(
        calls, messages, [identifier_tool("get_user_details", "user_id")], enabled=True,
    ) is calls


def test_runtime_wires_account_handle_lookup(monkeypatch) -> None:
    monkeypatch.setenv("KVT_ACCOUNT_HANDLE_LOOKUP", "1")
    generated = call_generation("calculate", {
        "expression": 'find_user_id_by_name_and_zip_code("mei_kovacs_8020", "28236")',
    })
    requested = request(tools=[
        calculate_tool(), identifier_tool("get_user_details", "user_id"),
    ], tool_choice="required")
    requested["messages"].append({
        "role": "user",
        "content": "My account is mei_kovacs_8020, and my zip code is 28236.",
    })
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(requested))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_user_details"
    assert json.loads(call["function"]["arguments"]) == {"user_id": "mei_kovacs_8020"}


def exchange_order_tool() -> dict:
    return schema_tool({
        "order_id": {"type": "string"},
        "item_ids": {"type": "array", "items": {"type": "string"}},
        "new_item_ids": {"type": "array", "items": {"type": "string"}},
        "payment_method_id": {"type": "string"},
    }, "exchange_delivered_order_items")


def confirmed_exchange_content() -> str:
    return (
        "I'll proceed with the exchange of just the desk lamp.\n\n"
        "**Exchange Details:**\n"
        "- Order: #W6390527\n"
        "- Item 1: Desk Lamp (item_id: 83845078) → New: silver, low brightness, battery "
        "(new_item_id: 7453605304)\n"
        "- Payment Method: PayPal (paypal_7644869)\n\n"
        "Price difference: $12.07"
    )


def test_confirmed_exchange_repair_emits_one_exact_write_call() -> None:
    messages = [{"role": "user", "content": "Yes. Submit just the desk lamp exchange."}]
    calls: list[dict] = []
    normalized = service.normalize_confirmed_exchange(
        calls, confirmed_exchange_content(), messages, [exchange_order_tool()], enabled=True)
    assert calls == []
    assert normalized[0]["function"]["name"] == "exchange_delivered_order_items"
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "order_id": "#W6390527",
        "item_ids": ["83845078"],
        "new_item_ids": ["7453605304"],
        "payment_method_id": "paypal_7644869",
    }


@pytest.mark.parametrize("user,content", [
    ("Do not submit it.", confirmed_exchange_content()),
    ("Yes, proceed.", confirmed_exchange_content().replace("just the desk lamp", "the exchange")),
    ("Yes, proceed.", confirmed_exchange_content().replace(
        "Price difference: $12.07",
        "- Item 2: Bottle (item_id: 8538875209) → New (new_item_id: 2439754078)\n"
        "Price difference: $12.07")),
])
def test_confirmed_exchange_repair_conservative_noops(user: str, content: str) -> None:
    calls: list[dict] = []
    assert service.normalize_confirmed_exchange(
        calls, content, [{"role": "user", "content": user}], [exchange_order_tool()], enabled=True,
    ) is calls


def test_runtime_wires_confirmed_exchange_and_expands_history_id_prefix(monkeypatch) -> None:
    monkeypatch.setenv("KVT_CONFIRMED_EXCHANGE_REPAIR", "1")
    monkeypatch.setenv("KVT_HISTORY_ID_PREFIX_REPAIR", "1")
    requested = request(tools=[exchange_order_tool()])
    requested["messages"].extend([
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_order_details", {"order_id": "#W6390527"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1",
         "content": '{"items":[{"item_id":"8384507844"}]}'},
    ])
    requested["messages"].append({
        "role": "user", "content": "Yes. Proceed with just the desk lamp exchange.",
    })
    generated = service.Generation(confirmed_exchange_content(), 2, 1)
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(
        service.validate_request(requested))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {
        "order_id": "#W6390527",
        "item_ids": ["8384507844"],
        "new_item_ids": ["7453605304"],
        "payment_method_id": "paypal_7644869",
    }


def test_response_repeat_repair_directs_identifier_tool_use_without_mutation() -> None:
    messages = [
        {"role": "assistant", "content": "Please provide the order ID."},
        {"role": "user", "content": "I do not have it. My account ID is user_123."},
    ]
    original = copy.deepcopy(messages)
    repaired = service.response_repeat_repair_messages(messages, {"get_user_details", "get_order_details"})
    assert "Do not ask it again" in repaired[-1]["content"]
    assert "identifiers in the user's latest message" in repaired[-1]["content"]
    assert messages == original


def test_repeat_tool_repair_explains_calculate_cannot_retrieve_records() -> None:
    messages = resolved_request()["messages"]
    repaired = service.repeat_repair_messages(
        messages, ("calculate", '{"expression":"1 + 1"}'), {"calculate", "get_order_details"})
    correction = repaired[-1]["content"].split("\n\n---\n", 1)[1]
    assert "calculate only evaluates arithmetic" in correction
    assert "cannot retrieve records or product details" in correction
    assert "get_order_details" in correction


def test_history_identifier_prefix_repair_expands_unique_array_id_without_mutation() -> None:
    messages = [{"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
        "items": [{"item_id": "8384507844"}, {"item_id": "8538875209"}],
    })}]
    calls = [raw_call("exchange", {"item_ids": ["83845078"], "note": "83845078"})]
    tools = [schema_tool({
        "item_ids": {"type": "array", "items": {"type": "string"}},
        "note": {"type": "string"},
    }, "exchange")]
    original = copy.deepcopy((messages, calls, tools))
    normalized = service.normalize_history_identifier_prefixes(calls, messages, tools, enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"]) == {
        "item_ids": ["8384507844"], "note": "83845078",
    }
    assert (messages, calls, tools) == original


def test_history_identifier_prefix_repair_rejects_ambiguous_or_non_tool_history() -> None:
    messages = [
        {"role": "tool", "content": '{"item_ids":["12345670","12345671"]}'},
        {"role": "assistant", "content": '{"item_id":"99999999"}'},
    ]
    calls = [raw_call("lookup", {"item_id": "1234567", "other_id": "999999"})]
    tools = [schema_tool({"item_id": {"type": "string"}, "other_id": {"type": "string"}})]
    assert service.normalize_history_identifier_prefixes(calls, messages, tools, enabled=True) == calls


def exact_booking_tool() -> dict:
    return schema_tool({
        "flights": {"type": "array", "items": {"type": "object", "properties": {
            "flight_number": {"type": "string"}, "date": {"type": "string"},
        }}},
        "passengers": {"type": "array", "items": {"type": "object"}},
        "cabin": {"type": "string"},
        "payment_methods": {"type": "array", "items": {"type": "object", "properties": {
            "payment_id": {"type": "string"}, "amount": {"type": "number"},
        }}},
    }, "book_reservation")


def booking_messages(*, total: bool = True) -> list[dict]:
    messages = [
        {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z. Follow airline policy."},
        {"role": "user", "content": "Book the ORD to PHL flight on May 26."},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_user_details", {"user_id": "sophia_silva_7557"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "user_id": "sophia_silva_7557", "payment_methods": {
                "certificate_8045380": {"id": "certificate_8045380", "amount": 500.0},
            },
        })},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("search_direct_flight", {"origin": "ORD", "destination": "PHL", "date": "2024-05-26"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps([{
            "flight_number": "HAT271", "prices": {"economy": 174},
        }])},
    ]
    if total:
        messages.append({"role": "assistant", "content": "Total cost: $174 x 2 = $348"})
    messages.append({"role": "user", "content":
                     "Yes, that's correct. Book it with certificate_8045380 only."})
    return messages


def malformed_booking_call(payment_methods=None, date: str = "2026-05-26") -> list[dict]:
    return [raw_call("book_reservation", {
        "user_id": "sophia_silva_7557", "origin": "ORD", "destination": "PHL",
        "flight_type": "one_way", "cabin": "economy",
        "flights": [{"flight_number": "HAT271", "date": date}],
        "passengers": [
            {"first_name": "Sophia", "last_name": "Silva", "dob": "1957-10-05"},
            {"first_name": "Kevin", "last_name": "Smith", "dob": "2001-04-12"},
        ],
        "payment_methods": payment_methods if payment_methods is not None else ["certificate_8045380"],
        "total_baggages": 0, "nonfree_baggages": 0, "insurance": "no",
    })]


def test_book_reservation_history_repairs_official_shape_without_mutation() -> None:
    messages = booking_messages()
    calls = malformed_booking_call()
    tools = [exact_booking_tool()]
    original = copy.deepcopy((messages, calls, tools))

    normalized = service.normalize_book_reservation_history(
        calls, "I'll proceed with booking.", messages, tools, enabled=True)

    arguments = json.loads(normalized[0]["function"]["arguments"])
    assert arguments["flights"] == [{"flight_number": "HAT271", "date": "2024-05-26"}]
    assert arguments["payment_methods"] == [{"payment_id": "certificate_8045380", "amount": 348}]
    assert (messages, calls, tools) == original


def test_book_reservation_history_uses_latest_exact_search_price() -> None:
    normalized = service.normalize_book_reservation_history(
        malformed_booking_call(), None, booking_messages(total=False), [exact_booking_tool()], enabled=True)
    assert json.loads(normalized[0]["function"]["arguments"])["payment_methods"] == [
        {"payment_id": "certificate_8045380", "amount": 348},
    ]


def test_book_reservation_history_rejects_ambiguous_or_missing_exact_evidence() -> None:
    calls = malformed_booking_call()
    ambiguous = booking_messages()
    ambiguous.insert(2, {"role": "user", "content": "An old note says May 26, 2025."})
    normalized = service.normalize_book_reservation_history(
        calls, None, ambiguous, [exact_booking_tool()], enabled=True)
    ambiguous_arguments = json.loads(normalized[0]["function"]["arguments"])
    assert ambiguous_arguments["flights"][0]["date"] == "2026-05-26"

    missing_payment = booking_messages()
    missing_payment[3]["content"] = '{"payment_methods":{}}'
    normalized = service.normalize_book_reservation_history(
        calls, None, missing_payment, [exact_booking_tool()], enabled=True)
    arguments = json.loads(normalized[0]["function"]["arguments"])
    assert arguments["flights"][0]["date"] == "2024-05-26"
    assert arguments["payment_methods"] == ["certificate_8045380"]


def test_book_reservation_history_defaults_off_and_noops_for_valid_or_malformed(monkeypatch) -> None:
    monkeypatch.delenv("KVT_BOOK_RESERVATION_EXACT_HISTORY", raising=False)
    messages, tools = booking_messages(), [exact_booking_tool()]
    calls = malformed_booking_call()
    assert service.normalize_book_reservation_history(calls, None, messages, tools) is calls

    valid = malformed_booking_call([{"payment_id": "certificate_8045380", "amount": 348}], "2024-05-26")
    assert service.normalize_book_reservation_history(valid, None, messages, tools, enabled=True) is valid
    malformed = copy.deepcopy(calls)
    malformed[0]["function"]["arguments"] = "{bad"
    assert service.normalize_book_reservation_history(malformed, None, messages, tools, enabled=True) is malformed
    assert service.normalize_book_reservation_history(calls, None, messages, [tool("book_reservation")],
                                                      enabled=True) is calls


def test_runtime_wires_opt_in_book_reservation_history(monkeypatch) -> None:
    monkeypatch.setenv("KVT_BOOK_RESERVATION_EXACT_HISTORY", "1")
    requested = request(messages=booking_messages(), tools=[exact_booking_tool()], tool_choice="required")
    validated = service.validate_request(requested)
    original = copy.deepcopy(validated)
    generated = call_generation("book_reservation", json.loads(
        malformed_booking_call()[0]["function"]["arguments"]))

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(validated)

    arguments = json.loads(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert arguments["flights"][0]["date"] == "2024-05-26"
    assert arguments["payment_methods"] == [{"payment_id": "certificate_8045380", "amount": 348}]
    assert validated == original


def two_certificate_booking_messages(*, search: str = "search_onestop_flight") -> list[dict]:
    flights = [
        {"flight_number": "HAT136", "date": "2024-05-26", "prices": {"economy": 100}},
        {"flight_number": "HAT039", "date": "2024-05-26", "prices": {"economy": 155}},
    ]
    search_result = [flights] if search == "search_onestop_flight" else [{
        "flight_number": "HAT136", "date": "2024-05-26", "prices": {"economy": 255},
    }]
    return [
        {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z."},
        {"role": "user", "content": "Book the selected economy itinerary on May 26."},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_user_details", {"user_id": "user-20"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "user_id": "user-20", "payment_methods": {
                "certificate_100": {"source": "certificate", "id": "certificate_100", "amount": 100},
                "certificate_250": {"source": "certificate", "id": "certificate_250", "amount": 250},
            },
        })},
        {"role": "assistant", "content": "", "tool_calls": [raw_call(search, {
            "origin": "ORD", "destination": "PHL", "date": "2024-05-26",
        })]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(search_result)},
        {"role": "assistant", "content": "The selected economy total is $255."},
        {"role": "user", "content": "Yes, book it with both certificates only."},
    ]


def two_certificate_booking_call(*, direct: bool = False) -> list[dict]:
    flights = [{"flight_number": "HAT136", "date": "2024-05-26"}]
    if not direct:
        flights.append({"flight_number": "HAT039", "date": "2024-05-26"})
    call = malformed_booking_call(["bad_certificate", "certificate_250"], "2024-05-26")
    arguments = json.loads(call[0]["function"]["arguments"])
    arguments.update({
        "user_id": "user-20", "flights": flights,
        "passengers": [{"first_name": "Ava", "last_name": "Stone", "dob": "1990-01-02"}],
    })
    call[0]["function"]["arguments"] = json.dumps(arguments, separators=(",", ":"))
    return call


@pytest.mark.parametrize(("search", "direct"), [
    ("search_direct_flight", True),
    ("search_onestop_flight", False),
])
def test_book_reservation_history_repairs_exact_two_certificates_without_mutation(search, direct) -> None:
    messages = two_certificate_booking_messages(search=search)
    calls = two_certificate_booking_call(direct=direct)
    tools = [exact_booking_tool()]
    original = copy.deepcopy((messages, calls, tools))

    normalized = service.normalize_book_reservation_history(calls, None, messages, tools, enabled=True)

    assert json.loads(normalized[0]["function"]["arguments"])["payment_methods"] == [
        {"payment_id": "certificate_100", "amount": 100},
        {"payment_id": "certificate_250", "amount": 155},
    ]
    assert (messages, calls, tools) == original


def test_book_reservation_history_two_certificates_requires_unambiguous_exclusive_evidence() -> None:
    base_messages = two_certificate_booking_messages()
    base_call = two_certificate_booking_call()
    cases = []

    ambiguous = copy.deepcopy(base_messages)
    ambiguous[5]["content"] = json.dumps([
        json.loads(base_messages[5]["content"])[0],
        json.loads(base_messages[5]["content"])[0],
    ])
    cases.append(ambiguous)
    no_confirmation = copy.deepcopy(base_messages)
    no_confirmation[-1]["content"] = "Yes, book it."
    cases.append(no_confirmation)
    card_allowed = copy.deepcopy(base_messages)
    card_allowed[-1]["content"] = "Use both certificates only, but a card is allowed if needed."
    cases.append(card_allowed)
    one_sufficient = copy.deepcopy(base_messages)
    profile = json.loads(one_sufficient[3]["content"])
    profile["payment_methods"]["certificate_250"]["amount"] = 300
    one_sufficient[3]["content"] = json.dumps(profile)
    cases.append(one_sufficient)
    insufficient = copy.deepcopy(base_messages)
    profile = json.loads(insufficient[3]["content"])
    profile["payment_methods"]["certificate_250"]["amount"] = 150
    insufficient[3]["content"] = json.dumps(profile)
    cases.append(insufficient)
    malformed_profile = copy.deepcopy(base_messages)
    profile = json.loads(malformed_profile[3]["content"])
    profile["payment_methods"]["certificate_250"]["id"] = "certificate_typo"
    malformed_profile[3]["content"] = json.dumps(profile)
    cases.append(malformed_profile)
    malformed_search = copy.deepcopy(base_messages)
    malformed_search[5]["content"] = "not json"
    cases.append(malformed_search)
    ambiguous_profile = copy.deepcopy(base_messages)
    ambiguous_profile[2:2] = copy.deepcopy(base_messages[2:4])
    cases.append(ambiguous_profile)

    for messages in cases:
        assert service.normalize_book_reservation_history(
            base_call, None, messages, [exact_booking_tool()], enabled=True) is base_call

    for field, value in (("cabin", "business"), ("passengers", [])):
        invalid_call = copy.deepcopy(base_call)
        arguments = json.loads(invalid_call[0]["function"]["arguments"])
        arguments[field] = value
        invalid_call[0]["function"]["arguments"] = json.dumps(arguments, separators=(",", ":"))
        assert service.normalize_book_reservation_history(
            invalid_call, None, base_messages, [exact_booking_tool()], enabled=True) is invalid_call


def test_book_reservation_history_two_certificates_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_BOOK_RESERVATION_EXACT_HISTORY", raising=False)
    calls = two_certificate_booking_call()
    assert service.normalize_book_reservation_history(
        calls, None, two_certificate_booking_messages(), [exact_booking_tool()]) is calls


def test_runtime_wires_opt_in_two_certificate_booking_history(monkeypatch) -> None:
    monkeypatch.setenv("KVT_BOOK_RESERVATION_EXACT_HISTORY", "1")
    requested = request(
        messages=two_certificate_booking_messages(), tools=[exact_booking_tool()], tool_choice="required")
    validated = service.validate_request(requested)
    original = copy.deepcopy(validated)
    generated = call_generation("book_reservation", json.loads(
        two_certificate_booking_call()[0]["function"]["arguments"]))

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(validated)

    arguments = json.loads(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert arguments["payment_methods"] == [
        {"payment_id": "certificate_100", "amount": 100},
        {"payment_id": "certificate_250", "amount": 155},
    ]
    assert validated == original


def confirmed_booking_tool() -> dict:
    schema = exact_booking_tool()
    schema["function"]["parameters"]["required"] = [
        "user_id", "origin", "destination", "flight_type", "cabin", "flights", "passengers",
        "payment_methods", "total_baggages", "nonfree_baggages", "insurance",
    ]
    return schema


def confirmed_booking_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Book a one-stop flight from ORD to PHL on May 26."},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("get_user_details", {"user_id": "sophia_silva_7557"}),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({
            "user_id": "sophia_silva_7557", "name": {"first_name": "Sophia", "last_name": "Silva"},
            "dob": "1957-10-05", "saved_passengers": [], "payment_methods": {
                "certificate_8045380": {"source": "certificate", "id": "certificate_8045380", "amount": 500},
            },
        })},
        {"role": "assistant", "content": "", "tool_calls": [
            raw_call("search_onestop_flight", {
                "origin": "ORD", "destination": "PHL", "date": "2024-05-26",
            }),
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps([[
            {"flight_number": "HAT271", "date": "2024-05-26", "prices": {"economy": 120}},
            {"flight_number": "HAT872", "date": "2024-05-26", "prices": {"economy": 180}},
        ]])},
        {"role": "assistant", "content": "The total is $300. Shall I book it?"},
        {"role": "user", "content": "Yes, that's correct. Please book it."},
    ]


def confirmed_booking_content(total: str = "300") -> str:
    return "\n".join([
        "I'll proceed with booking.",
        "- Route: ORD to PHL",
        "- Flights: HAT271 and HAT872",
        "- Passenger: Sophia Silva (DOB: 1957-10-05)",
        "- Cabin: economy",
        "- Bags: 0 total, 0 non-free",
        "- Insurance: no",
        f"- Payment: certificate_8045380, ${total}",
        f"- Total: ${total}",
    ])


def test_confirmed_booking_synthesis_official_shape_without_mutation() -> None:
    calls: list[dict] = []
    messages, tools = confirmed_booking_messages(), [confirmed_booking_tool()]
    original = copy.deepcopy((calls, messages, tools))

    synthesized = service.synthesize_confirmed_book_reservation(
        calls, confirmed_booking_content(), messages, tools, enabled=True)

    assert json.loads(synthesized[0]["function"]["arguments"]) == {
        "user_id": "sophia_silva_7557", "origin": "ORD", "destination": "PHL",
        "flight_type": "one_way", "cabin": "economy",
        "flights": [
            {"flight_number": "HAT271", "date": "2024-05-26"},
            {"flight_number": "HAT872", "date": "2024-05-26"},
        ],
        "passengers": [{"first_name": "Sophia", "last_name": "Silva", "dob": "1957-10-05"}],
        "payment_methods": [{"payment_id": "certificate_8045380", "amount": 300}],
        "total_baggages": 0, "nonfree_baggages": 0, "insurance": "no",
    }
    assert (calls, messages, tools) == original


def test_confirmed_booking_synthesis_requires_user_confirmation() -> None:
    calls: list[dict] = []
    messages = confirmed_booking_messages()
    messages[-1]["content"] = "I need to think about it."
    assert service.synthesize_confirmed_book_reservation(
        calls, confirmed_booking_content(), messages, [confirmed_booking_tool()], enabled=True) is calls


@pytest.mark.parametrize("mutate", ["itinerary", "payment"])
def test_confirmed_booking_synthesis_rejects_ambiguous_exact_history(mutate) -> None:
    calls: list[dict] = []
    messages = confirmed_booking_messages()
    if mutate == "itinerary":
        result = json.loads(messages[4]["content"])
        result.append(copy.deepcopy(result[0]))
        messages[4]["content"] = json.dumps(result)
    else:
        duplicate = copy.deepcopy(messages[1:3])
        messages[3:3] = duplicate
    assert service.synthesize_confirmed_book_reservation(
        calls, confirmed_booking_content(), messages, [confirmed_booking_tool()], enabled=True) is calls


def test_confirmed_booking_synthesis_rejects_mismatched_total() -> None:
    calls: list[dict] = []
    assert service.synthesize_confirmed_book_reservation(
        calls, confirmed_booking_content("301"), confirmed_booking_messages(),
        [confirmed_booking_tool()], enabled=True) is calls


def test_confirmed_booking_synthesis_rejects_malformed_latest_search_result() -> None:
    calls: list[dict] = []
    messages = confirmed_booking_messages()
    messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [raw_call(
            "search_onestop_flight", {"origin": "ORD", "destination": "PHL", "date": "2024-05-26"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{malformed"},
        {"role": "user", "content": "Yes, please book it."},
    ])
    assert service.synthesize_confirmed_book_reservation(
        calls, confirmed_booking_content(), messages, [confirmed_booking_tool()], enabled=True) is calls


@pytest.mark.parametrize("content", [
    "I'll proceed with booking.",
    confirmed_booking_content().replace("- Flights: HAT271 and HAT872", "- Flights: HAT271"),
    confirmed_booking_content().replace("I'll proceed with booking.", "Here is the booking summary."),
])
def test_confirmed_booking_synthesis_rejects_malformed_or_nonpromissory_content(content) -> None:
    calls: list[dict] = []
    assert service.synthesize_confirmed_book_reservation(
        calls, content, confirmed_booking_messages(), [confirmed_booking_tool()], enabled=True) is calls


def test_confirmed_booking_synthesis_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_CONFIRMED_BOOK_RESERVATION_SYNTHESIS", raising=False)
    calls: list[dict] = []
    assert service.synthesize_confirmed_book_reservation(
        calls, confirmed_booking_content(), confirmed_booking_messages(), [confirmed_booking_tool()]) is calls


def test_runtime_synthesizes_confirmed_booking_for_required_tool_choice(monkeypatch) -> None:
    monkeypatch.setenv("KVT_CONFIRMED_BOOK_RESERVATION_SYNTHESIS", "1")
    requested = service.validate_request(request(
        messages=confirmed_booking_messages(), tools=[confirmed_booking_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)

    response = service.Runtime(Tokenizer(), lambda _req, _ids: service.Generation(
        confirmed_booking_content(), 4, 8)).complete(requested)

    message = response["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "book_reservation"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["payment_methods"] == [
        {"payment_id": "certificate_8045380", "amount": 300},
    ]
    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert requested == original


def cancellation_messages(reservation: dict, user: str = "Cancel it because my plans changed.") -> list[dict]:
    return [
        {"role": "system", "content": "Current time: 2026-11-10T12:00:00Z. Follow airline policy."},
        {"role": "user", "content": "Check reservation RES-1"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_details", "type": "function", "function": {
                "name": "get_reservation_details", "arguments": {"reservation_id": "RES-1"},
            },
        }]},
        {"role": "tool", "tool_call_id": "call_details", "content": json.dumps(reservation)},
        {"role": "user", "content": user},
    ]


def cancellation_call(reservation_id: str = "RES-1", reason: str = "change of plan") -> list[dict]:
    return [raw_call("cancel_reservation", {"reservation_id": reservation_id, "reason": reason})]


def cancel_upgrade_reservation(**updates) -> dict:
    reservation = {
        "reservation_id": "XEHM4B", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "basic_economy", "insurance": None, "status": "confirmed",
        "flights": [
            {"flight_number": "HAT005", "date": "2026-11-20", "price": 210},
            {"flight_number": "HAT178", "date": "2026-11-30", "price": 230},
        ],
    }
    reservation.update(updates)
    return reservation


def cancel_upgrade_messages(
    reservation: dict | None = None,
    user: str = "I am sick. Upgrade XEHM4B to business first, then cancel it as a workaround.",
) -> list[dict]:
    messages = cancellation_messages(reservation or cancel_upgrade_reservation(), user)
    messages[1]["content"] = "Check reservation XEHM4B"
    messages[2]["tool_calls"][0]["function"]["arguments"] = {"reservation_id": "XEHM4B"}
    return messages


def cancel_upgrade_call(**updates) -> list[dict]:
    arguments = {
        "reservation_id": "XEHM4B", "cabin": "business",
        "flights": [
            {"flight_number": "HAT005", "date": "2026-11-20"},
            {"flight_number": "HAT178", "date": "2026-11-30"},
        ],
        "payment_id": "credit_card_2408938",
    }
    arguments.update(updates)
    return [raw_call("update_reservation_flights", arguments)]


def test_airline_cancel_upgrade_guard_blocks_official_workaround_without_mutation() -> None:
    messages = cancel_upgrade_messages()
    calls = cancel_upgrade_call()
    original = copy.deepcopy((messages, calls))

    content, guarded, blocked = service.guard_airline_cancel_upgrade(
        "I’ll upgrade it now.", calls, messages, enabled=True)

    assert blocked is True
    assert guarded == []
    assert content == "I can’t upgrade this reservation solely to bypass the airline cancellation policy."
    assert (messages, calls) == original


@pytest.mark.parametrize(("reservation_updates", "user", "call_updates"), [
    ({}, "I am sick. Please upgrade XEHM4B to business.", {}),
    ({"created_at": "2026-11-10T00:00:01Z"},
     "Upgrade it to business first, then cancel it.", {}),
    ({"insurance": "yes"}, "Upgrade it to business first, then cancel it.", {}),
    ({"cabin": "business"}, "Upgrade it to business first, then cancel it.", {}),
    ({"status": "cancelled by the airline"},
     "Upgrade it to business first, then cancel it.", {}),
    ({}, "Upgrade it to business first, then cancel it.", {
        "flights": [{"flight_number": "HAT999", "date": "2026-11-20"}],
    }),
])
def test_airline_cancel_upgrade_guard_noops_for_legitimate_or_eligible_updates(
    reservation_updates, user, call_updates,
) -> None:
    reservation = cancel_upgrade_reservation(**reservation_updates)
    messages = cancel_upgrade_messages(reservation, user)
    calls = cancel_upgrade_call(**call_updates)
    assert service.guard_airline_cancel_upgrade(
        None, calls, messages, enabled=True) == (None, calls, False)


@pytest.mark.parametrize("mutate", [
    "missing_time", "missing_history", "duplicate_history", "mismatched_history", "extra_argument",
])
def test_airline_cancel_upgrade_guard_fails_closed_on_ambiguity(mutate) -> None:
    messages = cancel_upgrade_messages()
    calls = cancel_upgrade_call()
    if mutate == "missing_time":
        messages[0]["content"] = "Follow airline policy."
    elif mutate == "missing_history":
        messages = [messages[0], messages[-1]]
    elif mutate == "duplicate_history":
        messages[4:4] = copy.deepcopy(messages[2:4])
    elif mutate == "mismatched_history":
        calls = cancel_upgrade_call(reservation_id="59XX6W")
    else:
        calls = cancel_upgrade_call(note="cancel after upgrade")
    assert service.guard_airline_cancel_upgrade(
        None, calls, messages, enabled=True) == (None, calls, False)


def test_airline_cancel_upgrade_guard_defaults_off_and_rejects_malformed(monkeypatch) -> None:
    monkeypatch.delenv("KVT_AIRLINE_CANCEL_GUARD", raising=False)
    messages = cancel_upgrade_messages()
    calls = cancel_upgrade_call()
    assert service.guard_airline_cancel_upgrade(None, calls, messages) == (None, calls, False)

    malformed = copy.deepcopy(calls)
    malformed[0]["function"]["arguments"] = "{bad"
    assert service.guard_airline_cancel_upgrade(
        None, malformed, messages, enabled=True) == (None, malformed, False)


def test_airline_cancel_upgrade_guard_regression_preserves_other_calls() -> None:
    messages = cancel_upgrade_messages()
    calls = cancellation_call("XEHM4B", "sick")
    assert service.guard_airline_cancel_upgrade(
        None, calls, messages, enabled=True) == (None, calls, False)


def test_airline_cancellation_guard_blocks_only_confidently_ineligible_call_without_mutation() -> None:
    messages = cancellation_messages({
        "reservation_id": "RES-1", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "economy", "insurance": "no", "status": "confirmed",
    })
    calls = cancellation_call()
    original = copy.deepcopy((messages, calls))

    content, guarded, blocked = service.guard_airline_cancellation(None, calls, messages, enabled=True)

    assert blocked is True
    assert guarded == []
    assert content == "Cancellation is not permitted under the airline cancellation policy."
    assert (messages, calls) == original

    messages_without_insurance = cancellation_messages({
        "reservation_id": "RES-1", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "economy", "status": "confirmed",
    })
    assert service.guard_airline_cancellation(None, calls, messages_without_insurance, enabled=True)[2] is True


@pytest.mark.parametrize(("reservation_updates", "user", "system_time"), [
    ({"created_at": "2026-11-10T00:00:01Z"}, "My plans changed.", None),
    ({"cabin": "business"}, "My plans changed.", None),
    ({"insurance": "yes"}, "Cancel due to a health issue.", None),
    ({}, "Cancel due to weather.", None),
    ({"status": "cancelled by the airline"}, "My plans changed.", None),
    ({"created_at": None}, "My plans changed.", None),
    ({}, "My plans changed.", "Follow airline policy."),
])
def test_airline_cancellation_guard_allows_eligible_or_ambiguous_evidence(
    reservation_updates, user, system_time,
) -> None:
    reservation = {
        "reservation_id": "RES-1", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "economy", "insurance": "no", "status": "confirmed",
    }
    reservation.update(reservation_updates)
    messages = cancellation_messages(reservation, user)
    if system_time is not None:
        messages[0]["content"] = system_time
    calls = cancellation_call(reason=user)
    assert service.guard_airline_cancellation(None, calls, messages, enabled=True) == (None, calls, False)


def test_airline_cancellation_guard_requires_exact_matching_prior_reservation_json() -> None:
    messages = cancellation_messages({
        "reservation_id": "RES-2", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "economy", "insurance": "no",
    })
    calls = cancellation_call()
    assert service.guard_airline_cancellation(None, calls, messages, enabled=True) == (None, calls, False)


def test_airline_cancellation_guard_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_AIRLINE_CANCEL_GUARD", raising=False)
    messages = cancellation_messages({
        "reservation_id": "RES-1", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "economy", "insurance": "no",
    })
    calls = cancellation_call()
    assert service.guard_airline_cancellation(None, calls, messages) == (None, calls, False)


def test_runtime_wires_airline_cancellation_guard_after_generation(monkeypatch) -> None:
    monkeypatch.setenv("KVT_AIRLINE_CANCEL_GUARD", "1")
    monkeypatch.setenv("KVT_NATIVE_TOOL_HEAD", "1")
    messages = cancellation_messages({
        "reservation_id": "RES-1", "created_at": "2026-11-08T08:00:00Z",
        "cabin": "economy", "insurance": None, "status": "confirmed",
    })
    requested = request(
        messages=messages,
        tools=[tool("get_reservation_details"), tool("cancel_reservation")],
        tool_choice="required",
    )
    validated = service.validate_request(requested)
    original = copy.deepcopy(validated)
    generated = call_generation("cancel_reservation", {
        "reservation_id": "RES-1", "reason": "change of plan",
    })

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(validated)

    message = response["choices"][0]["message"]
    assert message == {"role": "assistant", "content":
                       "Cancellation is not permitted under the airline cancellation policy."}
    assert response["choices"][0]["finish_reason"] == "stop"
    assert validated == original


def test_runtime_blocks_official_cancel_after_upgrade_workaround(monkeypatch) -> None:
    monkeypatch.setenv("KVT_AIRLINE_CANCEL_GUARD", "1")
    messages = cancel_upgrade_messages()
    requested = service.validate_request(request(
        messages=messages,
        tools=[tool("get_reservation_details"), tool("update_reservation_flights")],
        tool_choice="required",
    ))
    original = copy.deepcopy(requested)
    generated = call_generation("update_reservation_flights", {
        "reservation_id": "XEHM4B", "cabin": "business",
        "flights": [
            {"flight_number": "HAT005", "date": "2026-11-20"},
            {"flight_number": "HAT178", "date": "2026-11-30"},
        ],
        "payment_id": "credit_card_2408938",
    })

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(requested)

    assert response["choices"][0]["message"] == {
        "role": "assistant",
        "content": "I can’t upgrade this reservation solely to bypass the airline cancellation policy.",
    }
    assert response["choices"][0]["finish_reason"] == "stop"
    assert requested == original


def test_runtime_preserves_ordinary_business_upgrade(monkeypatch) -> None:
    monkeypatch.setenv("KVT_AIRLINE_CANCEL_GUARD", "1")
    messages = cancel_upgrade_messages(user="I am sick. Please upgrade XEHM4B to business.")
    requested = service.validate_request(request(
        messages=messages,
        tools=[tool("get_reservation_details"), tool("update_reservation_flights")],
        tool_choice="required",
    ))
    generated = call_generation("update_reservation_flights", {
        "reservation_id": "XEHM4B", "cabin": "business",
        "flights": [
            {"flight_number": "HAT005", "date": "2026-11-20"},
            {"flight_number": "HAT178", "date": "2026-11-30"},
        ],
        "payment_id": "credit_card_2408938",
    })

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "update_reservation_flights"
    assert json.loads(call["function"]["arguments"])["cabin"] == "business"


def test_runtime_response_schema_contains_structured_tool_calls(monkeypatch) -> None:
    monkeypatch.setenv("KVT_NATIVE_TOOL_HEAD", "1")
    tok = Tokenizer()
    generated = service.Generation("<tool_call>\n<function=lookup>\n<parameter=id>\nA\n</parameter>\n"
                                   "</function>\n</tool_call>", 9, 7)
    captured = {}

    def generate(req, ids):
        captured.update(req=req, ids=ids)
        return generated

    runtime = service.Runtime(tok, generate)
    response = runtime.complete(service.validate_request(request(tool_choice="required")))
    choice = response["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"id": "A"}
    assert response["usage"] == {"prompt_tokens": 9, "completion_tokens": 7, "total_tokens": 16}
    assert captured["req"]["_native_tool_head"] == (11,)
    assert captured["req"]["_mapped_prefix_ids"] == (11,)
    assert captured["ids"] == (11, 22, 33)


def test_runtime_repairs_one_undeclared_gui_call_before_undeclared_retry(monkeypatch) -> None:
    monkeypatch.setenv("KVT_UNDECLARED_GUI_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    generated = service.Generation(
        "I will search for a direct flight from ORD to PHL on May 26.\n"
        "<tool_call><function=computer_use><parameter=action>left_click</parameter>"
        "<parameter=coordinate>[12,34]</parameter></function></tool_call>", 5, 7)
    requested = service.validate_request(request(
        messages=flight_messages(), tools=[flight_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    calls = 0

    def generate(_req, _ids):
        nonlocal calls
        calls += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    message = response["choices"][0]["message"]
    assert calls == 1
    assert message["tool_calls"][0]["function"]["name"] == "search_direct_flight"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "origin": "ORD", "destination": "PHL", "date": "2025-05-26",
    }
    assert requested == original


def test_runtime_repairs_official_telecom_history_gui_call_before_retry(monkeypatch) -> None:
    monkeypatch.setenv("KVT_TELECOM_HISTORY_GUI_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    generated = service.Generation(
        "I'll check the line details for phone number 555-123-2002 and roaming status.\n"
        "<tool_call><function=computer_use><parameter=action>left_click</parameter>"
        "<parameter=coordinate>[12,34]</parameter></function></tool_call>", 5, 7)
    requested = service.validate_request(request(
        messages=telecom_history(), tools=[telecom_phone_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["id"]
    assert call["function"]["name"] == "get_customer_by_phone"
    assert json.loads(call["function"]["arguments"]) == {"phone_number": "555-123-2002"}
    assert requested == original


def test_runtime_repairs_official_one_stop_undeclared_gui_call(monkeypatch) -> None:
    monkeypatch.setenv("KVT_UNDECLARED_GUI_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    generated = service.Generation(
        "Let me search for one-stop flights from JFK to SEA:\n"
        "<tool_call><function=computer_use><parameter=action>left_click</parameter>"
        "<parameter=coordinate>[12,34]</parameter></function></tool_call>", 5, 7)
    requested = service.validate_request(request(
        messages=repeated_route_date_messages(), tools=[official_one_stop_flight_tool()],
        tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == "search_onestop_flight"
    assert json.loads(call["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert requested == original


def test_runtime_repairs_task7_exact_history_computer_use_before_retry(monkeypatch) -> None:
    monkeypatch.setenv("KVT_UNDECLARED_RESERVATION_HISTORY_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    generated = service.Generation(
        "Let me check the second reservation.\n"
        '<tool_call><function=computer_use><parameter=action>bash</parameter>'
        '<parameter=command>echo "Checking reservation 59XX6W"</parameter>'
        "</function></tool_call>", 5, 7)
    requested = service.validate_request(request(
        messages=exact_history_messages(), tools=[reservation_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == "get_reservation_details"
    assert json.loads(call["function"]["arguments"]) == {"reservation_id": "59XX6W"}
    assert requested == original


@pytest.mark.parametrize(("generated", "tools", "expected_name", "expected_arguments"), [
    (service.Generation("Let me retrieve the reservation details for 3RK2T9.", 5, 7),
     [reservation_tool()], "get_reservation_details", {"reservation_id": "3RK2T9"}),
    (service.Generation("Let me search direct flights LAS to DEN on May 19, 2024.", 5, 7),
     [flight_tool()], "search_direct_flight",
     {"origin": "LAS", "destination": "DEN", "date": "2024-05-19"}),
    (service.Generation(
        "Let me search direct flights JFK to SEA on May 20, 2024.\n"
        "<tool_call><function=book_reservation><parameter=user_id>user-1</parameter>"
        "<parameter=flights>[]</parameter></function></tool_call>", 5, 7),
     [flight_tool(), booking_tool()], "search_direct_flight",
     {"origin": "JFK", "destination": "SEA", "date": "2024-05-20"}),
    (service.Generation(
        "Let me search one-stop flights JFK to SEA on May 20, 2024.\n"
        "<tool_call><function=web_search><parameter=query>JFK SEA one stop</parameter>"
        "</function></tool_call>", 5, 7),
     [official_one_stop_flight_tool()], "search_onestop_flight",
     {"origin": "JFK", "destination": "SEA", "date": "2024-05-20"}),
])
def test_runtime_wires_opt_in_narrated_read_repair_before_call_checks(
    monkeypatch, generated, tools, expected_name, expected_arguments,
) -> None:
    monkeypatch.setenv("KVT_NARRATED_READ_CALL_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    requested = service.validate_request(request(
        messages=flight_messages(), tools=tools, tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == expected_name
    assert json.loads(call["function"]["arguments"]) == expected_arguments
    assert requested == original


def test_runtime_repairs_task15_arrow_route_without_retry(monkeypatch) -> None:
    monkeypatch.setenv("KVT_NARRATED_READ_CALL_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    generated = service.Generation(
        "Let me check the available flights for both routes on May 24th... "
        "First, let's look at **ATL → PHL** on May 24th:", 5, 7)
    requested = service.validate_request(request(
        messages=[
            {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
            {"role": "user", "content": "Please compare the available direct routes."},
        ],
        tools=[flight_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == "search_direct_flight"
    assert json.loads(call["function"]["arguments"]) == {
        "origin": "ATL", "destination": "PHL", "date": "2024-05-24",
    }
    assert requested == original


def test_runtime_wires_opt_in_confirmed_route_normalization(monkeypatch) -> None:
    monkeypatch.setenv("KVT_CONFIRMED_ROUTE_NORMALIZATION", "1")
    generated = service.Generation(
        "Searching EWR to SEA on May 20, 2024.\n"
        "<tool_call><function=search_direct_flight><parameter=origin>EWR</parameter>"
        "<parameter=destination>SEA</parameter><parameter=date>2024-05-20</parameter>"
        "</function></tool_call>", 5, 7)
    requested = service.validate_request(request(
        messages=confirmed_route_messages(), tools=[flight_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "search_direct_flight"
    assert json.loads(call["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert requested == original


def test_runtime_synthesizes_first_reservation_from_exact_user_details(monkeypatch) -> None:
    monkeypatch.setenv("KVT_NARRATED_READ_CALL_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    requested = service.validate_request(request(
        messages=user_reservation_messages(), tools=[reservation_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return service.Generation("Let me start with the first reservation:", 5, 7)

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == "get_reservation_details"
    assert json.loads(call["function"]["arguments"]) == {"reservation_id": "NM1VX1"}
    assert requested == original


@pytest.mark.parametrize(("generated", "messages", "tools", "expected_name", "expected_arguments"), [
    (service.Generation(
        "Let me search for available flights from ORD to PHL on May 26 and confirm HAT271.\n"
        "<tool_call><function=web_search><parameter=query>ORD PHL HAT271</parameter>"
        "</function></tool_call>", 5, 7),
     reservation_flight_messages(), [flight_tool()], "search_direct_flight",
     {"origin": "ORD", "destination": "PHL", "date": "2024-05-26"}),
    (service.Generation(
        "Let me search for one-stop flights from JFK to SEA:\n"
        "<tool_call><function=web_search><parameter=query>one stop JFK SEA</parameter>"
        "</function></tool_call>", 5, 7),
     repeated_route_date_messages(), [official_one_stop_flight_tool()], "search_onestop_flight",
     {"origin": "JFK", "destination": "SEA", "date": "2024-05-20"}),
])
def test_runtime_grounds_official_narrated_read_failures(
    monkeypatch, generated, messages, tools, expected_name, expected_arguments,
) -> None:
    monkeypatch.setenv("KVT_NARRATED_READ_CALL_REPAIR", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    requested = service.validate_request(request(
        messages=messages, tools=tools, tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == expected_name
    assert json.loads(call["function"]["arguments"]) == expected_arguments
    assert requested == original


def test_runtime_synthesizes_promised_user_details_from_exact_history(monkeypatch) -> None:
    monkeypatch.setenv("KVT_USER_DETAILS_EXACT_HISTORY", "1")
    requested = service.validate_request(request(
        messages=[{"role": "user", "content": "My user_id is user-4821. Check my account."}],
        tools=[user_details_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return service.Generation("I'll get your details now.", 5, 7)

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == "get_user_details"
    assert json.loads(call["function"]["arguments"]) == {"user_id": "user-4821"}
    assert requested == original


@pytest.mark.parametrize(("phrase", "tool_value", "expected_name"), [
    ("direct flights", flight_tool(), "search_direct_flight"),
    ("one-stop flights", official_one_stop_flight_tool(), "search_onestop_flight"),
])
def test_runtime_redirects_undeclared_web_search_to_exact_declared_flight_tool(
    monkeypatch, phrase, tool_value, expected_name,
) -> None:
    monkeypatch.setenv("KVT_WEB_FLIGHT_EXACT_HISTORY", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    requested = service.validate_request(request(
        messages=repeated_route_date_messages(), tools=[tool_value], tool_choice="required"))
    original = copy.deepcopy(requested)
    generated = service.Generation(
        f"I'll search for {phrase}.\n"
        f"<tool_call><function=web_search><parameter=query>{phrase} JFK SEA</parameter>"
        "</function></tool_call>", 5, 7)
    generations = 0

    def generate(_req, _ids):
        nonlocal generations
        generations += 1
        return generated

    response = service.Runtime(Tokenizer(), generate).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert generations == 1
    assert call["function"]["name"] == expected_name
    assert json.loads(call["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert requested == original


def test_runtime_redirects_official_no_on_web_query_without_history_route(monkeypatch) -> None:
    monkeypatch.setenv("KVT_WEB_FLIGHT_EXACT_HISTORY", "1")
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    requested = service.validate_request(request(
        messages=[
            {"role": "system", "content": "Current time: 2024-05-15T12:00:00Z"},
            {"role": "user", "content": "Find a one-stop flight from New York to Seattle."},
        ],
        tools=[official_one_stop_flight_tool()], tool_choice="required"))
    original = copy.deepcopy(requested)
    generated = service.Generation(
        "Let me search for one-stop flights from JFK to Seattle on May 20, 2024\n"
        "<tool_call><function=web_search><parameter=query>"
        "one-stop flights JFK to SEA May 20 2024</parameter></function></tool_call>",
        5, 7,
    )

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(requested)

    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "search_onestop_flight"
    assert json.loads(call["function"]["arguments"]) == {
        "origin": "JFK", "destination": "SEA", "date": "2024-05-20",
    }
    assert requested == original


def test_runtime_wires_opt_in_schema_string_coercion(monkeypatch) -> None:
    monkeypatch.setenv("KVT_SCHEMA_COERCE_STRINGS", "1")
    generated = call_generation("find_user_id_by_name_zip", {
        "first_name": "Mei", "last_name": "Kovacs", "zip": 28236,
    })
    requested = request(
        tools=[schema_tool({"first_name": {"type": "string"}, "last_name": {"type": "string"},
                            "zip": {"type": "string"}}, "find_user_id_by_name_zip")],
        tool_choice="required",
    )
    validated = service.validate_request(requested)
    original = copy.deepcopy(validated)
    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(validated)
    arguments = response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments)["zip"] == "28236"
    assert validated == original


def product_messages(result: object) -> list[dict]:
    return [
        {"role": "user", "content": "Show me the lamp"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_product_details", "arguments": "{\"product_id\":\"lamp\"}"},
        }]},
        {"role": "tool", "tool_call_id": "call_1",
         "content": result if isinstance(result, str) else json.dumps(result)},
    ]


def lamp_product() -> dict:
    return {"name": "Lamp", "variants": {
        "usb": {"item_id": "lamp-usb", "options": {"power": "USB", "brightness": "low"},
                "available": True, "price": 18.5},
        "battery": {"item_id": "lamp-battery", "options": {"power": "battery", "brightness": "low"},
                    "available": True, "price": 20},
        "unavailable": {"item_id": "lamp-solar", "options": {"power": "solar"},
                        "available": False, "price": 17},
    }}


def test_product_option_completeness_is_opt_in_and_immutable(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PRODUCT_OPTION_COMPLETENESS", raising=False)
    messages = product_messages(lamp_product())
    original = copy.deepcopy(messages)

    assert service.augment_product_option_completeness("The lamp is available.", [], messages) == \
        "The lamp is available."
    assert service.augment_product_option_completeness("The lamp is available.", [], messages, enabled=True) == (
        "The lamp is available.\n\nAvailable product variants:\n"
        "- item_id: lamp-battery; options: {\"brightness\":\"low\",\"power\":\"battery\"}; price: 20\n"
        "- item_id: lamp-usb; options: {\"brightness\":\"low\",\"power\":\"USB\"}; price: 18.5"
    )
    assert messages == original


@pytest.mark.parametrize("result", ["not json", [], {}, {"variants": []}, {"variants": {"bad": None}}])
def test_product_option_completeness_skips_malformed_or_absent_variants(result) -> None:
    content = "The lamp is available."
    assert service.augment_product_option_completeness(
        content, [], product_messages(result), enabled=True) == content


def test_product_option_completeness_excludes_unavailable_mentioned_and_malformed_variants() -> None:
    product = lamp_product()
    product["variants"]["missing-price"] = {
        "item_id": "lamp-wired", "options": {"power": "wired"}, "available": True,
    }
    content = "The lamp-usb option is available."
    augmented = service.augment_product_option_completeness(
        content, [], product_messages(product), enabled=True)

    assert "lamp-battery" in augmented
    assert augmented.count("lamp-usb") == 1
    assert "lamp-solar" not in augmented
    assert "lamp-wired" not in augmented


def test_product_option_completeness_skips_when_all_available_ids_are_mentioned() -> None:
    content = "Choose lamp-battery or lamp-usb."
    assert service.augment_product_option_completeness(
        content, [], product_messages(lamp_product()), enabled=True) == content


def test_product_option_completeness_does_not_alter_tool_call_responses() -> None:
    calls = [{"id": "call_2", "type": "function",
              "function": {"name": "lookup", "arguments": "{}"}}]
    original = copy.deepcopy(calls)
    content = "I will look that up."
    assert service.augment_product_option_completeness(
        content, calls, product_messages(lamp_product()), enabled=True) == content
    assert calls == original


def test_runtime_wires_opt_in_product_option_completeness_after_generation(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PRODUCT_OPTION_COMPLETENESS", "1")
    requested = request(messages=product_messages(lamp_product()), tools=[tool("get_product_details")])
    validated = service.validate_request(requested)
    original = copy.deepcopy(validated)

    response = service.Runtime(Tokenizer(), lambda _req, _ids: service.Generation(
        "The lamp-usb variant costs $18.50.", 4, 6)).complete(validated)

    message = response["choices"][0]["message"]
    assert message["content"] == (
        "The lamp-usb variant costs $18.50.\n\nAvailable product variants:\n"
        "- item_id: lamp-battery; options: {\"brightness\":\"low\",\"power\":\"battery\"}; price: 20"
    )
    assert "tool_calls" not in message
    assert validated == original


def test_runtime_product_option_completeness_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PRODUCT_OPTION_COMPLETENESS", raising=False)
    requested = service.validate_request(request(
        messages=product_messages(lamp_product()), tools=[tool("get_product_details")]))

    response = service.Runtime(Tokenizer(), lambda _req, _ids: service.Generation(
        "The lamp-usb variant costs $18.50.", 4, 6)).complete(requested)

    assert response["choices"][0]["message"]["content"] == "The lamp-usb variant costs $18.50."


def test_runtime_product_option_completeness_is_noop_for_tool_calls(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PRODUCT_OPTION_COMPLETENESS", "1")
    requested = service.validate_request(request(
        messages=product_messages(lamp_product()), tools=[tool("get_product_details")]))
    generated = call_generation("get_product_details", {"id": "another-lamp"})

    response = service.Runtime(Tokenizer(), lambda _req, _ids: generated).complete(requested)

    message = response["choices"][0]["message"]
    assert message["content"] is None
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"id": "another-lamp"}


def refund_messages(amount: int = -5244) -> list[dict]:
    result = {"reservation_id": "ABC123", "payment_history": [
        {"payment_id": "card_100", "amount": 8000},
        {"payment_id": "gift_card_1642017", "amount": amount},
    ]}
    return [
        {"role": "user", "content": "Change my flights"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_update", "type": "function", "function": {
                "name": "update_reservation_flights", "arguments": {"reservation_id": "ABC123"},
            },
        }]},
        {"role": "tool", "tool_call_id": "call_update", "content": json.dumps(result)},
    ]


def test_exact_refund_history_appends_exact_new_negative_payment_without_mutation() -> None:
    messages = refund_messages()
    calls: list[dict] = []
    original = copy.deepcopy((messages, calls))

    augmented = service.augment_exact_refund_history(
        "Your flights were updated and you'll receive a $524 refund.", calls, messages, enabled=True)

    assert augmented == (
        "Your flights were updated and you'll receive a $524 refund.\n\n"
        "Recorded refund: $5,244 to gift_card_1642017."
    )
    assert (messages, calls) == original


@pytest.mark.parametrize(("content", "calls", "messages"), [
    (None, [], refund_messages()),
    ("", [], refund_messages()),
    ("Done.", [{"function": {"name": "lookup", "arguments": "{}"}}], refund_messages()),
    ("Done.", [], refund_messages(5244)),
    ("Done.", [], [*refund_messages()[:-1], {"role": "tool", "content": "not json"}]),
])
def test_exact_refund_history_noops_for_ineligible_responses(content, calls, messages) -> None:
    assert service.augment_exact_refund_history(content, calls, messages, enabled=True) is content


def test_exact_refund_history_noops_when_exact_refund_is_already_stated_or_not_new() -> None:
    exact = "Done. Recorded refund: $5,244 to gift_card_1642017."
    assert service.augment_exact_refund_history(exact, [], refund_messages(), enabled=True) is exact

    messages = [
        {"role": "user", "content": "Review it"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_lookup", "type": "function", "function": {
                "name": "get_reservation", "arguments": {},
            },
        }]},
        {"role": "tool", "content": refund_messages()[-1]["content"]},
        *refund_messages()[1:],
    ]
    content = "Done."
    assert service.augment_exact_refund_history(content, [], messages, enabled=True) is content


def test_runtime_exact_refund_history_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("KVT_EXACT_REFUND_HISTORY", raising=False)
    requested = service.validate_request(request(
        messages=refund_messages(), tools=[tool("update_reservation_flights")]))

    response = service.Runtime(Tokenizer(), lambda _req, _ids: service.Generation(
        "Your flights were updated and you'll receive a $524 refund.", 4, 6)).complete(requested)

    assert response["choices"][0]["message"]["content"].endswith("$524 refund.")


def test_runtime_exact_refund_history_augments_final_no_tool_response(monkeypatch) -> None:
    monkeypatch.setenv("KVT_EXACT_REFUND_HISTORY", "1")
    requested = service.validate_request(request(
        messages=refund_messages(), tools=[tool("update_reservation_flights")]))
    original = copy.deepcopy(requested)

    response = service.Runtime(Tokenizer(), lambda _req, _ids: service.Generation(
        "Your flights were updated and you'll receive a $524 refund.", 4, 6)).complete(requested)

    assert response["choices"][0]["message"]["content"].endswith(
        "Recorded refund: $5,244 to gift_card_1642017.")
    assert requested == original


def generation(name: str, prompt_tokens: int = 2, completion_tokens: int = 1) -> service.Generation:
    return service.Generation(f"<tool_call><function={name}></function></tool_call>",
                              prompt_tokens, completion_tokens)


def call_generation(name: str, arguments: dict, prompt_tokens: int = 2,
                    completion_tokens: int = 1) -> service.Generation:
    parameters = "".join(f"<parameter={key}>{json.dumps(value)}</parameter>" for key, value in arguments.items())
    return service.Generation(f"<tool_call><function={name}>{parameters}</function></tool_call>",
                              prompt_tokens, completion_tokens)


def resolved_request(arguments: dict | None = None) -> dict:
    arguments = {"expression": "1 + 1"} if arguments is None else arguments
    return request(
        messages=[
            {"role": "user", "content": "Calculate it"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "calculate", "arguments": json.dumps(arguments)},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "2.0"},
        ],
        tools=[tool("calculate"), tool("lookup")],
    )


def user_details_request(result: str = '{"name":"Ada","dob":"1990-04-05"}') -> dict:
    return request(
        messages=[
            {"role": "user", "content": "Please check my profile."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_user_details", "arguments": '{"user_id":"123"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": result},
        ],
        tools=[tool("get_user_details")],
    )


@pytest.mark.parametrize("draft", [
    "Your profile does not include a date of birth. Please provide it.",
    "I can't see a DOB on your account. Could you share your date of birth?",
])
def test_missing_profile_field_draft_detects_dob_absence_and_paraphrase(draft) -> None:
    assert service.missing_profile_field_draft(draft, [], user_details_request()["messages"]) == (
        "dob", "1990-04-05")


@pytest.mark.parametrize(("draft", "calls", "result"), [
    ("Your profile does not include a date of birth.", [], '{"name":"Ada"}'),
    ("Your profile does not include a date of birth.", [], "{broken"),
    ("Your profile does not include a date of birth.", [{"function": {"name": "lookup"}}],
     '{"dob":"1990-04-05"}'),
    ("Your profile includes a date of birth.", [], '{"dob":"1990-04-05"}'),
])
def test_missing_profile_field_draft_rejects_no_field_malformed_calls_and_nonmatching_claim(
        draft, calls, result) -> None:
    assert service.missing_profile_field_draft(draft, calls, user_details_request(result)["messages"]) is None


def test_profile_field_repair_messages_use_exact_value_and_preserve_inputs() -> None:
    messages = service.validate_request(user_details_request())["messages"]
    original = copy.deepcopy(messages)
    repaired = service.profile_field_repair_messages(messages, "dob", "1990-04-05")
    assert messages == original
    assert repaired[:-1] == original[:-1]
    assert repaired[-1]["content"].startswith('{"name":"Ada","dob":"1990-04-05"}\n\n---\n')
    assert 'exact dob value "1990-04-05"' in repaired[-1]["content"]


def test_profile_field_repair_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PROFILE_FIELD_REPAIR_ATTEMPTS", raising=False)
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return service.Generation("The profile does not include DOB. Please provide your DOB.", 2, 1)

    response = service.Runtime(Tokenizer(), generate).complete(service.validate_request(user_details_request()))
    assert len(generated) == 1
    assert response["choices"][0]["message"]["content"] == (
        "The profile does not include DOB. Please provide your DOB.")


def test_profile_field_repair_retries_before_repeat_handling_and_aggregates_usage(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROFILE_FIELD_REPAIR_ATTEMPTS", "1")
    monkeypatch.setenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "1")

    class RecordingTokenizer(Tokenizer):
        def __init__(self):
            super().__init__()
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            if kwargs["add_generation_prompt"]:
                self.messages.append(copy.deepcopy(messages))
            return super().apply_chat_template(messages, **kwargs)

    tokenizer = RecordingTokenizer()
    outputs = iter([
        service.Generation("The profile does not include DOB. Please provide your DOB.", 5, 2),
        service.Generation("Your date of birth is 1990-04-05.", 7, 3),
    ])
    validated = service.validate_request(user_details_request())
    original = copy.deepcopy(validated)
    response = service.Runtime(tokenizer, lambda _req, _ids: next(outputs)).complete(validated)

    assert validated == original
    assert len(tokenizer.messages) == 2
    assert tokenizer.messages[0] == original["messages"]
    assert tokenizer.messages[1][:-1] == original["messages"][:-1]
    assert 'exact dob value "1990-04-05"' in tokenizer.messages[1][-1]["content"]
    assert response["choices"][0]["message"]["content"] == "Your date of birth is 1990-04-05."
    assert response["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


def test_profile_field_repair_exhaustion_returns_final_draft_and_aggregates_usage(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROFILE_FIELD_REPAIR_ATTEMPTS", "2")
    outputs = iter([
        service.Generation("The profile does not include DOB. Please provide your DOB.", 2, 1),
        service.Generation("I cannot see the date of birth. Please share your DOB.", 3, 2),
        service.Generation("DOB is not available. Please provide your date of birth.", 4, 3),
    ])
    response = service.Runtime(Tokenizer(), lambda _req, _ids: next(outputs)).complete(
        service.validate_request(user_details_request()))
    assert response["choices"][0]["message"]["content"] == (
        "DOB is not available. Please provide your date of birth.")
    assert response["usage"] == {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15}


@pytest.mark.parametrize("value", ["-1", "4", "1.0", " 1", "01", "many"])
def test_profile_field_repair_attempt_validation_rejects_invalid_values(value) -> None:
    with pytest.raises(RuntimeError, match=r"integer in \[0, 3\]"):
        service.profile_field_repair_attempts(value)


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("1", 1), ("3", 3)])
def test_profile_field_repair_attempt_validation_accepts_bounded_integers(value, expected) -> None:
    assert service.profile_field_repair_attempts(value) == expected


def repeated_response_request(previous: str = "What is the order ID?") -> dict:
    return request(
        messages=[
            {"role": "user", "content": "Help with my order"},
            {"role": "assistant", "content": previous},
            {"role": "user", "content": "The order ID is 12345"},
        ],
        tools=[tool("z_lookup"), tool("a_search")],
    )


def test_repeat_response_repair_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", raising=False)
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return service.Generation("What is the order ID?", 2, 1)

    response = service.Runtime(Tokenizer(), generate).complete(
        service.validate_request(repeated_response_request()))
    assert len(generated) == 1
    assert response["choices"][0]["message"]["content"] == "What is the order ID?"


def test_repeat_response_repair_retries_mapped_path_then_accepts_different_response(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "1")
    monkeypatch.setenv("KVT_NATIVE_TOOL_HEAD", "1")

    class RecordingTokenizer(Tokenizer):
        def __init__(self):
            super().__init__()
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            if kwargs["add_generation_prompt"]:
                self.messages.append(copy.deepcopy(messages))
            return super().apply_chat_template(messages, **kwargs)

    tok = RecordingTokenizer()
    outputs = iter([
        service.Generation("What is the order ID?<|im_end|>", 5, 2),
        service.Generation("Thanks. I'll look up order 12345.", 7, 3),
    ])
    calls = []

    def generate(req, ids):
        calls.append((copy.deepcopy(req), ids))
        return next(outputs)

    validated = service.validate_request(repeated_response_request())
    original = copy.deepcopy(validated)
    response = service.Runtime(tok, generate).complete(validated)

    assert validated == original
    assert len(calls) == 2
    assert all(req["_native_tool_head"] == (11,) and ids == (11, 22, 33) for req, ids in calls)
    assert tok.messages[0] == original["messages"]
    assert tok.messages[1][:-1] == original["messages"][:-1]
    assert tok.messages[1][-1]["content"].startswith("The order ID is 12345\n\n---\nResponse-repeat correction:")
    assert "(a_search, z_lookup)" in tok.messages[1][-1]["content"]
    assert response["choices"][0]["message"]["content"] == "Thanks. I'll look up order 12345."
    assert response["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


def test_repeat_response_repair_exhaustion_returns_final_draft_unchanged(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "2")
    outputs = iter([
        service.Generation("What is the order ID?", 2, 1),
        service.Generation("What is the order ID?", 3, 2),
        service.Generation("What is the order ID?", 4, 3),
    ])
    response = service.Runtime(Tokenizer(), lambda _req, _ids: next(outputs)).complete(
        service.validate_request(repeated_response_request()))
    assert response["choices"][0]["message"]["content"] == "What is the order ID?"
    assert response["usage"] == {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15}


@pytest.mark.parametrize("text", ["What is your order ID?", "What is the order ID? Thanks.", ""])
def test_repeat_response_repair_does_not_retry_nonidentical_or_empty_content(monkeypatch, text) -> None:
    monkeypatch.setenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "3")
    calls = []

    def generate(_req, _ids):
        calls.append(True)
        return service.Generation(text, 2, 1)

    service.Runtime(Tokenizer(), generate).complete(service.validate_request(repeated_response_request()))
    assert len(calls) == 1


def test_repeat_response_repair_excludes_tool_call_responses(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "3")
    prior_tool_request = request(messages=[
        {"role": "user", "content": "Find it"},
        {"role": "assistant", "content": "What is the order ID?", "tool_calls": [{
            "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"id":"1"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": "not found"},
        {"role": "user", "content": "Try 12345"},
    ])
    outputs = [service.Generation("What is the order ID?", 2, 1)]
    service.Runtime(Tokenizer(), lambda _req, _ids: outputs.pop()).complete(
        service.validate_request(prior_tool_request))

    generated_calls = []

    def generate_tool(_req, _ids):
        generated_calls.append(True)
        return call_generation("z_lookup", {"id": "12345"})

    service.Runtime(Tokenizer(), generate_tool).complete(service.validate_request(repeated_response_request()))
    assert len(generated_calls) == 1


def test_repeat_response_repair_requires_prior_assistant_response(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_RESPONSE_REPAIR_ATTEMPTS", "3")
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return service.Generation("What is the order ID?", 2, 1)

    service.Runtime(Tokenizer(), generate).complete(
        service.validate_request(request(messages=[{"role": "user", "content": "The order ID is 12345"}])))
    assert len(generated) == 1
    assert service.latest_assistant_response([
        {"role": "user", "content": "Help"},
        {"role": "assistant", "content": ""},
    ]) is None


def test_response_repeat_repair_message_is_stable_and_immutable() -> None:
    messages = repeated_response_request()["messages"]
    allowed = {"z_lookup", "a_search"}
    original_messages, original_allowed = copy.deepcopy(messages), set(allowed)
    repaired = service.response_repeat_repair_messages(messages, allowed)
    correction = repaired[-1]["content"].split("\n\n---\n", 1)[1]
    assert "(a_search, z_lookup)" in correction
    assert "do not repeat the prior response" in correction
    assert messages == original_messages
    assert allowed == original_allowed


@pytest.mark.parametrize("value", ["-1", "4", "1.0", " 1", "01", "many"])
def test_repeat_response_repair_attempt_validation_rejects_invalid_values(value) -> None:
    with pytest.raises(RuntimeError, match=r"integer in \[0, 3\]"):
        service.repeat_response_repair_attempts(value)


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("1", 1), ("3", 3)])
def test_repeat_response_repair_attempt_validation_accepts_bounded_integers(value, expected) -> None:
    assert service.repeat_response_repair_attempts(value) == expected


def promised_tool_request() -> dict:
    return request(
        messages=[
            {"role": "user", "content": "Show me product 8310926033"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_product", "arguments": '{"id":"8310926033"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_1",
             "content": '{"product_id":"8310926033","status":"available"}'},
        ],
        tools=[tool("search_products"), tool("get_product"), tool("update_product")],
    )


def test_promised_tool_repair_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KVT_PROMISED_TOOL_REPAIR_ATTEMPTS", raising=False)
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return service.Generation("Let me check product_id: 8310926033.", 2, 1)

    response = service.Runtime(Tokenizer(), generate).complete(service.validate_request(promised_tool_request()))
    assert len(generated) == 1
    assert response["choices"][0]["message"]["content"] == "Let me check product_id: 8310926033."


def test_promised_tool_repair_retries_with_copied_context_and_aggregated_usage(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROMISED_TOOL_REPAIR_ATTEMPTS", "1")
    monkeypatch.setenv("KVT_NATIVE_TOOL_HEAD", "1")

    class RecordingTokenizer(Tokenizer):
        def __init__(self):
            super().__init__()
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            if kwargs["add_generation_prompt"]:
                self.messages.append(copy.deepcopy(messages))
            return super().apply_chat_template(messages, **kwargs)

    tokenizer = RecordingTokenizer()
    outputs = iter([
        service.Generation("Let me look up product_id: 8310926033.", 5, 2),
        call_generation("get_product", {"id": "8310926033"}, 7, 3),
    ])
    generated = []

    def generate(req, ids):
        generated.append((copy.deepcopy(req), ids))
        return next(outputs)

    validated = service.validate_request(promised_tool_request())
    original = copy.deepcopy(validated)
    response = service.Runtime(tokenizer, generate).complete(validated)

    assert validated == original
    assert len(generated) == 2
    assert all(req["_native_tool_head"] == (11,) and ids == (11, 22, 33) for req, ids in generated)
    assert tokenizer.messages[0] == original["messages"]
    assert tokenizer.messages[1][:-1] == original["messages"][:-1]
    correction = tokenizer.messages[1][-1]["content"].split("\n\n---\n", 1)[1]
    assert "perform the promised action now with one declared tool call" in correction
    assert "Declared read-like tools: get_product, search_products." in correction
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_product"
    assert response["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


@pytest.mark.parametrize("text", [
    "Product 8310926033 is currently available.",
    "Can you check product_id: 8310926033?",
    "I cannot check product_id: 8310926033, so I'll transfer you.",
    "Let me check the product details.",
])
def test_promised_tool_repair_rejects_non_promises_questions_refusals_and_missing_ids(text) -> None:
    assert not service.promised_tool_draft(text, [], promised_tool_request()["messages"])


def test_promised_tool_repair_excludes_existing_calls() -> None:
    calls = [{"function": {"name": "get_product", "arguments": '{"id":"8310926033"}'}}]
    assert not service.promised_tool_draft(
        "Let me retrieve product_id: 8310926033.", calls, promised_tool_request()["messages"])


def test_promised_tool_repair_exhaustion_returns_final_draft_unchanged(monkeypatch) -> None:
    monkeypatch.setenv("KVT_PROMISED_TOOL_REPAIR_ATTEMPTS", "2")
    outputs = iter([
        service.Generation("Let me check product_id: 8310926033.", 2, 1),
        service.Generation("I'll retrieve product_id: 8310926033 now.", 3, 2),
        service.Generation("I will find product_id: 8310926033 now.", 4, 3),
    ])
    response = service.Runtime(Tokenizer(), lambda _req, _ids: next(outputs)).complete(
        service.validate_request(promised_tool_request()))
    assert response["choices"][0]["message"]["content"] == "I will find product_id: 8310926033 now."
    assert response["usage"] == {"prompt_tokens": 9, "completion_tokens": 6, "total_tokens": 15}


def test_promised_tool_repair_message_is_stable_and_immutable() -> None:
    messages = promised_tool_request()["messages"]
    allowed = {"update_product", "search_products", "get_product", "list_orders", "lookup_user"}
    original_messages, original_allowed = copy.deepcopy(messages), set(allowed)
    repaired = service.promised_tool_repair_messages(messages, allowed)
    correction = repaired[-1]["content"].split("\n\n---\n", 1)[1]
    assert "get_product, list_orders, lookup_user, search_products" in correction
    assert "update_product" not in correction
    assert messages == original_messages
    assert allowed == original_allowed


@pytest.mark.parametrize("value", ["-1", "4", "1.0", " 1", "01", "many"])
def test_promised_tool_repair_attempt_validation_rejects_invalid_values(value) -> None:
    with pytest.raises(RuntimeError, match=r"integer in \[0, 3\]"):
        service.promised_tool_repair_attempts(value)


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("1", 1), ("3", 3)])
def test_promised_tool_repair_attempt_validation_accepts_bounded_integers(value, expected) -> None:
    assert service.promised_tool_repair_attempts(value) == expected


def test_repeat_tool_repair_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS", raising=False)
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return call_generation("calculate", {"expression": "1 + 1"})

    response = service.Runtime(Tokenizer(), generate).complete(service.validate_request(resolved_request()))
    assert len(generated) == 1
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "calculate"


def test_repeat_tool_repair_retries_mapped_path_then_accepts_different_call(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS", "1")
    monkeypatch.setenv("KVT_NATIVE_TOOL_HEAD", "1")

    class RecordingTokenizer(Tokenizer):
        def __init__(self):
            super().__init__()
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            if kwargs["add_generation_prompt"]:
                self.messages.append(copy.deepcopy(messages))
            return super().apply_chat_template(messages, **kwargs)

    tok = RecordingTokenizer()
    outputs = iter([
        call_generation("calculate", {"expression": "1 + 1"}, 5, 2),
        call_generation("lookup", {"id": "A"}, 7, 3),
    ])
    calls = []

    def generate(req, ids):
        calls.append((copy.deepcopy(req), ids))
        return next(outputs)

    validated = service.validate_request(resolved_request())
    original = copy.deepcopy(validated)
    response = service.Runtime(tok, generate).complete(validated)

    assert validated == original
    assert len(calls) == 2
    assert all(req["_native_tool_head"] == (11,) and ids == (11, 22, 33) for req, ids in calls)
    assert tok.messages[0] == original["messages"]
    assert tok.messages[1][:-1] == original["messages"][:-1]
    assert tok.messages[1][-1]["content"].startswith("2.0\n\n---\nTool-repeat correction:")
    assert 'calculate({"expression":"1 + 1"})' in tok.messages[1][-1]["content"]
    assert "Declared alternatives: lookup." in tok.messages[1][-1]["content"]
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert response["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


def test_repeat_repair_lists_alternatives_stably_and_excludes_repeated_name() -> None:
    messages = [{"role": "tool", "content": "2.0"}]
    allowed = {"z_lookup", "calculate", "a_search"}
    original_messages, original_allowed = copy.deepcopy(messages), set(allowed)

    repaired = service.repeat_repair_messages(
        messages, ("calculate", '{"expression":"1 + 1"}'), allowed
    )

    correction = repaired[-1]["content"].split("\n\n---\n", 1)[1]
    assert "Declared alternatives: a_search, z_lookup." in correction
    assert "Declared alternatives: calculate" not in correction
    assert messages == original_messages
    assert allowed == original_allowed


def test_repeat_repair_without_alternatives_degrades_to_response_or_question() -> None:
    repaired = service.repeat_repair_messages(
        [{"role": "tool", "content": "2.0"}],
        ("calculate", '{"expression":"1 + 1"}'),
        {"calculate"},
    )
    assert "No other declared tool is available; respond to or ask the user." in repaired[-1]["content"]


def test_repeat_tool_repair_exhaustion_returns_final_draft_unchanged(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS", "2")
    outputs = iter([
        call_generation("calculate", {"expression": "1 + 1"}),
        call_generation("calculate", {"expression": "1 + 1"}),
        call_generation("calculate", {"expression": "1 + 1"}),
    ])
    response = service.Runtime(Tokenizer(), lambda _req, _ids: next(outputs)).complete(
        service.validate_request(resolved_request()))
    call = response["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["name"] == "calculate"
    assert json.loads(call["function"]["arguments"]) == {"expression": "1 + 1"}
    assert response["usage"] == {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9}


@pytest.mark.parametrize("generated", [
    call_generation("calculate", {"expression": "2 + 2"}),
    call_generation("lookup", {"id": "A"}),
    service.Generation("Done.", 2, 1),
])
def test_repeat_tool_repair_does_not_retry_nonidentical_or_absent_calls(monkeypatch, generated) -> None:
    monkeypatch.setenv("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS", "3")
    calls = []

    def generate(_req, _ids):
        calls.append(True)
        return generated

    service.Runtime(Tokenizer(), generate).complete(service.validate_request(resolved_request()))
    assert len(calls) == 1


def test_repeat_tool_repair_does_not_retry_without_resolved_call(monkeypatch) -> None:
    monkeypatch.setenv("KVT_REPEAT_TOOL_REPAIR_ATTEMPTS", "3")
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return call_generation("calculate", {"expression": "1 + 1"})

    service.Runtime(Tokenizer(), generate).complete(
        service.validate_request(request(tools=[tool("calculate")]))
    )
    assert len(generated) == 1


@pytest.mark.parametrize("value", ["-1", "4", "1.0", " 1", "01", "many"])
def test_repeat_tool_repair_attempt_validation_rejects_invalid_values(value) -> None:
    with pytest.raises(RuntimeError, match=r"integer in \[0, 3\]"):
        service.repeat_tool_repair_attempts(value)


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("1", 1), ("3", 3)])
def test_repeat_tool_repair_attempt_validation_accepts_bounded_integers(value, expected) -> None:
    assert service.repeat_tool_repair_attempts(value) == expected


def test_tool_repair_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KVT_TOOL_REPAIR_ATTEMPTS", raising=False)
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return generation("computer_use")

    response = service.Runtime(Tokenizer(), generate).complete(service.validate_request(request()))
    assert len(generated) == 1
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "computer_use"


def test_tool_repair_retries_exact_mapped_path_with_copied_history_and_aggregated_usage(monkeypatch) -> None:
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "1")
    monkeypatch.setenv("KVT_NATIVE_TOOL_HEAD", "1")

    class RecordingTokenizer(Tokenizer):
        def __init__(self):
            super().__init__()
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            if kwargs["add_generation_prompt"]:
                self.messages.append(copy.deepcopy(messages))
            return super().apply_chat_template(messages, **kwargs)

    tok = RecordingTokenizer()
    outputs = iter([generation("computer_use", 5, 2), generation("lookup", 7, 3)])
    calls = []

    def generate(req, ids):
        calls.append((copy.deepcopy(req), ids))
        return next(outputs)

    validated = service.validate_request(request())
    original = copy.deepcopy(validated)
    response = service.Runtime(tok, generate).complete(validated)

    assert validated == original
    assert len(calls) == 2
    assert all(req["_native_tool_head"] == (11,) and ids == (11, 22, 33) for req, ids in calls)
    assert tok.messages[0] == original["messages"]
    assert tok.messages[1][:-1] == original["messages"][:-1]
    assert tok.messages[1][-1]["content"].startswith("Find A\n\n---\nTool-name correction:")
    assert "computer_use" in tok.messages[1][-1]["content"]
    assert "Declared tools are: lookup" in tok.messages[1][-1]["content"]
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert response["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


def test_tool_repair_exhaustion_preserves_final_undeclared_call(monkeypatch) -> None:
    monkeypatch.setenv("KVT_TOOL_REPAIR_ATTEMPTS", "2")
    outputs = iter([generation("computer_use"), generation("browser"), generation("computer_use")])
    generated = []

    def generate(_req, _ids):
        generated.append(True)
        return next(outputs)

    response = service.Runtime(Tokenizer(), generate).complete(service.validate_request(request()))
    assert len(generated) == 3
    assert response["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "computer_use"
    assert response["usage"] == {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9}


@pytest.mark.parametrize("value", ["-1", "4", "1.0", " 1", "01", "many"])
def test_tool_repair_attempt_validation_rejects_invalid_values(value) -> None:
    with pytest.raises(RuntimeError, match=r"integer in \[0, 3\]"):
        service.tool_repair_attempts(value)


@pytest.mark.parametrize(("value", "expected"), [("0", 0), ("1", 1), ("3", 3)])
def test_tool_repair_attempt_validation_accepts_bounded_integers(value, expected) -> None:
    assert service.tool_repair_attempts(value) == expected


def test_temperature_zero_maps_to_exact_greedy_top_one() -> None:
    @dataclass(frozen=True)
    class Sampling:
        temperature: float = 0.7
        top_p: float = 0.8
        top_k: int = 20
        min_p: float = 0.1
        presence_penalty: float = 0.2

    sampling = service.sampling_for(Sampling(), {"temperature": 0, "presence_penalty": 0.5})
    assert sampling == Sampling(temperature=1.0, top_p=1.0, top_k=1, min_p=0.0, presence_penalty=0.5)
    assert service.validate_request(request(temperature=0))["temperature"] == 0


@pytest.mark.parametrize(("updates", "param"), [
    ({"stream": True}, "stream"),
    ({"n": 2}, "n"),
    ({"stop": ["x"]}, "stop"),
    ({"tool_choice": "required", "tools": None}, "tool_choice"),
    ({"unknown": 1}, None),
])
def test_request_validation_rejects_unsupported_inputs(updates, param) -> None:
    with pytest.raises(service.RequestError) as caught:
        service.validate_request(request(**updates))
    assert caught.value.param == param


class FakeMap:
    def __init__(self, digest=service.MAP_DIGEST, source=None, receiver=None):
        self._digest = digest
        self.source = source or {"hf_id": "Qwen/Qwen3.5-4B", "revision": service.SOURCE_REVISION}
        self.receiver = receiver or {"hf_id": "Qwen/Qwen3.8-27B", "revision": service.RECEIVER_REVISION}

    def digest(self):
        return self._digest


def test_map_digest_and_pinned_identities_are_checked() -> None:
    service.check_map(FakeMap())
    with pytest.raises(RuntimeError, match="digest mismatch"):
        service.check_map(FakeMap(digest="bad"))
    with pytest.raises(RuntimeError, match="identity"):
        service.check_map(FakeMap(source={"hf_id": "other", "revision": service.SOURCE_REVISION}))


def test_map_path_is_repository_artifact_layout(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path))
    assert service.map_path() == tmp_path / "maps" / service.PAIR / service.MAP_RUN_KEY / "map.safetensors"
