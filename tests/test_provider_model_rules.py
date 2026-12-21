"""Per-model request rules for the 2026 model generations.

GPT-6, Claude 5 and Gemini 4 reject (or ignore) request fields that older
models accepted. These tests pin the rules without calling any API.
"""

import pytest

from flowagent.core.providers.anthropic_provider import AnthropicProvider
from flowagent.core.providers.google_provider import GoogleProvider
from flowagent.core.providers.openai_provider import OpenAIProvider


@pytest.mark.parametrize("model", [
    "gpt-5.4", "gpt-5.4-mini", "gpt-5.6-luna", "gpt-6-luna", "gpt-6.1-terra",
    "gpt-6.2-sol", "gpt-6.2-astra", "gpt-7-anything", "o3",
])
def test_openai_reasoning_models(model):
    assert OpenAIProvider._is_reasoning_model(model)


@pytest.mark.parametrize("model", ["gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini"])
def test_openai_non_reasoning_models(model):
    assert not OpenAIProvider._is_reasoning_model(model)


def test_openai_tools_route_to_responses_api_from_gpt6():
    assert OpenAIProvider._tools_need_responses_api("gpt-6.2-sol")
    assert OpenAIProvider._tools_need_responses_api("gpt-6-luna")
    assert not OpenAIProvider._tools_need_responses_api("gpt-5.6-sol")
    assert not OpenAIProvider._tools_need_responses_api("gpt-4.1")


def test_openai_tool_history_converts_to_responses_items():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "check samtools"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "check_tool", "arguments": '{"tool": "samtools"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"available": true}'},
    ]
    instructions, items = OpenAIProvider._tool_messages_for_responses_api(messages)
    assert instructions == "sys"
    assert items == [
        {"role": "user", "content": "check samtools"},
        {"type": "function_call", "call_id": "call_1", "name": "check_tool",
         "arguments": '{"tool": "samtools"}'},
        {"type": "function_call_output", "call_id": "call_1",
         "output": '{"available": true}'},
    ]


def test_openai_tool_definitions_flatten_for_responses_api():
    tools = [{"type": "function", "function": {
        "name": "run", "description": "d", "parameters": {"type": "object"}}}]
    assert OpenAIProvider._tools_for_responses_api(tools) == [
        {"type": "function", "name": "run", "description": "d",
         "parameters": {"type": "object"}},
    ]


@pytest.mark.parametrize("model", [
    "claude-fable-5-2", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
    "claude-sonnet-5", "claude-haiku-5-5", "claude-opus-4-8", "claude-opus-4-7",
    "claude-opus-4-6", "claude-opus-4-5", "claude-opus-4-5-20251101",
])
def test_anthropic_models_without_temperature(model):
    assert not AnthropicProvider._accepts_temperature(model)


@pytest.mark.parametrize("model", [
    "claude-sonnet-4-6", "claude-haiku-4-5", "claude-haiku-4-5-20251001",
    "claude-opus-4-1", "claude-opus-4-20250514", "claude-3-5-sonnet-20241022",
])
def test_anthropic_models_with_temperature(model):
    assert AnthropicProvider._accepts_temperature(model)


def test_anthropic_thinking_models_get_token_headroom():
    assert AnthropicProvider._default_max_tokens("claude-opus-5-5") == 16000
    assert AnthropicProvider._default_max_tokens("claude-fable-5-2") == 16000
    assert AnthropicProvider._default_max_tokens("claude-opus-4-8") == 16000
    assert AnthropicProvider._default_max_tokens("claude-sonnet-4-6") == 16000


def test_anthropic_strict_schema_closes_objects():
    schema = {"title": "plan", "type": "object", "properties": {
        "steps": {"type": "array", "items": {"type": "object", "properties": {}}}}}
    out = AnthropicProvider._strict_schema(schema)
    assert "title" not in out
    assert out["additionalProperties"] is False
    assert out["properties"]["steps"]["items"]["additionalProperties"] is False


@pytest.mark.parametrize("model,accepts", [
    ("gemini-2.5-flash-lite", True), ("gemini-3.1-pro-preview", True),
    ("gemini-3.5-flash-lite", True), ("gemini-3.6-flash", False),
    ("gemini-3.8-flash", False), ("gemini-4-carbon", False),
    ("models/gemini-4-hydrogen", False),
])
def test_gemini_temperature_rule(model, accepts):
    assert GoogleProvider._accepts_temperature(model) is accepts


def test_gemini_schema_cleaning_keeps_property_names():
    schema = {"type": "object", "additionalProperties": False, "properties": {
        "title": {"type": "string"},
        "opts": {"type": "object", "additionalProperties": False, "properties": {}},
    }}
    out = GoogleProvider._clean_schema(schema)
    assert "additionalProperties" not in out
    assert "title" in out["properties"]          # a property *named* title survives
    assert "additionalProperties" not in out["properties"]["opts"]
