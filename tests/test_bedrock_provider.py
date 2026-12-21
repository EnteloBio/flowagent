"""Unit tests for BedrockProvider message conversion and Converse mapping."""

from __future__ import annotations

import asyncio
import json
import os
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from flowagent.core.providers.bedrock_provider import (
    BedrockProvider,
    _messages_to_bedrock,
    _openai_tools_to_bedrock,
    _parse_output_message,
    _split_system,
    _usage_from_response,
)


def _make_provider(client: MagicMock | None = None) -> BedrockProvider:
    mock_client = client or MagicMock()
    with patch("boto3.Session") as session_cls:
        session = MagicMock()
        session.client.return_value = mock_client
        session_cls.return_value = session
        with patch("botocore.config.Config"):
            provider = BedrockProvider(
                model="deepseek.v3.2",
                region="us-east-1",
                max_retries=2,
                timeout=30.0,
            )
    provider.client = mock_client
    return provider


def test_split_system_and_message_conversion():
    system, chat = _split_system([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "name": "list_files",
                "arguments": {"path": "."},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
    ])
    assert system == [{"text": "You are helpful."}]
    bedrock_msgs = _messages_to_bedrock(chat)
    assert bedrock_msgs[0]["role"] == "user"
    assert bedrock_msgs[1]["role"] == "assistant"
    assert "toolUse" in bedrock_msgs[1]["content"][0]
    assert bedrock_msgs[2]["role"] == "user"
    assert "toolResult" in bedrock_msgs[2]["content"][0]


def test_tools_and_usage_helpers():
    tools = _openai_tools_to_bedrock([{
        "type": "function",
        "function": {
            "name": "check_tool",
            "description": "Check a binary",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
        },
    }])
    assert tools[0]["toolSpec"]["name"] == "check_tool"
    assert "json" in tools[0]["toolSpec"]["inputSchema"]
    assert _usage_from_response({"usage": {"inputTokens": 11, "outputTokens": 7}}) == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
    }


def test_parse_output_message_tool_use():
    content, tool_calls = _parse_output_message({
        "role": "assistant",
        "content": [
            {"text": "working"},
            {"toolUse": {
                "toolUseId": "t1",
                "name": "structured_response",
                "input": {"workflow_type": "rna_seq"},
            }},
        ],
    })
    assert content == "working"
    assert tool_calls[0]["name"] == "structured_response"
    assert tool_calls[0]["arguments"]["workflow_type"] == "rna_seq"


def test_chat_normalizes_usage_and_content():
    client = MagicMock()
    client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
        "usage": {"inputTokens": 3, "outputTokens": 1},
    }
    provider = _make_provider(client)
    resp = asyncio.run(provider.chat([{"role": "user", "content": "hi"}]))
    assert resp.content == "hello"
    assert resp.usage == {"prompt_tokens": 3, "completion_tokens": 1}
    assert client.converse.call_args.kwargs["modelId"] == "deepseek.v3.2"
    assert "system" not in client.converse.call_args.kwargs


def test_chat_with_system_and_tools():
    client = MagicMock()
    client.converse.return_value = {
        "output": {"message": {
            "role": "assistant",
            "content": [{
                "toolUse": {
                    "toolUseId": "t1",
                    "name": "list_files",
                    "input": {"path": "data"},
                }
            }],
        }},
        "usage": {"inputTokens": 5, "outputTokens": 2},
    }
    provider = _make_provider(client)
    resp = asyncio.run(provider.chat_with_tools(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "list"},
        ],
        [{
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files",
                "parameters": {"type": "object", "properties": {}},
            },
        }],
        tool_choice="auto",
    ))
    kwargs = client.converse.call_args.kwargs
    assert kwargs["system"] == [{"text": "sys"}]
    assert "toolConfig" in kwargs
    assert resp.tool_calls[0]["name"] == "list_files"


def test_chat_structured_uses_forced_tool():
    client = MagicMock()
    client.converse.return_value = {
        "output": {"message": {
            "role": "assistant",
            "content": [{
                "toolUse": {
                    "toolUseId": "t1",
                    "name": "structured_response",
                    "input": {"ok": True},
                }
            }],
        }},
        "usage": {"inputTokens": 4, "outputTokens": 2},
    }
    provider = _make_provider(client)
    resp = asyncio.run(provider.chat_structured(
        [{"role": "user", "content": "plan"}],
        {"type": "object", "properties": {"ok": {"type": "boolean"}}},
    ))
    assert json.loads(resp.content) == {"ok": True}
    tool_choice = client.converse.call_args.kwargs["toolConfig"]["toolChoice"]
    assert tool_choice == {"tool": {"name": "structured_response"}}


def test_chat_structured_falls_back_to_json_prompt_on_tool_failure():
    client = MagicMock()

    def _converse(**kwargs):
        if "toolConfig" in kwargs:
            raise RuntimeError("tools not supported")
        return {
            "output": {"message": {
                "role": "assistant",
                "content": [{"text": '{"ok": false}'}],
            }},
            "usage": {"inputTokens": 2, "outputTokens": 2},
        }

    client.converse.side_effect = _converse
    provider = _make_provider(client)
    resp = asyncio.run(provider.chat_structured(
        [{"role": "user", "content": "plan"}],
        {"type": "object", "properties": {"ok": {"type": "boolean"}}},
    ))
    assert '"ok"' in resp.content


def test_stream_yields_text_deltas():
    client = MagicMock()
    client.converse_stream.return_value = {
        "stream": iter([
            {"contentBlockDelta": {"delta": {"text": "Hel"}}},
            {"contentBlockDelta": {"delta": {"text": "lo"}}},
            {"messageStop": {"stopReason": "end_turn"}},
        ])
    }
    provider = _make_provider(client)

    async def _collect() -> List[str]:
        out = []
        async for tok in provider.stream([{"role": "user", "content": "hi"}]):
            out.append(tok)
        return out

    assert asyncio.run(_collect()) == ["Hel", "lo"]


def test_retry_on_throttling():
    client = MagicMock()
    client.converse.side_effect = [
        Exception("ThrottlingException: Rate exceeded"),
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "usage": {"inputTokens": 1, "outputTokens": 1},
        },
    ]
    provider = _make_provider(client)
    with patch("asyncio.sleep", return_value=None):
        resp = asyncio.run(provider.chat([{"role": "user", "content": "hi"}]))
    assert resp.content == "ok"
    assert client.converse.call_count == 2


def test_access_denied_maps_to_permission_error():
    client = MagicMock()
    client.converse.side_effect = Exception(
        "AccessDeniedException: User is not authorized to perform bedrock:InvokeModel"
    )
    provider = _make_provider(client)
    with pytest.raises(PermissionError, match="Bedrock access denied"):
        asyncio.run(provider.chat([{"role": "user", "content": "hi"}]))


@pytest.mark.skipif(
    not os.environ.get("FLOWAGENT_BEDROCK_LIVE"),
    reason="Set FLOWAGENT_BEDROCK_LIVE=1 and AWS credentials to run live smoke",
)
def test_live_bedrock_smoke():
    from flowagent.core.providers.bedrock_provider import BedrockProvider

    model = os.environ.get("FLOWAGENT_BEDROCK_MODEL", "deepseek.v3.2")
    provider = BedrockProvider(model=model)

    async def _run():
        try:
            resp = await provider.chat(
                [{"role": "user", "content": "Reply with exactly: ok"}],
                temperature=0.0,
                max_tokens=8,
            )
            assert resp.content
            assert "prompt_tokens" in resp.usage
        finally:
            await provider.aclose()

    asyncio.run(_run())
