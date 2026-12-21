"""Tests for Bedrock model-id resolution and registry routing."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from flowagent.core.providers.bedrock_models import (
    looks_like_bedrock_model_id,
    resolve_bedrock_model,
)
from flowagent.core.providers.registry import _infer_provider, create_provider


def test_resolve_bedrock_aliases():
    assert resolve_bedrock_model("bedrock-deepseek-v3.2") == "deepseek.v3.2"
    assert resolve_bedrock_model("bedrock/deepseek.v3.2") == "deepseek.v3.2"
    assert resolve_bedrock_model("qwen.qwen3-32b-v1:0") == "qwen.qwen3-32b-v1:0"


def test_looks_like_bedrock_model_id():
    assert looks_like_bedrock_model_id("deepseek.v3.2")
    assert looks_like_bedrock_model_id("qwen.qwen3-coder-next")
    assert looks_like_bedrock_model_id("us.anthropic.claude-sonnet-4-6")
    assert not looks_like_bedrock_model_id("claude-sonnet-4-6")
    assert not looks_like_bedrock_model_id("qwen2.5:32b")
    assert not looks_like_bedrock_model_id("mistral")


def test_infer_provider_routes_bedrock_ids_without_stealing_ollama():
    assert _infer_provider("deepseek.v3.2") == "bedrock"
    assert _infer_provider("mistral.mistral-large-3-675b-instruct") == "bedrock"
    assert _infer_provider("qwen.qwen3-32b-v1:0") == "bedrock"
    assert _infer_provider("deepseek") == "ollama"
    assert _infer_provider("mistral") == "ollama"
    assert _infer_provider("qwen2.5:32b") == "ollama"
    assert _infer_provider("claude-sonnet-4-6") == "anthropic"


def test_create_provider_bedrock_branch(monkeypatch):
    fake = MagicMock()
    with patch(
        "flowagent.core.providers.bedrock_provider.BedrockProvider",
        return_value=fake,
    ) as ctor:
        out = create_provider("bedrock", model="deepseek.v3.2", region="us-east-1")
    assert out is fake
    ctor.assert_called_once()
    assert ctor.call_args.kwargs.get("model") == "deepseek.v3.2"
    assert ctor.call_args.kwargs.get("region") == "us-east-1"


def test_set_provider_bedrock_requires_region(monkeypatch):
    from benchmarks.harness.runner import set_provider

    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    with pytest.raises(RuntimeError, match="AWS_REGION"):
        set_provider({
            "id": "bedrock-deepseek-v3.2",
            "provider": "bedrock",
            "api_id": "deepseek.v3.2",
            "env_var": None,
        })


def test_set_provider_bedrock_sets_model_and_region(monkeypatch):
    from benchmarks.harness.runner import set_provider

    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    set_provider({
        "id": "bedrock-deepseek-v3.2",
        "provider": "bedrock",
        "api_id": "deepseek.v3.2",
        "env_var": None,
        "region": "us-east-1",
    })
    assert os.environ["LLM_PROVIDER"] == "bedrock"
    assert os.environ["LLM_MODEL"] == "deepseek.v3.2"
    assert os.environ["AWS_REGION"] == "us-east-1"


def test_settings_active_api_key_bedrock_sentinel(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    from flowagent.config.settings import Settings
    s = Settings()
    assert s.active_api_key == "bedrock"
