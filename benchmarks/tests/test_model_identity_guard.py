"""The benchmark refuses to record a plan under the wrong model name."""

import pytest

from bench_planning import assert_model_identity


class AnthropicProvider:
    def __init__(self, model):
        self.default_model = model


def test_matching_model_passes(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-opus-4-8")
    assert_model_identity(AnthropicProvider("claude-opus-4-8"))


def test_stale_model_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-opus-4-8")
    with pytest.raises(RuntimeError, match="model identity"):
        assert_model_identity(AnthropicProvider("claude-opus-4-7"))


def test_wrong_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-6-luna")
    with pytest.raises(RuntimeError, match="model identity"):
        assert_model_identity(AnthropicProvider("gpt-6-luna"))
