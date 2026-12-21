"""A process that switches model must actually talk to the new model.

Regression test for a bug that invalidated multi-model benchmark sweeps:
``flowagent.core.llm`` read LLM_PROVIDER / LLM_MODEL once, at import, so every
``LLMInterface()`` built after the first kept the first model.
"""

import pytest

from flowagent.core.llm import LLMInterface


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(k, "test-key")


@pytest.mark.parametrize("sequence", [
    [("openai", "gpt-6.2-sol"), ("openai", "gpt-5.4-mini")],
    [("anthropic", "claude-haiku-5-5"), ("anthropic", "claude-opus-4-8"),
     ("openai", "gpt-6-luna"), ("google", "gemini-3.8-flash")],
])
def test_each_interface_uses_the_model_configured_when_it_is_built(monkeypatch, sequence):
    for provider, model in sequence:
        monkeypatch.setenv("LLM_PROVIDER", provider)
        monkeypatch.setenv("LLM_MODEL", model)
        llm = LLMInterface()
        assert llm.provider.default_model == model
        assert provider in type(llm.provider).__name__.lower()
        assert llm.settings.LLM_MODEL == model


def test_interfaces_built_earlier_keep_their_own_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-6.2-sol")
    first = LLMInterface()
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    second = LLMInterface()
    assert (first.provider.default_model, second.provider.default_model) == (
        "gpt-6.2-sol", "gpt-5.4-mini")
