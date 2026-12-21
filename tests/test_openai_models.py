"""Tests for OpenAI registry id -> API slug resolution."""

from flowagent.core.providers.openai_models import (
    requires_responses_api,
    resolve_openai_model,
)


def test_no_placeholder_aliases_remain():
    # gpt-5.5-mini was a placeholder for a model OpenAI never released.
    assert resolve_openai_model("gpt-5.5-mini") == "gpt-5.5-mini"


def test_passthrough_for_released_models():
    assert resolve_openai_model("gpt-5.5") == "gpt-5.5"
    assert resolve_openai_model("gpt-5.4-mini") == "gpt-5.4-mini"
    assert resolve_openai_model("gpt-6.2-sol") == "gpt-6.2-sol"
    assert resolve_openai_model("gpt-6-luna") == "gpt-6-luna"


def test_pro_models_require_responses_api():
    assert requires_responses_api("gpt-5.5-pro")
    assert requires_responses_api("gpt-5.4-pro")
    assert not requires_responses_api("gpt-5.5")
    assert not requires_responses_api("gpt-5.4-mini")
    assert requires_responses_api("gpt-5.2-pro")
    assert not requires_responses_api("gpt-6.2-astra")
