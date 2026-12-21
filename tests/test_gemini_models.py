"""Tests for Gemini API model id resolution."""

from flowagent.core.providers.gemini_models import resolve_gemini_model


def test_shut_down_preview_maps_to_ga_release():
    assert resolve_gemini_model("gemini-3.1-flash-lite-preview") == "gemini-3.1-flash-lite"


def test_ids_google_reroutes_are_not_aliased():
    # Google answers these ids with a different model; aliasing them here
    # would hide that, so they pass through unchanged.
    assert resolve_gemini_model("gemini-2.5-pro") == "gemini-2.5-pro"
    assert resolve_gemini_model("gemini-3.5-flash") == "gemini-3.5-flash"


def test_current_ga_names_pass_through():
    assert resolve_gemini_model("gemini-3.8-flash") == "gemini-3.8-flash"
    assert resolve_gemini_model("gemini-4-carbon") == "gemini-4-carbon"


def test_strips_models_prefix():
    assert resolve_gemini_model("models/gemini-2.5-pro") == "gemini-2.5-pro"


def test_set_provider_uses_api_id(monkeypatch):
    import os
    from benchmarks.harness.runner import set_provider

    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    set_provider({
        "id": "gemini-3.1-flash-lite-preview",
        "provider": "google",
        "env_var": "GOOGLE_API_KEY",
        "api_id": "gemini-3.1-flash-lite",
    })
    assert os.environ["LLM_MODEL"] == "gemini-3.1-flash-lite"
