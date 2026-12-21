"""Tests for Bedrock entries in the benchmark model registry / plot helpers."""

from __future__ import annotations

from pathlib import Path

import yaml


def test_bedrock_models_registered_in_yaml():
    cfg = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    data = yaml.safe_load(cfg.read_text())
    bedrock = [m for m in data["models"] if m.get("provider") == "bedrock"]
    ids = {m["id"] for m in bedrock}
    required = {
        "bedrock-deepseek-v3.2",
        "bedrock-glm-5",
        "bedrock-kimi-k2.5",
        "bedrock-qwen3-235b",
        "bedrock-qwen3-coder-480b",
        "bedrock-qwen3-coder-next",
        "bedrock-qwen3-next-80b",
        "bedrock-qwen3-32b",
        "bedrock-mistral-large-3",
        "bedrock-devstral-2-123b",
        "bedrock-magistral-small-2509",
        "bedrock-ministral-14b-3",
    }
    assert required <= ids
    for m in bedrock:
        assert m.get("api_id")
        assert "pricing" in m
        assert "input_per_1k" in m["pricing"]
        assert "output_per_1k" in m["pricing"]


def test_provider_for_model_id_reads_yaml():
    from harness.model_registry import provider_for_model_id

    assert provider_for_model_id("bedrock-deepseek-v3.2") == "bedrock"
    assert provider_for_model_id("gpt-4.1") == "openai"


def test_plot_provider_from_model_prefers_yaml():
    from harness.plot import _provider_from_model

    assert _provider_from_model("bedrock-qwen3-32b") == "bedrock"
    assert _provider_from_model("bedrock-mistral-large-3") == "bedrock"
    assert _provider_from_model("claude-sonnet-4-6") == "anthropic"
