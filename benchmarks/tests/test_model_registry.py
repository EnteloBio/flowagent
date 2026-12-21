"""Tests for registry → canonical model id remapping in figures/merges."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
sys.path.insert(0, str(BENCH_DIR))

from harness.model_registry import canonical_model_id, remap_model_column  # noqa: E402


def test_alias_maps_to_canonical_id(monkeypatch):
    from harness import model_registry
    monkeypatch.setattr(model_registry, "registry_plot_aliases",
                        lambda: {"old-label": "gpt-5.4-mini"})
    assert canonical_model_id("old-label") == "gpt-5.4-mini"
    assert canonical_model_id("gpt-6.2-sol") == "gpt-6.2-sol"


def test_remap_collapses_alias_rows(monkeypatch):
    from harness import model_registry
    monkeypatch.setattr(model_registry, "registry_plot_aliases",
                        lambda: {"old-label": "gpt-5.4-mini"})
    df = pd.DataFrame({
        "model": ["old-label", "gpt-5.4-mini"],
        "input_id": ["a", "a"],
        "overall_pass": [1, 0],
    })
    out = remap_model_column(df)
    assert list(out["model"]) == ["gpt-5.4-mini", "gpt-5.4-mini"]


def test_registry_ids_are_unique_and_dated():
    import yaml
    cfg = yaml.safe_load((BENCH_DIR / "config" / "models.yaml").read_text())
    ids = [m["id"] for m in cfg["models"]]
    assert len(ids) == len(set(ids))
    hosted = [m for m in cfg["models"] if m["provider"] in ("openai", "anthropic", "google")]
    assert all(m.get("released") for m in hosted)
    # Every provider has at least one model in the default sweep.
    for prov in ("openai", "anthropic", "google"):
        assert any(m["provider"] == prov and m["tier"] == "current" for m in hosted)


def test_retired_models_are_out_of_the_default_sweep():
    import yaml
    cfg = yaml.safe_load((BENCH_DIR / "config" / "models.yaml").read_text())
    tier = {m["id"]: m["tier"] for m in cfg["models"]}
    for gone in ("o4-mini", "o3-mini", "o1", "gpt-4-turbo", "gpt-4.1-nano",
                 "gpt-5.5-mini", "claude-sonnet-4-5", "claude-opus-4",
                 "gemini-1.5-pro", "gemini-1.5-flash"):
        assert gone not in tier
    for kept_for_rescoring in ("gpt-3.5-turbo", "claude-opus-4-1",
                               "gemini-2.5-pro", "gemini-2.5-flash", "gemini-3.5-flash"):
        assert tier[kept_for_rescoring] == "deprecated"
