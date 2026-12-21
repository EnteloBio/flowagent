"""Benchmark A — Planning correctness across LLM providers.

Feeds each prompt in ``corpus/prompts.yaml`` through FlowAgent's LLM
planner for each model in ``config/models.yaml``, with N replicates. Scores
every plan with ``harness.metrics.score_plan`` and writes results + figure.

Mock mode (``--mock``): the LLM is replaced with a canned response for each
prompt (pulled from ``PRESET_CATALOG`` when a ``gold_preset`` is declared),
so the harness can be exercised with no API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow ``python bench_planning.py`` to find both the harness package
# and the flowagent package installed as a sibling of benchmarks/.
_HERE_DIR = Path(__file__).parent
sys.path.insert(0, str(_HERE_DIR))
sys.path.insert(0, str(_HERE_DIR.parent))

from harness.metrics import score_plan, cost_usd   # noqa: E402
from harness.mock_plans import mock_plan_from_prompt  # noqa: E402
from harness.runner import (                       # noqa: E402
    load_yaml, set_provider, sweep, timestamped_dir,
)

HERE = Path(__file__).parent


# ── Real LLM call with token tracking ────────────────────────────

class _TokenTracker:
    """Wraps a provider and tallies token usage across all calls.

    FlowAgent's ``generate_workflow_plan`` makes several internal LLM
    calls (pattern extraction, plan generation, optional JSON repair).
    We intercept them by wrapping the provider so the benchmark sees
    the true per-plan token cost, not just a single final call.
    """

    def __init__(self, inner):
        self._inner = inner
        self.models_served = set()   # model ids the API reported answering
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0

    def _tally(self, resp):
        served = getattr(resp, "model", None)
        if served:
            self.models_served.add(str(served))
        u = getattr(resp, "usage", None) or {}
        self.prompt_tokens     += int(u.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(u.get("completion_tokens", 0) or 0)
        self.call_count        += 1
        return resp

    async def chat(self, *a, **kw):            return self._tally(await self._inner.chat(*a, **kw))
    async def chat_with_tools(self, *a, **kw): return self._tally(await self._inner.chat_with_tools(*a, **kw))
    async def chat_structured(self, *a, **kw): return self._tally(await self._inner.chat_structured(*a, **kw))
    async def stream(self, *a, **kw):          return await self._inner.stream(*a, **kw)

    def __getattr__(self, name):  # passthrough for anything we missed
        return getattr(self._inner, name)


def assert_model_identity(provider) -> None:
    """Refuse to run if the provider is not set to the model being benchmarked.

    ``set_provider`` selects a model by setting LLM_PROVIDER / LLM_MODEL. Until
    December 2026 FlowAgent read those once, at import, so every model after
    the first in a multi-model sweep was silently served by the first model
    and recorded under the wrong name. This check makes that impossible to
    miss: a mismatch stops the cell with an error instead of producing a row.
    """
    want = os.environ.get("LLM_MODEL", "")
    have = str(getattr(provider, "default_model", "") or "")
    want_provider = os.environ.get("LLM_PROVIDER", "").lower()
    have_provider = type(provider).__name__.lower()
    if want and have and want != have:
        raise RuntimeError(
            f"model identity check failed: benchmarking {want!r} but the "
            f"provider is configured for {have!r}")
    key = {"google": "google", "anthropic": "anthropic", "openai": "openai",
           "bedrock": "bedrock", "ollama": "ollama"}.get(want_provider)
    if key and key not in have_provider:
        raise RuntimeError(
            f"model identity check failed: expected a {want_provider} "
            f"provider, got {type(provider).__name__}")


async def _real_plan(prompt_entry: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    from flowagent.core.llm import LLMInterface
    from flowagent.core.schemas import PipelineContext

    from harness.prompt_inputs import context_for

    # Input-file names that match this prompt (corpus/prompt_inputs.yaml),
    # not one fixed RNA-seq pair for every assay.
    ctx = PipelineContext(
        **context_for(prompt_entry),
        workflow_type=prompt_entry.get("expected_workflow_type", ""),
    )
    llm = LLMInterface()
    assert_model_identity(llm.provider)
    tracker = _TokenTracker(llm.provider)
    llm.provider = tracker
    try:
        plan = await llm.generate_workflow_plan(prompt_entry["prompt"], context=ctx)
        usage = {
            "configured_model":  getattr(tracker, "default_model", None),
            "models_served":     sorted(tracker.models_served),
            "prompt_tokens":     tracker.prompt_tokens,
            "completion_tokens": tracker.completion_tokens,
            "llm_calls":         tracker.call_count,
        }
        return plan, usage
    finally:
        await llm.aclose()


# ── Mock LLM response ────────────────────────────────────────────

def _mock_plan(prompt_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Return a plausible plan without calling any LLM.

    If the prompt has a ``gold_preset``, use that preset verbatim so the
    metrics pipeline exercises a well-formed plan. Otherwise synthesise a
    minimal plan from ``expected_workflow_type`` + ``expected_tools``, padded
    to ``expected_min_steps`` (see :mod:`harness.mock_plans`).
    """
    return mock_plan_from_prompt(
        prompt_entry, step_name=lambda i: f"step_{i}",
    )


# ── Per-cell runner ──────────────────────────────────────────────

async def run_one(model_cfg: Dict[str, Any], entry: Dict[str, Any],
                  replicate: int, *, mock: bool = False,
                  defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
    if not mock:
        set_provider(model_cfg, defaults=defaults)
        plan, usage = await _real_plan(entry)
    else:
        plan = _mock_plan(entry)

    metrics = score_plan(plan, entry)
    cost = cost_usd(usage["prompt_tokens"], usage["completion_tokens"], model_cfg)
    return {
        "model": model_cfg["id"],
        "provider": model_cfg.get("provider"),
        "input_id": entry["id"],
        "prompt": entry["prompt"],
        "replicate": replicate,
        "plan": plan,
        "prompt_tokens":     usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "llm_calls":         usage["llm_calls"],
        "configured_model":  usage.get("configured_model"),
        "models_served":     ";".join(usage.get("models_served") or []),
        "cost_usd":          cost,
        **metrics,
    }


# ── CLI ──────────────────────────────────────────────────────────

def _load_models(cfg_path: Path, only: List[str]) -> List[Dict[str, Any]]:
    cfg = load_yaml(cfg_path)
    models = cfg["models"]
    if only:
        wanted = set(only)
        models = [m for m in models if m["id"] in wanted]
        if not models:
            raise SystemExit(f"No models in {cfg_path} match: {only}")
    else:
        # Default ``make plan-all`` sweep: skip retired models and Bedrock
        # entries (Bedrock requires AWS access + region; opt in via --models).
        models = [
            m for m in models
            if m.get("tier") != "deprecated" and m.get("provider") != "bedrock"
        ]
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="Comma-separated model IDs to run "
                                     "(default: all in config/models.yaml)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--mock", action="store_true",
                    help="Skip real LLM calls (uses canned preset responses)")
    ap.add_argument("--prompts", default=str(HERE / "corpus" / "prompts.yaml"))
    ap.add_argument("--config", default=str(HERE / "config" / "models.yaml"))
    ap.add_argument("--out", default="results")
    ap.add_argument(
        "--timeout", type=int, default=None,
        help="Per-call LLM timeout in seconds (sets LLM_TIMEOUT_SECONDS; "
             "default: models.yaml defaults.timeout_seconds or 300)",
    )
    ap.add_argument(
        "--resume", default=None,
        help="Path to an existing results/planning/<ts>/ dir. Skips cells "
             "already present in its results.jsonl; appends new cells to the "
             "same files. Use to recover from a killed or timed-out sweep.",
    )
    args = ap.parse_args()

    only = args.models.split(",") if args.models else []
    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    defaults = cfg.get("defaults") or {}
    models = _load_models(cfg_path, only)
    inputs = load_yaml(Path(args.prompts))["prompts"]

    if args.timeout is not None:
        os.environ["LLM_TIMEOUT_SECONDS"] = str(args.timeout)
    elif "LLM_TIMEOUT_SECONDS" not in os.environ and defaults.get("timeout_seconds"):
        os.environ["LLM_TIMEOUT_SECONDS"] = str(int(defaults["timeout_seconds"]))

    if args.resume:
        out_dir = Path(args.resume)
        if not out_dir.is_dir():
            raise SystemExit(f"--resume dir does not exist: {out_dir}")
        print(f"[resume] reusing {out_dir}")
    else:
        out_dir = timestamped_dir(Path(args.out), "planning")

    async def _runner(m, e, r):
        return await run_one(m, e, r, mock=args.mock, defaults=defaults)

    sweep_result = asyncio.run(sweep(
        _runner, models=models, inputs=inputs,
        replicates=args.replicates, out_dir=out_dir,
        benchmark_name="planning",
    ))
    print(f"[ok] wrote {len(sweep_result.results)} rows → {out_dir}")


if __name__ == "__main__":
    main()
