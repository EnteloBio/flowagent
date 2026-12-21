#!/usr/bin/env python3
"""Read-only AWS Bedrock preflight for FlowAgent benchmarks.

Confirms credentials, region, model access listing (best-effort), and a
cheap Converse capability probe without running a full sweep.

Usage::

    export AWS_REGION=us-east-1
    python benchmarks/bedrock_preflight.py
    python benchmarks/bedrock_preflight.py --models bedrock-deepseek-v3.2,bedrock-glm-5
    python benchmarks/bedrock_preflight.py --skip-invoke   # credentials only
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(BENCH_DIR))

from harness.runner import load_yaml, parse_models_filter, validate_bedrock_session  # noqa: E402


def _load_bedrock_models(models_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    cfg = load_yaml(BENCH_DIR / "config" / "models.yaml")
    models = [m for m in cfg.get("models", []) if m.get("provider") == "bedrock"]
    if models_filter:
        wanted = set(models_filter)
        models = [m for m in models if m["id"] in wanted]
        missing = wanted - {m["id"] for m in models}
        if missing:
            raise SystemExit(f"Unknown Bedrock model id(s): {sorted(missing)}")
    return models


async def _probe_model(model_cfg: Dict[str, Any], *, skip_invoke: bool) -> Dict[str, Any]:
    from flowagent.core.providers.bedrock_provider import BedrockProvider
    from flowagent.core.providers.bedrock_models import resolve_bedrock_model

    api_id = resolve_bedrock_model(model_cfg.get("api_id") or model_cfg["id"])
    region = model_cfg.get("region") or os.environ.get("AWS_REGION")
    result: Dict[str, Any] = {
        "id": model_cfg["id"],
        "api_id": api_id,
        "region": region,
        "ok": False,
        "error": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    if skip_invoke:
        result["ok"] = True
        result["skipped"] = True
        return result

    provider = BedrockProvider(model=api_id, region=region)
    try:
        resp = await provider.chat(
            [{"role": "user", "content": "Reply with exactly: ok"}],
            temperature=0.0,
            max_tokens=8,
        )
        result["ok"] = True
        result["prompt_tokens"] = resp.usage.get("prompt_tokens", 0)
        result["completion_tokens"] = resp.usage.get("completion_tokens", 0)
        result["content_preview"] = (resp.content or "")[:80]
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        await provider.aclose()
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated registry ids (default: all Bedrock entries)",
    )
    parser.add_argument(
        "--skip-invoke",
        action="store_true",
        help="Only validate credentials/region; do not call Converse",
    )
    parser.add_argument(
        "--list-foundation-models",
        action="store_true",
        help="Print a short Bedrock foundation-model inventory for the region",
    )
    args = parser.parse_args(argv)

    try:
        region = validate_bedrock_session()
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"OK: AWS credentials resolvable; region={region}")
    if os.environ.get("AWS_PROFILE"):
        print(f"OK: AWS_PROFILE={os.environ['AWS_PROFILE']}")

    if args.list_foundation_models:
        import boto3
        client = boto3.client("bedrock", region_name=region)
        try:
            resp = client.list_foundation_models()
            summaries = resp.get("modelSummaries") or []
            print(f"OK: list_foundation_models returned {len(summaries)} models")
            for s in summaries[:20]:
                print(f"  - {s.get('modelId')}")
            if len(summaries) > 20:
                print(f"  … {len(summaries) - 20} more")
        except Exception as exc:
            print(f"WARN: list_foundation_models failed: {type(exc).__name__}: {exc}")

    models = _load_bedrock_models(parse_models_filter(args.models) or None)
    if not models:
        print("No Bedrock models selected.")
        return 0

    print(f"Probing {len(models)} Bedrock model(s)"
          f"{' (skip-invoke)' if args.skip_invoke else ''}…")
    results = asyncio.run(
        asyncio.gather(*[_probe_model(m, skip_invoke=args.skip_invoke) for m in models])
    )

    failures = 0
    for r in results:
        if r.get("ok"):
            extra = "skipped" if r.get("skipped") else (
                f"tokens in={r['prompt_tokens']} out={r['completion_tokens']}"
            )
            print(f"OK: {r['id']} ({r['api_id']}) — {extra}")
        else:
            failures += 1
            print(f"FAIL: {r['id']} ({r['api_id']}) — {r['error']}", file=sys.stderr)

    if failures:
        print(
            f"\n{failures}/{len(results)} model probe(s) failed. "
            "Check Bedrock model access, quotas, and region.",
            file=sys.stderr,
        )
        return 2
    print(f"\nAll {len(results)} probe(s) succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
