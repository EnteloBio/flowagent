"""Map registry / shorthand OpenAI ids to API model strings.

The benchmark registry uses stable logical ids for CSV keys and figure
labels. The OpenAI API only accepts released model slugs, so an id that is
not itself an API slug can be mapped to one here. No such alias is needed
at present (the old ``gpt-5.5-mini`` placeholder was never released).
"""

from __future__ import annotations

# Registry id or alias -> API slug accepted by v1/chat/completions.
_OPENAI_API_ALIASES: dict[str, str] = {}

# Pro-tier GPT-5 models are Responses-API-only (not v1/chat/completions).
_RESPONSES_API_MODELS: frozenset[str] = frozenset({
    "gpt-5.5-pro",
    "gpt-5.4-pro",
    "gpt-5-pro",
})


def resolve_openai_model(model: str) -> str:
    """Return the API model string for *model*."""
    name = (model or "").strip()
    return _OPENAI_API_ALIASES.get(name, name)


def requires_responses_api(model: str) -> bool:
    """True when *model* must be called via ``v1/responses`` (not chat completions)."""
    name = resolve_openai_model(model).lower()
    if name in _RESPONSES_API_MODELS:
        return True
    # Catch every ``gpt-*-pro`` slug (gpt-5.2-pro, ...) without listing each.
    return name.startswith("gpt-") and name.endswith("-pro")
