"""Map registry / shorthand Bedrock ids to Bedrock Runtime ``modelId`` strings.

Benchmark labels use short stable ``id`` values (e.g. ``bedrock-deepseek-v3.2``).
The Bedrock Converse API expects vendor-prefixed foundation-model ids such as
``deepseek.v3.2`` or ``qwen.qwen3-32b-v1:0``.
"""

from __future__ import annotations

# Logical / shorthand id -> Bedrock Runtime modelId.
_BEDROCK_API_ALIASES: dict[str, str] = {
    "bedrock-deepseek-v3.2": "deepseek.v3.2",
    "deepseek-v3.2": "deepseek.v3.2",
    "bedrock-glm-5": "zai.glm-5",
    "glm-5": "zai.glm-5",
    "bedrock-kimi-k2.5": "moonshotai.kimi-k2.5",
    "kimi-k2.5": "moonshotai.kimi-k2.5",
    "bedrock-qwen3-235b": "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen3-235b-a22b-2507": "qwen.qwen3-235b-a22b-2507-v1:0",
    "bedrock-qwen3-coder-480b": "qwen.qwen3-coder-480b-a35b-v1:0",
    "qwen3-coder-480b": "qwen.qwen3-coder-480b-a35b-v1:0",
    "bedrock-qwen3-coder-next": "qwen.qwen3-coder-next",
    "qwen3-coder-next": "qwen.qwen3-coder-next",
    "bedrock-qwen3-next-80b": "qwen.qwen3-next-80b-a3b",
    "qwen3-next-80b-a3b": "qwen.qwen3-next-80b-a3b",
    "bedrock-qwen3-32b": "qwen.qwen3-32b-v1:0",
    "qwen3-32b": "qwen.qwen3-32b-v1:0",
    "bedrock-mistral-large-3": "mistral.mistral-large-3-675b-instruct",
    "mistral-large-3": "mistral.mistral-large-3-675b-instruct",
    "bedrock-devstral-2-123b": "mistral.devstral-2-123b",
    "devstral-2-123b": "mistral.devstral-2-123b",
    "bedrock-magistral-small-2509": "mistral.magistral-small-2509",
    "magistral-small-2509": "mistral.magistral-small-2509",
    "bedrock-ministral-14b-3": "mistral.ministral-3-14b-instruct",
    "ministral-14b-3": "mistral.ministral-3-14b-instruct",
}

# Vendor prefixes used by Bedrock foundation-model / inference-profile ids.
BEDROCK_VENDOR_PREFIXES = (
    "amazon.",
    "anthropic.",
    "ai21.",
    "cohere.",
    "meta.",
    "mistral.",
    "qwen.",
    "deepseek.",
    "zai.",
    "moonshotai.",
    "moonshot.",
    "nvidia.",
    "minimax.",
    "google.",
    "openai.",
    "writer.",
    "twelvelabs.",
)


def resolve_bedrock_model(model: str) -> str:
    """Return the Bedrock Runtime ``modelId`` for *model*."""
    name = (model or "").strip()
    if name.startswith("bedrock/"):
        name = name[len("bedrock/") :]
    return _BEDROCK_API_ALIASES.get(name, name)


def looks_like_bedrock_model_id(model: str) -> bool:
    """True when *model* looks like a Bedrock vendor-prefixed model id."""
    lower = (model or "").strip().lower()
    if lower.startswith("bedrock/"):
        return True
    if lower.startswith("us.") or lower.startswith("eu.") or lower.startswith("apac."):
        # Cross-region inference profile ids, e.g. us.anthropic.claude-...
        return True
    return any(lower.startswith(p) for p in BEDROCK_VENDOR_PREFIXES)
