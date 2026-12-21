"""Map registry / shorthand Gemini ids to Generative Language API model strings.

Benchmark CSVs and figures use the registry ``id``; an id that the API no
longer serves under that name can be mapped to its successor here.

Google also re-points some retired ids on its side (``gemini-2.5-pro`` now
answers as ``gemini-3.8-flash``, ``gemini-3.5-flash`` as
``gemini-3.6-flash``). Those are deliberately *not* aliased: results would
be attributed to the wrong model. They are marked ``deprecated`` in
``benchmarks/config/models.yaml`` instead.
"""

from __future__ import annotations

# Logical id or alias -> API model string accepted by google-genai.
_GEMINI_API_ALIASES: dict[str, str] = {
    # Preview id shut down 2026-05-25 -> its GA release.
    "gemini-3.1-flash-lite-preview": "gemini-3.1-flash-lite",
}


def resolve_gemini_model(model: str) -> str:
    """Return the API model string for *model* (strips optional ``models/`` prefix)."""
    name = (model or "").strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    return _GEMINI_API_ALIASES.get(name, name)
