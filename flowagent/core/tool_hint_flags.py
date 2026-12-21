"""Env-flag gating for the per-workflow tool allowlist planner hint (todo T3).

``FLOWAGENT_TOOL_HINT`` (default **on**) controls whether
:meth:`flowagent.core.llm.LLMInterface.generate_workflow_plan` injects
the "Valid tool names for this workflow…" block derived from
``_tool_hint_for_workflow_type``. When off, the LLM receives no
workflow-scoped tool catalogue in the planning prompt.

Read fresh on every call so benchmark harnesses can flip the flag per
cell without restarting the process.
"""

from __future__ import annotations

import os

_FALSE = frozenset({"0", "false", "no", "off"})


def tool_hint_enabled() -> bool:
    raw = os.environ.get("FLOWAGENT_TOOL_HINT")
    if raw is None:
        return True
    return raw.strip().lower() not in _FALSE


_STRICT = frozenset({"strict", "allowlist", "legacy"})


def tool_hint_mode() -> str:
    """Return ``"off"``, ``"strict"`` or ``"auto"`` (default).

    * ``auto``   -- the hint is a binding allowlist only when the prompt
      itself names a primary tool that the matched workflow template
      provides. Otherwise it is advisory: a non-exhaustive list of common
      tools, with the model free to pick any established tool.
    * ``strict`` -- always a binding allowlist (the pre-revision behaviour;
      kept so the earlier benchmark sweeps can be reproduced).
    * ``off``    -- no hint at all.
    """
    raw = os.environ.get("FLOWAGENT_TOOL_HINT")
    if raw is None:
        return "auto"
    val = raw.strip().lower()
    if val in _FALSE:
        return "off"
    if val in _STRICT:
        return "strict"
    return "auto"


_ADVISORY = frozenset({"auto", "advisory", "default_recipe"})


def template_mode() -> str:
    """Return ``"open"`` (default), ``"auto"`` or ``"strict"``.

    ``FLOWAGENT_TEMPLATE_MODE`` controls how a keyword-matched workflow
    template is presented to the planner model.

    * ``open``   -- the template's tool recipe is mandatory when the prompt
      names a compatible primary tool. When the prompt names no tool the
      recipe is not shown at all and the request is planned as a custom
      workflow, so the model chooses the tools from the data type and goal.
    * ``auto``   -- as ``open`` when a tool is named; when none is named the
      recipe is offered as a default that the model should depart from if
      it does not fit. A recipe shown "as a default" still anchors the
      model (a kallisto recipe draws kallisto plans even for a request
      that needs strand-aware gene counts), which is why ``open`` replaced
      it as the default. Also accepted as ``advisory``.
    * ``strict`` -- the recipe is always mandatory (pre-revision behaviour).
    """
    raw = os.environ.get("FLOWAGENT_TEMPLATE_MODE")
    if raw is None:
        return "open"
    val = raw.strip().lower()
    if val in _STRICT:
        return "strict"
    if val in _ADVISORY:
        return "auto"
    return "open"
