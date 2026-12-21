"""Anthropic provider (Claude 4 and Claude 5 families)."""

import asyncio
import re
import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)

TOOL_CHOICE_MAP = {
    "auto": {"type": "auto"},
    "required": {"type": "any"},
    "none": {"type": "auto"},
}


class AnthropicProvider(LLMProvider):
    """Wraps the ``anthropic`` async client."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-5-5",
        max_retries: int = 3,
        timeout: float = 120.0,
    ):
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "Install the anthropic package: pip install anthropic"
            )
        self.default_model = model
        self._max_retries = max_retries
        self.client = AsyncAnthropic(api_key=api_key, timeout=timeout)

    def _model(self, override: Optional[str]) -> str:
        return override or self.default_model

    # Claude 4.x-and-later ids look like ``claude-<family>-<major>[-<minor>]``;
    # a trailing 8-digit date (``claude-opus-4-20250514``) is not a minor.
    _MODEL_RE = re.compile(r"^claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2})(?!\d))?")

    @classmethod
    def _family_version(cls, model: str):
        """Return ``(family, major, minor)`` or ``None`` for pre-4 style ids."""
        m = cls._MODEL_RE.match((model or "").lower().strip())
        if not m:
            return None
        return m.group(1), int(m.group(2)), int(m.group(3) or 0)

    @classmethod
    def _accepts_temperature(cls, model: str) -> bool:
        """Whether a custom ``temperature`` may be sent.

        The API returns 400 for non-default sampling parameters on Opus 4.7
        and every later model (all of Claude 5, including Fable). Opus 4.5
        and 4.6 are also excluded, as they always have been here, so runs
        on those models stay comparable with earlier results.
        """
        parsed = cls._family_version(model)
        if parsed is None:
            return True
        family, major, minor = parsed
        if family in ("fable", "mythos") or major >= 5:
            return False
        if family == "opus" and (major, minor) >= (4, 5):
            return False
        return True

    @classmethod
    def _thinks_by_default(cls, model: str) -> bool:
        """Claude 5 models think unless told otherwise; 4.x models do not."""
        parsed = cls._family_version(model)
        if parsed is None:
            return False
        family, major, _ = parsed
        return family in ("fable", "mythos") or major >= 5

    @classmethod
    def _default_max_tokens(cls, model: str) -> int:
        """Output budget for one call.

        16,000 for every Claude 4-or-later model. The earlier 4,096 default
        cut long workflow plans off mid-JSON on Claude 4.x (a 40-step plan
        needs 5-12k tokens), leaving an empty plan after three truncated
        attempts; and on models that think by default the thinking tokens
        count toward the same budget. Pre-4 ids keep 4,096, their API limit.
        """
        return 16000 if cls._family_version(model) is not None else 4096

    @staticmethod
    def _split_system(messages: List[Dict[str, str]]):
        """Separate system messages (Anthropic uses a top-level ``system`` param)."""
        system_parts: List[str] = []
        chat: List[Dict[str, str]] = []
        for m in messages:
            if m["role"] == "system":
                system_parts.append(m["content"])
            else:
                chat.append(m)
        return "\n".join(system_parts) if system_parts else None, chat

    async def _call_with_retry(self, **kwargs) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(max(self._max_retries, 1)):
            try:
                return await self.client.messages.create(**kwargs)
            except Exception as exc:
                if "rate" in str(exc).lower() or "overloaded" in str(exc).lower():
                    last_err = exc
                    wait = 2 ** attempt
                    logger.warning("Anthropic rate-limited, retrying in %ss…", wait)
                    await asyncio.sleep(wait)
                else:
                    raise
        raise last_err  # type: ignore[misc]

    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> ProviderResponse:
        system, chat_msgs = self._split_system(messages)
        resolved_model = self._model(model)
        kwargs: Dict[str, Any] = {
            "model": resolved_model,
            "messages": chat_msgs,
            "max_tokens": max_tokens if max_tokens is not None else self._default_max_tokens(resolved_model),
        }
        if self._accepts_temperature(resolved_model):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system

        resp = await self._call_with_retry(**kwargs)
        content = "".join(
            block.text for block in resp.content if hasattr(block, "text")
        )
        return ProviderResponse(
            content=content,
            model=resp.model,
            usage={
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
            },
            raw=resp,
        )

    async def chat_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        tool_choice: str = "auto",
    ) -> ProviderResponse:
        system, chat_msgs = self._split_system(messages)
        anthropic_tools = []
        for t in tools:
            fn = t.get("function", t)
            anthropic_tools.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {}),
            })

        resolved_model = self._model(model)
        kwargs: Dict[str, Any] = {
            "model": resolved_model,
            "messages": chat_msgs,
            "tools": anthropic_tools,
            "max_tokens": self._default_max_tokens(resolved_model),
        }
        if self._accepts_temperature(resolved_model):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system
        tc = TOOL_CHOICE_MAP.get(tool_choice, {"type": tool_choice})
        kwargs["tool_choice"] = tc

        resp = await self._call_with_retry(**kwargs)
        content_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for block in resp.content:
            if hasattr(block, "text"):
                content_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "arguments": block.input,
                })

        return ProviderResponse(
            content="".join(content_parts),
            model=resp.model,
            usage={
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
            },
            tool_calls=tool_calls,
            raw=resp,
        )

    @classmethod
    def _strict_schema(cls, schema: Any) -> Any:
        """Native structured output requires closed objects."""
        if isinstance(schema, dict):
            out = {k: cls._strict_schema(v) for k, v in schema.items() if k != "title"}
            if out.get("type") == "object":
                out.setdefault("additionalProperties", False)
            return out
        if isinstance(schema, list):
            return [cls._strict_schema(v) for v in schema]
        return schema

    async def _chat_structured_native(
        self,
        messages: List[Dict[str, str]],
        response_schema: Dict[str, Any],
        *,
        model: str,
    ) -> ProviderResponse:
        """Structured output through ``output_config.format`` (JSON schema)."""
        system, chat_msgs = self._split_system(messages)
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": chat_msgs,
            "max_tokens": self._default_max_tokens(model),
            # Passed as extra_body so SDK versions that predate the typed
            # ``output_config`` argument still send it.
            "extra_body": {
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": self._strict_schema(response_schema),
                    },
                },
            },
        }
        if system:
            kwargs["system"] = system
        resp = await self._call_with_retry(**kwargs)
        content = "".join(
            block.text for block in resp.content
            if getattr(block, "type", None) == "text"
        )
        return ProviderResponse(
            content=content,
            model=resp.model,
            usage={
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
            },
            raw=resp,
        )

    async def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_schema: Dict[str, Any],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> ProviderResponse:
        resolved = self._model(model)
        if self._thinks_by_default(resolved):
            # Claude 5 models think before answering, and several of them
            # (Fable 5.1/5.2, Opus 5.5, Sonnet 5.5) reject the forced
            # ``tool_choice`` used below. Use native structured output.
            return await self._chat_structured_native(
                messages, response_schema, model=resolved,
            )
        schema_tool = {
            "name": "structured_response",
            "description": "Return a structured JSON response matching the schema.",
            "input_schema": response_schema,
        }
        system, chat_msgs = self._split_system(messages)
        resolved_model = self._model(model)
        kwargs: Dict[str, Any] = {
            "model": resolved_model,
            "messages": chat_msgs,
            "tools": [schema_tool],
            "tool_choice": {"type": "tool", "name": "structured_response"},
            "max_tokens": self._default_max_tokens(resolved_model),
        }
        if self._accepts_temperature(resolved_model):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system

        resp = await self._call_with_retry(**kwargs)
        content = ""
        for block in resp.content:
            if block.type == "tool_use" and block.name == "structured_response":
                content = json.dumps(block.input)
                break

        return ProviderResponse(
            content=content,
            model=resp.model,
            usage={
                "prompt_tokens": resp.usage.input_tokens,
                "completion_tokens": resp.usage.output_tokens,
            },
            raw=resp,
        )

    async def stream(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        system, chat_msgs = self._split_system(messages)
        resolved_model = self._model(model)
        kwargs: Dict[str, Any] = {
            "model": resolved_model,
            "messages": chat_msgs,
            "max_tokens": self._default_max_tokens(resolved_model),
        }
        if self._accepts_temperature(resolved_model):
            kwargs["temperature"] = temperature
        if system:
            kwargs["system"] = system

        async with self.client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text
