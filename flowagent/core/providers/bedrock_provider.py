"""AWS Bedrock provider via the Bedrock Runtime Converse APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, AsyncIterator, Dict, List, Optional

from .base import LLMProvider, ProviderResponse
from .bedrock_models import resolve_bedrock_model

logger = logging.getLogger(__name__)

_RETRYABLE_ERROR_TOKENS = (
    "throttl",
    "too many requests",
    "timeout",
    "timed out",
    "service unavailable",
    "internalserver",
    "model is getting throttled",
    "request timed out",
)


def _is_retryable(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "throttl" in name or "timeout" in name or "serviceunavailable" in name:
        return True
    return any(tok in text for tok in _RETRYABLE_ERROR_TOKENS)


def _usage_from_response(resp: Dict[str, Any]) -> Dict[str, int]:
    usage = resp.get("usage") or {}
    return {
        "prompt_tokens": int(usage.get("inputTokens") or 0),
        "completion_tokens": int(usage.get("outputTokens") or 0),
    }


def _openai_tools_to_bedrock(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in tools:
        fn = t.get("function", t)
        schema = fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}}
        out.append({
            "toolSpec": {
                "name": fn["name"],
                "description": fn.get("description") or "",
                "inputSchema": {"json": schema},
            }
        })
    return out


def _tool_choice_to_bedrock(tool_choice: Any) -> Optional[Dict[str, Any]]:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, dict):
        # Already Bedrock-shaped or OpenAI-shaped with name.
        if "auto" in tool_choice or "any" in tool_choice or "tool" in tool_choice:
            return tool_choice
        if tool_choice.get("type") == "function":
            name = (tool_choice.get("function") or {}).get("name")
            if name:
                return {"tool": {"name": name}}
        if tool_choice.get("type") == "tool" and tool_choice.get("name"):
            return {"tool": {"name": tool_choice["name"]}}
        return None
    choice = str(tool_choice).lower()
    if choice in ("auto", "none"):
        return {"auto": {}}
    if choice in ("required", "any"):
        return {"any": {}}
    return {"tool": {"name": str(tool_choice)}}


def _split_system(messages: List[Dict[str, Any]]):
    system_parts: List[str] = []
    chat: List[Dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content", "")
            if isinstance(content, list):
                system_parts.append(
                    " ".join(
                        c.get("text", "") if isinstance(c, dict) else str(c)
                        for c in content
                    )
                )
            else:
                system_parts.append(str(content))
        else:
            chat.append(m)
    system = [{"text": "\n".join(system_parts)}] if system_parts else None
    return system, chat


def _assistant_content_from_message(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    content = msg.get("content")
    if isinstance(content, str) and content:
        blocks.append({"text": content})
    elif isinstance(content, list):
        for c in content:
            if isinstance(c, dict) and "text" in c:
                blocks.append({"text": c["text"]})
            elif isinstance(c, str) and c:
                blocks.append({"text": c})
    for tc in msg.get("tool_calls") or []:
        args = tc.get("arguments", tc.get("input", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        blocks.append({
            "toolUse": {
                "toolUseId": tc.get("id") or tc.get("toolUseId") or f"tool_{tc.get('name', 'call')}",
                "name": tc.get("name", ""),
                "input": args if isinstance(args, dict) else {"value": args},
            }
        })
    return blocks or [{"text": ""}]


def _messages_to_bedrock(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI-style chat messages to Bedrock Converse messages."""
    out: List[Dict[str, Any]] = []
    pending_tool_results: List[Dict[str, Any]] = []

    def flush_tool_results() -> None:
        nonlocal pending_tool_results
        if pending_tool_results:
            out.append({"role": "user", "content": pending_tool_results})
            pending_tool_results = []

    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            result_content = msg.get("content", "")
            if not isinstance(result_content, str):
                result_content = json.dumps(result_content)
            pending_tool_results.append({
                "toolResult": {
                    "toolUseId": msg.get("tool_call_id") or msg.get("toolUseId") or "tool_0",
                    "content": [{"text": result_content}],
                }
            })
            continue

        flush_tool_results()

        if role == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                blocks = []
                for c in content:
                    if isinstance(c, dict) and "text" in c:
                        blocks.append({"text": c["text"]})
                    elif isinstance(c, str):
                        blocks.append({"text": c})
                out.append({"role": "user", "content": blocks or [{"text": ""}]})
            else:
                out.append({"role": "user", "content": [{"text": str(content)}]})
        elif role == "assistant":
            out.append({"role": "assistant", "content": _assistant_content_from_message(msg)})
        else:
            # Unknown roles are treated as user text.
            out.append({
                "role": "user",
                "content": [{"text": str(msg.get("content", ""))}],
            })

    flush_tool_results()
    return out


def _parse_output_message(msg: Dict[str, Any]) -> tuple[str, List[Dict[str, Any]]]:
    content_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for block in msg.get("content") or []:
        if "text" in block:
            content_parts.append(block["text"])
        elif "toolUse" in block:
            tu = block["toolUse"]
            tool_calls.append({
                "id": tu.get("toolUseId", ""),
                "name": tu.get("name", ""),
                "arguments": tu.get("input", {}),
            })
    return "".join(content_parts), tool_calls


class BedrockProvider(LLMProvider):
    """Wraps ``boto3`` Bedrock Runtime ``converse`` / ``converse_stream``."""

    def __init__(
        self,
        model: str = "deepseek.v3.2",
        *,
        region: Optional[str] = None,
        profile: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 300.0,
        api_key: Optional[str] = None,  # ignored; AWS credential chain is used
        base_url: Optional[str] = None,  # unused; kept for factory symmetry
        **kwargs: Any,
    ):
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:
            raise ImportError(
                "Install the bedrock optional dependency: pip install 'flowagent[bedrock]'"
            ) from exc

        self.default_model = resolve_bedrock_model(model)
        self._max_retries = max_retries
        self._timeout = timeout
        self.region = (
            region
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        self.profile = profile or os.environ.get("AWS_PROFILE")

        session_kwargs: Dict[str, Any] = {}
        if self.profile:
            session_kwargs["profile_name"] = self.profile
        session = boto3.Session(**session_kwargs)

        config = Config(
            read_timeout=int(timeout),
            connect_timeout=min(60, int(timeout)),
            retries={"max_attempts": 1, "mode": "standard"},
        )
        self.client = session.client(
            "bedrock-runtime",
            region_name=self.region,
            config=config,
        )

    def _model(self, override: Optional[str]) -> str:
        return resolve_bedrock_model(override or self.default_model)

    async def _converse(self, **kwargs: Any) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(max(self._max_retries, 1)):
            try:
                return await asyncio.to_thread(self.client.converse, **kwargs)
            except Exception as exc:
                if _is_retryable(exc) and attempt + 1 < max(self._max_retries, 1):
                    last_err = exc
                    wait = 2 ** attempt
                    logger.warning(
                        "Bedrock transient error (%s); retrying in %ss…",
                        type(exc).__name__,
                        wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                self._raise_friendly(exc)
        raise last_err  # type: ignore[misc]

    @staticmethod
    def _raise_friendly(exc: BaseException) -> None:
        text = str(exc)
        lower = text.lower()
        if "access denied" in lower or "is not authorized" in lower:
            raise PermissionError(
                "Bedrock access denied. Check IAM permissions and model access "
                f"in the Bedrock console. Original error: {exc}"
            ) from exc
        if "validation" in lower and "model" in lower:
            raise ValueError(
                "Invalid or inaccessible Bedrock model id. Confirm the model is "
                f"enabled in your region. Original error: {exc}"
            ) from exc
        raise exc

    def _base_kwargs(
        self,
        *,
        model: Optional[str],
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
    ) -> Dict[str, Any]:
        system, chat = _split_system(messages)
        kwargs: Dict[str, Any] = {
            "modelId": self._model(model),
            "messages": _messages_to_bedrock(chat),
            "inferenceConfig": {
                "temperature": temperature,
                "maxTokens": max_tokens if max_tokens is not None else 4096,
            },
        }
        if system:
            kwargs["system"] = system
        if tools:
            tool_config: Dict[str, Any] = {"tools": _openai_tools_to_bedrock(tools)}
            mapped = _tool_choice_to_bedrock(tool_choice)
            if mapped is not None:
                tool_config["toolChoice"] = mapped
            kwargs["toolConfig"] = tool_config
        return kwargs

    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> ProviderResponse:
        resp = await self._converse(
            **self._base_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        content, _ = _parse_output_message(resp.get("output", {}).get("message", {}))
        return ProviderResponse(
            content=content,
            model=self._model(model),
            usage=_usage_from_response(resp),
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
        resp = await self._converse(
            **self._base_kwargs(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=4096,
                tools=tools,
                tool_choice=tool_choice,
            )
        )
        content, tool_calls = _parse_output_message(
            resp.get("output", {}).get("message", {})
        )
        return ProviderResponse(
            content=content,
            model=self._model(model),
            usage=_usage_from_response(resp),
            tool_calls=tool_calls,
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
        schema_tool = [{
            "type": "function",
            "function": {
                "name": "structured_response",
                "description": "Return a structured JSON response matching the schema.",
                "parameters": response_schema,
            },
        }]
        try:
            resp = await self.chat_with_tools(
                messages,
                schema_tool,
                model=model,
                temperature=temperature,
                tool_choice="structured_response",
            )
            for tc in resp.tool_calls:
                if tc.get("name") == "structured_response":
                    args = tc.get("arguments", {})
                    content = args if isinstance(args, str) else json.dumps(args)
                    return ProviderResponse(
                        content=content,
                        model=resp.model,
                        usage=resp.usage,
                        raw=resp.raw,
                    )
            if resp.content.strip():
                return resp
        except Exception as exc:
            logger.warning(
                "Bedrock structured tool-use failed (%s); falling back to JSON prompt",
                type(exc).__name__,
            )

        # Capability-aware fallback: instruct the model to emit JSON only.
        fallback_messages = list(messages) + [{
            "role": "user",
            "content": (
                "Respond with a single JSON object matching this schema and "
                f"no other text:\n{json.dumps(response_schema)}"
            ),
        }]
        plain = await self.chat(
            fallback_messages, model=model, temperature=temperature,
        )
        return plain

    async def stream(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        kwargs = self._base_kwargs(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=4096,
        )

        def _start_stream():
            return self.client.converse_stream(**kwargs)

        try:
            response = await asyncio.to_thread(_start_stream)
        except Exception as exc:
            self._raise_friendly(exc)
            raise

        stream = response.get("stream")
        if stream is None:
            return

        loop = asyncio.get_event_loop()

        def _next_event(it):
            try:
                return next(it)
            except StopIteration:
                return None

        iterator = iter(stream)
        while True:
            event = await loop.run_in_executor(None, _next_event, iterator)
            if event is None:
                break
            if "contentBlockDelta" in event:
                delta = event["contentBlockDelta"].get("delta") or {}
                text = delta.get("text")
                if text:
                    yield text

    async def aclose(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            result = close()
            if asyncio.iscoroutine(result):
                await result
