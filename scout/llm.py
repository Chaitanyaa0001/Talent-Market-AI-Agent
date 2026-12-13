"""LLM access layer (NVIDIA NIM through langchain-nvidia-ai-endpoints).

Reliability strategy for every structured call:
  1. use the provider's native Pydantic structured-output adapter
  2. fall back to tool calling, then JSON mode and a plain JSON prompt
  3. try the same strategies on the fallback model
Nothing here ever returns unvalidated free text.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from functools import lru_cache
from typing import Sequence, Type, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel

from .config import settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when no model could produce a valid answer. Nodes catch this and degrade gracefully."""


@lru_cache(maxsize=8)
def get_llm(model: str | None = None, max_tokens: int | None = None, temperature: float = 0.0):
    """Build a ChatNVIDIA client. The API key comes from the NVIDIA_API_KEY env var."""
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    model_name = model or settings.nvidia_model
    model_kwargs = {}
    if "nemotron-3.5" in model_name.lower():
        model_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

    return ChatNVIDIA(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens or settings.llm_max_tokens,
        model_kwargs=model_kwargs,
    )


def _model_names() -> list[str]:
    names = [settings.nvidia_model]
    if settings.nvidia_fallback_model and settings.nvidia_fallback_model not in names:
        names.append(settings.nvidia_fallback_model)
    return names


def _is_transient(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("429", "rate limit", "timeout", "timed out", "502", "503", "504",
                                   "connection", "temporarily", "overloaded", "unavailable"))


def _sleep_backoff(attempt: int) -> None:
    time.sleep(min(2 ** attempt, 20) + random.random())


def extract_json(text: str) -> dict:
    """Pull a JSON object out of a model reply (handles ```json fences and stray prose)."""
    cleaned = re.sub(r"```(?:json)?", "", text or "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    return json.loads(cleaned[start:end + 1])


def structured_call(schema: Type[T], messages: Sequence[BaseMessage], *, max_tokens: int | None = None) -> T:
    """Return a validated instance of `schema`, or raise LLMError."""
    last_err: Exception | None = None
    for name in _model_names():
        try:
            model = get_llm(name, max_tokens)
        except Exception as exc:  # missing key, unknown model name...
            last_err = exc
            log.warning("cannot build model %s: %s", name, exc)
            continue

        # Prefer the NVIDIA adapter's response_format/schema fallbacks over
        # manually translating Pydantic schemas into provider-specific fields.
        try:
            reply = model.with_structured_output(schema).invoke(list(messages))
            if reply is None:
                raise ValueError("model returned no structured output")
            return schema.model_validate(reply)
        except Exception as exc:
            last_err = exc
            log.warning("native structured output failed (%s): %s", name, exc)

        # Strategy 1: tool calling, retried on transient errors and invalid arguments.
        for attempt in range(settings.llm_attempts):
            try:
                reply = model.bind_tools([schema], tool_choice="required").invoke(list(messages))
                if not reply.tool_calls:
                    last_err = ValueError("model returned no tool call")
                    log.warning("tool-based structured output failed (%s): %s", name, last_err)
                    break
                return schema.model_validate(reply.tool_calls[0]["args"])
            except Exception as exc:
                last_err = exc
                log.warning("tool-based structured output failed (%s, attempt %d): %s", name, attempt + 1, exc)
                retryable = _is_transient(exc) or isinstance(exc, ValueError)
                if retryable and attempt < settings.llm_attempts - 1:
                    _sleep_backoff(attempt)
                    continue
                break

        # Strategy 2: JSON reply validated by the same schema.
        instruction = HumanMessage(content=(
            "Respond with ONLY one valid JSON object matching this JSON Schema. "
            "No prose, no markdown fences.\nSchema: " + json.dumps(schema.model_json_schema())))
        for json_mode in (True, False):
            try:
                runnable = model.bind(response_format={"type": "json_object"}) if json_mode else model
                reply = runnable.invoke(list(messages) + [instruction])
                return schema.model_validate(extract_json(str(reply.content)))
            except Exception as exc:
                last_err = exc
                log.warning("JSON fallback failed (%s, json_mode=%s): %s", name, json_mode, exc)
    raise LLMError(f"structured call for {schema.__name__} failed: {last_err}")


def invoke_with_tools(tools: list, messages: Sequence[BaseMessage]) -> AIMessage:
    """Let the model decide which tool calls to make. Tries primary then fallback model."""
    last_err: Exception | None = None
    for name in _model_names():
        try:
            model = get_llm(name).bind_tools(tools)
        except Exception as exc:
            last_err = exc
            continue
        for attempt in range(settings.llm_attempts):
            try:
                return model.invoke(list(messages))
            except Exception as exc:
                last_err = exc
                log.warning("tool-calling failed (%s, attempt %d): %s", name, attempt + 1, exc)
                if _is_transient(exc) and attempt < settings.llm_attempts - 1:
                    _sleep_backoff(attempt)
                    continue
                break
    raise LLMError(f"tool-calling failed: {last_err}")  