"""Tool-calling OpenAI-compatible LLM client with isolated per-instance cooldowns."""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from typing import Any, Callable, TypeVar

from openai import (
    APITimeoutError,
    APIStatusError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, ValidationError

from agent import (
    DEFAULT_MODEL_COOLDOWN_SECONDS,
    LLMConfig,
    parse_first_json_object,
    strip_json_fences,
)
from kindus_agent.types import ToolCallRequest, UsageTelemetry

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMToolTurnResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    tool_calls: list[ToolCallRequest]
    usage: UsageTelemetry
    model_used: str
    finish_reason: str | None = None
    raw_assistant_message: dict[str, Any]


def _dedupe_candidates(candidates: list[str | None]) -> list[str]:
    chain: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in chain:
            chain.append(candidate)
    return chain


def _strip_strict_fields(
    tools: list[dict[str, Any]],
    *,
    strip_additional_properties: bool = False,
) -> list[dict[str, Any]]:
    def _clean_schema(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                k: _clean_schema(v)
                for k, v in node.items()
                if not (strip_additional_properties and k == "additionalProperties")
            }
        if isinstance(node, list):
            return [_clean_schema(item) for item in node]
        return node

    cleaned: list[dict[str, Any]] = []
    for tool in copy.deepcopy(tools):
        fn = tool.get("function")
        if isinstance(fn, dict):
            fn.pop("strict", None)
            if strip_additional_properties and "parameters" in fn:
                fn["parameters"] = _clean_schema(fn["parameters"])
        cleaned.append(tool)
    return cleaned


def _extract_usage(
    response: Any,
    *,
    model: str,
    latency_ms: float,
    slot0_sha256: str,
) -> UsageTelemetry:
    usage = getattr(response, "usage", None)
    if usage is None:
        return UsageTelemetry(model=model, latency_ms=latency_ms, slot0_sha256=slot0_sha256)

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached_raw = (
            details.get("cached_tokens")
            if isinstance(details, dict)
            else getattr(details, "cached_tokens", None)
        )
        cached_tokens = int(cached_raw or 0)
        cached_supported = True
    else:
        cached_tokens = 0
        cached_supported = False

    return UsageTelemetry(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens_supported=cached_supported,
        model=model,
        latency_ms=latency_ms,
        slot0_sha256=slot0_sha256,
    )


def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCallRequest]:
    parsed: list[ToolCallRequest] = []
    for tc in raw_tool_calls or []:
        if isinstance(tc, dict):
            call_id = str(tc.get("id", ""))
            fn = tc.get("function", {}) or {}
            name = str(fn.get("name", ""))
            args = fn.get("arguments", "{}")
            extra_content = tc.get("extra_content")
        else:
            call_id = str(getattr(tc, "id", ""))
            fn = getattr(tc, "function", None)
            name = str(getattr(fn, "name", ""))
            args = getattr(fn, "arguments", "{}")
            extra_content = getattr(tc, "extra_content", None)
            if extra_content is None:
                model_extra = getattr(tc, "model_extra", None)
                if isinstance(model_extra, dict):
                    extra_content = model_extra.get("extra_content")
        args_json = args if isinstance(args, str) else json.dumps(args, sort_keys=True)
        parsed.append(
            ToolCallRequest(
                call_id=call_id,
                name=name,
                arguments_json=args_json,
                extra_content=copy.deepcopy(extra_content) if isinstance(extra_content, dict) else None,
            )
        )
    return parsed


def _parse_model_json(raw_text: str, response_model: type[T]) -> T:
    cleaned = strip_json_fences(raw_text)
    try:
        return response_model.model_validate_json(cleaned)
    except ValidationError:
        obj = parse_first_json_object(cleaned)
        return response_model.model_validate(obj)


class AgentLLMClient:
    """OpenAI-compatible client for sequential tool calling and structured parsing."""

    def __init__(
        self,
        config: LLMConfig,
        client: Any | None = None,
        *,
        cooldown_seconds: float = DEFAULT_MODEL_COOLDOWN_SECONDS,
        timeout_seconds: float = 45.0,
        frontier_timeout_seconds: float = 90.0,
        final_fallback_retries: int = 3,
    ) -> None:
        self.config = config
        self.cooldown_seconds = cooldown_seconds
        self.timeout_seconds = timeout_seconds
        self.frontier_timeout_seconds = frontier_timeout_seconds
        self.final_fallback_retries = max(1, final_fallback_retries)
        self.last_model_used: str | None = None
        self.client = (
            client
            if client is not None
            else OpenAI(
                base_url=config.base_url,
                api_key=config.api_key,
                timeout=timeout_seconds,
                max_retries=0,
            )
        )
        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._failure_streak: dict[tuple[str, str], int] = {}

    def reset_cooldowns(self) -> None:
        self._cooldown_until.clear()
        self._failure_streak.clear()

    def _resolve_timeout(self, candidate: str) -> float:
        lower = candidate.lower()
        if self.timeout_seconds >= 30.0 and any(
            token in lower for token in ("helium", "hydrogen", "pro")
        ):
            return max(self.timeout_seconds, self.frontier_timeout_seconds)
        return self.timeout_seconds

    def default_candidates(self, role_label: str) -> list[str]:
        normalized = role_label.strip().lower()
        if normalized in ("orchestrator", "planner", "lead", "lead_orchestrator"):
            candidates = [
                self.config.planner_model,
                self.config.planner_fallback_model,
                self.config.planner_tertiary_model,
                self.config.model,
            ]
        elif normalized in ("worker", "scene_worker", "repair", "replan"):
            candidates = [
                self.config.repair_escalation_model,
                self.config.repair_escalation_fallback_model,
                self.config.model,
            ]
        else:
            candidates = [self.config.model]
        chain = _dedupe_candidates(candidates)
        return chain or [self.config.model]

    def _run_with_fallback(
        self,
        *,
        role_label: str,
        model_candidates: list[str] | None,
        invoke: Callable[[str], Any],
    ) -> tuple[Any, str, float]:
        chain = (
            _dedupe_candidates(list(model_candidates))
            if model_candidates is not None
            else self.default_candidates(role_label)
        )
        if not chain:
            raise ValueError(f"Empty model candidate chain for role '{role_label}'.")

        for idx, candidate in enumerate(chain):
            is_last = idx == len(chain) - 1
            cooldown_key = (role_label, candidate)
            if not is_last and self._cooldown_until.get(cooldown_key, 0.0) > time.monotonic():
                logger.warning(
                    "%s model '%s' is in cooldown; skipping to '%s'.",
                    role_label,
                    candidate,
                    chain[idx + 1],
                )
                continue

            max_attempts = self.final_fallback_retries if is_last else 1
            last_exc: Exception | None = None

            for attempt in range(max_attempts):
                t0 = time.perf_counter()
                try:
                    response = invoke(candidate)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    self._failure_streak.pop(cooldown_key, None)
                    self._cooldown_until.pop(cooldown_key, None)
                    self.last_model_used = candidate
                    return response, candidate, latency_ms
                except (RateLimitError, APITimeoutError, NotFoundError, APIStatusError) as exc:
                    if isinstance(exc, APIStatusError) and exc.status_code < 500 and exc.status_code not in (404, 429):
                        raise
                    last_exc = exc
                    if is_last and attempt < max_attempts - 1:
                        delay = min(30.0, (2 ** attempt) * 1.5 + random.uniform(0.25, 1.0))
                        time.sleep(delay)
                        continue
                    break

            assert last_exc is not None
            if is_last:
                raise last_exc

            if isinstance(last_exc, RateLimitError) or (
                isinstance(last_exc, APIStatusError) and last_exc.status_code == 429
            ):
                self._cooldown_until[cooldown_key] = time.monotonic() + self.cooldown_seconds
                self._failure_streak[cooldown_key] = 0
            elif isinstance(last_exc, APITimeoutError) or (
                isinstance(last_exc, APIStatusError) and last_exc.status_code >= 500
            ):
                streak = self._failure_streak.get(cooldown_key, 0) + 1
                self._failure_streak[cooldown_key] = streak
                if streak >= 2:
                    self._cooldown_until[cooldown_key] = time.monotonic() + self.cooldown_seconds

            logger.warning(
                "%s model '%s' unavailable (%s); falling back to '%s'.",
                role_label,
                candidate,
                type(last_exc).__name__,
                chain[idx + 1],
            )

        raise RuntimeError(f"Exhausted {role_label} candidate chain: {chain}")

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        role_label: str = "Agent",
        model_candidates: list[str] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        temperature: float = 0.2,
        slot0_sha256: str = "",
    ) -> LLMToolTurnResult:
        def _invoke(candidate: str) -> Any:
            kwargs: dict[str, Any] = {
                "model": candidate,
                "messages": messages,
                "temperature": temperature,
                "timeout": self._resolve_timeout(candidate),
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice

            try:
                return self.client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                err_lower = str(exc).lower()
                if tools and ("strict" in err_lower or "additionalproperties" in err_lower):
                    kwargs["tools"] = _strip_strict_fields(
                        tools,
                        strip_additional_properties="additionalproperties" in err_lower,
                    )
                    return self.client.chat.completions.create(**kwargs)
                raise

        response, model_used, latency_ms = self._run_with_fallback(
            role_label=role_label,
            model_candidates=model_candidates,
            invoke=_invoke,
        )
        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None) or ""
        tool_calls = _parse_tool_calls(getattr(message, "tool_calls", None))

        raw_assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            serialized_calls: list[dict[str, Any]] = []
            for tc in tool_calls:
                entry: dict[str, Any] = {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                if tc.extra_content is not None:
                    entry["extra_content"] = copy.deepcopy(tc.extra_content)
                serialized_calls.append(entry)
            raw_assistant_message["tool_calls"] = serialized_calls

        usage = _extract_usage(
            response,
            model=model_used,
            latency_ms=latency_ms,
            slot0_sha256=slot0_sha256,
        )
        return LLMToolTurnResult(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            model_used=model_used,
            finish_reason=getattr(choice, "finish_reason", None),
            raw_assistant_message=raw_assistant_message,
        )

    def parse_structured(
        self,
        messages: list[dict[str, Any]],
        response_model: type[T],
        *,
        role_label: str = "Agent",
        model_candidates: list[str] | None = None,
        temperature: float = 0.1,
        slot0_sha256: str = "",
    ) -> tuple[T, UsageTelemetry]:
        def _invoke(candidate: str) -> Any:
            call_timeout = self._resolve_timeout(candidate)
            parse_fn = getattr(self.client.chat.completions, "parse", None)
            if callable(parse_fn):
                try:
                    return parse_fn(
                        model=candidate,
                        messages=messages,
                        response_format=response_model,
                        temperature=temperature,
                        timeout=call_timeout,
                    )
                except BadRequestError:
                    pass
            return self.client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=temperature,
                timeout=call_timeout,
            )

        response, model_used, latency_ms = self._run_with_fallback(
            role_label=role_label,
            model_candidates=model_candidates,
            invoke=_invoke,
        )
        choice = response.choices[0]
        message = choice.message
        parsed_obj = getattr(message, "parsed", None)
        if parsed_obj is not None:
            model_instance = (
                parsed_obj
                if isinstance(parsed_obj, response_model)
                else response_model.model_validate(parsed_obj)
            )
        else:
            content = getattr(message, "content", None) or ""
            model_instance = _parse_model_json(content, response_model)

        usage = _extract_usage(
            response,
            model=model_used,
            latency_ms=latency_ms,
            slot0_sha256=slot0_sha256,
        )
        return model_instance, usage


__all__ = ["AgentLLMClient", "LLMToolTurnResult"]
