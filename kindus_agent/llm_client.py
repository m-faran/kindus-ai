"""Tool-calling OpenAI-compatible LLM client with isolated per-instance cooldowns."""

from __future__ import annotations

import copy
import json
import logging
import random
import re
import threading
import time
from typing import Any, Callable, Literal, TypeVar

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

RateLimitKind = Literal["rpm", "rpd", "unknown"]
ToolStripMode = Literal["strict", "strict_and_additional_properties"]

DEFAULT_MODEL_MIN_INTERVAL_S: dict[str, float] = {
    "gemini-helium": 13.0,
    "gemini-4-hydrogen": 13.0,
    "gemini-3.8-flash": 13.0,
    "gemini-3.5-flash-lite": 4.5,
}

_RPD_RE = re.compile(
    r"PerDay|per_day|per day|daily|GenerateRequestsPerDay",
    re.IGNORECASE,
)
_RPM_RE = re.compile(
    r"PerMinute|per_minute|per minute|(?<![A-Za-z])RPM(?![A-Za-z])|"
    r"GenerateRequestsPerMinute|TokensPerMinute|(?<![A-Za-z])TPM(?![A-Za-z])",
    re.IGNORECASE,
)
_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"retryDelay['\":=\s]+(\d+(?:\.\d+)?)s?", re.IGNORECASE)


def classify_rate_limit(exc: Exception) -> tuple[RateLimitKind, str, float | None]:
    """Classify a 429 exception as RPD vs RPM vs unknown and extract short detail + retry delay."""
    raw = " ".join(str(exc).split())
    body = getattr(exc, "body", None)
    search_text = raw
    if body is not None:
        body_str = " ".join(str(body).split())
        if body_str and body_str not in raw:
            search_text = f"{raw} {body_str}".strip()

    detail = raw[:237].rstrip() + "..." if len(raw) > 240 else raw

    kind: RateLimitKind
    if _RPD_RE.search(search_text):
        kind = "rpd"
    elif _RPM_RE.search(search_text):
        kind = "rpm"
    else:
        kind = "unknown"

    retry_delay: float | None = None
    for pattern in (_RETRY_IN_RE, _RETRY_DELAY_RE):
        match = pattern.search(search_text)
        if match:
            try:
                retry_delay = float(match.group(1))
            except ValueError:
                retry_delay = None
            break

    return kind, detail, retry_delay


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
        timeout_seconds: float = 90.0,
        frontier_timeout_seconds: float = 180.0,
        final_fallback_retries: int = 3,
        model_min_interval_s: dict[str, float] | None = None,
        rpm_retries_per_model: int = 2,
        exhausted_models: set[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.cooldown_seconds = cooldown_seconds
        self.timeout_seconds = timeout_seconds
        self.frontier_timeout_seconds = frontier_timeout_seconds
        self.final_fallback_retries = max(1, final_fallback_retries)
        self.rpm_retries_per_model = max(0, int(rpm_retries_per_model))
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self.last_model_used: str | None = None
        if model_min_interval_s is not None:
            self._model_min_interval_s = {
                k: max(0.0, float(v)) for k, v in model_min_interval_s.items()
            }
        elif client is None:
            self._model_min_interval_s = dict(DEFAULT_MODEL_MIN_INTERVAL_S)
        else:
            self._model_min_interval_s = {}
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
        self._last_request_at: dict[str, float] = {}
        self._model_tool_strip_mode: dict[str, ToolStripMode] = {}
        self._exhausted_models: set[str] = (
            exhausted_models if exhausted_models is not None else set()
        )

    @property
    def exhausted_models(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._exhausted_models)

    def reset_cooldowns(self) -> None:
        with self._lock:
            self._cooldown_until.clear()
            self._failure_streak.clear()
            self._exhausted_models.clear()
            self._last_request_at.clear()
            self._model_tool_strip_mode.clear()

    def _min_interval_for(self, candidate: str) -> float:
        if not self._model_min_interval_s:
            return 0.0
        if candidate in self._model_min_interval_s:
            return self._model_min_interval_s[candidate]
        lower = candidate.lower()
        for key, val in self._model_min_interval_s.items():
            if key.lower() == lower:
                return val
        return 0.0

    def _wait_for_pacing_slot(self, candidate: str) -> None:
        min_interval = self._min_interval_for(candidate)
        if min_interval <= 0.0:
            return
        with self._lock:
            now = self._clock()
            last_at = self._last_request_at.get(candidate)
            if last_at is None:
                self._last_request_at[candidate] = now
                wait_s = 0.0
            else:
                next_slot = max(now, last_at + min_interval)
                self._last_request_at[candidate] = next_slot
                wait_s = next_slot - now
        if wait_s > 0.0:
            self._sleep(wait_s)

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

        with self._lock:
            available = [c for c in chain if c not in self._exhausted_models]
        if not available:
            raise RuntimeError(
                f"All {role_label} candidate models are RPD-exhausted for this session: {chain}"
            )

        for idx, candidate in enumerate(available):
            is_last = idx == len(available) - 1
            cooldown_key = (role_label, candidate)
            with self._lock:
                if candidate in self._exhausted_models:
                    if is_last:
                        raise RuntimeError(
                            f"All {role_label} candidate models are RPD-exhausted for this session: {chain}"
                        )
                    continue
                in_cooldown = (
                    not is_last
                    and self._cooldown_until.get(cooldown_key, 0.0) > self._clock()
                )
            if in_cooldown:
                logger.warning(
                    "%s model '%s' is in cooldown; skipping to '%s'.",
                    role_label,
                    candidate,
                    available[idx + 1],
                )
                continue

            min_interval = self._min_interval_for(candidate)
            rpm_retries_done = 0
            fallback_attempts_done = 0
            skip_next_pacing = False
            last_exc: Exception | None = None
            marked_rpd_exhausted = False

            while True:
                if not skip_next_pacing:
                    self._wait_for_pacing_slot(candidate)
                skip_next_pacing = False

                t0 = time.perf_counter()
                try:
                    response = invoke(candidate)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    with self._lock:
                        self._failure_streak.pop(cooldown_key, None)
                        self._cooldown_until.pop(cooldown_key, None)
                        self.last_model_used = candidate
                    return response, candidate, latency_ms
                except (RateLimitError, APITimeoutError, NotFoundError, APIStatusError) as exc:
                    if (
                        isinstance(exc, APIStatusError)
                        and exc.status_code < 500
                        and exc.status_code not in (404, 429)
                    ):
                        raise
                    last_exc = exc

                    is_429 = isinstance(exc, RateLimitError) or (
                        isinstance(exc, APIStatusError) and exc.status_code == 429
                    )
                    if is_429:
                        kind, detail, retry_delay = classify_rate_limit(exc)
                        logger.warning(
                            "%s model '%s' hit 429 (%s): %s",
                            role_label,
                            candidate,
                            kind,
                            detail,
                        )
                        if kind == "rpd":
                            with self._lock:
                                self._exhausted_models.add(candidate)
                                self._failure_streak.pop(cooldown_key, None)
                            marked_rpd_exhausted = True
                            logger.warning(
                                "%s model '%s' daily quota (RPD) exhausted for session; %s",
                                role_label,
                                candidate,
                                "no fallback left."
                                if is_last
                                else f"skipping to '{available[idx + 1]}'.",
                            )
                            break

                        if kind == "rpm":
                            if rpm_retries_done < self.rpm_retries_per_model:
                                wait_s = min(
                                    65.0,
                                    max(retry_delay or 0.0, min_interval or 13.0),
                                )
                                rpm_retries_done += 1
                                logger.warning(
                                    "%s model '%s' RPM throttled; sleeping %.2fs before retry %d/%d.",
                                    role_label,
                                    candidate,
                                    wait_s,
                                    rpm_retries_done,
                                    self.rpm_retries_per_model,
                                )
                                self._sleep(wait_s)
                                with self._lock:
                                    self._last_request_at[candidate] = max(
                                        self._last_request_at.get(candidate, 0.0),
                                        self._clock(),
                                    )
                                skip_next_pacing = True
                                continue
                            break

                    fallback_attempts_done += 1
                    if is_last and fallback_attempts_done < self.final_fallback_retries:
                        delay = min(
                            30.0,
                            (2 ** (fallback_attempts_done - 1)) * 1.5
                            + random.uniform(0.25, 1.0),
                        )
                        self._sleep(delay)
                        continue
                    break

            assert last_exc is not None
            if is_last:
                raise last_exc

            if not marked_rpd_exhausted:
                with self._lock:
                    if isinstance(last_exc, RateLimitError) or (
                        isinstance(last_exc, APIStatusError) and last_exc.status_code == 429
                    ):
                        self._cooldown_until[cooldown_key] = (
                            self._clock() + self.cooldown_seconds
                        )
                        self._failure_streak[cooldown_key] = 0
                    elif isinstance(last_exc, APITimeoutError) or (
                        isinstance(last_exc, APIStatusError) and last_exc.status_code >= 500
                    ):
                        streak = self._failure_streak.get(cooldown_key, 0) + 1
                        self._failure_streak[cooldown_key] = streak
                        if streak >= 2:
                            self._cooldown_until[cooldown_key] = (
                                self._clock() + self.cooldown_seconds
                            )

                logger.warning(
                    "%s model '%s' unavailable (%s); falling back to '%s'.",
                    role_label,
                    candidate,
                    type(last_exc).__name__,
                    available[idx + 1],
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
            applied_mode: ToolStripMode | None = None
            if tools:
                with self._lock:
                    applied_mode = self._model_tool_strip_mode.get(candidate)

            while True:
                if tools:
                    if applied_mode is None:
                        kwargs["tools"] = tools
                    else:
                        kwargs["tools"] = _strip_strict_fields(
                            tools,
                            strip_additional_properties=(
                                applied_mode == "strict_and_additional_properties"
                            ),
                        )
                    kwargs["tool_choice"] = tool_choice

                try:
                    return self.client.chat.completions.create(**kwargs)
                except BadRequestError as exc:
                    if not tools or applied_mode == "strict_and_additional_properties":
                        raise
                    err_lower = str(exc).lower()
                    if "additionalproperties" in err_lower:
                        next_mode: ToolStripMode = "strict_and_additional_properties"
                    elif "strict" in err_lower and applied_mode is None:
                        next_mode = "strict"
                    else:
                        raise
                    with self._lock:
                        existing = self._model_tool_strip_mode.get(candidate)
                        if existing == "strict_and_additional_properties":
                            applied_mode = existing
                        else:
                            self._model_tool_strip_mode[candidate] = next_mode
                            applied_mode = next_mode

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


__all__ = [
    "AgentLLMClient",
    "DEFAULT_MODEL_MIN_INTERVAL_S",
    "LLMToolTurnResult",
    "RateLimitKind",
    "ToolStripMode",
    "classify_rate_limit",
]
