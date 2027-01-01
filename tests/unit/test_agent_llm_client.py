"""Unit tests for AgentLLMClient tool calling, telemetry, cooldowns, and structured parsing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIStatusError, APITimeoutError, BadRequestError, RateLimitError
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
from pydantic import BaseModel

import agent as legacy_agent
from agent import LLMConfig
from kindus_agent import AgentLLMClient, ToolCallRequest
from kindus_agent.llm_client import (
    DEFAULT_MODEL_MIN_INTERVAL_S,
    classify_rate_limit,
)

pytestmark = pytest.mark.unit


class _SampleDecision(BaseModel):
    action: str
    confidence: float


def _make_config() -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="coder-fallback",
        planner_model="planner-primary",
        planner_fallback_model="planner-secondary",
        planner_tertiary_model="planner-tertiary",
        repair_model="coder-fallback",
        repair_escalation_model="worker-primary",
        repair_escalation_fallback_model="worker-secondary",
    )


def _http_error(cls: type[APIStatusError], status_code: int, message: str = "error") -> APIStatusError:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(status_code=status_code, request=request)
    return cls(message=message, response=response, body={"error": {"message": message}})


def _timeout_error() -> APITimeoutError:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return APITimeoutError(request=request)


def _fake_completion(
    *,
    content: str = "",
    tool_calls: list[Any] | None = None,
    usage: Any = None,
    finish_reason: str = "stop",
    parsed: Any = None,
) -> Any:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, parsed=parsed)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class _FakeCompletions:
    def __init__(self, create_handler=None, parse_handler=None) -> None:
        self._create_handler = create_handler
        self._parse_handler = parse_handler
        self.create_calls: list[dict[str, Any]] = []
        self.parse_calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.create_calls.append(kwargs)
        assert self._create_handler is not None
        return self._create_handler(kwargs)

    def parse(self, **kwargs: Any) -> Any:
        self.parse_calls.append(kwargs)
        assert self._parse_handler is not None
        return self._parse_handler(kwargs)


def _fake_client(create_handler=None, parse_handler=None) -> tuple[Any, _FakeCompletions]:
    completions = _FakeCompletions(create_handler=create_handler, parse_handler=parse_handler)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def test_chat_with_tools_parses_tool_calls_and_cached_tokens_telemetry() -> None:
    tool_call = ChatCompletionMessageToolCall(
        id="call_abc123",
        type="function",
        function=Function(name="search_curriculum", arguments='{"query":"Hooke law"}'),
    )
    usage = CompletionUsage(
        prompt_tokens=2400,
        completion_tokens=120,
        total_tokens=2520,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=1800),
    )
    fake_sdk, completions = _fake_client(
        create_handler=lambda _: _fake_completion(
            content="Searching OpenStax first.",
            tool_calls=[tool_call],
            usage=usage,
            finish_reason="tool_calls",
        )
    )
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    result = llm.chat_with_tools(
        messages=[{"role": "system", "content": "System"}, {"role": "user", "content": "Go"}],
        tools=[{"type": "function", "function": {"name": "search_curriculum", "parameters": {}}}],
        role_label="Orchestrator",
        slot0_sha256="deadbeef",
    )

    assert result.model_used == "planner-primary"
    assert result.content == "Searching OpenStax first."
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == [
        ToolCallRequest(
            call_id="call_abc123",
            name="search_curriculum",
            arguments_json='{"query":"Hooke law"}',
        )
    ]
    assert result.raw_assistant_message["role"] == "assistant"
    assert result.raw_assistant_message["tool_calls"][0]["id"] == "call_abc123"
    assert result.usage.prompt_tokens == 2400
    assert result.usage.cached_tokens == 1800
    assert result.usage.completion_tokens == 120
    assert result.usage.total_tokens == 2520
    assert result.usage.cached_tokens_supported is True
    assert result.usage.model == "planner-primary"
    assert result.usage.slot0_sha256 == "deadbeef"
    assert completions.create_calls[0]["model"] == "planner-primary"


def test_chat_with_tools_handles_missing_prompt_tokens_details() -> None:
    usage = CompletionUsage(prompt_tokens=500, completion_tokens=50, total_tokens=550)
    fake_sdk, _ = _fake_client(
        create_handler=lambda _: _fake_completion(content="Done.", usage=usage)
    )
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    result = llm.chat_with_tools(
        messages=[{"role": "user", "content": "Hello"}],
        role_label="Worker",
    )

    assert result.model_used == "worker-primary"
    assert result.tool_calls == []
    assert "tool_calls" not in result.raw_assistant_message
    assert result.usage.cached_tokens == 0
    assert result.usage.cached_tokens_supported is False


def test_rate_limit_429_triggers_isolated_cooldown_without_mutating_legacy_agent() -> None:
    legacy_agent.reset_model_cooldowns()
    calls: list[str] = []

    def handler(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls.append(model)
        if model == "planner-primary":
            raise _http_error(RateLimitError, 429, "quota exceeded")
        return _fake_completion(content=f"ok from {model}")

    fake_sdk, _ = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk, cooldown_seconds=60.0)

    first = llm.chat_with_tools(messages=[{"role": "user", "content": "1"}], role_label="Planner")
    second = llm.chat_with_tools(messages=[{"role": "user", "content": "2"}], role_label="Planner")

    assert first.model_used == "planner-secondary"
    assert second.model_used == "planner-secondary"
    assert calls == ["planner-primary", "planner-secondary", "planner-secondary"]
    assert legacy_agent._MODEL_COOLDOWN_UNTIL == {}

    llm.reset_cooldowns()
    third = llm.chat_with_tools(messages=[{"role": "user", "content": "3"}], role_label="Planner")
    assert third.model_used == "planner-secondary"
    assert calls == [
        "planner-primary",
        "planner-secondary",
        "planner-secondary",
        "planner-primary",
        "planner-secondary",
    ]


def test_two_streak_503_or_timeout_triggers_cooldown() -> None:
    calls: list[str] = []
    primary_failures = [
        _http_error(APIStatusError, 503, "service unavailable"),
        _timeout_error(),
    ]

    def handler(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls.append(model)
        if model == "worker-primary":
            raise primary_failures.pop(0)
        return _fake_completion(content=f"served by {model}")

    fake_sdk, _ = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk, cooldown_seconds=60.0)

    r1 = llm.chat_with_tools(messages=[{"role": "user", "content": "1"}], role_label="Worker")
    r2 = llm.chat_with_tools(messages=[{"role": "user", "content": "2"}], role_label="Worker")
    r3 = llm.chat_with_tools(messages=[{"role": "user", "content": "3"}], role_label="Worker")

    assert [r1.model_used, r2.model_used, r3.model_used] == [
        "worker-secondary",
        "worker-secondary",
        "worker-secondary",
    ]
    assert calls == [
        "worker-primary",
        "worker-secondary",
        "worker-primary",
        "worker-secondary",
        "worker-secondary",
    ]


def test_chat_with_tools_strips_strict_and_additional_properties_on_bad_request() -> None:
    def handler(kwargs: dict[str, Any]) -> Any:
        tool_fn = kwargs["tools"][0]["function"]
        if "strict" in tool_fn or "additionalProperties" in tool_fn["parameters"]:
            raise _http_error(
                BadRequestError,
                400,
                "Invalid schema: strict and additionalProperties are not supported",
            )
        return _fake_completion(content="Recovered after stripping strict.")

    fake_sdk, completions = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "validate_scene_code",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"code": {"type": "string"}},
                },
            },
        }
    ]
    result = llm.chat_with_tools(
        messages=[{"role": "user", "content": "Check"}],
        tools=tools,
        role_label="Worker",
    )

    assert result.content == "Recovered after stripping strict."
    assert len(completions.create_calls) == 2
    assert "strict" not in completions.create_calls[1]["tools"][0]["function"]
    assert "additionalProperties" not in completions.create_calls[1]["tools"][0]["function"]["parameters"]


def test_parse_structured_native_parse_and_bad_request_json_fallback() -> None:
    usage = CompletionUsage(
        prompt_tokens=300,
        completion_tokens=40,
        total_tokens=340,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=150),
    )

    native_sdk, _ = _fake_client(
        parse_handler=lambda _: _fake_completion(
            parsed=_SampleDecision(action="render", confidence=0.95),
            usage=usage,
        )
    )
    llm_native = AgentLLMClient(_make_config(), client=native_sdk)
    decision, telemetry = llm_native.parse_structured(
        messages=[{"role": "user", "content": "Decide"}],
        response_model=_SampleDecision,
        role_label="Orchestrator",
        slot0_sha256="hash1",
    )
    assert decision == _SampleDecision(action="render", confidence=0.95)
    assert telemetry.cached_tokens == 150
    assert telemetry.cached_tokens_supported is True
    assert telemetry.slot0_sha256 == "hash1"

    fallback_sdk, completions = _fake_client(
        parse_handler=lambda _: (_ for _ in ()).throw(
            _http_error(BadRequestError, 400, "response_format json_schema unsupported")
        ),
        create_handler=lambda _: _fake_completion(
            content='```json\n{"action": "reflect", "confidence": 0.8}\n```',
            usage=CompletionUsage(prompt_tokens=200, completion_tokens=25, total_tokens=225),
        ),
    )
    llm_fallback = AgentLLMClient(_make_config(), client=fallback_sdk)
    decision_fb, telemetry_fb = llm_fallback.parse_structured(
        messages=[{"role": "user", "content": "Decide"}],
        response_model=_SampleDecision,
        role_label="Worker",
    )
    assert decision_fb == _SampleDecision(action="reflect", confidence=0.8)
    assert telemetry_fb.prompt_tokens == 200
    assert telemetry_fb.cached_tokens_supported is False
    assert len(completions.parse_calls) == 1
    assert len(completions.create_calls) == 1


def test_default_candidates_deduplicates_per_role() -> None:
    cfg = _make_config()
    llm = AgentLLMClient(cfg, client=SimpleNamespace())
    assert llm.default_candidates("Orchestrator") == [
        "planner-primary",
        "planner-secondary",
        "planner-tertiary",
        "coder-fallback",
    ]
    assert llm.default_candidates("Worker") == [
        "worker-primary",
        "worker-secondary",
        "coder-fallback",
    ]
    assert llm.default_candidates("Agent") == ["coder-fallback"]


def test_resolve_timeout_extends_frontier_models_and_keeps_flash_fast() -> None:
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-helium",
        planner_fallback_model="gemini-4-hydrogen",
        planner_tertiary_model="gemini-3.8-flash",
    )
    fake_sdk, completions = _fake_client(
        create_handler=lambda _: _fake_completion(content="ok"),
        parse_handler=lambda _: _fake_completion(
            parsed=_SampleDecision(action="plan", confidence=0.9)
        ),
    )
    llm = AgentLLMClient(cfg, client=fake_sdk, timeout_seconds=45.0, frontier_timeout_seconds=90.0)

    llm.chat_with_tools(
        messages=[{"role": "user", "content": "plan"}],
        role_label="Orchestrator",
        model_candidates=["gemini-helium"],
    )
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "pro"}],
        role_label="Orchestrator",
        model_candidates=["gemini-2.5-pro"],
    )
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "code"}],
        role_label="SceneWorker",
        model_candidates=["gemini-3.5-flash-lite"],
    )
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "flash"}],
        role_label="SceneWorker",
        model_candidates=["gemini-3.8-flash"],
    )
    llm.parse_structured(
        messages=[{"role": "user", "content": "parse"}],
        response_model=_SampleDecision,
        model_candidates=["gemini-4-hydrogen"],
    )

    assert completions.create_calls[0]["timeout"] == 90.0
    assert completions.create_calls[1]["timeout"] == 90.0
    assert completions.create_calls[2]["timeout"] == 45.0
    assert completions.create_calls[3]["timeout"] == 45.0
    assert completions.parse_calls[0]["timeout"] == 90.0

    short_llm = AgentLLMClient(cfg, client=fake_sdk, timeout_seconds=10.0, frontier_timeout_seconds=90.0)
    short_llm.chat_with_tools(
        messages=[{"role": "user", "content": "short"}],
        role_label="Orchestrator",
        model_candidates=["gemini-helium"],
    )
    assert completions.create_calls[4]["timeout"] == 10.0


def test_classify_rate_limit_parses_rpd_rpm_unknown_and_retry_delay() -> None:
    rpd_exc = _http_error(
        RateLimitError,
        429,
        "Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel. Please retry in 3600s.",
    )
    kind, detail, delay = classify_rate_limit(rpd_exc)
    assert kind == "rpd"
    assert delay == 3600.0
    assert "\n" not in detail
    assert len(detail) <= 240

    rpm_exc = _http_error(
        RateLimitError,
        429,
        'Rate limit hit: GenerateRequestsPerMinute exceeded. {"retryDelay": "19.5s"}',
    )
    kind, detail, delay = classify_rate_limit(rpm_exc)
    assert kind == "rpm"
    assert delay == 19.5
    assert "GenerateRequestsPerMinute" in detail

    tpm_exc = _http_error(RateLimitError, 429, "TokensPerMinute limit reached; retry in 8s")
    kind, _, delay = classify_rate_limit(tpm_exc)
    assert kind == "rpm"
    assert delay == 8.0

    long_unknown = _http_error(RateLimitError, 429, "generic limit\n" + ("x" * 400))
    kind, detail, delay = classify_rate_limit(long_unknown)
    assert kind == "unknown"
    assert delay is None
    assert "\n" not in detail
    assert len(detail) <= 240
    assert detail.endswith("...")


def test_per_model_rpm_pacing_enforces_intervals_with_fake_clock() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 4))
        now[0] += dt

    fake_sdk, _ = _fake_client(create_handler=lambda _: _fake_completion(content="ok"))
    llm = AgentLLMClient(
        _make_config(),
        client=fake_sdk,
        model_min_interval_s=DEFAULT_MODEL_MIN_INTERVAL_S,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )

    for model, expected_gap in (
        ("gemini-helium", 13.0),
        ("gemini-4-hydrogen", 13.0),
        ("gemini-3.8-flash", 13.0),
        ("gemini-3.5-flash-lite", 4.5),
    ):
        sleeps.clear()
        llm.chat_with_tools(
            messages=[{"role": "user", "content": "1"}],
            model_candidates=[model],
        )
        assert sleeps == []
        now[0] += 1.0
        llm.chat_with_tools(
            messages=[{"role": "user", "content": "2"}],
            model_candidates=[model],
        )
        assert sleeps == [pytest.approx(expected_gap - 1.0, abs=1e-3)]


def test_rpm_429_sleeps_and_retries_same_model_before_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = [50.0]
    sleeps: list[float] = []
    calls: list[str] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 3))
        now[0] += dt

    attempts_for_primary = [0]

    def handler(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls.append(model)
        if model == "gemini-4-hydrogen":
            attempts_for_primary[0] += 1
            if attempts_for_primary[0] <= 2:
                raise _http_error(
                    RateLimitError,
                    429,
                    "Quota exceeded: GenerateRequestsPerMinute. Please retry in 18s.",
                )
        return _fake_completion(content=f"ok from {model}")

    fake_sdk, _ = _fake_client(create_handler=handler)
    llm = AgentLLMClient(
        _make_config(),
        client=fake_sdk,
        model_min_interval_s=DEFAULT_MODEL_MIN_INTERVAL_S,
        rpm_retries_per_model=2,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )

    with caplog.at_level(logging.WARNING, logger="kindus_agent.llm_client"):
        res = llm.chat_with_tools(
            messages=[{"role": "user", "content": "hello"}],
            role_label="SceneWorker",
            model_candidates=["gemini-4-hydrogen", "gemini-3.8-flash"],
        )

    assert res.model_used == "gemini-4-hydrogen"
    assert calls == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-4-hydrogen"]
    assert sleeps == [18.0, 18.0]
    assert "gemini-4-hydrogen" not in llm.exhausted_models
    assert any("hit 429 (rpm)" in rec.message and "GenerateRequestsPerMinute" in rec.message for rec in caplog.records)

    calls.clear()
    sleeps.clear()

    def always_rpm_primary(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls.append(model)
        if model == "gemini-4-hydrogen":
            raise _http_error(RateLimitError, 429, "PerMinute limit hit, retry in 90s")
        return _fake_completion(content=f"served by {model}")

    fake_sdk2, _ = _fake_client(create_handler=always_rpm_primary)
    llm2 = AgentLLMClient(
        _make_config(),
        client=fake_sdk2,
        model_min_interval_s=DEFAULT_MODEL_MIN_INTERVAL_S,
        rpm_retries_per_model=2,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    res2 = llm2.chat_with_tools(
        messages=[{"role": "user", "content": "hello"}],
        role_label="SceneWorker",
        model_candidates=["gemini-4-hydrogen", "gemini-3.8-flash"],
    )
    assert res2.model_used == "gemini-3.8-flash"
    assert calls == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert sleeps == [65.0, 65.0]


def test_rpd_429_marks_model_exhausted_for_session_and_skips_subsequent_calls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = [10.0]
    sleeps: list[float] = []
    calls: list[str] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def handler(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls.append(model)
        if model == "gemini-helium":
            raise _http_error(
                RateLimitError,
                429,
                "Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel (daily limit).",
            )
        return _fake_completion(content=f"ok from {model}")

    fake_sdk, _ = _fake_client(create_handler=handler)
    llm = AgentLLMClient(
        _make_config(),
        client=fake_sdk,
        cooldown_seconds=30.0,
        model_min_interval_s=DEFAULT_MODEL_MIN_INTERVAL_S,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )

    with caplog.at_level(logging.WARNING, logger="kindus_agent.llm_client"):
        first = llm.chat_with_tools(
            messages=[{"role": "user", "content": "plan 1"}],
            role_label="LeadOrchestrator",
            model_candidates=["gemini-helium", "gemini-4-hydrogen"],
        )

    assert first.model_used == "gemini-4-hydrogen"
    assert calls == ["gemini-helium", "gemini-4-hydrogen"]
    assert sleeps == []
    assert "gemini-helium" in llm.exhausted_models
    assert any("hit 429 (rpd)" in rec.message and "GenerateRequestsPerDay" in rec.message for rec in caplog.records)
    assert any("daily quota (RPD) exhausted for session" in rec.message for rec in caplog.records)

    now[0] += 500.0
    second = llm.chat_with_tools(
        messages=[{"role": "user", "content": "plan 2"}],
        role_label="LeadOrchestrator",
        model_candidates=["gemini-helium", "gemini-4-hydrogen"],
    )
    assert second.model_used == "gemini-4-hydrogen"
    assert calls == ["gemini-helium", "gemini-4-hydrogen", "gemini-4-hydrogen"]

    with pytest.raises(RuntimeError, match="RPD-exhausted"):
        llm.chat_with_tools(
            messages=[{"role": "user", "content": "plan 3"}],
            role_label="LeadOrchestrator",
            model_candidates=["gemini-helium"],
        )


def test_default_pacing_enabled_only_for_real_client_or_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 4))
        now[0] += dt

    fake_sdk, _ = _fake_client(create_handler=lambda _: _fake_completion(content="ok"))
    injected_llm = AgentLLMClient(
        _make_config(),
        client=fake_sdk,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    for model in ("gemini-helium", "gemini-3.5-flash-lite"):
        injected_llm.chat_with_tools(
            messages=[{"role": "user", "content": "1"}],
            model_candidates=[model],
        )
        now[0] += 1.0
        injected_llm.chat_with_tools(
            messages=[{"role": "user", "content": "2"}],
            model_candidates=[model],
        )
    assert sleeps == []

    monkeypatch.setattr("kindus_agent.llm_client.OpenAI", lambda **_kw: fake_sdk)
    real_llm = AgentLLMClient(
        _make_config(),
        client=None,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    for model, expected_gap in (
        ("gemini-helium", 13.0),
        ("gemini-4-hydrogen", 13.0),
        ("gemini-3.8-flash", 13.0),
        ("gemini-3.5-flash-lite", 4.5),
    ):
        sleeps.clear()
        real_llm.chat_with_tools(
            messages=[{"role": "user", "content": "1"}],
            model_candidates=[model],
        )
        assert sleeps == []
        now[0] += 1.0
        real_llm.chat_with_tools(
            messages=[{"role": "user", "content": "2"}],
            model_candidates=[model],
        )
        assert sleeps == [pytest.approx(expected_gap - 1.0, abs=1e-3)]


def test_default_timeouts_match_workflow_repair_budget() -> None:
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-helium",
        planner_fallback_model="gemini-4-hydrogen",
        planner_tertiary_model="gemini-3.8-flash",
    )
    fake_sdk, completions = _fake_client(create_handler=lambda _: _fake_completion(content="ok"))
    llm = AgentLLMClient(cfg, client=fake_sdk)

    assert llm.timeout_seconds == 90.0
    assert llm.frontier_timeout_seconds == 180.0

    llm.chat_with_tools(
        messages=[{"role": "user", "content": "fast"}],
        model_candidates=["gemini-3.5-flash-lite"],
    )
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "frontier"}],
        model_candidates=["gemini-4-hydrogen"],
    )
    assert completions.create_calls[0]["timeout"] == 90.0
    assert completions.create_calls[1]["timeout"] == 180.0


def test_shared_exhausted_models_persists_rpd_across_clients() -> None:
    shared_exhausted: set[str] = set()
    calls_c1: list[str] = []
    calls_c2: list[str] = []

    def handler_c1(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls_c1.append(model)
        if model == "gemini-4-hydrogen":
            raise _http_error(
                RateLimitError,
                429,
                "Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel.",
            )
        return _fake_completion(content=f"c1 ok from {model}")

    def handler_c2(kwargs: dict[str, Any]) -> Any:
        model = kwargs["model"]
        calls_c2.append(model)
        return _fake_completion(content=f"c2 ok from {model}")

    sdk1, _ = _fake_client(create_handler=handler_c1)
    sdk2, _ = _fake_client(create_handler=handler_c2)

    client1 = AgentLLMClient(
        _make_config(),
        client=sdk1,
        exhausted_models=shared_exhausted,
    )
    client2 = AgentLLMClient(
        _make_config(),
        client=sdk2,
        exhausted_models=shared_exhausted,
    )

    r1 = client1.chat_with_tools(
        messages=[{"role": "user", "content": "topic 1"}],
        role_label="SceneWorker",
        model_candidates=["gemini-4-hydrogen", "gemini-3.8-flash"],
    )
    assert r1.model_used == "gemini-3.8-flash"
    assert calls_c1 == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert "gemini-4-hydrogen" in shared_exhausted
    assert "gemini-4-hydrogen" in client2.exhausted_models

    r2 = client2.chat_with_tools(
        messages=[{"role": "user", "content": "topic 2"}],
        role_label="SceneWorker",
        model_candidates=["gemini-4-hydrogen", "gemini-3.8-flash"],
    )
    assert r2.model_used == "gemini-3.8-flash"
    assert calls_c2 == ["gemini-3.8-flash"]


def _strict_tools_payload() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "validate_scene_code",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"code": {"type": "string"}},
                },
            },
        }
    ]


def test_chat_with_tools_caches_strict_strip_mode_across_turns() -> None:
    bad_requests = 0

    def handler(kwargs: dict[str, Any]) -> Any:
        nonlocal bad_requests
        tool_fn = kwargs["tools"][0]["function"]
        if "strict" in tool_fn:
            bad_requests += 1
            raise _http_error(BadRequestError, 400, "Invalid schema: strict is not supported")
        return _fake_completion(content="ok")

    fake_sdk, completions = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    for turn in range(5):
        res = llm.chat_with_tools(
            messages=[{"role": "user", "content": f"turn {turn}"}],
            tools=_strict_tools_payload(),
            role_label="Worker",
            model_candidates=["worker-primary"],
            slot0_sha256="slot0hash",
        )
        assert res.content == "ok"
        assert res.usage.slot0_sha256 == "slot0hash"

    assert bad_requests == 1
    assert len(completions.create_calls) == 6
    assert "strict" in completions.create_calls[0]["tools"][0]["function"]
    for call in completions.create_calls[1:]:
        assert "strict" not in call["tools"][0]["function"]


def test_chat_with_tools_upgrades_cached_strip_mode_and_avoids_infinite_retry() -> None:
    reject_additional_properties = False
    always_reject_even_stripped = False

    def handler(kwargs: dict[str, Any]) -> Any:
        tool_fn = kwargs["tools"][0]["function"]
        if always_reject_even_stripped:
            raise _http_error(
                BadRequestError,
                400,
                "Invalid schema: additionalProperties still rejected",
            )
        if "strict" in tool_fn:
            raise _http_error(BadRequestError, 400, "Invalid schema: strict is not supported")
        if reject_additional_properties and "additionalProperties" in tool_fn["parameters"]:
            raise _http_error(
                BadRequestError,
                400,
                "Invalid schema: additionalProperties is not supported",
            )
        return _fake_completion(content="ok")

    fake_sdk, completions = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    llm.chat_with_tools(
        messages=[{"role": "user", "content": "turn 1"}],
        tools=_strict_tools_payload(),
        model_candidates=["worker-primary"],
    )
    assert len(completions.create_calls) == 2
    assert "strict" not in completions.create_calls[1]["tools"][0]["function"]
    assert "additionalProperties" in completions.create_calls[1]["tools"][0]["function"]["parameters"]

    reject_additional_properties = True
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "turn 2"}],
        tools=_strict_tools_payload(),
        model_candidates=["worker-primary"],
    )
    assert len(completions.create_calls) == 4
    assert "strict" not in completions.create_calls[2]["tools"][0]["function"]
    assert "additionalProperties" in completions.create_calls[2]["tools"][0]["function"]["parameters"]
    assert "strict" not in completions.create_calls[3]["tools"][0]["function"]
    assert "additionalProperties" not in completions.create_calls[3]["tools"][0]["function"]["parameters"]

    llm.chat_with_tools(
        messages=[{"role": "user", "content": "turn 3"}],
        tools=_strict_tools_payload(),
        model_candidates=["worker-primary"],
    )
    assert len(completions.create_calls) == 5
    assert "additionalProperties" not in completions.create_calls[4]["tools"][0]["function"]["parameters"]

    always_reject_even_stripped = True
    with pytest.raises(BadRequestError):
        llm.chat_with_tools(
            messages=[{"role": "user", "content": "turn 4"}],
            tools=_strict_tools_payload(),
            model_candidates=["worker-primary"],
        )
    assert len(completions.create_calls) == 6


def test_chat_with_tools_shares_cached_strip_mode_across_threads() -> None:
    counter_lock = threading.Lock()
    bad_requests = 0

    def handler(kwargs: dict[str, Any]) -> Any:
        nonlocal bad_requests
        tool_fn = kwargs["tools"][0]["function"]
        if "strict" in tool_fn or "additionalProperties" in tool_fn["parameters"]:
            with counter_lock:
                bad_requests += 1
            raise _http_error(
                BadRequestError,
                400,
                "Invalid schema: strict and additionalProperties are not supported",
            )
        return _fake_completion(content="ok")

    fake_sdk, completions = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    wave1_barrier = threading.Barrier(6)

    def run_wave1(idx: int) -> str:
        wave1_barrier.wait()
        return llm.chat_with_tools(
            messages=[{"role": "user", "content": f"w1-{idx}"}],
            tools=_strict_tools_payload(),
            model_candidates=["worker-primary"],
        ).content

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(run_wave1, range(6))) == ["ok"] * 6

    bad_after_wave1 = bad_requests
    calls_after_wave1 = len(completions.create_calls)
    assert bad_after_wave1 >= 1

    wave2_barrier = threading.Barrier(6)

    def run_wave2(idx: int) -> str:
        wave2_barrier.wait()
        return llm.chat_with_tools(
            messages=[{"role": "user", "content": f"w2-{idx}"}],
            tools=_strict_tools_payload(),
            model_candidates=["worker-primary"],
        ).content

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(run_wave2, range(6))) == ["ok"] * 6

    assert bad_requests == bad_after_wave1
    assert len(completions.create_calls) == calls_after_wave1 + 6


def test_reset_cooldowns_clears_cached_tool_strip_mode() -> None:
    def handler(kwargs: dict[str, Any]) -> Any:
        tool_fn = kwargs["tools"][0]["function"]
        if "strict" in tool_fn:
            raise _http_error(BadRequestError, 400, "Invalid schema: strict is not supported")
        return _fake_completion(content="ok")

    fake_sdk, completions = _fake_client(create_handler=handler)
    llm = AgentLLMClient(_make_config(), client=fake_sdk)

    llm.chat_with_tools(
        messages=[{"role": "user", "content": "1"}],
        tools=_strict_tools_payload(),
        model_candidates=["worker-primary"],
    )
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "2"}],
        tools=_strict_tools_payload(),
        model_candidates=["worker-primary"],
    )
    assert len(completions.create_calls) == 3

    llm.reset_cooldowns()
    llm.chat_with_tools(
        messages=[{"role": "user", "content": "3"}],
        tools=_strict_tools_payload(),
        model_candidates=["worker-primary"],
    )
    assert len(completions.create_calls) == 5
    assert "strict" in completions.create_calls[3]["tools"][0]["function"]
    assert "strict" not in completions.create_calls[4]["tools"][0]["function"]

